#!/usr/bin/env python3
"""
Preprocessing utilities for ThyroidXL and TN5000 ROI classification.

The default configuration preserves the v1.6 baseline. Additional crop and
intensity-standardization modes are explicit opt-in candidates for v2.0.
"""

import math
import zipfile
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageFilter


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NYUL_PERCENTILES = (1.0, 10.0, 25.0, 50.0, 75.0, 90.0, 99.0)
_VALID_CROP_MODES = {"letterbox", "square"}
_VALID_INTENSITY_MODES = {
    "none",
    "percentile",
    "robust_z",
    "nyul",
    "gaussian_highpass",
}


class UnifiedThyroidPreprocessor:
    """Applies one explicit, deterministic preprocessing profile to every split."""

    def __init__(
        self,
        target_size: int = 224,
        context_padding: float = 0.15,
        crop_mode: str = "letterbox",
        intensity_mode: str = "none",
        percentile_low: float = 1.0,
        percentile_high: float = 99.0,
        robust_z_clip: float = 3.0,
        nyul_landmarks: Optional[Sequence[float]] = None,
        highpass_sigma: float = 5.0,
    ):
        if target_size < 1:
            raise ValueError("target_size must be positive.")
        if context_padding < 0:
            raise ValueError("context_padding cannot be negative.")
        if crop_mode not in _VALID_CROP_MODES:
            raise ValueError(f"Unsupported crop_mode: {crop_mode}")
        if intensity_mode not in _VALID_INTENSITY_MODES:
            raise ValueError(f"Unsupported intensity_mode: {intensity_mode}")
        if not 0 <= percentile_low < percentile_high <= 100:
            raise ValueError("Percentile bounds must satisfy 0 <= low < high <= 100.")
        if robust_z_clip <= 0:
            raise ValueError("robust_z_clip must be positive.")
        if not math.isfinite(highpass_sigma) or highpass_sigma <= 0:
            raise ValueError("highpass_sigma must be finite and positive.")

        self.target_size = target_size
        self.context_padding = context_padding
        self.crop_mode = crop_mode
        self.intensity_mode = intensity_mode
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high
        self.robust_z_clip = robust_z_clip
        self.nyul_landmarks = self._validate_nyul_landmarks(nyul_landmarks)
        self.highpass_sigma = highpass_sigma

        if self.intensity_mode == "nyul" and self.nyul_landmarks is None:
            raise ValueError("nyul_landmarks are required when intensity_mode is 'nyul'.")

    @staticmethod
    def _validate_nyul_landmarks(
        landmarks: Optional[Sequence[float]],
    ) -> Optional[np.ndarray]:
        if landmarks is None:
            return None

        validated = np.asarray(landmarks, dtype=np.float32)
        if validated.shape != (len(NYUL_PERCENTILES),):
            raise ValueError(
                "nyul_landmarks must contain one value for each configured percentile."
            )
        if not np.isfinite(validated).all():
            raise ValueError("nyul_landmarks must be finite.")
        return UnifiedThyroidPreprocessor._strictly_increasing(validated)

    @staticmethod
    def _strictly_increasing(values: np.ndarray) -> np.ndarray:
        adjusted = np.asarray(values, dtype=np.float32).copy()
        for index in range(1, len(adjusted)):
            adjusted[index] = max(adjusted[index], adjusted[index - 1] + 1e-3)
        return adjusted

    @staticmethod
    def _validate_box(
        box_x0: int,
        box_x1: int,
        box_y0: int,
        box_y1: int,
    ) -> None:
        if box_x1 <= box_x0 or box_y1 <= box_y0:
            raise ValueError("Bounding box must have positive area.")

    def load_thyroidxl_image(
        self,
        rel_path: Union[str, Path],
        root_dir: Union[str, Path],
    ) -> Image.Image:
        """Loads a ThyroidXL image from disk."""
        full_path = Path(root_dir) / rel_path
        if not full_path.exists():
            raise FileNotFoundError(f"ThyroidXL image not found: {full_path}")
        return Image.open(full_path)

    def load_tn5000_image(
        self,
        zip_ref: zipfile.ZipFile,
        rel_zip_path: str,
    ) -> Image.Image:
        """Loads a TN5000 JPEG image from an open archive."""
        with zip_ref.open(rel_zip_path) as file_handle:
            image = Image.open(file_handle)
            image.load()
        return image

    def crop_with_context(
        self,
        image: Image.Image,
        box_x0: int,
        box_x1: int,
        box_y0: int,
        box_y1: int,
    ) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        """
        Extracts a 15%-context ROI using the configured rectangular or square policy.

        Square crops are shifted within the image when possible rather than padded
        before preprocessing. A source image smaller than the requested square is
        returned at its available bounds.
        """
        self._validate_box(box_x0, box_x1, box_y0, box_y1)
        image_width, image_height = image.size
        if not 0 <= box_x0 < box_x1 <= image_width:
            raise ValueError("Bounding box x-coordinates fall outside the image.")
        if not 0 <= box_y0 < box_y1 <= image_height:
            raise ValueError("Bounding box y-coordinates fall outside the image.")

        box_width = box_x1 - box_x0
        box_height = box_y1 - box_y0
        context_x = self.context_padding * box_width
        context_y = self.context_padding * box_height

        crop_x0 = max(0, int(math.floor(box_x0 - context_x)))
        crop_x1 = min(image_width, int(math.ceil(box_x1 + context_x)))
        crop_y0 = max(0, int(math.floor(box_y0 - context_y)))
        crop_y1 = min(image_height, int(math.ceil(box_y1 + context_y)))

        if self.crop_mode == "square":
            crop_x0, crop_x1, crop_y0, crop_y1 = self._square_crop_bounds(
                image_width,
                image_height,
                crop_x0,
                crop_x1,
                crop_y0,
                crop_y1,
            )

        crop = image.crop((crop_x0, crop_y0, crop_x1, crop_y1))
        return crop, (crop_x0, crop_x1, crop_y0, crop_y1)

    @staticmethod
    def _square_crop_bounds(
        image_width: int,
        image_height: int,
        crop_x0: int,
        crop_x1: int,
        crop_y0: int,
        crop_y1: int,
    ) -> Tuple[int, int, int, int]:
        crop_width = crop_x1 - crop_x0
        crop_height = crop_y1 - crop_y0
        side_length = max(crop_width, crop_height)

        if side_length <= 0:
            raise ValueError("Context crop must have positive area.")

        target_width = min(side_length, image_width)
        target_height = min(side_length, image_height)
        centre_x = (crop_x0 + crop_x1) / 2.0
        centre_y = (crop_y0 + crop_y1) / 2.0

        square_x0 = int(math.floor(centre_x - target_width / 2.0))
        square_y0 = int(math.floor(centre_y - target_height / 2.0))
        square_x0 = min(max(square_x0, 0), image_width - target_width)
        square_y0 = min(max(square_y0, 0), image_height - target_height)

        return (
            square_x0,
            square_x0 + target_width,
            square_y0,
            square_y0 + target_height,
        )

    def harmonize_color_space(self, crop: Image.Image) -> Image.Image:
        """Converts an image to replicated BT.601 grayscale."""
        grayscale = crop.convert("L")
        return Image.merge("RGB", (grayscale, grayscale, grayscale))

    def standardize_intensity(self, crop: Image.Image) -> Image.Image:
        """
        Applies the selected deterministic intensity transform to a grayscale crop.

        The caller must invoke this before resizing and padding, so padding pixels
        never influence per-crop statistics.
        """
        grayscale = np.asarray(crop.convert("L"), dtype=np.float32)

        if self.intensity_mode == "none":
            standardized = grayscale
        elif self.intensity_mode == "percentile":
            standardized = self._percentile_min_max(grayscale)
        elif self.intensity_mode == "robust_z":
            standardized = self._robust_z_score(grayscale)
        elif self.intensity_mode == "gaussian_highpass":
            residual, scale = self.gaussian_highpass_residual(crop)
            return self.encode_gaussian_highpass_residual(residual, scale)
        else:
            standardized = self._nyul_standardize(grayscale)

        standardized_uint8 = np.clip(np.rint(standardized), 0, 255).astype(np.uint8)
        standardized_gray = Image.fromarray(standardized_uint8, mode="L")
        return Image.merge("RGB", (standardized_gray, standardized_gray, standardized_gray))

    def _percentile_min_max(self, values: np.ndarray) -> np.ndarray:
        lower = float(np.percentile(values, self.percentile_low))
        upper = float(np.percentile(values, self.percentile_high))
        if upper - lower < 1e-6:
            return np.full_like(values, 127.5)

        clipped = np.clip(values, lower, upper)
        return (clipped - lower) * (255.0 / (upper - lower))

    def _robust_z_score(self, values: np.ndarray) -> np.ndarray:
        median = float(np.median(values))
        median_absolute_deviation = float(np.median(np.abs(values - median)))
        robust_scale = 1.4826 * median_absolute_deviation
        if robust_scale < 1e-6:
            standardized = np.zeros_like(values)
        else:
            standardized = (values - median) / robust_scale

        clipped = np.clip(standardized, -self.robust_z_clip, self.robust_z_clip)
        return (clipped + self.robust_z_clip) * (255.0 / (2.0 * self.robust_z_clip))

    def _nyul_standardize(self, values: np.ndarray) -> np.ndarray:
        if self.nyul_landmarks is None:
            raise RuntimeError("Nyul landmarks are not configured.")

        source_landmarks = np.percentile(values, NYUL_PERCENTILES).astype(np.float32)
        source_landmarks = self._strictly_increasing(source_landmarks)
        source_points = np.concatenate(([0.0], source_landmarks, [255.0]))
        target_points = np.concatenate(([0.0], self.nyul_landmarks, [255.0]))
        target_points = self._strictly_increasing(target_points)
        return np.interp(values, source_points, target_points).astype(np.float32)

    def gaussian_highpass_residual(
        self,
        crop: Image.Image,
    ) -> Tuple[np.ndarray, float]:
        """Return I - GaussianBlur(I) and its robust 99th-percentile absolute scale."""
        grayscale = crop.convert("L")
        values = np.asarray(grayscale, dtype=np.float32)
        blurred = np.asarray(
            grayscale.filter(ImageFilter.GaussianBlur(radius=self.highpass_sigma)),
            dtype=np.float32,
        )
        residual = values - blurred
        scale = float(np.percentile(np.abs(residual), 99.0))
        return residual, scale

    @staticmethod
    def encode_gaussian_highpass_residual(
        residual: np.ndarray,
        scale: float,
    ) -> Image.Image:
        """Map signed residuals symmetrically to an RGB image in the 0-255 range."""
        if scale < 1e-6:
            standardized = np.full_like(residual, 127.5, dtype=np.float32)
        else:
            standardized = 127.5 + residual * (127.5 / scale)
        encoded = np.clip(np.rint(standardized), 0, 255).astype(np.uint8)
        gray = Image.fromarray(encoded, mode="L")
        return Image.merge("RGB", (gray, gray, gray))

    @classmethod
    def fit_nyul_landmarks(
        cls,
        grayscale_crops: Iterable[Image.Image],
    ) -> Tuple[float, ...]:
        """
        Fits frozen Nyul landmarks from ThyroidXL training crops only.

        The caller is responsible for supplying only approved training samples and
        serializing the returned values with the run configuration.
        """
        landmark_rows = []
        for crop in grayscale_crops:
            values = np.asarray(crop.convert("L"), dtype=np.float32)
            if values.size == 0:
                raise ValueError("Cannot fit Nyul landmarks from an empty crop.")
            landmark_rows.append(np.percentile(values, NYUL_PERCENTILES))

        if not landmark_rows:
            raise ValueError("At least one training crop is required for Nyul fitting.")

        fitted = np.median(np.stack(landmark_rows, axis=0), axis=0)
        return tuple(cls._strictly_increasing(fitted).tolist())

    def resize_and_pad(
        self,
        image: Image.Image,
    ) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        """Resizes while preserving aspect ratio, then symmetrically zero-pads."""
        original_width, original_height = image.size
        scale = self.target_size / max(original_width, original_height)
        resized_width = max(1, int(round(original_width * scale)))
        resized_height = max(1, int(round(original_height * scale)))
        resized = image.resize(
            (resized_width, resized_height),
            Image.Resampling.BILINEAR,
        )

        total_padding_width = self.target_size - resized_width
        total_padding_height = self.target_size - resized_height
        padding_left = total_padding_width // 2
        padding_right = total_padding_width - padding_left
        padding_top = total_padding_height // 2
        padding_bottom = total_padding_height - padding_top

        canvas = Image.new(
            "RGB",
            (self.target_size, self.target_size),
            (0, 0, 0),
        )
        canvas.paste(resized, (padding_left, padding_top))
        return canvas, (padding_left, padding_top, padding_right, padding_bottom)

    def normalize(self, canvas: Image.Image) -> np.ndarray:
        """Converts a canvas to an ImageNet-normalized CHW float32 array."""
        array = np.asarray(canvas, dtype=np.float32) / 255.0
        normalized = (array - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(normalized, (2, 0, 1))

    def preprocess_sample(
        self,
        image: Image.Image,
        box_x0: int,
        box_x1: int,
        box_y0: int,
        box_y1: int,
    ) -> Tuple[np.ndarray, Image.Image, Image.Image]:
        """Runs crop, grayscale, intensity standardization, resize, and normalization."""
        crop, _ = self.crop_with_context(image, box_x0, box_x1, box_y0, box_y1)
        harmonized = self.harmonize_color_space(crop)
        standardized = self.standardize_intensity(harmonized)
        canvas, _ = self.resize_and_pad(standardized)
        normalized = self.normalize(canvas)
        return normalized, crop, canvas
