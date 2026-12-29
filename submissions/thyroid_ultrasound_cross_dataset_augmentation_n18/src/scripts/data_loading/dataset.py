#!/usr/bin/env python3
"""
scripts/data_loading/dataset.py
PyTorch Dataset and DataLoader implementations for ThyroidXL and TN5000.
Strictly adheres to:
- Research Protocol v1.6 Section 9 (Factorial Augmentation Design)
- Research Protocol v1.6 Section 10 (Unified Preprocessing Pipeline)
"""

import csv
import zipfile
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
from PIL import Image

from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor

class UltrasoundAugmentor:
    """
    Ultrasound-specific augmentation module complying with Protocol v1.6 Section 9.
    Implements 2^3 factorial conditions:
    - Factor A (Geometric): Horizontal flip (p=0.5) + Rotation in [-8, 8) deg (p=0.5)
    - Factor B (Photometric): Contrast in [0.9925, 1.0075] (p=0.5) + Brightness shift [-2, +2] (p=0.5)
    - Factor C (Noise): Independent multiplicative noise N(0, 0.005^2) (p=0.5)
    """
    def __init__(
        self,
        use_geometric: bool = False,
        use_photometric: bool = False,
        use_noise: bool = False,
        rng: Optional[np.random.Generator] = None
    ):
        self.use_geometric = use_geometric
        self.use_photometric = use_photometric
        self.use_noise = use_noise
        self.rng = rng if rng is not None else np.random.default_rng()

    def __call__(self, crop_pil: Image.Image) -> Image.Image:
        """
        Applies active augmentation factors to the raw context crop
        before aspect-preserving resizing and padding.
        """
        img = crop_pil.copy()

        # 1. Geometric transforms
        if self.use_geometric:
            # Horizontal flip
            if self.rng.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            # Center rotation [-8, 8) degrees
            if self.rng.random() < 0.5:
                angle = float(self.rng.uniform(-8.0, 8.0))
                # Rotate about center, bilinear, expand=False
                img = img.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False)

        # 2. Photometric & Noise transforms (computed in float32 on [0, 255])
        if self.use_photometric or self.use_noise:
            arr = np.array(img, dtype=np.float32)

            if self.use_photometric:
                # Contrast adjustment
                if self.rng.random() < 0.5:
                    c = float(self.rng.uniform(0.9925, 1.0075))
                    arr = (arr - 127.5) * c + 127.5

                # Brightness shift
                if self.rng.random() < 0.5:
                    b = float(self.rng.uniform(-2.0, 2.0))
                    arr = arr + b

            if self.use_noise:
                # Multiplicative noise: I_aug = I * (1 + eta), eta ~ N(0, 0.005^2)
                if self.rng.random() < 0.5:
                    eta = self.rng.normal(loc=0.0, scale=0.005, size=arr.shape).astype(np.float32)
                    arr = arr * (1.0 + eta)

            # Strict clipping to [0, 255] and round to uint8
            arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)

        return img


class ThyroidXLDataset:
    """
    PyTorch-compatible dataset for ThyroidXL (train, val, test partitions).
    """
    def __init__(
        self,
        manifest_path: str,
        workspace_dir: str,
        split: str = "train",
        augmentor: Optional[UltrasoundAugmentor] = None,
        preprocessor: Optional[UnifiedThyroidPreprocessor] = None,
        cache_crops: bool = True
    ):
        self.workspace_dir = Path(workspace_dir)
        self.split = split
        self.augmentor = augmentor if split == "train" else None
        self.preprocessor = preprocessor if preprocessor is not None else UnifiedThyroidPreprocessor()
        self.cache_crops = cache_crops
        self._crop_cache: Dict[int, Image.Image] = {}

        # Standardize split name ('val' -> 'validation')
        target_partition = "validation" if split in ("val", "validation") else split

        # Load samples filtered by derived_partition
        self.samples = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["derived_partition"] == target_partition:
                    self.samples.append(row)

        print(f"[ThyroidXLDataset] Initialized '{split}' partition: {len(self.samples)} samples (cache_crops={cache_crops}).")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.samples[idx]
        sample_id = row["sample_id"]
        patient_id = row["patient_id"]
        label = float(row["label"])

        # 1. Retrieve or compute 15% context crop
        if self.cache_crops and idx in self._crop_cache:
            crop = self._crop_cache[idx]
        else:
            box_x0 = int(row["box_x0"])
            box_x1 = int(row["box_x1"])
            box_y0 = int(row["box_y0"])
            box_y1 = int(row["box_y1"])

            raw_img = self.preprocessor.load_thyroidxl_image(row["rel_image_path"], self.workspace_dir)
            crop, _ = self.preprocessor.crop_with_context(raw_img, box_x0, box_x1, box_y0, box_y1)
            crop = self.preprocessor.harmonize_color_space(crop)
            crop = self.preprocessor.standardize_intensity(crop)
            if self.cache_crops:
                self._crop_cache[idx] = crop

        # 2. Apply augmentation if training (on a copy so cache remains pristine)
        if self.augmentor is not None:
            crop = self.augmentor(crop)

        canvas, _ = self.preprocessor.resize_and_pad(crop)

        tensor = self.preprocessor.normalize(canvas)

        return {
            "image": tensor,
            "label": label,
            "sample_id": sample_id,
            "patient_id": patient_id,
            "is_duplicate": int(row["is_exact_duplicate"])
        }


class TN5000Dataset:
    """
    PyTorch-compatible dataset for external benchmark TN5000.
    """
    def __init__(
        self,
        manifest_path: str,
        zip_path: str,
        split: str = "test",
        primary_only: bool = True,
        preprocessor: Optional[UnifiedThyroidPreprocessor] = None,
        cache_crops: bool = True
    ):
        self.zip_path = Path(zip_path)
        self.split = split
        self.primary_only = primary_only
        self.preprocessor = preprocessor if preprocessor is not None else UnifiedThyroidPreprocessor()
        self.cache_crops = cache_crops
        self._crop_cache: Dict[int, Image.Image] = {}

        # Open zip reference for random access
        self.zip_ref = zipfile.ZipFile(self.zip_path, "r")

        # Load samples filtered by partition and primary_eval flag
        self.samples = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["partition"] == split:
                    if primary_only and int(row["primary_eval"]) == 0:
                        continue  # Skip anomalous cases (e.g. 004092) in primary benchmark
                    self.samples.append(row)

        print(f"[TN5000Dataset] Initialized '{split}' partition: {len(self.samples)} samples (primary_only={primary_only}, cache_crops={cache_crops}).")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.samples[idx]
        sample_id = row["sample_id"]
        patient_id = row["patient_id"]
        label = float(row["label"])

        # 1. Retrieve or compute 15% context crop
        if self.cache_crops and idx in self._crop_cache:
            crop = self._crop_cache[idx]
        else:
            box_x0 = int(row["box_x0"])
            box_x1 = int(row["box_x1"])
            box_y0 = int(row["box_y0"])
            box_y1 = int(row["box_y1"])

            raw_img = self.preprocessor.load_tn5000_image(self.zip_ref, row["rel_image_zip_path"])
            crop, _ = self.preprocessor.crop_with_context(raw_img, box_x0, box_x1, box_y0, box_y1)
            crop = self.preprocessor.harmonize_color_space(crop)
            crop = self.preprocessor.standardize_intensity(crop)
            if self.cache_crops:
                self._crop_cache[idx] = crop

        # 2. Aspect-ratio preserving resize and symmetric zero-canvas padding to 224x224
        canvas, _ = self.preprocessor.resize_and_pad(crop)

        # 3. Normalize with ImageNet mean & std -> (3, 224, 224) float32
        tensor = self.preprocessor.normalize(canvas)

        return {
            "image": tensor,
            "label": label,
            "sample_id": sample_id,
            "patient_id": patient_id,
            "primary_eval": int(row["primary_eval"])
        }

    def close(self):
        if self.zip_ref:
            self.zip_ref.close()
