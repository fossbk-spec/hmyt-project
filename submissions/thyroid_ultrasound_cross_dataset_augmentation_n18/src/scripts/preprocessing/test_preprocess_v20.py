import unittest
import csv
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.data_loading.dataset import UltrasoundAugmentor
from scripts.preprocessing.fit_nyul_landmarks import fit_landmarks
from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor


class PreprocessorV20Tests(unittest.TestCase):
    def setUp(self):
        gradient = np.tile(np.arange(100, dtype=np.uint8), (80, 1))
        self.image = Image.fromarray(gradient, mode="L").convert("RGB")

    def test_square_context_crop_has_equal_dimensions_when_image_allows_it(self):
        preprocessor = UnifiedThyroidPreprocessor(crop_mode="square")
        crop, _ = preprocessor.crop_with_context(self.image, 20, 60, 25, 45)

        self.assertEqual(crop.width, crop.height)

    def test_percentile_standardization_returns_three_channels_with_valid_range(self):
        preprocessor = UnifiedThyroidPreprocessor(intensity_mode="percentile")
        standardized = preprocessor.standardize_intensity(self.image)

        array = np.asarray(standardized)
        self.assertEqual(standardized.mode, "RGB")
        self.assertGreaterEqual(array.min(), 0)
        self.assertLessEqual(array.max(), 255)
        self.assertTrue(np.array_equal(array[..., 0], array[..., 1]))
        self.assertTrue(np.array_equal(array[..., 1], array[..., 2]))

    def test_robust_z_handles_constant_crop(self):
        constant_image = Image.new("RGB", (20, 20), (90, 90, 90))
        preprocessor = UnifiedThyroidPreprocessor(intensity_mode="robust_z")

        standardized = preprocessor.standardize_intensity(constant_image)
        values = np.asarray(standardized)

        self.assertTrue(np.all(values == values[0, 0, 0]))
        self.assertIn(int(values[0, 0, 0]), (127, 128))

    def test_gaussian_highpass_maps_constant_crop_to_neutral_gray(self):
        constant_image = Image.new("RGB", (40, 30), (90, 90, 90))
        preprocessor = UnifiedThyroidPreprocessor(
            intensity_mode="gaussian_highpass",
            highpass_sigma=3,
        )

        standardized = preprocessor.standardize_intensity(constant_image)

        values = np.asarray(standardized)
        self.assertTrue(np.all(values == values[0, 0, 0]))
        self.assertIn(int(values[0, 0, 0]), (127, 128))

    def test_gaussian_highpass_preserves_signed_edges_and_input_range(self):
        step = np.zeros((64, 64), dtype=np.uint8)
        step[:, 32:] = 200
        image = Image.fromarray(step, mode="L")
        preprocessor = UnifiedThyroidPreprocessor(
            intensity_mode="gaussian_highpass",
            highpass_sigma=5,
        )

        residual, scale = preprocessor.gaussian_highpass_residual(image)
        standardized = np.asarray(preprocessor.standardize_intensity(image))

        self.assertGreater(scale, 0)
        self.assertLess(float(residual[:, 30].mean()), 0)
        self.assertGreater(float(residual[:, 33].mean()), 0)
        self.assertLessEqual(int(standardized.max()), 255)
        self.assertGreaterEqual(int(standardized.min()), 0)
        self.assertTrue(np.array_equal(standardized[..., 0], standardized[..., 2]))

    def test_nyul_landmarks_fit_and_apply(self):
        dark_crop = Image.new("L", (10, 10), 50)
        bright_crop = Image.new("L", (10, 10), 180)
        landmarks = UnifiedThyroidPreprocessor.fit_nyul_landmarks(
            [dark_crop, bright_crop]
        )
        preprocessor = UnifiedThyroidPreprocessor(
            intensity_mode="nyul",
            nyul_landmarks=landmarks,
        )

        standardized = preprocessor.standardize_intensity(self.image)

        self.assertEqual(len(landmarks), 7)
        self.assertEqual(standardized.size, self.image.size)

    def test_nyul_fit_uses_only_training_manifest_rows(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory)
            rows = []
            for split, pixel_value in (("train", 50), ("validation", 180)):
                relative_path = Path("images") / f"{split}.png"
                image_path = workspace / relative_path
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("L", (20, 20), pixel_value).save(image_path)
                rows.append({
                    "derived_partition": split,
                    "rel_image_path": relative_path.as_posix(),
                    "box_x0": 5,
                    "box_x1": 15,
                    "box_y0": 5,
                    "box_y1": 15,
                })

            manifest_path = workspace / "manifest.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as file_handle:
                writer = csv.DictWriter(file_handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)

            landmarks = fit_landmarks(manifest_path, workspace)

        self.assertEqual(len(landmarks), 7)
        self.assertTrue(all(49.0 <= value <= 51.0 for value in landmarks))


class UltrasoundAugmentorTests(unittest.TestCase):
    def test_inactive_augmentation_leaves_crop_unchanged(self):
        image = Image.new("RGB", (64, 48), (120, 120, 120))
        augmentor = UltrasoundAugmentor(
            use_geometric=False,
            use_photometric=False,
            use_noise=False,
            rng=np.random.default_rng(101),
        )

        augmented = augmentor(image)

        self.assertTrue(np.array_equal(np.asarray(augmented), np.asarray(image)))

    def test_active_c7_augmentation_preserves_image_size_and_mode(self):
        image = Image.new("RGB", (64, 48), (120, 120, 120))
        augmentor = UltrasoundAugmentor(
            use_geometric=True,
            use_photometric=True,
            use_noise=True,
            rng=np.random.default_rng(103),
        )

        augmented = augmentor(image)

        self.assertEqual(augmented.size, image.size)
        self.assertEqual(augmented.mode, image.mode)


if __name__ == "__main__":
    unittest.main()

