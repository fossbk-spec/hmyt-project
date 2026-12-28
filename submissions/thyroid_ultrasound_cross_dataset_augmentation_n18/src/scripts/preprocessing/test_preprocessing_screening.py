import unittest

import numpy as np
from PIL import Image

from scripts.preprocessing.verify_cross_dataset_preprocess import (
    build_preprocessor,
    make_labeled_panel,
)


class PreprocessingOutputTests(unittest.TestCase):
    def test_gallery_panel_includes_caption_and_preserves_image(self):
        image = Image.new("RGB", (4, 3), (10, 20, 30))
        panel = make_labeled_panel("Original image", image)
        panel_array = np.asarray(panel)
        image_left = (panel.width - image.width) // 2

        self.assertEqual(panel.height, image.height + 22)
        self.assertTrue(np.any(np.any(panel_array[:22] != (40, 40, 40), axis=2)))
        np.testing.assert_array_equal(
            panel_array[22:, image_left:image_left + image.width],
            np.asarray(image),
        )

    def test_all_screening_profiles_produce_preprocessed_canvases(self):
        image_values = np.tile(np.arange(64, dtype=np.uint8) * 3, (64, 1))
        image = Image.fromarray(image_values, mode="L")
        nyul_landmarks = (5, 25, 50, 90, 130, 180, 240)
        outputs = {}

        for profile in ("p_base", "p_percentile", "p_nyul"):
            preprocessor = build_preprocessor(profile, nyul_landmarks)
            _, _, canvas = preprocessor.preprocess_sample(image, 8, 56, 8, 56)
            outputs[profile] = np.asarray(canvas)
            self.assertEqual(outputs[profile].shape, (224, 224, 3))

        for profile in ("p_percentile", "p_nyul"):
            self.assertFalse(
                np.array_equal(outputs["p_base"], outputs[profile]),
                f"{profile} should produce a different intensity-preprocessed canvas.",
            )


if __name__ == "__main__":
    unittest.main()
