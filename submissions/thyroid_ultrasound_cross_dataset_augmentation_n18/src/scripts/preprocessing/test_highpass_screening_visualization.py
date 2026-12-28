import unittest

from scripts.preprocessing.visualize_highpass_screening import profile_names


class HighpassVisualizationTests(unittest.TestCase):
    def test_selects_configured_sigma_profiles_and_baseline(self):
        self.assertEqual(
            profile_names([15, 20]),
            ("p_base", "p_hp_sigma15", "p_hp_sigma20"),
        )

    def test_rejects_duplicate_or_unconfigured_sigmas(self):
        with self.assertRaises(ValueError):
            profile_names([15, 15])
        with self.assertRaises(ValueError):
            profile_names([12])


if __name__ == "__main__":
    unittest.main()
