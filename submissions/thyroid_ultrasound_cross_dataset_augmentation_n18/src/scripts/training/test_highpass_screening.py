import unittest
from types import SimpleNamespace

from scripts.training.run_highpass_screening import PROFILES, build_command


class HighpassScreeningRunnerTests(unittest.TestCase):
    def test_builds_three_no_augmentation_validation_only_runs(self):
        args = SimpleNamespace(
            seed=42,
            epochs=50,
            batch_size=32,
            learning_rate=1e-4,
            weight_decay=1e-2,
            num_workers=0,
            output_dir="outputs/models/highpass_screening",
            cpu=False,
        )

        commands = [build_command(args, profile) for profile in PROFILES]

        self.assertEqual(len(commands), 3)
        for profile, command in zip(PROFILES, commands):
            self.assertIn(profile, command)
            self.assertIn("42", command)
            self.assertIn("C0_none", command)
            self.assertIn("--validation-only", command)
            self.assertNotIn("--evaluate-external", command)
            self.assertNotIn("--evaluate-internal-test-only", command)


if __name__ == "__main__":
    unittest.main()
