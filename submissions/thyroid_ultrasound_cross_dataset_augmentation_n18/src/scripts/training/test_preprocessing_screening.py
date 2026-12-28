import unittest
from types import SimpleNamespace

from scripts.training.run_preprocessing_screening import (
    SCREENING_PROFILES,
    build_command,
    build_external_evaluation_command,
    build_internal_test_evaluation_command,
    build_comparison,
)


class PreprocessingScreeningRunnerTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            seed=42,
            epochs=50,
            batch_size=32,
            learning_rate=1e-4,
            weight_decay=1e-2,
            num_workers=0,
            output_dir="outputs/models/preprocessing_screening",
            nyul_landmarks="outputs/preprocessing/nyul_landmarks.json",
            cpu=False,
        )

    def test_builds_three_shared_seed_validation_only_commands(self):
        commands = [build_command(self.args, profile) for profile in SCREENING_PROFILES]

        self.assertEqual(len(commands), 3)
        for profile, command in zip(SCREENING_PROFILES, commands):
            self.assertIn(profile, command)
            self.assertIn("42", command)
            self.assertIn("C0_none", command)
            self.assertIn("v16", command)
            self.assertIn("--validation-only", command)
            self.assertNotIn("--evaluate-external", command)
        self.assertIn("--nyul-landmarks", commands[-1])
        self.assertNotIn("--nyul-landmarks", commands[0])

    def test_comparison_uses_validation_auc_pairwise_differences_and_tie_order(self):
        scores = {
            "p_base": 0.80,
            "p_percentile": 0.82,
            "p_nyul": 0.82,
        }
        records = []
        for profile in SCREENING_PROFILES:
            records.append({
                "preprocess_profile": profile,
                "best_epoch": 4,
                "locked_threshold": 0.5,
                "validation_metrics": {
                    "auc": scores[profile],
                    "accuracy": 0.7,
                    "balanced_accuracy": 0.7,
                    "sensitivity": 0.6,
                    "specificity": 0.8,
                },
            })

        comparison = build_comparison(records, seed=42)

        self.assertEqual(comparison["screening_leader"], "p_percentile")
        self.assertAlmostEqual(comparison["profiles"][1]["delta_auc_vs_p_base"], 0.02)
        self.assertEqual(
            comparison["candidate_pairwise_auc_differences"][0]["delta_auc_a_minus_b"],
            0.0,
        )

    def test_external_evaluation_commands_reuse_checkpoints_without_training(self):
        for profile in SCREENING_PROFILES:
            command = build_external_evaluation_command(self.args, profile)
            self.assertIn("--evaluate-external", command)
            self.assertIn("--evaluate-only", command)
            self.assertIn(profile, command)
            self.assertIn("42", command)
            self.assertNotIn("--validation-only", command)

    def test_internal_test_evaluation_commands_reuse_checkpoints_without_training(self):
        for profile in SCREENING_PROFILES:
            command = build_internal_test_evaluation_command(self.args, profile)
            self.assertIn("--evaluate-internal-test-only", command)
            self.assertIn(profile, command)
            self.assertIn("42", command)
            self.assertNotIn("--validation-only", command)


if __name__ == "__main__":
    unittest.main()
