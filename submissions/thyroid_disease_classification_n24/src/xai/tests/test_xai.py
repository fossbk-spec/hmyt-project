"""Unit tests kiểm định module XAI (TreeSHAP) cho Thyroid-CDSS."""

import unittest
import numpy as np

from xai.explainer import ThyroidTreeExplainer
from xai.schemas import LocalExplanation


class TestThyroidTreeExplainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.explainer = ThyroidTreeExplainer(feature_set="TH2")

    def test_explainer_initialization(self):
        self.assertEqual(len(self.explainer.feature_names), 21)
        self.assertEqual(len(self.explainer.expected_values), 3)
        self.assertIn("TSH", self.explainer.feature_names)
        self.assertIn("FTI", self.explainer.feature_names)
        self.assertIn("TT4", self.explainer.feature_names)
        # Verify base expected values
        self.assertGreater(self.explainer.expected_values[0], 0.0)  # Negative is majority
        self.assertLess(self.explainer.expected_values[1], 0.0)     # Compensated is minority
        self.assertLess(self.explainer.expected_values[2], 0.0)     # Primary is minority

    def test_local_explanation_primary_hypothyroid(self):
        # Case: Primary Hypothyroid
        patient = {
            "age": 65,
            "TSH": 28.5,
            "TT4": 35.0,
            "FTI": 30.4,
            "T3": 1.2,
            "T4U": 1.15,
            "sex": "F",
        }
        res: LocalExplanation = self.explainer.explain_patient(patient)

        self.assertEqual(res.explained_class, "primary")
        self.assertGreater(res.predicted_probability, 0.90)
        self.assertTrue(res.is_additive)
        self.assertLess(res.additivity_residual, 1e-10)
        self.assertEqual(len(res.top_features), 5)
        self.assertEqual(len(res.all_features), 21)

        # Check ranking order
        abs_vals = [f.abs_shap for f in res.top_features]
        self.assertEqual(abs_vals, sorted(abs_vals, reverse=True))

        # TSH or FTI should be among the top driving features
        top_names = [f.feature for f in res.top_features]
        self.assertTrue("TSH" in top_names or "FTI" in top_names)

    def test_local_explanation_negative(self):
        # Case: Euthyroid Normal Patient
        patient = {
            "age": 45,
            "TSH": 1.5,
            "TT4": 110.0,
            "FTI": 105.0,
            "T3": 2.1,
            "T4U": 1.05,
            "sex": "F",
        }
        res = self.explainer.explain_patient(patient)
        self.assertEqual(res.explained_class, "negative")
        self.assertGreater(res.predicted_probability, 0.95)
        self.assertTrue(res.is_additive)
        self.assertLess(res.additivity_residual, 1e-10)

    def test_local_explanation_compensated(self):
        # Case: Compensated Hypothyroid (High TSH, Normal FTI)
        patient = {
            "age": 52,
            "TSH": 8.5,
            "TT4": 98.0,
            "FTI": 92.0,
            "T3": 1.8,
            "T4U": 1.07,
            "sex": "M",
        }
        res = self.explainer.explain_patient(patient)
        self.assertEqual(res.explained_class, "compensated")
        self.assertTrue(res.is_additive)
        self.assertLess(res.additivity_residual, 1e-10)


if __name__ == "__main__":
    unittest.main()
