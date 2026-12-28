"""Unit tests cho ContextBuilder."""

import unittest
from unittest.mock import MagicMock

from llm.context_builder import ContextBuilder
from llm.schemas import ConsistencyInput


class TestContextBuilder(unittest.TestCase):
    def setUp(self) -> None:
        self.builder = ContextBuilder(default_top_k=3)

    def test_extract_patient_summary(self) -> None:
        patient = {
            "age": 45,
            "sex": "F",
            "TSH": 15.5,
            "TT4": 45.0,
            "T3": 1.1,
            "T4U": 1.05,
            "FTI": 42.8,
            "on_thyroxine": "f",
            "sick": "t",
            "random_col": "ignored",
        }
        summary = self.builder._extract_patient_summary(patient)
        self.assertEqual(summary["age"], 45)
        self.assertEqual(summary["sex"], "F")
        self.assertEqual(summary["TSH"], 15.5)
        self.assertIn("sick", summary["active_symptoms_flags"])
        self.assertNotIn("on_thyroxine", summary["active_symptoms_flags"])
        self.assertNotIn("random_col", summary)

    def test_query_generation_for_different_classes(self) -> None:
        q_prim = self.builder._generate_rag_query("primary", [1, 2], None, None)
        self.assertIn("primary", q_prim)
        self.assertIn("rule_1", q_prim)

        q_comp = self.builder._generate_rag_query("compensated", [5], None, None)
        self.assertIn("compensated", q_comp)
        self.assertIn("rule_5", q_comp)

        q_neg = self.builder._generate_rag_query("negative", [], None, None)
        self.assertIn("negative", q_neg)

        q_sec = self.builder._generate_rag_query(
            "negative", [], "SUSPECT_SECONDARY_HYPOTHYROID", None
        )
        self.assertIn("secondary", q_sec)
        self.assertIn("pituitary", q_sec)

    def test_build_context_with_mock_kb(self) -> None:
        mock_kb = MagicMock()
        mock_chunk = MagicMock()
        mock_chunk.chunk_id = "chunk_001"
        mock_chunk.content = "TSH > 6.0 indicates hypothyroidism. See doi: 10.1000/182"
        mock_chunk.score = 0.95
        mock_chunk.metadata = {"source_file": "guideline.md", "section": "Diagnostics"}
        mock_chunk.citations = ["10.1000/182"]
        mock_kb.retrieve_evidence.return_value = [mock_chunk]

        patient = {"age": 50, "TSH": 12.0, "TT4": 50.0, "FTI": 55.0}
        rule_pred = {
            "predicted_class": "primary",
            "triggered_rule_ids": [1],
            "is_default": False,
            "clinical_alert": None,
        }

        context = self.builder.build_context(
            patient_features=patient,
            rule_prediction=rule_pred,
            knowledge_base=mock_kb,
        )

        self.assertEqual(context.patient_summary["TSH"], 12.0)
        self.assertEqual(context.rule_prediction["predicted_class"], "primary")
        self.assertEqual(len(context.evidence_items), 1)
        self.assertEqual(context.evidence_items[0]["chunk_id"], "chunk_001")
        self.assertIn("10.1000/182", context.allowed_citations)


if __name__ == "__main__":
    unittest.main()
