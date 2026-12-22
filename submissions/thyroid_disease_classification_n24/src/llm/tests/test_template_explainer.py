"""Unit tests cho TemplateExplainer."""

import unittest

from llm.schemas import ConsistencyInput, PromptContext
from llm.template_explainer import TemplateExplainer


class TestTemplateExplainer(unittest.TestCase):
    def setUp(self) -> None:
        self.explainer = TemplateExplainer()

    def test_explain_primary_case(self) -> None:
        context = PromptContext(
            patient_summary={"age": 55, "sex": "F", "TSH": 25.0, "TT4": 30.0, "FTI": 35.0},
            rule_prediction={
                "predicted_class": "primary",
                "triggered_rule_ids": [1],
                "is_default": False,
                "has_conflict": False,
                "missing_attributes": [],
                "clinical_alert": None,
            },
            consistency=ConsistencyInput(status="ML_NOT_READY"),
            evidence_items=(
                {
                    "chunk_id": "chunk_01",
                    "content": "Primary hypothyroidism is characterized by high TSH and low FT4.",
                    "source_file": "ata_guideline.md",
                    "section": "Diagnosis",
                    "citations": ["10.1089/thy.2012.0205"],
                },
            ),
            allowed_citations=("10.1089/thy.2012.0205",),
        )

        res = self.explainer.explain(context)
        self.assertEqual(res.predicted_class, "primary")
        self.assertEqual(res.generation_mode, "template")
        self.assertTrue(res.validation_report.is_valid)

        # Kiểm tra nội dung các phần
        self.assertIn("Suy giáp nguyên phát", res.explanation_markdown)
        self.assertIn("#1", res.explanation_markdown)
        self.assertIn("25.0", res.explanation_markdown)
        self.assertIn("ata_guideline.md", res.explanation_markdown)
        self.assertIn("10.1089/thy.2012.0205", res.explanation_markdown)
        self.assertTrue(res.is_disclaimer_included)

    def test_explain_secondary_alert_case(self) -> None:
        context = PromptContext(
            patient_summary={"age": 32, "sex": "M", "TSH": 2.1, "TT4": 40.0, "FTI": 45.0},
            rule_prediction={
                "predicted_class": "negative",
                "triggered_rule_ids": [],
                "is_default": True,
                "has_conflict": False,
                "missing_attributes": [],
                "clinical_alert": "SUSPECT_SECONDARY_HYPOTHYROID",
            },
            consistency=ConsistencyInput(status="ML_NOT_READY"),
            evidence_items=(),
            allowed_citations=(),
        )

        res = self.explainer.explain(context)
        self.assertEqual(res.predicted_class, "negative")
        self.assertEqual(res.clinical_alert, "SUSPECT_SECONDARY_HYPOTHYROID")
        self.assertIn("NGHI NGỜ SUY GIÁP THỨ PHÁT / TRUNG ƯƠNG", res.explanation_markdown)
        self.assertIn("Default Fallback", res.explanation_markdown)


if __name__ == "__main__":
    unittest.main()
