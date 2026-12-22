"""Integration test: Kiểm thử toàn diện chuỗi xử lý từ RuleEngine -> RAG -> ThyroidExplainer.

Chạy 100% offline, kiểm tra trên các nhóm ca bệnh thực tế:
1. Primary Hypothyroidism (Suy giáp nguyên phát)
2. Compensated Hypothyroidism (Suy giáp bù)
3. Negative Euthyroid (Bình giáp - Khớp luật C5.0 Rule #5)
4. Negative Euthyroid (Bình giáp - Default Fallback khi không khớp luật)
5. Suspect Secondary Hypothyroidism (Cảnh báo lâm sàng nguy cơ cao)
6. Auto-fallback test khi Ollama vắng mặt.
"""

import os
import unittest

from llm.config import LLMConfig
from llm.explainer import ThyroidExplainer
from rag.knowledge_base import KnowledgeBase
from rule_based.rule_engine import RuleEngine


class TestThyroidExplainerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Khóa biến môi trường offline tuyệt đối
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        cls.engine = RuleEngine()
        cls.kb = KnowledgeBase()
        cls.config = LLMConfig(mode="template")
        cls.explainer = ThyroidExplainer(config=cls.config, knowledge_base=cls.kb)

    def test_explain_primary_case(self) -> None:
        patient_record = {
            "age": 60,
            "sex": "F",
            "on_thyroxine": "f",
            "query_on_thyroxine": "f",
            "on_antithyroid_medication": "f",
            "sick": "f",
            "pregnant": "f",
            "thyroid_surgery": "f",
            "I131_treatment": "f",
            "query_hypothyroid": "t",
            "query_hyperthyroid": "f",
            "lithium": "f",
            "goitre": "f",
            "tumor": "f",
            "hypopituitary": "f",
            "psych": "f",
            "TSH": 85.0,
            "T3": 0.7,
            "TT4": 25.0,
            "T4U": 0.95,
            "FTI": 26.3,
        }
        rule_pred = self.engine.predict(patient_record)
        self.assertEqual(rule_pred.predicted_class, "primary")

        res = self.explainer.explain(patient_record, rule_pred)
        self.assertEqual(res.predicted_class, "primary")
        self.assertEqual(res.generation_mode, "template")
        self.assertTrue(res.validation_report.is_valid)
        self.assertTrue(
            any(k in res.explanation_markdown.lower() for k in ["suy giáp nguyên phát", "suy giáp tiên phát", "primary"])
        )
        self.assertGreater(len(res.citations), 0)
        self.assertTrue(res.is_disclaimer_included)

    def test_explain_compensated_case(self) -> None:
        patient_record = {
            "age": 45,
            "sex": "F",
            "on_thyroxine": "f",
            "query_on_thyroxine": "f",
            "on_antithyroid_medication": "f",
            "sick": "f",
            "pregnant": "f",
            "thyroid_surgery": "f",
            "I131_treatment": "f",
            "query_hypothyroid": "f",
            "query_hyperthyroid": "f",
            "lithium": "f",
            "goitre": "f",
            "tumor": "f",
            "hypopituitary": "f",
            "psych": "f",
            "TSH": 8.5,
            "T3": 1.8,
            "TT4": 95.0,
            "T4U": 1.0,
            "FTI": 95.0,
        }
        rule_pred = self.engine.predict(patient_record)
        self.assertEqual(rule_pred.predicted_class, "compensated")

        res = self.explainer.explain(patient_record, rule_pred)
        self.assertEqual(res.predicted_class, "compensated")
        self.assertTrue(res.validation_report.is_valid)
        self.assertIn("suy giáp bù", res.explanation_markdown.lower())

    def test_explain_negative_rule_triggered_case(self) -> None:
        patient_record = {
            "age": 30,
            "sex": "M",
            "on_thyroxine": "f",
            "query_on_thyroxine": "f",
            "on_antithyroid_medication": "f",
            "sick": "f",
            "pregnant": "f",
            "thyroid_surgery": "f",
            "I131_treatment": "f",
            "query_hypothyroid": "f",
            "query_hyperthyroid": "f",
            "lithium": "f",
            "goitre": "f",
            "tumor": "f",
            "hypopituitary": "f",
            "psych": "f",
            "TSH": 1.5,
            "T3": 2.0,
            "TT4": 110.0,
            "T4U": 1.0,
            "FTI": 110.0,
        }
        rule_pred = self.engine.predict(patient_record)
        self.assertEqual(rule_pred.predicted_class, "negative")
        self.assertFalse(rule_pred.is_default)
        self.assertIn(5, rule_pred.triggered_rule_ids)

        res = self.explainer.explain(patient_record, rule_pred)
        self.assertEqual(res.predicted_class, "negative")
        self.assertTrue(res.validation_report.is_valid)
        self.assertIn("bình giáp", res.explanation_markdown.lower())

    def test_explain_negative_default_fallback_case(self) -> None:
        patient_record = {
            "age": 30,
            "sex": "M",
            "TSH": 25.0,
            "TT4": 100.0,
            "FTI": 70.0,
            "T3": 2.5,
            "thyroid surgery": "f",
            "on thyroxine": None,
        }
        rule_pred = self.engine.predict(patient_record)
        self.assertEqual(rule_pred.predicted_class, "negative")
        self.assertTrue(rule_pred.is_default)

        res = self.explainer.explain(patient_record, rule_pred)
        self.assertEqual(res.predicted_class, "negative")
        self.assertTrue(res.validation_report.is_valid)
        self.assertIn("default fallback", res.explanation_markdown.lower())

    def test_explain_suspect_secondary_case(self) -> None:
        patient_record = {
            "age": 28,
            "sex": "F",
            "on_thyroxine": "f",
            "query_on_thyroxine": "f",
            "on_antithyroid_medication": "f",
            "sick": "f",
            "pregnant": "f",
            "thyroid_surgery": "f",
            "I131_treatment": "f",
            "query_hypothyroid": "t",
            "query_hyperthyroid": "f",
            "lithium": "f",
            "goitre": "f",
            "tumor": "f",
            "hypopituitary": "f",
            "psych": "f",
            "TSH": 2.0,  # TSH <= 6.0
            "T3": 0.9,
            "TT4": 40.0,  # TT4 <= 61.0 -> kích hoạt DEC-004
            "T4U": 0.95,
            "FTI": 42.1,
        }
        rule_pred = self.engine.predict(patient_record)
        self.assertEqual(rule_pred.clinical_alert, "SUSPECT_SECONDARY_HYPOTHYROID")

        res = self.explainer.explain(patient_record, rule_pred)
        self.assertEqual(res.clinical_alert, "SUSPECT_SECONDARY_HYPOTHYROID")
        self.assertIn("nghi ngờ suy giáp thứ phát", res.explanation_markdown.lower())
        self.assertTrue(res.validation_report.is_valid)

    def test_auto_fallback_when_ollama_offline(self) -> None:
        auto_config = LLMConfig(mode="auto", ollama_base_url="http://localhost:11434")
        explainer_auto = ThyroidExplainer(config=auto_config, knowledge_base=self.kb)

        patient_record = {
            "age": 50,
            "sex": "F",
            "thyroid_surgery": "f",
            "on_thyroxine": "f",
            "TSH": 25.0,
            "TT4": 35.0,
            "T3": 1.0,
            "FTI": 40.0,
        }
        rule_pred = self.engine.predict(patient_record)

        # Chạy explain: nếu Ollama online sẽ chạy ollama, nếu offline sẽ fallback sang template
        res = explainer_auto.explain(patient_record, rule_pred)
        self.assertIn(res.generation_mode, {"template", "template_fallback", "ollama"})
        self.assertTrue(res.validation_report.is_valid)
        self.assertTrue(
            any(k in res.explanation_markdown.lower() for k in ["suy giáp nguyên phát", "suy giáp tiên phát", "primary"])
        )


if __name__ == "__main__":
    unittest.main()
