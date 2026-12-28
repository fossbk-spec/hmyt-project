"""Unit tests cho CDSSService trong backend."""

import os
import unittest

from backend.schemas import PatientInputRequest
from backend.service import CDSSService


class TestCDSSService(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        cls.service = CDSSService()

    def test_system_status(self) -> None:
        status = self.service.check_system_status()
        self.assertEqual(status["rule_engine"]["status"], "ONLINE")
        self.assertEqual(status["rule_engine"]["rules_loaded"], 9)
        self.assertEqual(status["rag_knowledge_base"]["status"], "ONLINE")
        self.assertGreater(status["rag_knowledge_base"]["chunks_count"], 0)
        self.assertIn("ollama_llm", status)
        self.assertIn("machine_learning", status)
        self.assertEqual(status["machine_learning"]["status"], "ONLINE")
        self.assertEqual(status["machine_learning"]["feature_set"], "TH2")

    def test_predict_and_explain_primary_case(self) -> None:
        req = PatientInputRequest(
            age=60,
            sex="F",
            TSH=85.0,
            TT4=25.0,
            FTI=26.3,
            T3=0.7,
            T4U=0.95,
            query_hypothyroid=True,
            explanation_mode="template",
        )
        resp = self.service.predict_and_explain(req)
        self.assertEqual(resp.status, "SUCCESS")
        self.assertEqual(resp.predicted_class, "primary")
        self.assertIn("primary", resp.class_display_name.lower())
        self.assertIn(1, resp.triggered_rule_ids)
        self.assertIn("suy giáp nguyên phát", resp.explanation_markdown.lower())
        self.assertGreater(len(resp.citations), 0)
        self.assertTrue(resp.is_valid_validation)
        self.assertEqual(resp.ml_predicted_class, "primary")
        self.assertEqual(resp.consistency_status, "AGREEMENT")
        self.assertTrue(resp.is_agreement)
        self.assertIn("primary", resp.ml_probabilities)
        self.assertIn("đồng thuận (agreement)", resp.explanation_markdown.lower())

    def test_predict_and_explain_compensated_case(self) -> None:
        req = PatientInputRequest(
            age=45,
            sex="F",
            TSH=8.5,
            TT4=95.0,
            FTI=95.0,
            T3=1.8,
            T4U=1.0,
            explanation_mode="template",
        )
        resp = self.service.predict_and_explain(req)
        self.assertEqual(resp.predicted_class, "compensated")
        self.assertTrue(resp.is_valid_validation)
        self.assertIn("suy giáp bù", resp.explanation_markdown.lower())

    def test_predict_and_explain_negative_case(self) -> None:
        req = PatientInputRequest(
            age=30,
            sex="M",
            TSH=1.5,
            TT4=110.0,
            FTI=110.0,
            T3=2.0,
            T4U=1.0,
            explanation_mode="template",
        )
        resp = self.service.predict_and_explain(req)
        self.assertEqual(resp.predicted_class, "negative")
        self.assertTrue(resp.is_valid_validation)

    def test_predict_and_explain_secondary_alert_case(self) -> None:
        req = PatientInputRequest(
            age=28,
            sex="F",
            TSH=2.0,  # <= 6.0
            TT4=40.0,  # <= 61.0 -> kích hoạt DEC-004
            FTI=42.1,
            T3=0.9,
            T4U=0.95,
            query_hypothyroid=True,
            explanation_mode="template",
        )
        resp = self.service.predict_and_explain(req)
        self.assertEqual(resp.clinical_alert, "SUSPECT_SECONDARY_HYPOTHYROID")
        self.assertIn("nghi ngờ suy giáp thứ phát", resp.explanation_markdown.lower())

    def test_automatic_fti_calculation(self) -> None:
        # FTI là None, nhưng có TT4 = 100.0 và T4U = 1.0 -> FTI được tự động tính = 100.0
        req = PatientInputRequest(
            age=35,
            sex="F",
            TSH=1.8,
            TT4=100.0,
            T4U=1.0,
            FTI=None,
            explanation_mode="template",
        )
        resp = self.service.predict_and_explain(req)
        self.assertEqual(resp.predicted_class, "negative")
        # Kiểm tra bảng phân tích xét nghiệm có chứa FTI tự động tính
        self.assertIn("100.0", resp.explanation_markdown)


if __name__ == "__main__":
    unittest.main()
