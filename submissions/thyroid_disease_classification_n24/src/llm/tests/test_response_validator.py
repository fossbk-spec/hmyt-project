"""Unit tests cho ResponseValidator."""

import unittest

from llm.response_validator import ResponseValidator
from llm.schemas import ConsistencyInput, PromptContext


class TestResponseValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = ResponseValidator()
        self.base_context = PromptContext(
            patient_summary={"TSH": 18.0, "TT4": 45.0, "FTI": 50.0},
            rule_prediction={
                "predicted_class": "primary",
                "triggered_rule_ids": [1],
                "clinical_alert": None,
            },
            consistency=ConsistencyInput(),
            evidence_items=(),
            allowed_citations=("10.1089/thy.2012.0205", "https://thyroid.org/guidelines"),
        )

    def test_valid_response(self) -> None:
        text = (
            "Kết luận: Ca bệnh được xác định là suy giáp nguyên phát (Primary Hypothyroidism).\n"
            "Chỉ số TSH = 18.0 mU/L tăng cao, TT4 = 45.0 nmol/L giảm.\n"
            "Cơ sở tham khảo: Hướng dẫn ATA 2012 (DOI: 10.1089/thy.2012.0205).\n"
            "Lưu ý: Hệ thống nghiên cứu học tập, không thay thế chẩn đoán bác sĩ chuyên khoa."
        )
        report = self.validator.validate(text, self.base_context)
        self.assertTrue(report.is_valid)
        self.assertTrue(report.label_consistent)
        self.assertEqual(len(report.hallucinated_citations), 0)

    def test_detect_hallucinated_doi(self) -> None:
        text = (
            "Kết luận: Ca bệnh được xác định là suy giáp nguyên phát.\n"
            "Trích dẫn bài báo bịa: DOI: 10.9999/fake-paper-not-in-rag.\n"
            "Lưu ý: Hệ thống nghiên cứu học tập, không thay thế chẩn đoán bác sĩ chuyên khoa."
        )
        report = self.validator.validate(text, self.base_context)
        self.assertFalse(report.is_valid)
        self.assertIn("DOI:10.9999/fake-paper-not-in-rag", report.hallucinated_citations)

    def test_detect_inconsistent_label(self) -> None:
        # Context yêu cầu primary nhưng text chỉ khẳng định bình giáp
        text = (
            "Kết luận: Ca bệnh này hoàn toàn bình giáp (negative), không có bệnh lý giáp.\n"
            "Lưu ý: Hệ thống nghiên cứu học tập, không thay thế chẩn đoán bác sĩ chuyên khoa."
        )
        report = self.validator.validate(text, self.base_context)
        self.assertFalse(report.is_valid)
        self.assertFalse(report.label_consistent)

    def test_detect_missing_secondary_alert(self) -> None:
        sec_context = PromptContext(
            patient_summary={"TSH": 2.0, "TT4": 40.0, "FTI": 45.0},
            rule_prediction={
                "predicted_class": "negative",
                "triggered_rule_ids": [],
                "clinical_alert": "SUSPECT_SECONDARY_HYPOTHYROID",
            },
            consistency=ConsistencyInput(),
            evidence_items=(),
            allowed_citations=(),
        )
        # Văn bản không nhắc gì tới suy giáp thứ phát / tuyến yên
        text = (
            "Kết luận: Bệnh nhân bình giáp, TSH bình thường.\n"
            "Lưu ý: Hệ thống nghiên cứu học tập, không thay thế chẩn đoán bác sĩ chuyên khoa."
        )
        report = self.validator.validate(text, sec_context)
        self.assertFalse(report.is_valid)
        self.assertIn("SUSPECT_SECONDARY_HYPOTHYROID", report.missing_safety_warnings)

    def test_detect_missing_disclaimer(self) -> None:
        text = (
            "Kết luận: Ca bệnh suy giáp nguyên phát.\n"
            "TSH = 18.0 tăng cao.\n"
        )
        report = self.validator.validate(text, self.base_context)
        self.assertFalse(report.is_valid)


if __name__ == "__main__":
    unittest.main()
