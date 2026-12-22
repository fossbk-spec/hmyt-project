"""Unit tests cho suy luận của `RuleEngine`: dữ liệu thiếu, xung đột, phá hòa, fallback và cảnh báo."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from rule_based.data_adapter import DataAdapter
from rule_based.rule_engine import RuleEngine


class TestRuleEngineInference(unittest.TestCase):
    """Kiểm tra cơ chế bỏ phiếu, phá hòa 3 bậc, dữ liệu thiếu, fallback và cảnh báo lâm sàng."""

    def setUp(self) -> None:
        self.engine = RuleEngine()
        with (Path(__file__).resolve().parents[1] / "c5_original_rules.json").open("r", encoding="utf-8") as f:
            self.base_spec = json.load(f)

    def test_missing_value_isolation_allows_unaffected_rules(self) -> None:
        # Thiếu TSH -> R1-R5, R8 không khớp, nhưng R6 (on thyroxine='t', FTI>65) và R9 (thyroid surgery='t') vẫn khớp
        pred = self.engine.predict(
            {"TSH": None, "TT4": 100.0, "T3": 2.0, "FTI": 80.0, "on thyroxine": "t", "thyroid surgery": "t"}
        )
        self.assertEqual(pred.predicted_class, "negative")
        self.assertFalse(pred.is_default)
        self.assertEqual(pred.triggered_rule_ids, (6, 9))
        self.assertEqual(pred.missing_attributes, ("TSH",))
        self.assertEqual(pred.evidence_status, "RULE_TRIGGERED")

        # Thiếu từng biến riêng lẻ trên các luật phụ thuộc
        pred_no_t3 = self.engine.predict(
            {"TSH": 10.0, "TT4": 100.0, "T3": None, "FTI": 80.0, "on thyroxine": "f", "thyroid surgery": "f"}
        )
        self.assertEqual(pred_no_t3.triggered_rule_ids, (3,))
        self.assertEqual(pred_no_t3.predicted_class, "compensated")

        pred_no_fti = self.engine.predict(
            {"TSH": 10.0, "TT4": 30.0, "T3": 2.0, "FTI": None, "on thyroxine": "f", "thyroid surgery": "f"}
        )
        self.assertEqual(pred_no_fti.triggered_rule_ids, (1,))
        self.assertEqual(pred_no_fti.predicted_class, "primary")

    def test_inter_class_voting_conflict_and_multi_rule_accumulation(self) -> None:
        # R3 (compensated, 0.986) vs R9 (negative, 0.925) -> compensated thắng
        pred1 = self.engine.predict(
            {"on thyroxine": "f", "thyroid surgery": "f", "TSH": 10.0, "TT4": 100.0, "FTI": 80.0, "T3": 2.5}
        )
        # R3 kích hoạt; thử thêm kịch bản R2 (primary, 0.892) vs R9 (negative, 0.925) -> negative thắng
        pred_conflict = self.engine.predict(
            {"on thyroxine": "f", "thyroid surgery": "t", "TSH": 10.0, "TT4": 30.0, "FTI": 50.0, "T3": 1.0}
        )
        self.assertTrue(pred_conflict.has_conflict)
        self.assertEqual(set(pred_conflict.triggered_rule_ids), {2, 9})
        self.assertEqual(pred_conflict.predicted_class, "negative")
        self.assertFalse(pred_conflict.tie_broken)

        # Cộng dồn R3 (0.986) + R4 (0.784) = 1.770 (compensated) vs R8 (0.968, negative) -> compensated thắng
        pred_accum = self.engine.predict(
            {"on thyroxine": "f", "thyroid surgery": "f", "TSH": 15.0, "TT4": 100.0, "FTI": 80.0, "T3": 2.0}
        )
        self.assertEqual(pred_accum.triggered_rule_ids, (3, 4))
        self.assertEqual(pred_accum.predicted_class, "compensated")
        self.assertAlmostEqual(pred_accum.class_scores["compensated"], 0.986 + 0.784, places=6)

        # R4 (compensated, 0.784) + R3 (0.986) vs R7 (0.996) không cùng xảy ra, nhưng R4 (0.784) vs R8? Không, T3 loại trừ nhau.
        # R2 (primary, 0.892) vs R6 (negative, 0.997) -> không cùng xảy ra (FTI<=65 vs >65).
        # R1 (primary, 0.970) + R2 (primary, 0.892) = 1.862 vs R9 (negative, 0.925): cần thyroid_surgery='f' cho R1 nên không cùng R9.
        self.assertEqual(pred1.predicted_class, "compensated")

    def test_tie_breaking_level_2_highest_single_rule_confidence(self) -> None:
        # Tạo spec giả lập 9 quy tắc sao cho tổng điểm primary == compensated (0.90 == 0.45 + 0.45)
        # nhưng max_rule_confidence của primary (0.90) > compensated (0.45)
        spec = copy.deepcopy(self.base_spec)
        for r in spec["rules"]:
            r["conditions"] = [{"attribute": "TSH", "operator": ">", "value": 9999.0, "type": "continuous"}]
        spec["rules"][0].update(
            {
                "target_class": "compensated",
                "confidence": 0.45,
                "conditions": [{"attribute": "TSH", "operator": ">", "value": 6.0, "type": "continuous"}],
            }
        )
        spec["rules"][1].update(
            {
                "target_class": "compensated",
                "confidence": 0.45,
                "conditions": [{"attribute": "TSH", "operator": ">", "value": 6.0, "type": "continuous"}],
            }
        )
        spec["rules"][2].update(
            {
                "target_class": "primary",
                "confidence": 0.90,
                "conditions": [{"attribute": "TSH", "operator": ">", "value": 6.0, "type": "continuous"}],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "tie2.json"
            p.write_text(json.dumps(spec), encoding="utf-8")
            eng = RuleEngine(rules_path=p)
            pred = eng.predict({"TSH": 10.0})
            self.assertTrue(pred.has_conflict)
            self.assertTrue(pred.tie_broken)
            self.assertEqual(pred.predicted_class, "primary")

    def test_tie_breaking_level_3_deterministic_class_priority(self) -> None:
        # Cả tổng điểm và max_rule_confidence đều bằng 0.80 giữa primary (đứng trước) và negative (đứng sau)
        spec = copy.deepcopy(self.base_spec)
        for r in spec["rules"]:
            r["conditions"] = [{"attribute": "TSH", "operator": ">", "value": 9999.0, "type": "continuous"}]
        spec["rules"][0].update(
            {
                "target_class": "primary",
                "confidence": 0.80,
                "conditions": [{"attribute": "TSH", "operator": ">", "value": 6.0, "type": "continuous"}],
            }
        )
        spec["rules"][1].update(
            {
                "target_class": "negative",
                "confidence": 0.80,
                "conditions": [{"attribute": "TSH", "operator": ">", "value": 6.0, "type": "continuous"}],
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "tie3.json"
            p.write_text(json.dumps(spec), encoding="utf-8")
            eng = RuleEngine(rules_path=p)
            pred = eng.predict({"TSH": 10.0})
            self.assertTrue(pred.has_conflict)
            self.assertTrue(pred.tie_broken)
            self.assertEqual(pred.predicted_class, "negative")

    def test_default_fallback_when_no_rule_triggers(self) -> None:
        # Thiếu toàn bộ
        pred_empty = self.engine.predict({})
        self.assertEqual(pred_empty.predicted_class, "negative")
        self.assertTrue(pred_empty.is_default)
        self.assertEqual(pred_empty.evidence_status, "DEFAULT_FALLBACK")
        self.assertEqual(pred_empty.triggered_rule_ids, ())

        # Đủ 4 xét nghiệm sinh hóa (TSH > 22.0 để không khớp R8) nhưng thiếu on thyroxine -> không luật nào khớp
        pred_partial = self.engine.predict(
            {"TSH": 25.0, "TT4": 100.0, "FTI": 70.0, "T3": 2.5, "thyroid surgery": "f", "on thyroxine": None}
        )
        self.assertEqual(pred_partial.predicted_class, "negative")
        self.assertTrue(pred_partial.is_default)
        self.assertEqual(pred_partial.evidence_status, "DEFAULT_FALLBACK")

    def test_clinical_alert_suspect_secondary_hypothyroid(self) -> None:
        # TSH <= 6.0 và TT4 <= 61.0 -> bật cảnh báo nhưng giữ nguyên nhãn C5.0 ('negative')
        pred_tt4 = self.engine.predict({"TSH": 2.0, "TT4": 61.0, "FTI": 80.0})
        self.assertEqual(pred_tt4.predicted_class, "negative")
        self.assertEqual(pred_tt4.clinical_alert, "SUSPECT_SECONDARY_HYPOTHYROID")

        # TSH <= 6.0 và FTI <= 65.0 -> bật cảnh báo
        pred_fti = self.engine.predict({"TSH": 6.0, "TT4": 80.0, "FTI": 65.0})
        self.assertEqual(pred_fti.clinical_alert, "SUSPECT_SECONDARY_HYPOTHYROID")

        # Ngoài ngưỡng -> không cảnh báo
        self.assertIsNone(self.engine.predict({"TSH": 6.01, "TT4": 50.0, "FTI": 50.0}).clinical_alert)
        self.assertIsNone(self.engine.predict({"TSH": 2.0, "TT4": 61.01, "FTI": 65.01}).clinical_alert)
        self.assertIsNone(self.engine.predict({"TSH": None, "TT4": 50.0, "FTI": 50.0}).clinical_alert)

    def test_outlier_age_455_end_to_end(self) -> None:
        data_path = Path(__file__).resolve().parents[2] / "data" / "allhypo.data"
        adapter = DataAdapter(fti_mode="calculated", fallback_to_recorded_fti=True)
        records = adapter.load_allhypo_file(data_path)
        rec_861 = next(r for r in records if r.record_id == "861")
        pred = self.engine.predict(rec_861)
        self.assertEqual(pred.predicted_class, "negative")
        self.assertFalse(pred.is_default)

    def test_spec_validation_errors(self) -> None:
        bad_spec = copy.deepcopy(self.base_spec)
        bad_spec["rules"][0]["confidence"] = 1.5
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad_conf.json"
            p.write_text(json.dumps(bad_spec), encoding="utf-8")
            with self.assertRaises(ValueError):
                RuleEngine(rules_path=p)

        bad_cond = copy.deepcopy(self.base_spec)
        bad_cond["rules"][0]["conditions"] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad_cond.json"
            p.write_text(json.dumps(bad_cond), encoding="utf-8")
            with self.assertRaises(ValueError):
                RuleEngine(rules_path=p)


if __name__ == "__main__":
    unittest.main()
