"""Integration tests đối chiếu khả năng tái lập giữa `RuleEngine` mới và kết quả kiểm định gốc."""

from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from rule_based.data_adapter import DataAdapter
from rule_based.rule_engine import RuleEngine

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TEST_FILE = _REPO_ROOT / "data" / "allhypo.test"
_TRAIN_FILE = _REPO_ROOT / "data" / "allhypo.data"
_AUDIT_METRICS_CSV = _REPO_ROOT / "rule_based" / "audit" / "processed" / "ruleset_metrics.csv"
_EXCLUSION_CSV = _REPO_ROOT / "rule_based" / "audit" / "processed" / "exclusion_candidates.csv"


class TestIntegrationParity(unittest.TestCase):
    """Kiểm tra tính nhất quán số liệu trên Allhypo Test (972) và Clean Holdout (864)."""

    def setUp(self) -> None:
        self.engine = RuleEngine()
        self.audit_df = pd.read_csv(_AUDIT_METRICS_CSV)

    def _eval_records(self, records):
        in_scope = [r for r in records if r.c5_target in {"primary", "compensated", "negative"}]
        preds = self.engine.predict_batch(in_scope)
        y_true = [r.c5_target for r in in_scope]
        y_pred = [p.predicted_class for p in preds]
        return {
            "n": len(in_scope),
            "acc": round(accuracy_score(y_true, y_pred), 4),
            "bal_acc": round(balanced_accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
            "preds": preds,
        }

    def test_parity_with_evaluate_c5_rules_on_allhypo_test(self) -> None:
        # Lưu ý: ở chế độ calculated_FTI, đối chiếu parity với evaluate_c5_rules.py
        # yêu cầu fallback_to_recorded_fti=False để khớp hành vi trên 4 ca thiếu TT4/T4U.
        for fti_mode, fallback, audit_mode in [
            ("recorded", False, "recorded_FTI"),
            ("calculated", False, "calculated_FTI"),
        ]:
            adapter = DataAdapter(fti_mode=fti_mode, fallback_to_recorded_fti=fallback)
            records = adapter.load_allhypo_file(_TEST_FILE)
            res = self._eval_records(records)
            row = self.audit_df[
                (self.audit_df["dataset"] == "allhypo_test") & (self.audit_df["fti_mode"] == audit_mode)
            ].iloc[0]

            self.assertEqual(res["n"], int(row["total_samples"]))
            self.assertEqual(res["acc"], float(row["accuracy"]))
            self.assertEqual(res["bal_acc"], float(row["balanced_accuracy"]))
            self.assertEqual(res["macro_f1"], float(row["macro_f1"]))

    def test_clean_holdout_864_and_clinical_alerts(self) -> None:
        excl_df = pd.read_csv(_EXCLUSION_CSV)
        excluded_ids = {str(pid).strip() for pid in excl_df["patient_id"].tolist()}
        self.assertEqual(len(excluded_ids), 108)

        adapter = DataAdapter(fti_mode="calculated", fallback_to_recorded_fti=True)
        test_records = adapter.load_allhypo_file(_TEST_FILE)
        clean_records = [r for r in test_records if r.record_id not in excluded_ids]
        self.assertEqual(len(clean_records), 864)

        res_972 = self._eval_records(test_records)
        res_864 = self._eval_records(clean_records)
        self.assertAlmostEqual(res_864["acc"], 0.9977, places=4)
        self.assertAlmostEqual(res_864["bal_acc"], 0.9881, places=4)
        self.assertAlmostEqual(res_864["macro_f1"], 0.9881, places=4)

        alerts_972 = sum(1 for p in res_972["preds"] if p.clinical_alert == "SUSPECT_SECONDARY_HYPOTHYROID")
        alerts_864 = sum(1 for p in res_864["preds"] if p.clinical_alert == "SUSPECT_SECONDARY_HYPOTHYROID")
        self.assertEqual(alerts_972, 28)
        self.assertEqual(alerts_864, 26)

    def test_secondary_hypothyroid_out_of_scope_cases(self) -> None:
        adapter = DataAdapter(fti_mode="calculated", fallback_to_recorded_fti=True)
        train_records = adapter.load_allhypo_file(_TRAIN_FILE)
        sec_records = [r for r in train_records if r.c5_target == "out_of_scope"]
        self.assertEqual(len(sec_records), 2)
        for rec in sec_records:
            pred = self.engine.predict(rec)
            self.assertEqual(pred.predicted_class, "negative")
            self.assertEqual(pred.triggered_rule_ids, (5,))


if __name__ == "__main__":
    unittest.main()
