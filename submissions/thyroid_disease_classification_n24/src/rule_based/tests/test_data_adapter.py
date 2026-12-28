"""Unit tests cho `rule_based.data_adapter.DataAdapter`."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rule_based.data_adapter import AdaptedRecord, DataAdapter

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _REPO_ROOT / "data"


class TestDataAdapter(unittest.TestCase):
    """Kiểm tra chuẩn hóa dữ liệu, xử lý FTI và đọc file Allhypo."""

    def setUp(self) -> None:
        self.adapter_calc_fb = DataAdapter(fti_mode="calculated", fallback_to_recorded_fti=True)
        self.adapter_calc_strict = DataAdapter(fti_mode="calculated", fallback_to_recorded_fti=False)
        self.adapter_rec = DataAdapter(fti_mode="recorded")

    def test_invalid_fti_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            DataAdapter(fti_mode="invalid")  # type: ignore[arg-type]

    def test_canonical_and_snake_case_aliases(self) -> None:
        raw_snake = {
            "thyroid_surgery": "F",
            "on_thyroxine": " true ",
            "TSH": "7.5",
            "TT4": 100.0,
            "T3": "2.1",
            "T4U": 1.0,
            "FTI": 95.0,
            "diagnosis": "compensated hypothyroid.|1234",
        }
        rec = self.adapter_calc_fb.adapt_record(raw_snake)
        self.assertIsInstance(rec, AdaptedRecord)
        self.assertEqual(rec.record_id, "1234")
        self.assertEqual(rec.diagnosis_raw, "compensated hypothyroid")
        self.assertEqual(rec.c5_target, "compensated")
        self.assertEqual(rec.features["thyroid surgery"], "f")
        self.assertEqual(rec.features["on thyroxine"], "t")
        self.assertAlmostEqual(rec.features["FTI"], 100.0)
        self.assertEqual(rec.fti_source, "calculated")
        self.assertEqual(rec.missing_required_attrs, ())

    def test_missing_tokens_and_boolean_normalization(self) -> None:
        for tok in ["?", "", "  ", "NA", "nan", "None", "null", None, float("nan"), float("inf")]:
            rec = self.adapter_rec.adapt_record({"TSH": tok, "thyroid_surgery": tok})
            self.assertIsNone(rec.features["TSH"], f"Token {tok!r} phải thành None")
            self.assertIsNone(rec.features["thyroid surgery"], f"Token {tok!r} phải thành None")

        for truthy in ["t", "T", "y", "Y", "true", "1", True]:
            rec = self.adapter_rec.adapt_record({"on_thyroxine": truthy})
            self.assertEqual(rec.features["on thyroxine"], "t")

        for falsy in ["f", "F", "n", "N", "false", "0", False]:
            rec = self.adapter_rec.adapt_record({"on_thyroxine": falsy})
            self.assertEqual(rec.features["on thyroxine"], "f")

    def test_fti_modes_and_fallback_behavior(self) -> None:
        # Đủ TT4 và T4U (> 0)
        raw_full = {"TT4": 60.0, "T4U": 1.0, "FTI": 70.0}
        self.assertAlmostEqual(self.adapter_calc_fb.adapt_record(raw_full).features["FTI"], 60.0)
        self.assertEqual(self.adapter_calc_fb.adapt_record(raw_full).fti_source, "calculated")
        self.assertAlmostEqual(self.adapter_rec.adapt_record(raw_full).features["FTI"], 70.0)
        self.assertEqual(self.adapter_rec.adapt_record(raw_full).fti_source, "recorded")

        # Thiếu TT4 hoặc T4U hoặc T4U <= 0 nhưng có FTI ghi sẵn
        edge_cases = [
            {"TT4": None, "T4U": 1.0, "FTI": 88.0},
            {"TT4": 88.0, "T4U": None, "FTI": 88.0},
            {"TT4": 88.0, "T4U": 0.0, "FTI": 88.0},
            {"TT4": 88.0, "T4U": -0.5, "FTI": 88.0},
        ]
        for raw in edge_cases:
            rec_fb = self.adapter_calc_fb.adapt_record(raw)
            self.assertEqual(rec_fb.fti_source, "recorded_fallback")
            self.assertAlmostEqual(rec_fb.features["FTI"], 88.0)

            rec_strict = self.adapter_calc_strict.adapt_record(raw)
            self.assertEqual(rec_strict.fti_source, "missing")
            self.assertIsNone(rec_strict.features["FTI"])
            self.assertIn("FTI", rec_strict.missing_required_attrs)

        # Thiếu cả TT4/T4U lẫn FTI
        rec_none = self.adapter_calc_fb.adapt_record({"TT4": None, "T4U": None, "FTI": None})
        self.assertEqual(rec_none.fti_source, "missing")
        self.assertIsNone(rec_none.features["FTI"])

    def test_four_real_allhypo_fallback_records_and_outlier_age(self) -> None:
        train_records = self.adapter_calc_fb.load_allhypo_file(_DATA_DIR / "allhypo.data")
        test_records = self.adapter_calc_fb.load_allhypo_file(_DATA_DIR / "allhypo.test")
        self.assertEqual(len(train_records), 2800)
        self.assertEqual(len(test_records), 972)

        all_fb = {r.record_id: r for r in (train_records + test_records)}
        for pid in ("2289", "3304", "705", "3167"):
            self.assertIn(pid, all_fb)
            self.assertEqual(all_fb[pid].fti_source, "recorded_fallback")
            self.assertIsNotNone(all_fb[pid].features["FTI"])

        # Kiểm tra khi tắt fallback trên 4 bản ghi này
        strict_train = self.adapter_calc_strict.load_allhypo_file(_DATA_DIR / "allhypo.data")
        strict_test = self.adapter_calc_strict.load_allhypo_file(_DATA_DIR / "allhypo.test")
        all_strict = {r.record_id: r for r in (strict_train + strict_test)}
        for pid in ("2289", "3304", "705", "3167"):
            self.assertEqual(all_strict[pid].fti_source, "missing")
            self.assertIsNone(all_strict[pid].features["FTI"])

        # Ngoại lai age=455.0 (patient_id=861) không làm lỗi adapter
        self.assertIn("861", all_fb)
        self.assertEqual(all_fb["861"].c5_target, "negative")

    def test_parse_diagnosis_and_id_and_dataframe(self) -> None:
        self.assertEqual(DataAdapter.parse_diagnosis_and_id("negative.|42"), ("negative", "42"))
        self.assertEqual(DataAdapter.parse_diagnosis_and_id("negative."), ("negative", None))
        self.assertEqual(DataAdapter.parse_diagnosis_and_id(None), (None, None))
        self.assertEqual(DataAdapter.parse_diagnosis_and_id("   "), (None, None))

        df = pd.DataFrame(
            [
                {
                    "thyroid_surgery": "f",
                    "on_thyroxine": "f",
                    "TSH": 2.0,
                    "TT4": 100.0,
                    "T3": 2.0,
                    "T4U": 1.0,
                    "FTI": 100.0,
                    "diagnosis": "negative.|10",
                }
            ]
        )
        adapted = self.adapter_calc_fb.adapt_dataframe(df)
        self.assertEqual(len(adapted), 1)
        self.assertEqual(adapted[0].record_id, "10")
        self.assertEqual(adapted[0].c5_target, "negative")

    def test_malformed_line_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_file = Path(tmpdir) / "bad.data"
            bad_file.write_text("1,2,3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                self.adapter_calc_fb.load_allhypo_file(bad_file)


if __name__ == "__main__":
    unittest.main()
