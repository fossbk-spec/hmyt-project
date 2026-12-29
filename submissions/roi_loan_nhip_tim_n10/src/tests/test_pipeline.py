"""Unit and integration QA tests for PTB-XL MI Localization pipeline."""

import json
from pathlib import Path
import unittest
import pandas as pd

from src.utils import load_config, resolve_path


class TestPipelineIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config()
        cls.processed_dir = resolve_path(cls.cfg, "processed_dir")
        cls.tables_dir = resolve_path(cls.cfg, "tables_dir")

    def test_patient_disjointness_across_splits(self) -> None:
        tr = pd.read_csv(self.processed_dir / "train_144_imputed.csv")
        va = pd.read_csv(self.processed_dir / "val_144_imputed.csv")
        te = pd.read_csv(self.processed_dir / "test_144_imputed.csv")
        p_tr, p_va, p_te = set(tr["patient_id"]), set(va["patient_id"]), set(te["patient_id"])
        self.assertEqual(len(p_tr & p_va), 0)
        self.assertEqual(len(p_tr & p_te), 0)
        self.assertEqual(len(p_va & p_te), 0)

    def test_144_feature_consistency_and_no_nans_after_imputation(self) -> None:
        with open(self.processed_dir / "features_144.json", "r", encoding="utf-8") as f:
            feats = json.load(f)
        self.assertEqual(len(feats), 144)
        for split in ["train_144_imputed.csv", "val_144_imputed.csv", "test_144_imputed.csv"]:
            df = pd.read_csv(self.processed_dir / split)
            self.assertTrue(all(c in df.columns for c in feats))
            self.assertEqual(int(df[feats].isna().sum().sum()), 0)

    def test_no_leakage_columns_in_features(self) -> None:
        with open(self.processed_dir / "features_144.json", "r", encoding="utf-8") as f:
            feats = set(json.load(f))
        forbidden = {"ecg_id", "patient_id", "strat_fold", "scp_codes", "report"} | set(self.cfg["cohort"]["target_labels"])
        self.assertEqual(len(feats & forbidden), 0)

    def test_statistical_outputs_exist_and_valid(self) -> None:
        ht_path = self.tables_dir / "stats_mannwhitney_1296_patient_level.csv"
        self.assertTrue(ht_path.exists())
        ht = pd.read_csv(ht_path)
        self.assertEqual(len(ht), 1296)
        self.assertTrue((ht["q_value"] >= 0).all() and (ht["q_value"] <= 1).all())
        self.assertTrue((ht["rank_biserial_r"].abs() <= 1.0001).all())


if __name__ == "__main__":
    unittest.main()
