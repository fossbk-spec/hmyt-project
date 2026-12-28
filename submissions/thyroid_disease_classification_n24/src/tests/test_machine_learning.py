"""Bộ kiểm thử toàn diện cho module `machine_learning/` và tích hợp `backend/service.py`.

Bao gồm:
1. Kiểm tra `StatelessCleaner` (xử lý `'?'`, loại `secondary`, lọc tuổi `[0, 110]`, khử trùng lặp train).
2. Kiểm tra tính toàn vẹn 0% Data Leakage của `KNNImputerWrapper` và `ThyroidPreprocessor`.
3. Kiểm tra artifacts, tải mô hình và suy luận `ThyroidMLPredictor` cho cả TH1/TH2 x HGB/RF.
4. Đối chiếu tái lập hiệu năng held-out test (`data/allhypo.test`, 972 dòng).
5. Kiểm tra tích hợp đầu cuối trong `CDSSService.analyze_patient()` (`AGREEMENT`, `DISAGREEMENT`, prompt LLM, và `ML_NOT_READY`).
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from backend.schemas import PatientInputRequest
from backend.service import CDSSService
from llm.context_builder import ContextBuilder
from llm.prompt_templates import build_user_prompt
from machine_learning import MLPrediction, ThyroidMLPredictor
from machine_learning.config import (
    ARTIFACTS_DIR,
    CLASSES,
    NUM_COLS,
    TEST_DATA_PATH,
    TH1_FEATURES,
    TH2_FEATURES,
    TRAIN_DATA_PATH,
)
from machine_learning.evaluate import compute_multiclass_metrics
from machine_learning.preprocessing import (
    KNNImputerWrapper,
    SkewTransform,
    StatelessCleaner,
    ThyroidPreprocessor,
    read_allhypo_raw,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPreprocessingAndNoLeakage(unittest.TestCase):
    """Kiểm tra tiền xử lý dữ liệu và đảm bảo 0% Data Leakage."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_train = read_allhypo_raw(TRAIN_DATA_PATH, "train")
        cls.raw_test = read_allhypo_raw(TEST_DATA_PATH, "test")
        cls.train_df, cls.test_df, cls.prep_log = StatelessCleaner.clean_datasets(
            cls.raw_train, cls.raw_test
        )

    def test_stateless_cleaning_counts_and_rules(self) -> None:
        self.assertEqual(len(self.raw_train), 2800)
        self.assertEqual(len(self.raw_test), 972)
        # Train: 2800 - 2 (secondary) - 47 (nội bộ trùng) = 2751; Test giữ nguyên 972
        self.assertEqual(self.prep_log["secondary_removed"].get("train"), 2)
        self.assertEqual(self.prep_log["train_duplicates_removed"], 47)
        self.assertEqual(len(self.train_df), 2751)
        self.assertEqual(len(self.test_df), 972)

        # Kiểm tra tuổi ngoài [0, 110] (age=455.0 ở patient_id=861) đã chuyển thành NaN
        self.assertEqual(self.prep_log["age_set_to_nan"]["count"], 1)
        self.assertIn(455.0, self.prep_log["age_set_to_nan"]["values"])
        self.assertTrue((self.train_df["age"].dropna().between(0, 110)).all())

        # Kiểm tra loại bỏ TBG, TBG_measured, FTI_measured
        for dropped in ("TBG", "TBG_measured", "FTI_measured"):
            self.assertNotIn(dropped, self.train_df.columns)
            self.assertNotIn(dropped, self.test_df.columns)

        # Kiểm tra mã hóa nhãn y chỉ thuộc {0, 1, 2}
        self.assertEqual(set(self.train_df["y"].unique()), {0, 1, 2})
        self.assertEqual(set(self.test_df["y"].unique()), {0, 1, 2})

    def test_zero_data_leakage_across_train_and_validation(self) -> None:
        X_tr = self.train_df.iloc[:400].copy()
        X_va_normal = self.test_df.iloc[:100].copy()
        X_va_extreme = X_va_normal.copy()
        X_va_extreme.loc[:, "TSH"] = 9999.0
        X_va_extreme.loc[:, "TT4"] = 999.0
        X_va_extreme.loc[:, "FTI"] = 999.0
        X_va_extreme.loc[:, "on_thyroxine"] = 1.0

        prep_a = ThyroidPreprocessor(feature_set="TH2").fit(X_tr)
        prep_b = ThyroidPreprocessor(feature_set="TH2").fit(X_tr)

        _ = prep_a.transform(X_va_normal)
        _ = prep_b.transform(X_va_extreme)

        # Tham số học được của imputer và scaler không thay đổi bất kể dữ liệu validation/test
        pd.testing.assert_series_equal(prep_a.imputer_.mu_, prep_b.imputer_.mu_)
        pd.testing.assert_series_equal(prep_a.imputer_.sd_, prep_b.imputer_.sd_)
        pd.testing.assert_series_equal(prep_a.imputer_.mode_, prep_b.imputer_.mode_)
        np.testing.assert_allclose(prep_a.scaler_.mean_, prep_b.scaler_.mean_)
        np.testing.assert_allclose(prep_a.scaler_.scale_, prep_b.scaler_.scale_)

        # Kiểm tra dữ liệu đã quan sát không bị ghi đè bởi KNN imputer, chỉ điền ô NaN
        x_miss = X_va_normal.iloc[:10].copy()
        x_miss.iloc[0, x_miss.columns.get_loc("T3")] = np.nan
        imputed = prep_a.imputer_.transform(x_miss)
        self.assertFalse(pd.isna(imputed.iloc[0]["T3"]))
        obs_tt4 = x_miss.iloc[0]["TT4"]
        if pd.notna(obs_tt4):
            self.assertAlmostEqual(float(imputed.iloc[0]["TT4"]), float(obs_tt4), places=6)

    def test_skew_transform_and_clean_patient_dict(self) -> None:
        # SkewTransform phải giữ nguyên không làm thay đổi dataframe đầu vào và clip >= 1e-3
        skew_df = pd.DataFrame({"TSH": [0.0, 1.0, np.e]})
        out = SkewTransform().fit_transform(skew_df)
        self.assertAlmostEqual(float(out.iloc[0]["TSH"]), float(np.log(1e-3)), places=6)
        self.assertAlmostEqual(float(out.iloc[1]["TSH"]), 0.0, places=6)
        self.assertAlmostEqual(float(out.iloc[2]["TSH"]), 1.0, places=6)

        # clean_patient_dict: tự tính FTI = TT4/T4U, xử lý tuổi 455 -> NaN, map khóa có dấu cách
        row_df = StatelessCleaner.clean_patient_dict(
            {
                "age": 455,
                "sex": "F",
                "TSH": "12.5",
                "TT4": 60.0,
                "T4U": 1.0,
                "T3": "?",
                "FTI": None,
                "thyroid surgery": "f",
                "on thyroxine": "t",
            },
            feature_set="TH2",
        )
        self.assertEqual(list(row_df.columns), list(TH2_FEATURES))
        self.assertEqual(len(TH2_FEATURES), 21)
        self.assertEqual(len(TH1_FEATURES), 25)
        self.assertTrue(pd.isna(row_df.iloc[0]["age"]))
        self.assertTrue(pd.isna(row_df.iloc[0]["T3"]))
        self.assertAlmostEqual(float(row_df.iloc[0]["FTI"]), 60.0, places=6)
        self.assertEqual(float(row_df.iloc[0]["on_thyroxine"]), 1.0)
        self.assertEqual(float(row_df.iloc[0]["thyroid_surgery"]), 0.0)


class TestModelsAndInference(unittest.TestCase):
    """Kiểm tra tải artifact, suy luận và tái lập kết quả held-out test."""

    def test_artifacts_and_metadata_exist_and_valid(self) -> None:
        expected_files = (
            "th1_hist_gradient_boosting.joblib",
            "th1_random_forest.joblib",
            "th2_hist_gradient_boosting.joblib",
            "th2_random_forest.joblib",
            "model_metadata.json",
            "test_results.json",
        )
        for fname in expected_files:
            self.assertTrue((ARTIFACTS_DIR / fname).exists(), f"Thiếu artifact: {fname}")

        meta = json.loads((ARTIFACTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["random_state"], 42)
        self.assertEqual(meta["classes"], list(CLASSES))
        self.assertEqual(len(meta["feature_sets"]["TH1"]), 25)
        self.assertEqual(len(meta["feature_sets"]["TH2"]), 21)
        self.assertEqual(meta["prep_log"]["final_rows"]["train"], 2751)
        self.assertEqual(meta["prep_log"]["final_rows"]["test"], 972)

    def test_all_four_predictors_inference_and_missing_values(self) -> None:
        primary_case = {
            "age": 60,
            "sex": "F",
            "TSH": 85.0,
            "TT4": 25.0,
            "FTI": 26.3,
            "T3": 0.7,
            "T4U": 0.95,
            "thyroid_surgery": "f",
            "on_thyroxine": "f",
        }
        compensated_case = {
            "age": 45,
            "sex": "F",
            "TSH": 9.5,
            "TT4": 92.0,
            "FTI": 92.0,
            "T3": 1.8,
            "T4U": 1.0,
            "thyroid_surgery": "f",
            "on_thyroxine": "f",
        }
        negative_case = {
            "age": 30,
            "sex": "M",
            "TSH": 1.5,
            "TT4": 110.0,
            "FTI": 110.0,
            "T3": 2.0,
            "T4U": 1.0,
            "thyroid_surgery": "f",
            "on_thyroxine": "f",
        }
        missing_heavy_case = {
            "age": None,
            "sex": "?",
            "TSH": None,
            "TT4": None,
            "FTI": None,
            "T3": None,
            "T4U": None,
        }

        for fs in ("TH1", "TH2"):
            for mname in ("hist_gradient_boosting", "random_forest"):
                predictor = ThyroidMLPredictor(feature_set=fs, model_name=mname)  # type: ignore[arg-type]

                p_prim = predictor.predict(primary_case)
                p_comp = predictor.predict(compensated_case)
                p_neg = predictor.predict(negative_case)
                p_miss = predictor.predict(missing_heavy_case)

                self.assertIsInstance(p_prim, MLPrediction)
                self.assertEqual(p_prim.predicted_class, "primary")
                self.assertEqual(p_comp.predicted_class, "compensated")
                self.assertEqual(p_neg.predicted_class, "negative")
                self.assertIn(p_miss.predicted_class, {"negative", "compensated", "primary"})

                for pred in (p_prim, p_comp, p_neg, p_miss):
                    self.assertEqual(set(pred.probabilities.keys()), {"negative", "compensated", "primary"})
                    self.assertAlmostEqual(sum(pred.probabilities.values()), 1.0, places=4)
                    self.assertEqual(
                        pred.predicted_class,
                        max(pred.probabilities, key=lambda k: pred.probabilities[k]),
                    )
                    self.assertGreater(len(pred.top_features), 0)
                    if mname == "random_forest":
                        self.assertIsNotNone(pred.top_features[0]["importance"])

    def test_held_out_test_reproducibility(self) -> None:
        raw_train = read_allhypo_raw(TRAIN_DATA_PATH, "train")
        raw_test = read_allhypo_raw(TEST_DATA_PATH, "test")
        _, test_df, _ = StatelessCleaner.clean_datasets(raw_train, raw_test)

        predictor = ThyroidMLPredictor(feature_set="TH2", model_name="hist_gradient_boosting")
        y_true = test_df["y"].to_numpy()
        y_pred = predictor.pipeline.predict(test_df)
        y_prob = predictor.pipeline.predict_proba(test_df)
        metrics = compute_multiclass_metrics(y_true, y_pred, y_prob=y_prob)

        saved = json.loads((ARTIFACTS_DIR / "test_results.json").read_text(encoding="utf-8"))
        ref = saved["held_out_test_results"]["TH2"]["hist_gradient_boosting"]
        self.assertAlmostEqual(metrics["macro_f1"], ref["macro_f1"], places=3)
        self.assertAlmostEqual(metrics["accuracy"], ref["accuracy"], places=3)
        self.assertEqual(metrics["confusion_matrix"], ref["confusion_matrix"])


class TestBackendMLIntegration(unittest.TestCase):
    """Kiểm tra tích hợp ML thực tế với Backend (`CDSSService`), Consistency và Prompt LLM."""

    @classmethod
    def setUpClass(cls) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        cls.service = CDSSService()

    def test_system_status_reports_ml_online(self) -> None:
        status = self.service.check_system_status()
        self.assertEqual(status["machine_learning"]["status"], "ONLINE")
        self.assertEqual(status["machine_learning"]["model_name"], "hist_gradient_boosting")
        self.assertEqual(status["machine_learning"]["feature_set"], "TH2")

    def test_analyze_patient_agreement_and_disagreement_and_llm_prompt(self) -> None:
        # 1. Trường hợp AGREEMENT: primary rõ ràng
        req_agree = PatientInputRequest(
            age=60,
            sex="F",
            TSH=85.0,
            TT4=25.0,
            FTI=26.3,
            T3=0.7,
            T4U=0.95,
            explanation_mode="template",
        )
        resp_agree = self.service.analyze_patient(req_agree)
        self.assertEqual(resp_agree.predicted_class, "primary")
        self.assertEqual(resp_agree.ml_predicted_class, "primary")
        self.assertEqual(resp_agree.consistency_status, "AGREEMENT")
        self.assertTrue(resp_agree.is_agreement)
        self.assertEqual(resp_agree.ml_model_name, "TH2:hist_gradient_boosting")
        self.assertIn("ĐỒNG THUẬN (AGREEMENT)", resp_agree.explanation_markdown)

        # 2. Trường hợp DISAGREEMENT: TSH=25.0 nhưng khuyết TT4 và FTI -> RuleEngine fallback negative, ML dự đoán compensated
        req_disagree = PatientInputRequest(
            age=50,
            sex="F",
            TSH=25.0,
            TT4=None,
            FTI=None,
            T3=1.8,
            T4U=None,
            thyroid_surgery=False,
            on_thyroxine=False,
            explanation_mode="template",
        )
        resp_disagree = self.service.analyze_patient(req_disagree)
        self.assertEqual(resp_disagree.predicted_class, "negative")
        self.assertTrue(resp_disagree.is_default)
        self.assertEqual(resp_disagree.ml_predicted_class, "compensated")
        self.assertEqual(resp_disagree.consistency_status, "DISAGREEMENT")
        self.assertFalse(resp_disagree.is_agreement)
        self.assertIn("BẤT ĐỒNG THUẬN (DISAGREEMENT)", resp_disagree.explanation_markdown)

        # Kiểm tra build_user_prompt đưa đúng kết quả ML và trạng thái mâu thuẫn vào prompt LLM
        rule_pred = self.service.rule_engine.predict(req_disagree.to_features_dict())
        from llm.schemas import ConsistencyInput

        ctx = ContextBuilder().build_context(
            patient_features=req_disagree.to_features_dict(),
            rule_prediction=rule_pred,
            knowledge_base=self.service.knowledge_base,
            consistency_result=ConsistencyInput(
                ml_predicted_class=resp_disagree.ml_predicted_class,
                ml_confidence=resp_disagree.ml_probabilities["compensated"],
                is_agreement=False,
                status="DISAGREEMENT",
            ),
        )
        prompt_text = build_user_prompt(ctx)
        self.assertIn("Dự đoán ML: compensated", prompt_text)
        self.assertIn("Mâu thuẫn với Rule Engine", prompt_text)

    def test_ml_not_ready_fallback_when_predictor_disabled(self) -> None:
        degraded_service = CDSSService(
            rule_engine=self.service.rule_engine,
            knowledge_base=self.service.knowledge_base,
            explainer=self.service.explainer,
        )
        degraded_service.ml_predictor = None
        resp = degraded_service.analyze_patient(
            PatientInputRequest(age=30, sex="M", TSH=1.5, TT4=110.0, FTI=110.0, explanation_mode="template")
        )
        self.assertEqual(resp.consistency_status, "ML_NOT_READY")
        self.assertIsNone(resp.ml_predicted_class)
        self.assertIn("ML_NOT_READY", resp.explanation_markdown)


if __name__ == "__main__":
    unittest.main()
