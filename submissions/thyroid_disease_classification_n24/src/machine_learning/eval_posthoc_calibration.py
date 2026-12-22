"""Phân tích bổ sung: Post-hoc Platt scaling & Isotonic Regression fit trên OOF của tập train (N=2,751).

Lưu ý:
- Chỉ là phân tích bổ sung (supplementary analysis), KHÔNG thay thế mô hình triển khai
  `TH2_hist_gradient_boosting.joblib` và KHÔNG dùng để chọn mô hình.
- Calibrator chỉ được fit trên out-of-fold (OOF) predictions của tập train (5-fold StratifiedKFold, seed=42),
  sau đó áp dụng lên xác suất test đã lưu trong `test_predictions_and_probs.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

from machine_learning.config import (
    ARTIFACTS_DIR,
    RANDOM_STATE,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from machine_learning.eval_calibration_and_ci import (
    CLASS_INDICES,
    CLASS_LABELS,
    PRIMARY_EPS,
    _fit_calibration_slope,
    _fit_citl_intercept,
)
from machine_learning.models import create_model
from machine_learning.preprocessing import (
    StatelessCleaner,
    ThyroidPreprocessor,
    read_allhypo_raw,
)


def _logit(p: np.ndarray, eps: float = PRIMARY_EPS) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _eval_prob_matrix(
    y_true: np.ndarray,
    y_bin: np.ndarray,
    p_mat: np.ndarray,
    train_prev: dict[str, float],
    eps: float = PRIMARY_EPS,
) -> dict[str, Any]:
    multiclass_brier = float(np.mean(np.sum((p_mat - y_bin) ** 2, axis=1)))
    p_null = np.array([train_prev[c] for c in CLASS_LABELS], dtype=float)
    multiclass_brier_null = float(np.mean(np.sum((p_null[None, :] - y_bin) ** 2, axis=1)))

    roc_per = [float(roc_auc_score(y_bin[:, c], p_mat[:, c]) * 100.0) for c in CLASS_INDICES]
    pr_per = [float(average_precision_score(y_bin[:, c], p_mat[:, c]) * 100.0) for c in CLASS_INDICES]

    per_class: dict[str, Any] = {}
    for c, cname in zip(CLASS_INDICES, CLASS_LABELS):
        yc = y_bin[:, c]
        pc = p_mat[:, c]
        p_clip = np.clip(pc, eps, 1.0 - eps)
        per_class[cname] = {
            "brier_score": float(np.mean((pc - yc) ** 2)),
            "brier_null_train_prevalence": float(np.mean((train_prev[cname] - yc) ** 2)),
            "mean_predicted_prob": float(np.mean(pc)),
            "observed_rate": float(np.mean(yc)),
            "citl": _fit_citl_intercept(yc, p_clip),
            "calibration_slope": _fit_calibration_slope(yc, p_clip),
        }

    return {
        "multiclass_brier_score": multiclass_brier,
        "multiclass_brier_null_train_prevalence": multiclass_brier_null,
        "roc_auc_macro": float(np.mean(roc_per)),
        "pr_auc_macro": float(np.mean(pr_per)),
        "per_class": per_class,
    }


def main() -> None:
    raw_train = read_allhypo_raw(TRAIN_DATA_PATH, "train")
    raw_test = read_allhypo_raw(TEST_DATA_PATH, "test")
    train_df, test_df, _ = StatelessCleaner.clean_datasets(raw_train, raw_test)

    y_train = train_df["y"].to_numpy()
    y_test = test_df["y"].to_numpy()
    y_bin_train = label_binarize(y_train, classes=list(CLASS_INDICES))
    y_bin_test = label_binarize(y_test, classes=list(CLASS_INDICES))

    train_prev = {
        cname: float(np.sum(y_train == c) / len(y_train))
        for c, cname in zip(CLASS_INDICES, CLASS_LABELS)
    }

    # 1. Tạo OOF predictions trên tập train (5-fold StratifiedKFold, seed=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = np.zeros((len(y_train), len(CLASS_INDICES)), dtype=float)

    for tr_idx, va_idx in skf.split(train_df, y_train):
        X_tr, y_tr = train_df.iloc[tr_idx], y_train[tr_idx]
        X_va = train_df.iloc[va_idx]
        pipe = Pipeline(
            steps=[
                ("preprocessor", ThyroidPreprocessor(feature_set="TH2")),
                ("classifier", create_model("hist_gradient_boosting", random_state=RANDOM_STATE)),
            ]
        )
        pipe.fit(X_tr, y_tr)
        oof_probs[va_idx] = pipe.predict_proba(X_va)

    # 2. Nạp xác suất test đã lưu của mô hình triển khai TH2_hist_gradient_boosting
    with open(ARTIFACTS_DIR / "test_predictions_and_probs.json", encoding="utf-8") as f:
        pred_store = json.load(f)
    test_probs_raw = np.asarray(
        pred_store["models"]["TH2_hist_gradient_boosting"]["y_prob"],
        dtype=float,
    )

    # 3. Fit OvR Platt scaling trên OOF train -> áp dụng lên test -> chuẩn hóa hàng về 1
    platt_test = np.zeros_like(test_probs_raw)
    for c in CLASS_INDICES:
        lr = LogisticRegression(C=1e12, max_iter=1000)
        lr.fit(_logit(oof_probs[:, c]).reshape(-1, 1), y_bin_train[:, c])
        platt_test[:, c] = lr.predict_proba(_logit(test_probs_raw[:, c]).reshape(-1, 1))[:, 1]
    platt_test = platt_test / np.sum(platt_test, axis=1, keepdims=True)

    # 4. Fit OvR Isotonic Regression trên OOF train -> áp dụng lên test -> chuẩn hóa hàng về 1
    iso_test = np.zeros_like(test_probs_raw)
    for c in CLASS_INDICES:
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_probs[:, c], y_bin_train[:, c])
        iso_test[:, c] = iso.predict(test_probs_raw[:, c])
    row_sums = np.sum(iso_test, axis=1, keepdims=True)
    # Fallback an toàn nếu tổng hàng bằng 0
    zero_mask = row_sums[:, 0] <= 0
    if np.any(zero_mask):
        iso_test[zero_mask] = test_probs_raw[zero_mask]
        row_sums = np.sum(iso_test, axis=1, keepdims=True)
    iso_test = iso_test / row_sums

    results = {
        "metadata": {
            "purpose": "Supplementary post-hoc calibration analysis on OOF train predictions (does not alter deployed model)",
            "oof_cv": "5-fold StratifiedKFold (shuffle=True, random_state=42) on train N=2,751",
            "test_rows": int(len(y_test)),
            "epsilon": PRIMARY_EPS,
        },
        "uncalibrated_deployed": _eval_prob_matrix(y_test, y_bin_test, test_probs_raw, train_prev),
        "platt_scaling_oof": _eval_prob_matrix(y_test, y_bin_test, platt_test, train_prev),
        "isotonic_regression_oof": _eval_prob_matrix(y_test, y_bin_test, iso_test, train_prev),
    }

    out_path = ARTIFACTS_DIR / "posthoc_calibration_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
