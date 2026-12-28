"""Đánh giá mô hình đa lớp mất cân bằng và tái lập Cross-Validation 15-fold (5x3)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

from machine_learning.config import (
    CLASSES,
    N_REPEATS,
    N_SPLITS,
    RANDOM_STATE,
    FeatureSetType,
    ModelNameType,
)
from machine_learning.models import create_model
from machine_learning.preprocessing import ThyroidPreprocessor

_CLASS_INDICES = [0, 1, 2]


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Tính đầy đủ các metric đa lớp cho bài toán suy giáp mất cân bằng."""
    macro_rec = recall_score(y_true, y_pred, labels=_CLASS_INDICES, average="macro", zero_division=0) * 100.0
    macro_f1 = f1_score(y_true, y_pred, labels=_CLASS_INDICES, average="macro", zero_division=0) * 100.0
    acc = accuracy_score(y_true, y_pred) * 100.0
    bal_acc = balanced_accuracy_score(y_true, y_pred) * 100.0

    rec_per_cls = recall_score(y_true, y_pred, labels=_CLASS_INDICES, average=None, zero_division=0) * 100.0
    prec_per_cls = precision_score(y_true, y_pred, labels=_CLASS_INDICES, average=None, zero_division=0) * 100.0

    pr_auc: Optional[float] = None
    if y_prob is not None:
        y_bin = label_binarize(y_true, classes=_CLASS_INDICES)
        pr_auc = float(average_precision_score(y_bin, y_prob, average="macro") * 100.0)

    cm = confusion_matrix(y_true, y_pred, labels=_CLASS_INDICES).tolist()

    return {
        "macro_recall": float(macro_rec),
        "macro_f1": float(macro_f1),
        "ovr_pr_auc": pr_auc,
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "recall_negative": float(rec_per_cls[0]),
        "recall_compensated": float(rec_per_cls[1]),
        "recall_primary": float(rec_per_cls[2]),
        "precision_negative": float(prec_per_cls[0]),
        "precision_compensated": float(prec_per_cls[1]),
        "precision_primary": float(prec_per_cls[2]),
        "confusion_matrix": cm,
    }


def run_repeated_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_set: FeatureSetType,
    model_names: tuple[ModelNameType, ...] = ("hist_gradient_boosting", "random_forest"),
    n_splits: int = N_SPLITS,
    n_repeats: int = N_REPEATS,
    random_state: int = RANDOM_STATE,
) -> dict[str, dict[str, Any]]:
    """Chạy 15-fold CV (5-fold x 3 repeats) với preprocessor fit strictly trong từng fold."""
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    folds = list(rskf.split(X_train, y_train))

    metric_keys = (
        "macro_recall",
        "macro_f1",
        "ovr_pr_auc",
        "recall_primary",
        "precision_primary",
        "recall_compensated",
        "recall_negative",
    )

    cv_summary: dict[str, dict[str, Any]] = {}
    for model_name in model_names:
        collected: dict[str, list[float]] = {k: [] for k in metric_keys}

        for tr_idx, va_idx in folds:
            X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
            X_va, y_va = X_train.iloc[va_idx], y_train[va_idx]

            pipe = Pipeline(
                steps=[
                    ("preprocessor", ThyroidPreprocessor(feature_set=feature_set)),
                    ("classifier", create_model(model_name, random_state=random_state)),
                ]
            )
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_va)
            y_prob = pipe.predict_proba(X_va)

            fold_metrics = compute_multiclass_metrics(y_va, y_pred, y_prob=y_prob)
            for k in metric_keys:
                if fold_metrics[k] is not None:
                    collected[k].append(float(fold_metrics[k]))

        cv_summary[model_name] = {
            "feature_set": feature_set,
            "n_folds": len(folds),
            "metrics": {
                k: {
                    "mean": round(float(np.mean(vals)), 2),
                    "std": round(float(np.std(vals)), 2),
                    "summary": f"{np.mean(vals):.1f} ± {np.std(vals):.1f}",
                }
                for k, vals in collected.items()
            },
        }

    return cv_summary
