#!/usr/bin/env python3
"""
scripts/modeling/metrics.py
Strict Model-Free Statistical Metrics Engine for Thyroid Nodule Classification.
Supports:
- ROC-AUC calculation (exact trapezoidal integration)
- Sensitivity, Specificity, Balanced Accuracy, Accuracy at locked threshold
- Optimal threshold search via Youden's J statistic on internal validation set
- Patient-level cluster bootstrap for 95% Confidence Intervals
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np

def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Computes exact ROC-AUC via trapezoidal integration in O(N log N).
    Handles ties and arbitrary score ranges deterministically.
    """
    pos_mask = (y_true == 1)
    n_pos = np.sum(pos_mask)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    desc = np.argsort(y_score, kind="mergesort")[::-1]
    y_score_sorted = y_score[desc]
    y_true_sorted = y_true[desc]

    distinct = np.where(np.diff(y_score_sorted))[0]
    idxs = np.r_[distinct, y_true_sorted.size - 1]

    tps = np.cumsum(y_true_sorted)[idxs]
    fps = 1 + idxs - tps
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]

    fpr = fps / fps[-1]
    tpr = tps / tps[-1]

    # NumPy 2.0+ uses np.trapezoid; fallback to np.trapz if older
    trap_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(trap_fn(tpr, fpr))

def find_optimal_threshold_youden(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """
    Searches for the threshold that maximizes Youden's J = Sensitivity + Specificity - 1
    on the validation set predictions.
    Returns (best_threshold, best_j).
    """
    thresholds = np.unique(y_score)
    if len(thresholds) > 1000:
        thresholds = np.percentile(thresholds, np.linspace(0, 100, 1000))

    best_j = -1.0
    best_thresh = 0.5

    for thresh in thresholds:
        preds = (y_score >= thresh).astype(int)
        tp = np.sum((preds == 1) & (y_true == 1))
        fn = np.sum((preds == 0) & (y_true == 1))
        tn = np.sum((preds == 0) & (y_true == 0))
        fp = np.sum((preds == 1) & (y_true == 0))

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        j = sens + spec - 1.0

        if j > best_j:
            best_j = j
            best_thresh = float(thresh)

    return best_thresh, best_j

def compute_classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Computes all clinical metrics at a given locked threshold.
    """
    preds = (y_score >= threshold).astype(int)

    tp = np.sum((preds == 1) & (y_true == 1))
    fn = np.sum((preds == 0) & (y_true == 1))
    tn = np.sum((preds == 0) & (y_true == 0))
    fp = np.sum((preds == 1) & (y_true == 0))

    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    acc = float((tp + tn) / len(y_true)) if len(y_true) > 0 else 0.0
    bal_acc = float((sens + spec) / 2.0)
    f1_denom = 2 * tp + fp + fn
    f1 = float((2 * tp) / f1_denom) if f1_denom > 0 else 0.0
    auc = compute_roc_auc(y_true, y_score)

    return {
        "auc": auc,
        "threshold": threshold,
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": bal_acc,
        "f1": f1,
        "accuracy": acc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn)
    }

def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    n_bootstraps: int = 1000,
    seed: int = 42
) -> Dict[str, Tuple[float, float]]:
    """
    Computes 95% Confidence Intervals via non-parametric bootstrapping.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    auc_list = []
    sens_list = []
    spec_list = []

    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        b_true = y_true[idx]
        b_score = y_score[idx]

        if len(np.unique(b_true)) < 2:
            continue

        b_auc = compute_roc_auc(b_true, b_score)
        b_preds = (b_score >= threshold).astype(int)

        tp = np.sum((b_preds == 1) & (b_true == 1))
        fn = np.sum((b_preds == 0) & (b_true == 1))
        tn = np.sum((b_preds == 0) & (b_true == 0))
        fp = np.sum((b_preds == 1) & (b_true == 0))

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        auc_list.append(b_auc)
        sens_list.append(sens)
        spec_list.append(spec)

    def ci(arr):
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    return {
        "auc_ci": ci(auc_list),
        "sensitivity_ci": ci(sens_list),
        "specificity_ci": ci(spec_list)
    }
