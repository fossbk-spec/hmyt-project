"""Đánh giá Calibration và 95% Confidence Intervals trên tập held-out test (N=972).

Script độc lập: chỉ nạp 4 mô hình đã huấn luyện trong `machine_learning/artifacts/`,
không train lại, không thay đổi hyperparameter hay ngưỡng quyết định.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import scipy.optimize
import scipy.stats
import sklearn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

from machine_learning.config import (
    ARTIFACTS_DIR,
    CLASSES,
    PROJECT_ROOT_DIR,
    RANDOM_STATE,
    TEST_DATA_PATH,
    TRAIN_DATA_PATH,
)
from machine_learning.preprocessing import StatelessCleaner, read_allhypo_raw

SEED: int = RANDOM_STATE  # 42
B_BOOTSTRAP: int = 2000
PRIMARY_EPS: float = 1e-15
EPSILONS: tuple[float, ...] = (1e-15, 1e-12, 1e-9, 1e-6, 1e-4)
CLASS_LABELS: tuple[str, ...] = ("negative", "compensated", "primary")
CLASS_INDICES: tuple[int, ...] = (0, 1, 2)


def _logit(p: np.ndarray) -> np.ndarray:
    return np.log(p / (1.0 - p))


def _fit_citl_intercept(y_bin: np.ndarray, p_clip: np.ndarray) -> dict[str, Any]:
    """Ước lượng calibration-in-the-large: logit(P(Y=1)) = alpha + 1 * logit(p)."""
    offset = _logit(p_clip)

    def nll(alpha_arr: np.ndarray) -> float:
        alpha = float(alpha_arr[0])
        z = np.clip(alpha + offset, -500.0, 500.0)
        # log(1 + exp(z)) - y * z
        loss = np.logaddexp(0.0, z) - y_bin * z
        return float(np.sum(loss))

    def grad(alpha_arr: np.ndarray) -> np.ndarray:
        alpha = float(alpha_arr[0])
        z = np.clip(alpha + offset, -500.0, 500.0)
        prob = 1.0 / (1.0 + np.exp(-z))
        return np.array([float(np.sum(prob - y_bin))])

    res = scipy.optimize.minimize(nll, x0=np.array([0.0]), jac=grad, method="BFGS")
    return {
        "intercept": float(res.x[0]),
        "converged": bool(res.success),
        "nll": float(res.fun),
    }


def _fit_calibration_slope(y_bin: np.ndarray, p_clip: np.ndarray) -> dict[str, Any]:
    """Ước lượng logistic calibration slope không regularization: logit(P(Y=1)) = b0 + b1 * logit(p)."""
    x = _logit(p_clip)

    # Kiểm tra tách hoàn toàn (complete / quasi-complete separation)
    pos_min = float(np.min(x[y_bin == 1]))
    neg_max = float(np.max(x[y_bin == 0]))
    complete_separation = pos_min > neg_max

    def nll(params: np.ndarray) -> float:
        b0, b1 = float(params[0]), float(params[1])
        z = np.clip(b0 + b1 * x, -500.0, 500.0)
        return float(np.sum(np.logaddexp(0.0, z) - y_bin * z))

    def grad(params: np.ndarray) -> np.ndarray:
        b0, b1 = float(params[0]), float(params[1])
        z = np.clip(b0 + b1 * x, -500.0, 500.0)
        diff = (1.0 / (1.0 + np.exp(-z))) - y_bin
        return np.array([float(np.sum(diff)), float(np.sum(diff * x))])

    res = scipy.optimize.minimize(nll, x0=np.array([0.0, 1.0]), jac=grad, method="BFGS")
    return {
        "intercept_free": float(res.x[0]),
        "slope": float(res.x[1]),
        "converged": bool(res.success),
        "complete_separation": bool(complete_separation),
        "pos_min_logit": pos_min,
        "neg_max_logit": neg_max,
        "nll": float(res.fun),
    }


def _calibration_curve_with_counts(
    y_bin: np.ndarray,
    p: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Tính calibration curve uniform [0, 1] kèm số mẫu mỗi bin."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b < n_bins - 1:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)
        count = int(np.sum(mask))
        if count > 0:
            mean_pred = float(np.mean(p[mask]))
            frac_pos = float(np.mean(y_bin[mask]))
            pos_count = int(np.sum(y_bin[mask]))
        else:
            mean_pred = None
            frac_pos = None
            pos_count = 0
        bins.append(
            {
                "bin_index": b,
                "bin_lower": lo,
                "bin_upper": hi,
                "count": count,
                "positive_count": pos_count,
                "mean_predicted_prob": mean_pred,
                "observed_fraction": frac_pos,
            }
        )
    return bins


def _wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score 95% confidence interval cho tỉ lệ k/n (trả về %)."""
    if n == 0:
        return (0.0, 0.0)
    z = float(scipy.stats.norm.ppf(1.0 - alpha / 2.0))
    p_hat = k / n
    denom = 1.0 + (z**2) / n
    center = (p_hat + (z**2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p_hat * (1.0 - p_hat) + (z**2) / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half) * 100.0), float(min(1.0, center + half) * 100.0))


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper-Pearson exact binomial 95% confidence interval cho k/n (trả về %)."""
    if n == 0:
        return (0.0, 0.0)
    lo = 0.0 if k == 0 else float(scipy.stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(scipy.stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo * 100.0, hi * 100.0)


def _compute_metrics_for_sample(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """Tính ROC-AUC, PR-AUC, F1, Recall (từng lớp và macro) cho 1 tập mẫu (trả về %)."""
    y_bin = label_binarize(y_true, classes=list(CLASS_INDICES))
    rec_per = recall_score(y_true, y_pred, labels=list(CLASS_INDICES), average=None, zero_division=0) * 100.0
    f1_per = f1_score(y_true, y_pred, labels=list(CLASS_INDICES), average=None, zero_division=0) * 100.0

    roc_per = [
        float(roc_auc_score(y_bin[:, c], y_prob[:, c]) * 100.0)
        for c in CLASS_INDICES
    ]
    pr_per = [
        float(average_precision_score(y_bin[:, c], y_prob[:, c]) * 100.0)
        for c in CLASS_INDICES
    ]

    return {
        "roc_auc_macro": float(np.mean(roc_per)),
        "roc_auc_negative": roc_per[0],
        "roc_auc_compensated": roc_per[1],
        "roc_auc_primary": roc_per[2],
        "pr_auc_macro": float(np.mean(pr_per)),
        "pr_auc_negative": pr_per[0],
        "pr_auc_compensated": pr_per[1],
        "pr_auc_primary": pr_per[2],
        "f1_macro": float(np.mean(f1_per)),
        "f1_negative": float(f1_per[0]),
        "f1_compensated": float(f1_per[1]),
        "f1_primary": float(f1_per[2]),
        "recall_macro": float(np.mean(rec_per)),
        "recall_negative": float(rec_per[0]),
        "recall_compensated": float(rec_per[1]),
        "recall_primary": float(rec_per[2]),
    }


def _stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = B_BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, dict[str, float]]:
    """Stratified bootstrap theo lớp trên test (percentile 2.5% - 97.5%)."""
    rng = np.random.default_rng(seed)
    cls_indices = [np.where(y_true == c)[0] for c in CLASS_INDICES]

    point = _compute_metrics_for_sample(y_true, y_pred, y_prob)
    boot_vals: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_boot):
        sampled = np.concatenate(
            [rng.choice(idx, size=len(idx), replace=True) for idx in cls_indices]
        )
        m = _compute_metrics_for_sample(y_true[sampled], y_pred[sampled], y_prob[sampled])
        for k, v in m.items():
            boot_vals[k].append(v)

    summary: dict[str, dict[str, float]] = {}
    for k, vals in boot_vals.items():
        arr = np.asarray(vals, dtype=float)
        summary[k] = {
            "point": float(point[k]),
            "ci_lower": float(np.percentile(arr, 2.5)),
            "ci_upper": float(np.percentile(arr, 97.5)),
            "boot_mean": float(np.mean(arr)),
            "boot_std": float(np.std(arr, ddof=1)),
        }
    return summary


def _plot_calibration_figure(
    calib_data: dict[str, Any],
    y_test: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
) -> None:
    """Vẽ calibration curve (1x3 OvR) kèm histogram xác suất và số mẫu mỗi bin."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), gridspec_kw={"height_ratios": [2.2, 1.0]}, sharex="col")

    titles = [
        "Class 0: Negative (n=901)",
        "Class 1: Compensated Hypothyroid (n=40)",
        "Class 2: Primary Hypothyroid (n=31)",
    ]

    for c, cls_name in enumerate(CLASS_LABELS):
        ax_top = axes[0, c]
        ax_bot = axes[1, c]

        bins = calib_data["per_class"][cls_name]["calibration_bins"]
        xs = [b["mean_predicted_prob"] for b in bins if b["count"] > 0]
        ys = [b["observed_fraction"] for b in bins if b["count"] > 0]
        cnts = [b["count"] for b in bins if b["count"] > 0]

        ax_top.plot([0, 1], [0, 1], "k--", lw=1.1, label="Perfect calibration")
        ax_top.plot(xs, ys, "o-", color="#1b6ca8", lw=1.8, ms=5.5, label="TH2 HistGradientBoosting")
        for x_val, y_val, cnt in zip(xs, ys, cnts):
            ax_top.annotate(
                f"n={cnt}",
                (x_val, y_val),
                textcoords="offset points",
                xytext=(0, 6 if y_val < 0.85 else -12),
                ha="center",
                fontsize=7.5,
                color="#333333",
            )

        brier = calib_data["per_class"][cls_name]["brier_score"]
        brier_null = calib_data["per_class"][cls_name]["brier_null_train_prevalence"]
        citl = calib_data["per_class"][cls_name]["primary_eps_metrics"]["citl"]["intercept"]
        slope = calib_data["per_class"][cls_name]["primary_eps_metrics"]["calibration_slope"]["slope"]
        sep = calib_data["per_class"][cls_name]["primary_eps_metrics"]["calibration_slope"]["complete_separation"]
        slope_str = f"{slope:.2f} (sep.)" if sep else f"{slope:.2f}"

        ax_top.set_title(titles[c], fontsize=10.5, fontweight="bold")
        ax_top.set_ylim(-0.05, 1.08)
        ax_top.set_xlim(-0.02, 1.02)
        ax_top.grid(alpha=0.25, linestyle=":")
        if c == 0:
            ax_top.set_ylabel("Observed Fraction of Positives", fontsize=9.5)
        ax_top.legend(loc="lower right" if c == 0 else "upper left", fontsize=8, frameon=True)
        ax_top.text(
            0.03,
            0.62 if c > 0 else 0.72,
            f"Brier: {brier:.5f} (null: {brier_null:.5f})\nCITL: {citl:+.3f} | Slope: {slope_str}",
            transform=ax_top.transAxes,
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f9fb", edgecolor="#cccccc"),
        )

        # Histogram xác suất dự đoán
        p_c = y_prob[:, c]
        edges = np.linspace(0.0, 1.0, 11)
        counts, _, patches = ax_bot.hist(p_c, bins=edges, color="#5b9bd5", edgecolor="white", alpha=0.85)
        ax_bot.set_yscale("log")
        ax_bot.set_ylim(0.8, 2000)
        ax_bot.grid(alpha=0.25, linestyle=":")
        ax_bot.set_xlabel("Predicted Probability", fontsize=9.5)
        if c == 0:
            ax_bot.set_ylabel("Sample Count (log)", fontsize=9.5)
        for rect, cnt in zip(patches, counts):
            if cnt > 0:
                ax_bot.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    cnt * 1.12,
                    f"{int(cnt)}",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                )

    fig.suptitle(
        "One-vs-Rest Calibration Curves & Probability Histograms — TH2 HistGradientBoosting (Held-Out Test, N = 972)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    raw_train = read_allhypo_raw(TRAIN_DATA_PATH, "train")
    raw_test = read_allhypo_raw(TEST_DATA_PATH, "test")
    train_df, test_df, _ = StatelessCleaner.clean_datasets(raw_train, raw_test)

    y_train = train_df["y"].to_numpy()
    y_test = test_df["y"].to_numpy()
    n_train = len(y_train)
    n_test = len(y_test)

    train_prevalence = {
        cls_name: float(np.sum(y_train == c) / n_train)
        for c, cls_name in zip(CLASS_INDICES, CLASS_LABELS)
    }
    test_prevalence = {
        cls_name: float(np.sum(y_test == c) / n_test)
        for c, cls_name in zip(CLASS_INDICES, CLASS_LABELS)
    }

    # Lưu y_true, xác suất dự đoán, seed, phiên bản thư viện
    predictions_store: dict[str, Any] = {
        "y_true": y_test.tolist(),
        "classes": list(CLASSES),
        "models": {},
    }

    bootstrap_results: dict[str, dict[str, Any]] = {}
    exact_recall_cis: dict[str, dict[str, Any]] = {}

    for fs in ("TH1", "TH2"):
        bootstrap_results[fs] = {}
        exact_recall_cis[fs] = {}
        for mname in ("hist_gradient_boosting", "random_forest"):
            pipe = joblib.load(ARTIFACTS_DIR / f"{fs.lower()}_{mname}.joblib")
            y_pred = pipe.predict(test_df)
            y_prob = pipe.predict_proba(test_df)

            predictions_store["models"][f"{fs}_{mname}"] = {
                "y_pred": y_pred.tolist(),
                "y_prob": y_prob.tolist(),
            }

            bootstrap_results[fs][mname] = _stratified_bootstrap_ci(
                y_true=y_test,
                y_pred=y_pred,
                y_prob=y_prob,
                n_boot=B_BOOTSTRAP,
                seed=SEED,
            )

            cls_exact: dict[str, Any] = {}
            for c, cls_name in zip(CLASS_INDICES, CLASS_LABELS):
                n_c = int(np.sum(y_test == c))
                k_c = int(np.sum((y_test == c) & (y_pred == c)))
                w_lo, w_hi = _wilson_ci(k_c, n_c)
                cp_lo, cp_hi = _clopper_pearson_ci(k_c, n_c)
                cls_exact[cls_name] = {
                    "tp": k_c,
                    "support": n_c,
                    "recall_pct": float(k_c / n_c * 100.0),
                    "wilson_95_ci": [w_lo, w_hi],
                    "clopper_pearson_95_ci": [cp_lo, cp_hi],
                }
            exact_recall_cis[fs][mname] = cls_exact

    # Calibration analysis cho mô hình triển khai: TH2 HistGradientBoosting
    y_prob_deploy = np.asarray(
        predictions_store["models"]["TH2_hist_gradient_boosting"]["y_prob"],
        dtype=float,
    )
    y_bin_test = label_binarize(y_test, classes=list(CLASS_INDICES))

    # Multiclass Brier score: (1/N) * sum_{i} sum_{c} (p_{i,c} - y_{i,c})^2
    multiclass_brier = float(np.mean(np.sum((y_prob_deploy - y_bin_test) ** 2, axis=1)))
    p_null_vec = np.array([train_prevalence[cls_name] for cls_name in CLASS_LABELS], dtype=float)
    multiclass_brier_null = float(np.mean(np.sum((p_null_vec[None, :] - y_bin_test) ** 2, axis=1)))

    per_class_calib: dict[str, Any] = {}
    for c, cls_name in zip(CLASS_INDICES, CLASS_LABELS):
        yc = y_bin_test[:, c]
        pc = y_prob_deploy[:, c]
        brier_c = float(np.mean((pc - yc) ** 2))
        brier_null_c = float(np.mean((train_prevalence[cls_name] - yc) ** 2))

        eps_sensitivity: dict[str, Any] = {}
        for eps in EPSILONS:
            p_clip = np.clip(pc, eps, 1.0 - eps)
            eps_sensitivity[f"{eps:.0e}"] = {
                "epsilon": eps,
                "citl": _fit_citl_intercept(yc, p_clip),
                "calibration_slope": _fit_calibration_slope(yc, p_clip),
            }

        per_class_calib[cls_name] = {
            "support": int(np.sum(yc)),
            "observed_rate": float(np.mean(yc)),
            "mean_predicted_prob": float(np.mean(pc)),
            "brier_score": brier_c,
            "brier_null_train_prevalence": brier_null_c,
            "brier_skill_score_vs_train_prev": float(1.0 - (brier_c / brier_null_c)),
            "calibration_bins": _calibration_curve_with_counts(yc, pc, n_bins=10),
            "primary_epsilon": PRIMARY_EPS,
            "primary_eps_metrics": eps_sensitivity[f"{PRIMARY_EPS:.0e}"],
            "epsilon_sensitivity": eps_sensitivity,
        }

    calib_summary = {
        "deployed_model": "TH2_hist_gradient_boosting",
        "multiclass_brier_formula": "BS_multi = (1/N) * sum_{i=1..N} sum_{c=0..2} (p_{i,c} - y_{i,c})^2",
        "multiclass_brier_score": multiclass_brier,
        "multiclass_brier_null_train_prevalence": multiclass_brier_null,
        "multiclass_brier_skill_score_vs_train_prev": float(1.0 - (multiclass_brier / multiclass_brier_null)),
        "per_class": per_class_calib,
    }

    output_payload = {
        "metadata": {
            "seed": SEED,
            "bootstrap_resamples": B_BOOTSTRAP,
            "bootstrap_method": "Stratified percentile bootstrap by true class on held-out test (no retraining)",
            "roc_auc_averaging": "macro One-vs-Rest (OvR)",
            "pr_auc_averaging": "macro One-vs-Rest (OvR)",
            "train_rows": n_train,
            "test_rows": n_test,
            "train_prevalence": train_prevalence,
            "test_prevalence": test_prevalence,
            "library_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "scipy": scipy.__version__,
                "joblib": joblib.__version__,
                "matplotlib": matplotlib.__version__,
            },
        },
        "calibration_th2_hgb": calib_summary,
        "bootstrap_95_ci": bootstrap_results,
        "exact_binomial_recall_95_ci": exact_recall_cis,
    }

    out_json = ARTIFACTS_DIR / "calibration_and_ci_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    out_preds = ARTIFACTS_DIR / "test_predictions_and_probs.json"
    with open(out_preds, "w", encoding="utf-8") as f:
        json.dump(predictions_store, f, indent=2, ensure_ascii=False)

    out_fig = PROJECT_ROOT_DIR / "report" / "figures" / "calibration_th2_hgb.png"
    _plot_calibration_figure(calib_summary, y_test, y_prob_deploy, out_fig)

    print("Saved:", out_json)
    print("Saved:", out_preds)
    print("Saved:", out_fig)


if __name__ == "__main__":
    main()
