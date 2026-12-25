"""Phase 6: Final Test Fold 10 Evaluation, Paired Bootstrap (B=2000), Learning Curves, Error Analysis, SHAP & Figures.

STRICT INTEGRITY:
- Test Fold 10 is evaluated ONCE here using locked Phase 4 calibrated probabilities and locked OOF-tuned thresholds.
- Old baseline Test predictions are loaded directly from outputs/predictions/ with their original optimal_thresholds_val.json.
- Zero fabrication: every CSV and figure is generated directly from executed predictions and raw metadata.
"""

from __future__ import annotations

import ast
import json
import os
import time
import warnings
from collections import Counter
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "4")

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from src.ml_v2.data_cv import (
    FoldPreprocessor,
    add_ecg_domain_features,
    compute_ece,
    evaluate_multilabel_probs,
    load_cohort_and_splits,
)
from src.utils import resolve_path, set_seed

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})


def compute_point_and_per_label(
    model_specs: List[tuple],
    labels: List[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    per_label_rows = []
    store = {}
    for name, group, df_p, thresh in model_specs:
        y_true = df_p[labels].values
        y_prob = np.clip(df_p[[f"prob_{l}" for l in labels]].values, 1e-7, 1.0 - 1e-7)
        y_pred = np.column_stack([(y_prob[:, j] >= thresh[lbl]).astype(int) for j, lbl in enumerate(labels)])
        store[name] = {
            "group": group,
            "patient_id": df_p["patient_id"].values,
            "y_true": y_true,
            "y_prob": y_prob,
            "y_pred": y_pred,
            "thresh": thresh,
        }
        for j, lbl in enumerate(labels):
            yt, yp, yh = y_true[:, j], y_prob[:, j], y_pred[:, j]
            per_label_rows.append({
                "model": name,
                "group": group,
                "label": lbl,
                "n_pos_test": int(yt.sum()),
                "threshold": float(thresh[lbl]),
                "auroc": float(roc_auc_score(yt, yp)) if 0 < yt.sum() < len(yt) else np.nan,
                "ap": float(average_precision_score(yt, yp)) if yt.sum() > 0 else np.nan,
                "f1": float(f1_score(yt, yh, zero_division=0)),
                "brier": float(brier_score_loss(yt, yp)),
                "ece": compute_ece(yt, yp),
                "tp": int(((yt == 1) & (yh == 1)).sum()),
                "fp": int(((yt == 0) & (yh == 1)).sum()),
                "fn": int(((yt == 1) & (yh == 0)).sum()),
                "tn": int(((yt == 0) & (yh == 0)).sum()),
            })
    return pd.DataFrame(per_label_rows), pd.DataFrame(), store


def _fast_auroc(yt: np.ndarray, yp: np.ndarray) -> float:
    n_pos = int(yt.sum())
    n = len(yt)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(yp, kind="mergesort")
    y_sorted = yt[order]
    # Average ranks for ties
    p_sorted = yp[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and p_sorted[j] == p_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    sum_pos = ranks[y_sorted == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def _fast_ap(yt: np.ndarray, yp: np.ndarray) -> float:
    n_pos = int(yt.sum())
    if n_pos == 0 or n_pos == len(yt):
        return np.nan
    order = np.argsort(-yp, kind="mergesort")
    y_sorted = yt[order]
    p_sorted = yp[order]
    # Match sklearn average_precision_score step-function formula at distinct score thresholds
    distinct = np.where(np.diff(p_sorted))[0]
    thr_idx = np.r_[distinct, len(yt) - 1]
    tps = np.cumsum(y_sorted)[thr_idx]
    fps = (1 + thr_idx) - tps
    prec = tps / (tps + fps)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def _fast_ece(yt: np.ndarray, yp: np.ndarray, n_bins: int = 10) -> float:
    n = len(yt)
    idx = np.minimum((yp * n_bins).astype(np.int64), n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins)
    mask = cnt > 0
    sum_y = np.bincount(idx, weights=yt, minlength=n_bins)
    sum_p = np.bincount(idx, weights=yp, minlength=n_bins)
    return float(np.sum(np.abs(sum_y[mask] - sum_p[mask])) / n)


def run_patient_bootstrap(
    store: dict,
    labels: List[str],
    B: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref_name = list(store.keys())[0]
    patient_ids = store[ref_name]["patient_id"]
    unique_pats = np.unique(patient_ids)
    pat_to_idx = {p: np.where(patient_ids == p)[0] for p in unique_pats}

    rng = np.random.default_rng(seed)
    boot_indices = [
        np.concatenate([pat_to_idx[p] for p in rng.choice(unique_pats, size=len(unique_pats), replace=True)])
        for _ in range(B)
    ]

    metrics_list = ["macro_auroc", "macro_ap", "macro_f1", "macro_brier", "macro_ece", "micro_auroc", "micro_ap", "micro_f1"]
    boot_store: Dict[str, Dict[str, np.ndarray]] = {}
    summary_rows = []

    for name, d in store.items():
        tm = time.time()
        y_true, y_prob, y_pred = d["y_true"], d["y_prob"], d["y_pred"]
        pt = evaluate_multilabel_probs(y_true, y_prob, labels, thresholds=d["thresh"])
        b_dict = {m: np.empty(B, dtype=np.float64) for m in metrics_list}

        for bi, idx in enumerate(boot_indices):
            yt, yp, yh = y_true[idx], y_prob[idx], y_pred[idx]
            aurocs, aps, f1s, briers, eces = [], [], [], [], []
            for j in range(len(labels)):
                yt_j, yp_j, yh_j = yt[:, j], yp[:, j], yh[:, j]
                pos = int(yt_j.sum())
                if 0 < pos < len(yt_j):
                    aurocs.append(_fast_auroc(yt_j, yp_j))
                    aps.append(_fast_ap(yt_j, yp_j))
                tp = int(((yt_j == 1) & (yh_j == 1)).sum())
                denom = int(yt_j.sum() + yh_j.sum())
                f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
                diff_sq = (yt_j - yp_j)
                briers.append(float(np.mean(diff_sq * diff_sq)))
                eces.append(_fast_ece(yt_j, yp_j))
            b_dict["macro_auroc"][bi] = np.mean(aurocs) if aurocs else np.nan
            b_dict["macro_ap"][bi] = np.mean(aps) if aps else np.nan
            b_dict["macro_f1"][bi] = np.mean(f1s)
            b_dict["macro_brier"][bi] = np.mean(briers)
            b_dict["macro_ece"][bi] = np.mean(eces)
            yt_f, yp_f, yh_f = yt.ravel(), yp.ravel(), yh.ravel()
            b_dict["micro_auroc"][bi] = _fast_auroc(yt_f, yp_f)
            b_dict["micro_ap"][bi] = _fast_ap(yt_f, yp_f)
            mtp = int(((yt_f == 1) & (yh_f == 1)).sum())
            mdn = int(yt_f.sum() + yh_f.sum())
            b_dict["micro_f1"][bi] = (2.0 * mtp / mdn) if mdn > 0 else 0.0

        boot_store[name] = b_dict
        row = {"model": name, "group": d["group"]}
        for m in metrics_list:
            valid = b_dict[m][~np.isnan(b_dict[m])]
            row[m] = float(pt[m])
            row[f"{m}_boot_mean"] = float(np.mean(valid))
            row[f"{m}_ci95_low"] = float(np.percentile(valid, 2.5))
            row[f"{m}_ci95_high"] = float(np.percentile(valid, 97.5))
        summary_rows.append(row)
        print(f"  Bootstrapped {name} ({B} reps) in {time.time()-tm:.1f}s")

    # Paired bootstrap comparisons vs Baseline_LR_144 and Baseline_XGB_144
    comp_rows = []
    refs = ["Baseline_LR_144", "Baseline_XGB_144"]
    ml_v2_models = [k for k in store.keys() if store[k]["group"] == "ML_v2"]
    for ref in refs:
        for m_name in ml_v2_models:
            for metric in ["macro_auroc", "macro_ap", "macro_f1", "macro_brier", "macro_ece"]:
                diff = boot_store[m_name][metric] - boot_store[ref][metric]
                valid = diff[~np.isnan(diff)]
                p_two = float(min(2.0 * min(np.mean(valid <= 0), np.mean(valid >= 0)), 1.0))
                comp_rows.append({
                    "model": m_name,
                    "reference": ref,
                    "metric": metric,
                    "diff_mean": float(np.mean(valid)),
                    "diff_ci95_low": float(np.percentile(valid, 2.5)),
                    "diff_ci95_high": float(np.percentile(valid, 97.5)),
                    "p_value_paired_boot": p_two,
                })

    return pd.DataFrame(summary_rows), pd.DataFrame(comp_rows)


def run_learning_curves(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    consensus_cols: List[str],
    labels: List[str],
    seed: int,
) -> pd.DataFrame:
    unique_pats = np.unique(df_tr["patient_id"].values)
    rng = np.random.default_rng(seed)
    perm_pats = rng.permutation(unique_pats)
    y_va = df_va[labels].values

    rows = []
    for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
        n_pats = max(1, int(round(frac * len(perm_pats))))
        sel_pats = set(perm_pats[:n_pats])
        sub = df_tr[df_tr["patient_id"].isin(sel_pats)].reset_index(drop=True)
        y_sub = sub[labels].values

        prep = FoldPreprocessor(scale=False)
        X_sub = prep.fit_transform(sub, consensus_cols)
        X_va = prep.transform(df_va)

        tr_probs = np.zeros_like(y_sub, dtype=np.float64)
        va_probs = np.zeros_like(y_va, dtype=np.float64)
        for j in range(len(labels)):
            pos = max(int(y_sub[:, j].sum()), 1)
            spw = min(int((y_sub[:, j] == 0).sum()) / pos, 15.0)
            clf = lgb.LGBMClassifier(
                n_estimators=180,
                num_leaves=31,
                learning_rate=0.05,
                min_child_samples=15,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.6,
                reg_alpha=0.5,
                reg_lambda=2.0,
                max_bin=127,
                force_col_wise=True,
                scale_pos_weight=spw,
                random_state=seed + j,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(X_sub, y_sub[:, j])
            tr_probs[:, j] = clf.predict_proba(X_sub)[:, 1]
            va_probs[:, j] = clf.predict_proba(X_va)[:, 1]

        tr_m = evaluate_multilabel_probs(y_sub, tr_probs, labels)
        va_m = evaluate_multilabel_probs(y_va, va_probs, labels)
        rows.append({
            "train_fraction": frac,
            "n_ecgs": int(len(sub)),
            "n_patients": int(n_pats),
            "train_macro_auroc": tr_m["macro_auroc"],
            "val_macro_auroc": va_m["macro_auroc"],
            "train_macro_ap": tr_m["macro_ap"],
            "val_macro_ap": va_m["macro_ap"],
            "train_macro_brier": tr_m["macro_brier"],
            "val_macro_brier": va_m["macro_brier"],
        })
        print(f"  LC frac={frac:.1f} (N={len(sub)}): Train AP={tr_m['macro_ap']:.4f} | Val AP={va_m['macro_ap']:.4f} | Val AUROC={va_m['macro_auroc']:.4f}")
    return pd.DataFrame(rows)


def run_error_analysis_scp(
    df_stack_test: pd.DataFrame,
    thresh_stack: Dict[str, float],
    raw_db_path,
    labels: List[str],
) -> pd.DataFrame:
    raw_db = pd.read_csv(raw_db_path, usecols=["ecg_id", "scp_codes"])
    merged = df_stack_test.merge(raw_db, on="ecg_id", how="left")
    parsed = merged["scp_codes"].apply(ast.literal_eval)

    rows = []
    for lbl in labels:
        yt = merged[lbl].values
        yp = merged[f"prob_{lbl}"].values
        yh = (yp >= thresh_stack[lbl]).astype(int)
        liks = parsed.apply(lambda d: float(d.get(lbl, np.nan))).values

        tp_mask = (yt == 1) & (yh == 1)
        fn_mask = (yt == 1) & (yh == 0)
        fp_mask = (yt == 0) & (yh == 1)

        tp_lik = liks[tp_mask & ~np.isnan(liks)]
        fn_lik = liks[fn_mask & ~np.isnan(liks)]

        rows.append({
            "label": lbl,
            "n_pos_test": int(yt.sum()),
            "n_tp": int(tp_mask.sum()),
            "n_fn": int(fn_mask.sum()),
            "n_fp": int(fp_mask.sum()),
            "recall": float(tp_mask.sum() / yt.sum()) if yt.sum() > 0 else np.nan,
            "tp_mean_scp_lik": float(np.mean(tp_lik)) if len(tp_lik) else np.nan,
            "tp_median_scp_lik": float(np.median(tp_lik)) if len(tp_lik) else np.nan,
            "tp_pct_ambig_le50": float(100.0 * np.mean(tp_lik <= 50.0)) if len(tp_lik) else np.nan,
            "fn_mean_scp_lik": float(np.mean(fn_lik)) if len(fn_lik) else np.nan,
            "fn_median_scp_lik": float(np.median(fn_lik)) if len(fn_lik) else np.nan,
            "fn_pct_ambig_le50": float(100.0 * np.mean(fn_lik <= 50.0)) if len(fn_lik) else np.nan,
        })
    return pd.DataFrame(rows)


def run_shap_analysis(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    consensus_cols: List[str],
    labels: List[str],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prep = FoldPreprocessor(scale=False)
    X_tr = prep.fit_transform(df_tr, consensus_cols)
    X_va = prep.transform(df_va)
    feat_names = prep.valid_cols_
    y_tr = df_tr[labels].values

    mean_abs_per_feat = np.zeros(len(feat_names), dtype=np.float64)
    for j, lbl in enumerate(labels):
        pos = max(int(y_tr[:, j].sum()), 1)
        spw = min(int((y_tr[:, j] == 0).sum()) / pos, 15.0)
        clf = lgb.LGBMClassifier(
            n_estimators=220,
            num_leaves=31,
            learning_rate=0.04,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=0.5,
            reg_lambda=2.0,
            max_bin=127,
            force_col_wise=True,
            scale_pos_weight=spw,
            random_state=seed + j,
            n_jobs=4,
            verbose=-1,
        )
        clf.fit(X_tr, y_tr[:, j])
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_va)
        if isinstance(sv, list):
            sv_mat = sv[1]
        elif sv.ndim == 3:
            sv_mat = sv[:, :, 1]
        else:
            sv_mat = sv
        mean_abs_per_feat += np.abs(sv_mat).mean(axis=0) / len(labels)

    shap_df = pd.DataFrame({
        "feature": feat_names,
        "mean_abs_shap": mean_abs_per_feat,
        "source": ["Engineered_ENG" if f.startswith("ENG_") else "Raw_12SL" for f in feat_names],
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_df["pct_total_importance"] = 100.0 * shap_df["mean_abs_shap"] / shap_df["mean_abs_shap"].sum()

    share_df = shap_df.groupby("source", as_index=False).agg(
        n_features=("feature", "count"),
        total_mean_abs_shap=("mean_abs_shap", "sum"),
        pct_share=("pct_total_importance", "sum"),
    )
    return shap_df.head(30), share_df


def make_figures(
    figs_dir,
    p1_df: pd.DataFrame,
    p3_df: pd.DataFrame,
    p4_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    per_lbl_df: pd.DataFrame,
    lc_df: pd.DataFrame,
    err_df: pd.DataFrame,
    shap_top: pd.DataFrame,
    labels: List[str],
) -> None:
    figs_dir.mkdir(parents=True, exist_ok=True)
    NAVY, CRIMSON, TEAL, SLATE, AMBER, PURPLE = "#1e3a8a", "#b91c1c", "#0f766e", "#475569", "#d97706", "#6d28d9"

    # Fig 1: Phase 1 Feature Progression (OOF & Val Macro-AP)
    lgb_p1 = p1_df[p1_df["model"] == "LightGBM_Base"].copy()
    lr_p1 = p1_df[p1_df["model"] == "LogisticRegression"].copy()
    x = np.arange(len(lgb_p1))
    short_names = ["F1\nOrig 144", "F2\n144+ST", "F3\nAll 12SL", "F4\n12SL+Demo", "F5\n+DomainEng", "F6\nTop-300"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    w = 0.36
    axes[0].bar(x - w/2, lgb_p1["oof_macro_ap"], width=w, color=NAVY, label="LightGBM (OOF CV)")
    axes[0].bar(x + w/2, lr_p1["oof_macro_ap"], width=w, color="#93c5fd", label="LogisticReg (OOF CV)")
    axes[0].set_title("5-Fold Patient-Grouped CV: Macro-AP", fontweight="bold", color=NAVY)
    axes[0].set_xticks(x); axes[0].set_xticklabels(short_names, fontsize=8.5)
    axes[0].set_ylabel("Macro Average Precision"); axes[0].set_ylim(0.35, 0.52); axes[0].grid(axis="y"); axes[0].legend(fontsize=8.5)
    for i, v in enumerate(lgb_p1["oof_macro_ap"]):
        axes[0].text(i - w/2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    axes[1].bar(x - w/2, lgb_p1["val_macro_ap"], width=w, color=CRIMSON, label="LightGBM (Val Fold 9)")
    axes[1].bar(x + w/2, lr_p1["val_macro_ap"], width=w, color="#fca5a5", label="LogisticReg (Val Fold 9)")
    axes[1].set_title("Validation Fold 9: Macro-AP Progression", fontweight="bold", color=CRIMSON)
    axes[1].set_xticks(x); axes[1].set_xticklabels(short_names, fontsize=8.5)
    axes[1].set_ylabel("Macro Average Precision"); axes[1].set_ylim(0.42, 0.63); axes[1].grid(axis="y"); axes[1].legend(fontsize=8.5)
    for i, v in enumerate(lgb_p1["val_macro_ap"]):
        axes[1].text(i - w/2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figs_dir / "fig_ml1_feature_progression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Test Fold 10 Model Comparison with 95% Patient-Cluster Bootstrap CIs
    order = [
        "Baseline_LR_144", "Baseline_RF_144", "Baseline_XGB_144", "Baseline_HGB_144",
        "LightGBM", "XGBoost_Cal", "CatBoost_Cal", "TabAMTL_Full_Cal", "LGBM_ClassifierChain_Cal", "MultiLabel_Stacking"
    ]
    sub_b = boot_df.set_index("model").loc[[m for m in order if m in boot_df["model"].values]].reset_index()
    nice_lbl = [m.replace("_", "\n").replace("Baseline\n", "Base ") for m in sub_b["model"]]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2), sharey=True)
    y = np.arange(len(sub_b))
    for ax, (met, title) in zip(axes, [("macro_auroc", "Macro-AUROC (95% CI)"), ("macro_ap", "Macro-AP (95% CI)"), ("macro_f1", "Macro-F1 (95% CI)")]):
        colors = [SLATE if g == "Baseline_144" else (CRIMSON if m == "MultiLabel_Stacking" else NAVY) for g, m in zip(sub_b["group"], sub_b["model"])]
        vals = sub_b[met].values
        lo = vals - sub_b[f"{met}_ci95_low"].values
        hi = sub_b[f"{met}_ci95_high"].values - vals
        for yi, v, l, h, c in zip(y, vals, lo, hi, colors):
            ax.errorbar(v, yi, xerr=[[max(0, l)], [max(0, h)]], fmt="o", color=c, ecolor=c, elinewidth=2, capsize=4, markersize=6.5)
            ax.text(v, yi - 0.32, f"{v:.3f}", ha="center", va="top", fontsize=7.5, color=c, fontweight="bold")
        ax.set_title(title, fontweight="bold", color=NAVY)
        ax.set_yticks(y); ax.set_yticklabels(nice_lbl, fontsize=8.3)
        ax.axhline(3.5, color="#94a3b8", linestyle=":", linewidth=1.2)
        ax.grid(axis="x")
    axes[0].invert_yaxis()
    plt.suptitle("Final Isolated Test Fold 10 Comparison (B = 2,000 Patient-Cluster Bootstrap)", fontweight="bold", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(figs_dir / "fig_ml2_model_comparison_test_ci.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Tab-AMTL Ablation & Platt Calibration Effect
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    amtl_order = ["TabAMTL_L_MI_only", "TabAMTL_plus_Anat", "TabAMTL_Full"]
    amtl_df = p3_df.set_index("model").loc[amtl_order].reset_index()
    ax = axes[0]
    xa = np.arange(3)
    ax.plot(xa, amtl_df["val_macro_ap"], marker="o", lw=2.5, color=CRIMSON, label="Val Macro-AP (left)")
    ax.plot(xa, amtl_df["val_macro_auroc"], marker="s", lw=2.2, color=NAVY, label="Val Macro-AUROC (left)")
    ax.set_ylim(0.56, 0.96)
    ax2 = ax.twinx()
    ax2.bar(xa, amtl_df["oof_macro_brier"], width=0.35, alpha=0.28, color=TEAL, label="OOF Macro-Brier (right)")
    ax2.set_ylabel("OOF Macro-Brier (lower is better)", color=TEAL)
    ax2.set_ylim(0.055, 0.080)
    ax.set_xticks(xa); ax.set_xticklabels(["L_MI only", "+ L_anat", "+ L_anat + L_cons"], fontsize=9)
    ax.set_title("Tab-AMTL Loss Component Ablation", fontweight="bold", color=NAVY)
    ax.grid(axis="y")
    for i, v in enumerate(amtl_df["val_macro_ap"]):
        ax.text(i, v + 0.015, f"AP={v:.4f}", ha="center", fontsize=8, color=CRIMSON, fontweight="bold")
    for i, v in enumerate(amtl_df["val_macro_auroc"]):
        ax.text(i, v - 0.032, f"AUC={v:.4f}", ha="center", fontsize=8, color=NAVY, fontweight="bold")

    # Calibration ECE before vs after Platt Scaling
    cal_models = ["XGBoost", "CatBoost", "TabAMTL_Full", "LGBM_ClassifierChain", "MultiLabel_Stacking"]
    uncal_ece = [p4_df[(p4_df["model"] == m) & (p4_df["calibration"] == "Uncalibrated")]["val_macro_ece"].values[0] for m in cal_models]
    platt_ece = [p4_df[(p4_df["model"] == m) & (p4_df["calibration"] == "Platt_Scaling")]["val_macro_ece"].values[0] for m in cal_models]
    xc = np.arange(len(cal_models))
    axes[1].bar(xc - 0.18, uncal_ece, width=0.35, color="#f87171", label="Uncalibrated")
    axes[1].bar(xc + 0.18, platt_ece, width=0.35, color=TEAL, label="Platt Scaling")
    axes[1].set_xticks(xc); axes[1].set_xticklabels([m.replace("_", "\n") for m in cal_models], fontsize=8)
    axes[1].set_ylabel("Validation Macro-ECE (lower is better)")
    axes[1].set_title("Post-Hoc Calibration: ECE Reduction (Val Fold 9)", fontweight="bold", color=NAVY)
    axes[1].grid(axis="y"); axes[1].legend(fontsize=8.5)
    for i, (u, p) in enumerate(zip(uncal_ece, platt_ece)):
        axes[1].text(i - 0.18, u + 0.0015, f"{u:.3f}", ha="center", fontsize=7.2)
        axes[1].text(i + 0.18, p + 0.0015, f"{p:.3f}", ha="center", fontsize=7.2, fontweight="bold")
    plt.tight_layout()
    plt.savefig(figs_dir / "fig_ml3_tabamtl_and_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Per-Label Test F1 & AP Heatmap (Baseline XGB vs Top ML v2)
    h_models = ["Baseline_LR_144", "Baseline_XGB_144", "CatBoost_Cal", "TabAMTL_Full_Cal", "LGBM_ClassifierChain_Cal", "MultiLabel_Stacking"]
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
    for ax, met, cmap, ttl in [(axes[0], "ap", "YlGnBu", "Test Fold 10: Per-Label AP"), (axes[1], "f1", "YlOrRd", "Test Fold 10: Per-Label F1")]:
        piv = per_lbl_df[per_lbl_df["model"].isin(h_models)].pivot(index="model", columns="label", values=met).loc[h_models, labels]
        im = ax.imshow(piv.values, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
        ax.set_yticks(np.arange(len(h_models))); ax.set_yticklabels([m.replace("_", " ") for m in h_models], fontsize=8)
        ax.set_title(ttl, fontweight="bold", color=NAVY)
        for r in range(len(h_models)):
            for c in range(len(labels)):
                v = piv.values[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 else "#0f172a", fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    plt.tight_layout()
    plt.savefig(figs_dir / "fig_ml4_per_label_test_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Learning Curves & scp_codes Error Analysis
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    axes[0].plot(lc_df["n_ecgs"], lc_df["train_macro_ap"], marker="o", lw=2.2, color=SLATE, label="Train Macro-AP")
    axes[0].plot(lc_df["n_ecgs"], lc_df["val_macro_ap"], marker="s", lw=2.4, color=CRIMSON, label="Val Fold 9 Macro-AP")
    axes[0].plot(lc_df["n_ecgs"], lc_df["val_macro_auroc"], marker="^", lw=2.2, color=NAVY, linestyle="--", label="Val Fold 9 Macro-AUROC")
    axes[0].set_xlabel("Training Cohort Size (ECGs, Patient-Grouped)")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Learning Curves (Bias–Variance, LightGBM Top-300)", fontweight="bold", color=NAVY)
    axes[0].grid(True); axes[0].legend(fontsize=8.5)

    valid_err = err_df.dropna(subset=["tp_mean_scp_lik", "fn_mean_scp_lik"], how="all")
    xe = np.arange(len(valid_err))
    tp_v = valid_err["tp_mean_scp_lik"].fillna(0).values
    fn_v = valid_err["fn_mean_scp_lik"].fillna(0).values
    axes[1].bar(xe - 0.18, tp_v, width=0.35, color=TEAL, label="True Positives (TP)")
    axes[1].bar(xe + 0.18, fn_v, width=0.35, color=AMBER, label="False Negatives (FN)")
    axes[1].set_xticks(xe); axes[1].set_xticklabels(valid_err["label"], fontsize=8.5, fontweight="bold")
    axes[1].set_ylabel("Mean SCP-ECG Likelihood (%)")
    axes[1].set_ylim(0, 115)
    axes[1].set_title("Error Analysis: Label Certainty (TP vs FN, Test)", fontweight="bold", color=NAVY)
    axes[1].grid(axis="y"); axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(figs_dir / "fig_ml5_learning_curves_and_errors.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig 6: Top-20 SHAP Features (Raw 12SL vs Engineered ENG_*)
    top20 = shap_top.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    bar_colors = [CRIMSON if s == "Engineered_ENG" else NAVY for s in top20["source"]]
    ax.barh(top20["feature"], top20["mean_abs_shap"], color=bar_colors)
    ax.set_xlabel("Mean |SHAP| Value (Averaged Across 9 MI Labels, Val Fold 9)")
    ax.set_title("Top-20 Global SHAP Features (Upgraded Top-300 Space: Raw 12SL vs ENG_*)", fontweight="bold", color=NAVY)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=CRIMSON, label="Domain-Engineered (ENG_*)"), Patch(color=NAVY, label="Raw PTB-XL+ 12SL")], loc="lower right", fontsize=9)
    ax.grid(axis="x")
    plt.tight_layout()
    plt.savefig(figs_dir / "fig_ml6_shap_top20_engineered.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    cfg, df_tr, df_va, df_te, labels, _f144, _fall = load_cohort_and_splits()
    seed = cfg["project"]["random_seed"]
    set_seed(seed)

    tables_dir = resolve_path(cfg, "tables_dir")
    models_dir = resolve_path(cfg, "models_dir")
    v2_models_dir = models_dir / "ml_v2"
    old_preds_dir = resolve_path(cfg, "predictions_dir")
    v2_preds_dir = old_preds_dir / "ml_v2"
    figs_dir = resolve_path(cfg, "figures_dir") / "ml_v2"

    # Add domain features for diagnostics (LC & SHAP)
    df_tr_eng, _ = add_ecg_domain_features(df_tr)
    df_va_eng, _ = add_ecg_domain_features(df_va)

    with open(models_dir / "optimal_thresholds_val.json", "r", encoding="utf-8") as f:
        old_thresh = json.load(f)
    with open(v2_models_dir / "locked_oof_thresholds.json", "r", encoding="utf-8") as f:
        lock_info = json.load(f)
    with open(v2_models_dir / "phase2_selected_cols_by_fold.json", "r", encoding="utf-8") as f:
        cols_by_fold = json.load(f)

    # Consensus Top-300 most frequently selected features across the 5 CV folds
    cnt = Counter(c for fc in cols_by_fold for c in fc)
    consensus_cols = [c for c, _ in cnt.most_common(300)]

    # OOF thresholds for LightGBM (not in Phase 4 dict)
    from src.ml_v2.data_cv import find_optimal_thresholds
    lgb_oof_df = pd.read_csv(v2_preds_dir / "LightGBM_oof_predictions.csv")
    t_lgb_oof = find_optimal_thresholds(df_tr[labels].values, lgb_oof_df[[f"prob_{l}" for l in labels]].values, labels)

    # Build unified model specs on Test Fold 10
    model_specs = [
        ("Baseline_LR_144", "Baseline_144", pd.read_csv(old_preds_dir / "LogisticRegression_test_predictions.csv"), old_thresh["LogisticRegression"]),
        ("Baseline_RF_144", "Baseline_144", pd.read_csv(old_preds_dir / "RandomForest_test_predictions.csv"), old_thresh["RandomForest"]),
        ("Baseline_XGB_144", "Baseline_144", pd.read_csv(old_preds_dir / "XGBoost_test_predictions.csv"), old_thresh["XGBoost"]),
        ("Baseline_HGB_144", "Baseline_144", pd.read_csv(old_preds_dir / "HistGradientBoosting_test_predictions.csv"), old_thresh["HistGradientBoosting"]),
        ("LightGBM", "ML_v2", pd.read_csv(v2_preds_dir / "LightGBM_test_predictions.csv"), t_lgb_oof),
        ("XGBoost_Cal", "ML_v2", pd.read_csv(v2_preds_dir / "XGBoost_calibrated_test_predictions.csv"), lock_info["oof_thresholds"]["XGBoost"]["Platt_Scaling"]),
        ("CatBoost_Cal", "ML_v2", pd.read_csv(v2_preds_dir / "CatBoost_calibrated_test_predictions.csv"), lock_info["oof_thresholds"]["CatBoost"]["Platt_Scaling"]),
        ("TabAMTL_Full_Cal", "ML_v2", pd.read_csv(v2_preds_dir / "TabAMTL_Full_calibrated_test_predictions.csv"), lock_info["oof_thresholds"]["TabAMTL_Full"]["Platt_Scaling"]),
        ("LGBM_ClassifierChain_Cal", "ML_v2", pd.read_csv(v2_preds_dir / "LGBM_ClassifierChain_calibrated_test_predictions.csv"), lock_info["oof_thresholds"]["LGBM_ClassifierChain"]["Platt_Scaling"]),
        ("MultiLabel_Stacking", "ML_v2", pd.read_csv(v2_preds_dir / "MultiLabel_Stacking_calibrated_test_predictions.csv"), lock_info["oof_thresholds"]["MultiLabel_Stacking"]["Uncalibrated"]),
    ]

    print("[1/5] Running Final Test Fold 10 Evaluation + Patient-Cluster Bootstrap (B=2000)...")
    per_lbl_df, _, store = compute_point_and_per_label(model_specs, labels)
    boot_df, comp_df = run_patient_bootstrap(store, labels, B=2000, seed=seed)
    per_lbl_df.to_csv(tables_dir / "ml_v2_phase6_test_per_label.csv", index=False)
    boot_df.to_csv(tables_dir / "ml_v2_phase6_test_summary_boot2000.csv", index=False)
    comp_df.to_csv(tables_dir / "ml_v2_phase6_test_paired_bootstrap.csv", index=False)
    print(boot_df[["model", "macro_auroc", "macro_ap", "macro_f1", "macro_brier", "macro_ece", "micro_ap", "micro_f1"]].to_string(index=False))

    print("\n[2/5] Running Learning Curves (Folds 1-8 -> Val Fold 9)...")
    lc_df = run_learning_curves(df_tr_eng, df_va_eng, consensus_cols, labels, seed)
    lc_df.to_csv(tables_dir / "ml_v2_phase6_learning_curves.csv", index=False)

    print("\n[3/5] Running Error Analysis Linked to scp_codes Likelihood (Test Fold 10)...")
    stack_te_df = pd.read_csv(v2_preds_dir / "MultiLabel_Stacking_calibrated_test_predictions.csv")
    err_df = run_error_analysis_scp(stack_te_df, lock_info["oof_thresholds"]["MultiLabel_Stacking"]["Uncalibrated"], resolve_path(cfg, "ptbxl_database"), labels)
    err_df.to_csv(tables_dir / "ml_v2_phase6_error_analysis_scp.csv", index=False)
    print(err_df.to_string(index=False))

    print("\n[4/5] Running SHAP Explainability (Consensus Top-300 incl. ENG_*, Val Fold 9)...")
    shap_top, share_df = run_shap_analysis(df_tr_eng, df_va_eng, consensus_cols, labels, seed)
    shap_top.to_csv(tables_dir / "ml_v2_phase6_shap_top30.csv", index=False)
    share_df.to_csv(tables_dir / "ml_v2_phase6_shap_source_share.csv", index=False)
    print(share_df.to_string(index=False))

    print("\n[5/5] Generating 6 Publication-Ready Figures (300 DPI)...")
    p1_df = pd.read_csv(tables_dir / "ml_v2_phase1_feature_benchmark.csv")
    p3_df = pd.read_csv(tables_dir / "ml_v2_phase3_dl_multilabel_cv_val.csv")
    p4_df = pd.read_csv(tables_dir / "ml_v2_phase4_calibration_val.csv")
    make_figures(figs_dir, p1_df, p3_df, p4_df, boot_df, per_lbl_df, lc_df, err_df, shap_top, labels)

    print(f"\nPhase 6 COMPLETE in {time.time() - t0:.1f}s! All tables and 6 figures saved.")


if __name__ == "__main__":
    main()
