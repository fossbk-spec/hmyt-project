"""Shared data loading, patient-grouped CV, domain feature engineering, preprocessing, and metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.utils import load_config, resolve_path, set_seed

# Ascending prevalence order (rarest first) for stratification key and classifier chains
LABELS_ASC_FREQ: List[str] = ["PMI", "IPMI", "IPLMI", "LMI", "ALMI", "ILMI", "AMI", "ASMI", "IMI"]
LABELS_DESC_FREQ: List[str] = list(reversed(LABELS_ASC_FREQ))

LEAD_GROUPS: Dict[str, List[str]] = {
    "Septal": ["V1", "V2"],
    "Anterior": ["V1", "V2", "V3", "V4"],
    "Lateral": ["I", "aVL", "V5", "V6"],
    "Inferior": ["II", "III", "aVF"],
}

GROUP_PREFIXES: List[str] = [
    "ST_Amp",
    "ST_AmpMax",
    "ST_AmpMin",
    "T_Amp",
    "T_Area",
    "Q_Area",
    "Q_Amp",
    "R_Amp",
    "S_Amp",
    "QRS_Area",
    "QRS_Balance",
]

RECIPROCAL_PREFIXES: List[str] = ["ST_Amp", "T_Amp", "Q_Area", "QRS_Area"]


def load_cohort_and_splits(cfg: Optional[dict] = None) -> Tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], List[str], List[str]]:
    """Load processed cohort and return (cfg, df_train, df_val, df_test, labels, features_144, features_all)."""
    if cfg is None:
        cfg = load_config()
    processed_dir = resolve_path(cfg, "processed_dir")
    df = pd.read_csv(processed_dir / "cohort_unimputed.csv")

    with open(processed_dir / "features_144.json", "r", encoding="utf-8") as f:
        f144: List[str] = json.load(f)
    with open(processed_dir / "features_all_12sl.json", "r", encoding="utf-8") as f:
        fall: List[str] = json.load(f)

    labels: List[str] = cfg["cohort"]["target_labels"]
    tr_folds = cfg["cohort"]["splits"]["train_folds"]
    va_folds = cfg["cohort"]["splits"]["val_folds"]
    te_folds = cfg["cohort"]["splits"]["test_folds"]

    df_tr = df[df["strat_fold"].isin(tr_folds)].reset_index(drop=True)
    df_va = df[df["strat_fold"].isin(va_folds)].reset_index(drop=True)
    df_te = df[df["strat_fold"].isin(te_folds)].reset_index(drop=True)

    # Strict patient isolation assertions
    p_tr = set(df_tr["patient_id"].unique())
    p_va = set(df_va["patient_id"].unique())
    p_te = set(df_te["patient_id"].unique())
    assert len(p_tr & p_va) == 0, "Patient leakage between Train and Val!"
    assert len(p_tr & p_te) == 0, "Patient leakage between Train and Test!"
    assert len(p_va & p_te) == 0, "Patient leakage between Val and Test!"

    return cfg, df_tr, df_va, df_te, labels, f144, fall


def make_patient_grouped_cv(
    df_train: pd.DataFrame,
    labels: List[str],
    n_splits: int = 5,
    seed: int = 42,
    save_summary_path: Optional[Path] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create 5-fold StratifiedGroupKFold grouped strictly by patient_id.

    Each ECG gets a stratification key equal to its rarest positive label.
    """
    asc_labels = [l for l in LABELS_ASC_FREQ if l in labels]
    # Assign stratification key: index of rarest positive label (len(asc_labels) if none)
    strat_key = np.full(len(df_train), len(asc_labels), dtype=int)
    for idx_lbl, lbl in reversed(list(enumerate(asc_labels))):
        mask = df_train[lbl].values == 1
        strat_key[mask] = idx_lbl

    groups = df_train["patient_id"].values
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    summary_rows = []

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(df_train, strat_key, groups)):
        tr_pats = set(groups[tr_idx])
        va_pats = set(groups[va_idx])
        assert len(tr_pats & va_pats) == 0, f"Patient overlap in CV fold {fold_idx}!"
        splits.append((tr_idx, va_idx))

        row = {
            "fold": fold_idx,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "n_train_patients": int(len(tr_pats)),
            "n_val_patients": int(len(va_pats)),
        }
        for lbl in labels:
            row[f"val_pos_{lbl}"] = int(df_train[lbl].values[va_idx].sum())
        summary_rows.append(row)

    if save_summary_path is not None:
        save_summary_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(summary_rows).to_csv(save_summary_path, index=False)

    return splits


def add_ecg_domain_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Compute stateless, row-wise ECG anatomical/domain-informed features (zero leakage)."""
    new_cols: Dict[str, np.ndarray] = {}
    existing = set(df.columns)

    # 1. Lead-group aggregations (mean, max, min) for key morphological prefixes
    group_means: Dict[Tuple[str, str], np.ndarray] = {}
    for prefix in GROUP_PREFIXES:
        for grp_name, leads in LEAD_GROUPS.items():
            cols = [f"{prefix}_{ld}" for ld in leads if f"{prefix}_{ld}" in existing]
            if not cols:
                continue
            vals = df[cols].to_numpy(dtype=np.float64)
            with np.errstate(all="ignore"):
                g_mean = np.nanmean(vals, axis=1)
                g_max = np.nanmax(vals, axis=1)
                g_min = np.nanmin(vals, axis=1)
            new_cols[f"ENG_{prefix}_{grp_name}_mean"] = g_mean
            new_cols[f"ENG_{prefix}_{grp_name}_max"] = g_max
            new_cols[f"ENG_{prefix}_{grp_name}_min"] = g_min
            group_means[(prefix, grp_name)] = g_mean

    # 2. Posterior MI markers (R/S ratio and ST/T mean in V1-V2)
    for ld in ["V1", "V2"]:
        r_col, s_col = f"R_Amp_{ld}", f"S_Amp_{ld}"
        if r_col in existing and s_col in existing:
            r_v = df[r_col].to_numpy(dtype=np.float64)
            s_v = df[s_col].to_numpy(dtype=np.float64)
            new_cols[f"ENG_R_to_S_{ld}"] = r_v / (np.abs(s_v) + 1.0)
            new_cols[f"ENG_R_minus_absS_{ld}"] = r_v - np.abs(s_v)

    if ("ST_Amp", "Septal") in group_means:
        new_cols["ENG_ST_V1V2_mean"] = group_means[("ST_Amp", "Septal")]
    if ("T_Amp", "Septal") in group_means:
        new_cols["ENG_T_V1V2_mean"] = group_means[("T_Amp", "Septal")]

    # 3. Reciprocal lead-group differences
    for prefix in RECIPROCAL_PREFIXES:
        if (prefix, "Inferior") in group_means and (prefix, "Lateral") in group_means:
            new_cols[f"ENG_{prefix}_Inf_minus_Lat"] = group_means[(prefix, "Inferior")] - group_means[(prefix, "Lateral")]
        if (prefix, "Anterior") in group_means and (prefix, "Inferior") in group_means:
            new_cols[f"ENG_{prefix}_Ant_minus_Inf"] = group_means[(prefix, "Anterior")] - group_means[(prefix, "Inferior")]
        if (prefix, "Inferior") in group_means and (prefix, "Septal") in group_means:
            new_cols[f"ENG_{prefix}_Inf_minus_Sep"] = group_means[(prefix, "Inferior")] - group_means[(prefix, "Septal")]
        if (prefix, "Anterior") in group_means and (prefix, "Lateral") in group_means:
            new_cols[f"ENG_{prefix}_Ant_minus_Lat"] = group_means[(prefix, "Anterior")] - group_means[(prefix, "Lateral")]

    # 4. Pathological Q-to-R ratio per anatomical group
    for grp_name, leads in LEAD_GROUPS.items():
        ratios = []
        for ld in leads:
            q_col, r_col = f"Q_Amp_{ld}", f"R_Amp_{ld}"
            if q_col in existing and r_col in existing:
                q_v = np.abs(df[q_col].to_numpy(dtype=np.float64))
                r_v = np.abs(df[r_col].to_numpy(dtype=np.float64))
                ratios.append(q_v / (r_v + 1.0))
        if ratios:
            arr = np.column_stack(ratios)
            with np.errstate(all="ignore"):
                new_cols[f"ENG_Q_to_R_{grp_name}_mean"] = np.nanmean(arr, axis=1)
                new_cols[f"ENG_Q_to_R_{grp_name}_max"] = np.nanmax(arr, axis=1)

    eng_df = pd.DataFrame(new_cols, index=df.index)
    # Replace inf with nan so imputers handle cleanly
    eng_df = eng_df.replace([np.inf, -np.inf], np.nan)
    eng_names = list(eng_df.columns)
    df_out = pd.concat([df, eng_df], axis=1)
    return df_out, eng_names


class FoldPreprocessor:
    """Leakage-free fold preprocessor: drops all-NaN train cols, median impute, optional scale+clip."""

    def __init__(self, scale: bool = False, clip_val: float = 10.0):
        self.scale = scale
        self.clip_val = clip_val
        self.valid_cols_: List[str] = []
        self.imputer_: Optional[SimpleImputer] = None
        self.scaler_: Optional[StandardScaler] = None

    def fit_transform(self, df_tr: pd.DataFrame, cols: List[str]) -> np.ndarray:
        self.valid_cols_ = [c for c in cols if df_tr[c].notna().any()]
        X = df_tr[self.valid_cols_].to_numpy(dtype=np.float32)
        self.imputer_ = SimpleImputer(strategy="median")
        X = self.imputer_.fit_transform(X)
        if self.scale:
            self.scaler_ = StandardScaler()
            X = self.scaler_.fit_transform(X)
            X = np.clip(X, -self.clip_val, self.clip_val)
        return X.astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.valid_cols_].to_numpy(dtype=np.float32)
        X = self.imputer_.transform(X)
        if self.scale and self.scaler_ is not None:
            X = self.scaler_.transform(X)
            X = np.clip(X, -self.clip_val, self.clip_val)
        return X.astype(np.float32)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def find_optimal_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: List[str],
    grid_points: int = 86,
) -> Dict[str, float]:
    """Optimize per-label F1 thresholds on given data (use OOF or Val only, never Test)."""
    thresholds: Dict[str, float] = {}
    grid = np.linspace(0.05, 0.90, grid_points)
    for j, lbl in enumerate(labels):
        yt = y_true[:, j]
        yp = y_prob[:, j]
        if yt.sum() == 0:
            thresholds[lbl] = 0.5
            continue
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            f1 = f1_score(yt, (yp >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        thresholds[lbl] = best_t
    return thresholds


def evaluate_multilabel_probs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: List[str],
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Compute comprehensive multi-label metrics (macro, micro, Brier, ECE, per-label)."""
    if thresholds is None:
        thresholds = {l: 0.5 for l in labels}

    aurocs, aps, f1s, briers, eces = [], [], [], [], []
    per_label: Dict[str, float] = {}
    y_pred = np.zeros_like(y_true, dtype=int)

    for j, lbl in enumerate(labels):
        yt = y_true[:, j]
        yp = np.clip(y_prob[:, j], 1e-7, 1.0 - 1e-7)
        yh = (yp >= thresholds[lbl]).astype(int)
        y_pred[:, j] = yh

        if 0 < yt.sum() < len(yt):
            a = float(roc_auc_score(yt, yp))
            ap = float(average_precision_score(yt, yp))
            aurocs.append(a)
            aps.append(ap)
            per_label[f"auroc_{lbl}"] = a
            per_label[f"ap_{lbl}"] = ap
        else:
            per_label[f"auroc_{lbl}"] = np.nan
            per_label[f"ap_{lbl}"] = np.nan

        f1 = float(f1_score(yt, yh, zero_division=0))
        br = float(brier_score_loss(yt, yp))
        ec = compute_ece(yt, yp)
        f1s.append(f1)
        briers.append(br)
        eces.append(ec)
        per_label[f"f1_{lbl}"] = f1

    out = {
        "macro_auroc": float(np.mean(aurocs)) if aurocs else np.nan,
        "macro_ap": float(np.mean(aps)) if aps else np.nan,
        "macro_f1": float(np.mean(f1s)),
        "macro_brier": float(np.mean(briers)),
        "macro_ece": float(np.mean(eces)),
        "micro_auroc": float(roc_auc_score(y_true, y_prob, average="micro")),
        "micro_ap": float(average_precision_score(y_true, y_prob, average="micro")),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
    }
    out.update(per_label)
    return out


def save_predictions_csv(
    path: Path,
    df_meta: pd.DataFrame,
    labels: List[str],
    probs: np.ndarray,
) -> None:
    """Save predictions in repository-standard format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pred_df = pd.concat(
        [
            df_meta[["ecg_id", "patient_id"] + labels].reset_index(drop=True),
            pd.DataFrame(probs, columns=[f"prob_{l}" for l in labels]),
        ],
        axis=1,
    )
    pred_df.to_csv(path, index=False)


def get_anatomy_targets(y_mi: np.ndarray, labels: List[str], cfg: dict) -> Tuple[np.ndarray, List[str], List[List[int]]]:
    """Build 5-territory binary anatomy targets and label-index mapping from config."""
    anat_dict: Dict[str, List[str]] = cfg["cohort"]["anatomical_regions"]
    anat_names = list(anat_dict.keys())
    label_to_idx = {l: i for i, l in enumerate(labels)}
    anat_groups: List[List[int]] = [[label_to_idx[l] for l in anat_dict[name]] for name in anat_names]
    y_anat = np.zeros((len(y_mi), len(anat_names)), dtype=np.float32)
    for r, idxs in enumerate(anat_groups):
        y_anat[:, r] = y_mi[:, idxs].max(axis=1)
    return y_anat, anat_names, anat_groups
