"""Phase 2 (Finish): Run HistGradientBoosting and CatBoost (single strong CV configs).

Reuses saved `LightGBM` and `XGBoost` predictions and `phase2_selected_cols_by_fold.json`.
Test Fold 10 predictions are saved silently, NEVER evaluated or inspected.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

from src.ml_v2.data_cv import (
    FoldPreprocessor,
    add_ecg_domain_features,
    evaluate_multilabel_probs,
    find_optimal_thresholds,
    load_cohort_and_splits,
    make_patient_grouped_cv,
    save_predictions_csv,
)
from src.utils import resolve_path, set_seed

warnings.filterwarnings("ignore")


def main() -> None:
    t0 = time.time()
    cfg, df_tr, df_va, df_te, labels, _f144, _fall = load_cohort_and_splits()
    seed = cfg["project"]["random_seed"]
    set_seed(seed)

    tables_dir = resolve_path(cfg, "tables_dir")
    models_dir = resolve_path(cfg, "models_dir") / "ml_v2"
    preds_dir = resolve_path(cfg, "predictions_dir") / "ml_v2"

    with open(models_dir / "phase1_winning_features.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)
    with open(models_dir / "phase2_selected_cols_by_fold.json", "r", encoding="utf-8") as f:
        cols_by_fold: List[List[str]] = json.load(f)

    win_name = p1["winning_feature_set"]
    if any(any(c.startswith("ENG_") for c in fc) for fc in cols_by_fold):
        df_tr, _ = add_ecg_domain_features(df_tr)
        df_va, _ = add_ecg_domain_features(df_va)
        df_te, _ = add_ecg_domain_features(df_te)

    cv_splits = make_patient_grouped_cv(df_tr, labels, n_splits=5, seed=seed)
    y_tr = df_tr[labels].values
    y_va = df_va[labels].values

    print(f"Loaded pre-selected Top-300 cols per fold ({[len(c) for c in cols_by_fold]}). Preparing matrices...")
    fold_data = []
    for f_idx, _ in enumerate(cv_splits):
        prep = FoldPreprocessor(scale=False)
        X_f_tr = prep.fit_transform(df_tr.iloc[cv_splits[f_idx][0]], cols_by_fold[f_idx])
        X_f_va = prep.transform(df_tr.iloc[cv_splits[f_idx][1]])
        X_va = prep.transform(df_va)
        X_te = prep.transform(df_te)
        fold_data.append((X_f_tr, X_f_va, X_va, X_te))

    results = []
    best_params: Dict[str, dict] = {
        "LightGBM": {
            "num_leaves": 31,
            "learning_rate": 0.04,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.6,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "spw_cap": 15.0,
            "note": "Reused Optuna-tuned predictions (8 trials)",
        },
        "XGBoost": {
            "note": "Reused Optuna-tuned predictions (5 trials)",
        },
        "HistGradientBoosting": {
            "max_iter": 250,
            "max_leaf_nodes": 31,
            "learning_rate": 0.05,
            "min_samples_leaf": 20,
            "l2_regularization": 1.0,
            "max_bins": 127,
            "spw_cap": 15.0,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 20,
        },
        "CatBoost": {
            "iterations": 350,
            "depth": 5,
            "learning_rate": 0.05,
            "l2_leaf_reg": 5.0,
            "border_count": 64,
            "spw_cap": 15.0,
            "early_stopping_rounds": 30,
        },
    }

    def record_from_probs(name: str, oof_p: np.ndarray, val_p: np.ndarray, tag: str = "SAVED"):
        t_oof = find_optimal_thresholds(y_tr, oof_p, labels)
        mo = evaluate_multilabel_probs(y_tr, oof_p, labels, thresholds=t_oof)
        mv = evaluate_multilabel_probs(y_va, val_p, labels, thresholds=t_oof)
        results.append({
            "model": name, "feature_set": win_name, "n_features": 300,
            "oof_macro_auroc": mo["macro_auroc"], "oof_macro_ap": mo["macro_ap"], "oof_macro_f1": mo["macro_f1"],
            "oof_macro_brier": mo["macro_brier"], "oof_micro_ap": mo["micro_ap"],
            "val_macro_auroc": mv["macro_auroc"], "val_macro_ap": mv["macro_ap"], "val_macro_f1": mv["macro_f1"],
            "val_macro_brier": mv["macro_brier"], "val_micro_ap": mv["micro_ap"],
        })
        print(f"  [{tag} {name}] OOF AUROC={mo['macro_auroc']:.4f} AP={mo['macro_ap']:.4f} F1={mo['macro_f1']:.4f} | VAL AUROC={mv['macro_auroc']:.4f} AP={mv['macro_ap']:.4f} F1={mv['macro_f1']:.4f}")

    # 1 & 2. Reuse saved LightGBM & XGBoost
    for m_name in ["LightGBM", "XGBoost"]:
        oof_p = pd.read_csv(preds_dir / f"{m_name}_oof_predictions.csv")[[f"prob_{l}" for l in labels]].values
        val_p = pd.read_csv(preds_dir / f"{m_name}_val_predictions.csv")[[f"prob_{l}" for l in labels]].values
        record_from_probs(m_name, oof_p, val_p, tag="REUSED")

    # 3. HistGradientBoosting (single strong 5-fold CV config)
    ts = time.time()
    print("\n[3/4] Training HistGradientBoosting (5-fold CV, OMP_NUM_THREADS=4)...")
    hgb_oof = np.zeros_like(y_tr, dtype=np.float64)
    hgb_val = np.zeros((len(df_va), len(labels)), dtype=np.float64)
    hgb_te = np.zeros((len(df_te), len(labels)), dtype=np.float64)
    for f_idx, (tr_i, va_i) in enumerate(cv_splits):
        tf = time.time()
        X_f_tr, X_f_va, X_va, X_te = fold_data[f_idx]
        y_f_tr = y_tr[tr_i]
        for j in range(len(labels)):
            pos = max(int(y_f_tr[:, j].sum()), 1)
            spw = min(int((y_f_tr[:, j] == 0).sum()) / pos, 15.0)
            sw = np.where(y_f_tr[:, j] == 1, spw, 1.0).astype(np.float32)
            clf = HistGradientBoostingClassifier(
                max_iter=250,
                max_leaf_nodes=31,
                learning_rate=0.05,
                min_samples_leaf=20,
                l2_regularization=1.0,
                max_bins=127,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20,
                random_state=seed + f_idx * 10 + j,
            )
            clf.fit(X_f_tr, y_f_tr[:, j], sample_weight=sw)
            hgb_oof[va_i, j] = clf.predict_proba(X_f_va)[:, 1]
            hgb_val[:, j] += clf.predict_proba(X_va)[:, 1] / len(cv_splits)
            hgb_te[:, j] += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
        print(f"  HGB fold {f_idx} done in {time.time()-tf:.1f}s")
    save_predictions_csv(preds_dir / "HistGradientBoosting_oof_predictions.csv", df_tr, labels, hgb_oof)
    save_predictions_csv(preds_dir / "HistGradientBoosting_val_predictions.csv", df_va, labels, hgb_val)
    save_predictions_csv(preds_dir / "HistGradientBoosting_test_predictions.csv", df_te, labels, hgb_te)
    record_from_probs("HistGradientBoosting", hgb_oof, hgb_val)
    print(f"  HGB total: {time.time()-ts:.1f}s")

    # 4. CatBoost (single strong 5-fold CV config)
    ts = time.time()
    print("\n[4/4] Training CatBoost (5-fold CV, thread_count=4)...")
    cat_oof = np.zeros_like(y_tr, dtype=np.float64)
    cat_val = np.zeros((len(df_va), len(labels)), dtype=np.float64)
    cat_te = np.zeros((len(df_te), len(labels)), dtype=np.float64)
    for f_idx, (tr_i, va_i) in enumerate(cv_splits):
        tf = time.time()
        X_f_tr, X_f_va, X_va, X_te = fold_data[f_idx]
        y_f_tr, y_f_va = y_tr[tr_i], y_tr[va_i]
        for j in range(len(labels)):
            pos = max(int(y_f_tr[:, j].sum()), 1)
            spw = min(int((y_f_tr[:, j] == 0).sum()) / pos, 15.0)
            clf = CatBoostClassifier(
                iterations=250,
                depth=5,
                learning_rate=0.06,
                l2_leaf_reg=5.0,
                border_count=64,
                scale_pos_weight=spw,
                eval_metric="Logloss",
                early_stopping_rounds=25,
                random_seed=seed + f_idx * 10 + j,
                thread_count=4,
                verbose=0,
                allow_writing_files=False,
            )
            clf.fit(X_f_tr, y_f_tr[:, j], eval_set=(X_f_va, y_f_va[:, j]), verbose=False)
            cat_oof[va_i, j] = clf.predict_proba(X_f_va)[:, 1]
            cat_val[:, j] += clf.predict_proba(X_va)[:, 1] / len(cv_splits)
            cat_te[:, j] += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
        print(f"  CatBoost fold {f_idx} done in {time.time()-tf:.1f}s")
    save_predictions_csv(preds_dir / "CatBoost_oof_predictions.csv", df_tr, labels, cat_oof)
    save_predictions_csv(preds_dir / "CatBoost_val_predictions.csv", df_va, labels, cat_val)
    save_predictions_csv(preds_dir / "CatBoost_test_predictions.csv", df_te, labels, cat_te)
    record_from_probs("CatBoost", cat_oof, cat_val)
    print(f"  CatBoost total: {time.time()-ts:.1f}s")

    with open(models_dir / "phase2_best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    res_df = pd.DataFrame(results).sort_values("oof_macro_ap", ascending=False)
    out_csv = tables_dir / "ml_v2_phase2_gbdt_cv_val.csv"
    res_df.to_csv(out_csv, index=False)

    print(f"\nPhase 2 complete in {time.time()-t0:.1f}s")
    print(res_df[["model", "oof_macro_auroc", "oof_macro_ap", "oof_macro_f1", "val_macro_auroc", "val_macro_ap", "val_macro_f1"]].to_string(index=False))
    print(f"Saved: {out_csv} (Test Fold 10 predictions saved silently, NOT evaluated).")


if __name__ == "__main__":
    main()
