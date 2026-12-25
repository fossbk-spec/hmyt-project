"""Phase 2 (Resumed): Tune & train XGBoost, HistGradientBoosting, and CatBoost.

Reuses saved `LightGBM` predictions and `phase2_selected_cols_by_fold.json` (zero leakage).
Prints per-trial progress cleanly. Test Fold 10 predictions are saved silently, NEVER evaluated.
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Dict, List, Tuple

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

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
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _macro_ap(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    aps = []
    for j in range(y_true.shape[1]):
        if 0 < y_true[:, j].sum() < len(y_true):
            aps.append(average_precision_score(y_true[:, j], y_prob[:, j]))
    return float(np.mean(aps)) if aps else 0.0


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
    for f_idx, (tr_i, va_i) in enumerate(cv_splits):
        prep = FoldPreprocessor(scale=False)
        X_f_tr = prep.fit_transform(df_tr.iloc[tr_i], cols_by_fold[f_idx])
        X_f_va = prep.transform(df_tr.iloc[va_i])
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
            "note": "Best Optuna preds already saved in LightGBM_{oof,val,test}_predictions.csv; clean params stored for ClassifierChain",
        }
    }

    # Recover already-completed LightGBM OOF & Val metrics
    lgb_oof = pd.read_csv(preds_dir / "LightGBM_oof_predictions.csv")[[f"prob_{l}" for l in labels]].values
    lgb_val = pd.read_csv(preds_dir / "LightGBM_val_predictions.csv")[[f"prob_{l}" for l in labels]].values
    t_lgb = find_optimal_thresholds(y_tr, lgb_oof, labels)
    m_oof = evaluate_multilabel_probs(y_tr, lgb_oof, labels, thresholds=t_lgb)
    m_val = evaluate_multilabel_probs(y_va, lgb_val, labels, thresholds=t_lgb)
    results.append({
        "model": "LightGBM", "feature_set": win_name, "n_features": 300,
        "oof_macro_auroc": m_oof["macro_auroc"], "oof_macro_ap": m_oof["macro_ap"], "oof_macro_f1": m_oof["macro_f1"],
        "oof_macro_brier": m_oof["macro_brier"], "oof_micro_ap": m_oof["micro_ap"],
        "val_macro_auroc": m_val["macro_auroc"], "val_macro_ap": m_val["macro_ap"], "val_macro_f1": m_val["macro_f1"],
        "val_macro_brier": m_val["macro_brier"], "val_micro_ap": m_val["micro_ap"],
    })
    print(f"[REUSED LightGBM] OOF AUROC={m_oof['macro_auroc']:.4f} AP={m_oof['macro_ap']:.4f} F1={m_oof['macro_f1']:.4f} | VAL AUROC={m_val['macro_auroc']:.4f} AP={m_val['macro_ap']:.4f}")

    def run_xgb_cv(params: dict, ret_vt: bool = False):
        oof = np.zeros_like(y_tr, dtype=np.float64)
        vp = np.zeros((len(df_va), len(labels)), dtype=np.float64) if ret_vt else None
        tp = np.zeros((len(df_te), len(labels)), dtype=np.float64) if ret_vt else None
        for f_idx, (tr_i, va_i) in enumerate(cv_splits):
            X_f_tr, X_f_va, X_va, X_te = fold_data[f_idx]
            y_f_tr, y_f_va = y_tr[tr_i], y_tr[va_i]
            for j in range(len(labels)):
                pos = max(int(y_f_tr[:, j].sum()), 1)
                spw = min(int((y_f_tr[:, j] == 0).sum()) / pos, params["spw_cap"])
                clf = XGBClassifier(
                    n_estimators=300,
                    tree_method="hist",
                    max_bin=127,
                    max_depth=params["max_depth"],
                    learning_rate=params["learning_rate"],
                    min_child_weight=params["min_child_weight"],
                    subsample=params["subsample"],
                    colsample_bytree=params["colsample_bytree"],
                    reg_alpha=params["reg_alpha"],
                    reg_lambda=params["reg_lambda"],
                    scale_pos_weight=spw,
                    eval_metric="logloss",
                    early_stopping_rounds=25,
                    random_state=seed + f_idx * 10 + j,
                    n_jobs=4,
                )
                clf.fit(X_f_tr, y_f_tr[:, j], eval_set=[(X_f_va, y_f_va[:, j])], verbose=False)
                oof[va_i, j] = clf.predict_proba(X_f_va)[:, 1]
                if ret_vt:
                    vp[:, j] += clf.predict_proba(X_va)[:, 1] / len(cv_splits)
                    tp[:, j] += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
        return oof, vp, tp

    def run_hgb_cv(params: dict, ret_vt: bool = False):
        oof = np.zeros_like(y_tr, dtype=np.float64)
        vp = np.zeros((len(df_va), len(labels)), dtype=np.float64) if ret_vt else None
        tp = np.zeros((len(df_te), len(labels)), dtype=np.float64) if ret_vt else None
        for f_idx, (tr_i, va_i) in enumerate(cv_splits):
            X_f_tr, X_f_va, X_va, X_te = fold_data[f_idx]
            y_f_tr = y_tr[tr_i]
            for j in range(len(labels)):
                clf = HistGradientBoostingClassifier(
                    max_iter=250,
                    max_leaf_nodes=params["max_leaf_nodes"],
                    learning_rate=params["learning_rate"],
                    min_samples_leaf=params["min_samples_leaf"],
                    l2_regularization=params["l2_regularization"],
                    class_weight="balanced",
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=20,
                    random_state=seed + f_idx * 10 + j,
                )
                clf.fit(X_f_tr, y_f_tr[:, j])
                oof[va_i, j] = clf.predict_proba(X_f_va)[:, 1]
                if ret_vt:
                    vp[:, j] += clf.predict_proba(X_va)[:, 1] / len(cv_splits)
                    tp[:, j] += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
        return oof, vp, tp

    def run_cat_cv(params: dict, ret_vt: bool = False):
        oof = np.zeros_like(y_tr, dtype=np.float64)
        vp = np.zeros((len(df_va), len(labels)), dtype=np.float64) if ret_vt else None
        tp = np.zeros((len(df_te), len(labels)), dtype=np.float64) if ret_vt else None
        for f_idx, (tr_i, va_i) in enumerate(cv_splits):
            X_f_tr, X_f_va, X_va, X_te = fold_data[f_idx]
            y_f_tr, y_f_va = y_tr[tr_i], y_tr[va_i]
            for j in range(len(labels)):
                pos = max(int(y_f_tr[:, j].sum()), 1)
                spw = min(int((y_f_tr[:, j] == 0).sum()) / pos, params["spw_cap"])
                clf = CatBoostClassifier(
                    iterations=280,
                    depth=params["depth"],
                    learning_rate=params["learning_rate"],
                    l2_leaf_reg=params["l2_leaf_reg"],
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
                oof[va_i, j] = clf.predict_proba(X_f_va)[:, 1]
                if ret_vt:
                    vp[:, j] += clf.predict_proba(X_va)[:, 1] / len(cv_splits)
                    tp[:, j] += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
        return oof, vp, tp

    def record(name: str, params: dict, runner):
        oof_p, val_p, te_p = runner(params, True)
        save_predictions_csv(preds_dir / f"{name}_oof_predictions.csv", df_tr, labels, oof_p)
        save_predictions_csv(preds_dir / f"{name}_val_predictions.csv", df_va, labels, val_p)
        save_predictions_csv(preds_dir / f"{name}_test_predictions.csv", df_te, labels, te_p)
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
        best_params[name] = params
        print(f"  [SAVED {name}] OOF AUROC={mo['macro_auroc']:.4f} AP={mo['macro_ap']:.4f} F1={mo['macro_f1']:.4f} | VAL AUROC={mv['macro_auroc']:.4f} AP={mv['macro_ap']:.4f} F1={mv['macro_f1']:.4f}")

    # XGBoost (5 trials, max_depth 3..5)
    print("\n[2/4] Tuning XGBoost (5 fast trials)...")
    ts = time.time()
    study_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 1))
    def obj_xgb(trial):
        tt = time.time()
        p = {
            "max_depth": trial.suggest_int("max_depth", 3, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.1, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 10.0),
            "subsample": trial.suggest_float("subsample", 0.7, 0.9),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.75),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 3.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 8.0, log=True),
            "spw_cap": trial.suggest_float("spw_cap", 6.0, 22.0),
        }
        oof, _, _ = run_xgb_cv(p, False)
        ap = _macro_ap(y_tr, oof)
        print(f"  XGB trial {trial.number}: AP={ap:.4f} ({time.time()-tt:.1f}s)")
        return ap
    study_xgb.optimize(obj_xgb, n_trials=5)
    print(f"  Best XGB AP={study_xgb.best_value:.4f} in {time.time()-ts:.1f}s")
    record("XGBoost", study_xgb.best_params, run_xgb_cv)

    # HistGradientBoosting (4 trials)
    print("\n[3/4] Tuning HistGradientBoosting (4 fast trials)...")
    ts = time.time()
    study_hgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 2))
    def obj_hgb(trial):
        tt = time.time()
        p = {
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 47),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.1, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 15, 40),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.05, 8.0, log=True),
        }
        oof, _, _ = run_hgb_cv(p, False)
        ap = _macro_ap(y_tr, oof)
        print(f"  HGB trial {trial.number}: AP={ap:.4f} ({time.time()-tt:.1f}s)")
        return ap
    study_hgb.optimize(obj_hgb, n_trials=4)
    print(f"  Best HGB AP={study_hgb.best_value:.4f} in {time.time()-ts:.1f}s")
    record("HistGradientBoosting", study_hgb.best_params, run_hgb_cv)

    # CatBoost (3 trials, depth 4..5)
    print("\n[4/4] Tuning CatBoost (3 fast trials)...")
    ts = time.time()
    study_cat = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 3))
    def obj_cat(trial):
        tt = time.time()
        p = {
            "depth": trial.suggest_categorical("depth", [4, 5]),
            "learning_rate": trial.suggest_categorical("learning_rate", [0.04, 0.07]),
            "l2_leaf_reg": trial.suggest_categorical("l2_leaf_reg", [3.0, 8.0]),
            "spw_cap": trial.suggest_categorical("spw_cap", [10.0, 20.0]),
        }
        oof, _, _ = run_cat_cv(p, False)
        ap = _macro_ap(y_tr, oof)
        print(f"  Cat trial {trial.number}: AP={ap:.4f} ({time.time()-tt:.1f}s)")
        return ap
    study_cat.optimize(obj_cat, n_trials=3)
    print(f"  Best CatBoost AP={study_cat.best_value:.4f} in {time.time()-ts:.1f}s")
    record("CatBoost", study_cat.best_params, run_cat_cv)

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
