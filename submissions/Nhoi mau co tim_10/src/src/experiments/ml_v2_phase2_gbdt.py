"""Phase 2: Advanced Tabular GBDTs + Optuna Tuning on 5-Fold Patient-Grouped CV.

STRICT ISOLATION: Test Fold 10 predictions are SAVED for Phase 6, NEVER evaluated or inspected here.
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Dict, List, Tuple

import lightgbm as lgb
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


def prepare_fold_matrices(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    df_te: pd.DataFrame,
    y_tr: np.ndarray,
    cols: List[str],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    top_k_lgbm: int | None,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]]:
    """Precompute leakage-free fold-preprocessed arrays once for all trials."""
    fold_data = []
    for fold_idx, (tr_i, va_i) in enumerate(cv_splits):
        df_f_tr = df_tr.iloc[tr_i]
        df_f_va = df_tr.iloc[va_i]
        prep = FoldPreprocessor(scale=False)
        X_f_tr = prep.fit_transform(df_f_tr, cols)
        X_f_va = prep.transform(df_f_va)
        X_va = prep.transform(df_va)
        X_te = prep.transform(df_te)
        sel_cols = prep.valid_cols_

        if top_k_lgbm is not None and X_f_tr.shape[1] > top_k_lgbm:
            imp_sum = np.zeros(X_f_tr.shape[1], dtype=np.float64)
            y_f_tr = y_tr[tr_i]
            for j in range(y_tr.shape[1]):
                pos_cnt = max(int(y_f_tr[:, j].sum()), 1)
                spw = min(int((y_f_tr[:, j] == 0).sum()) / pos_cnt, 15.0)
                sel_clf = lgb.LGBMClassifier(
                    n_estimators=120,
                    learning_rate=0.06,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.6,
                    max_bin=127,
                    force_col_wise=True,
                    scale_pos_weight=spw,
                    random_state=seed + fold_idx * 10 + j,
                    n_jobs=4,
                    verbose=-1,
                )
                sel_clf.fit(X_f_tr, y_f_tr[:, j])
                imp_sum += sel_clf.booster_.feature_importance(importance_type="gain")
            top_idx = np.argsort(imp_sum)[::-1][:top_k_lgbm]
            sel_cols = [sel_cols[k] for k in top_idx]
            X_f_tr = X_f_tr[:, top_idx]
            X_f_va = X_f_va[:, top_idx]
            X_va = X_va[:, top_idx]
            X_te = X_te[:, top_idx]

        fold_data.append((X_f_tr, X_f_va, X_va, X_te, sel_cols))
    return fold_data


def run_lgbm_cv(
    params: dict,
    fold_data: list,
    cv_splits: list,
    y_tr: np.ndarray,
    n_val: int,
    n_test: int,
    seed: int,
    return_val_test: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    n_labels = y_tr.shape[1]
    oof = np.zeros_like(y_tr, dtype=np.float64)
    val_p = np.zeros((n_val, n_labels), dtype=np.float64) if return_val_test else None
    te_p = np.zeros((n_test, n_labels), dtype=np.float64) if return_val_test else None

    for fold_idx, (tr_i, va_i) in enumerate(cv_splits):
        X_f_tr, X_f_va, X_va, X_te, _ = fold_data[fold_idx]
        y_f_tr, y_f_va = y_tr[tr_i], y_tr[va_i]
        for j in range(n_labels):
            pos_cnt = max(int(y_f_tr[:, j].sum()), 1)
            spw = min(int((y_f_tr[:, j] == 0).sum()) / pos_cnt, params["spw_cap"])
            clf = lgb.LGBMClassifier(
                n_estimators=400,
                num_leaves=params["num_leaves"],
                learning_rate=params["learning_rate"],
                min_child_samples=params["min_child_samples"],
                subsample=params["subsample"],
                subsample_freq=1,
                colsample_bytree=params["colsample_bytree"],
                reg_alpha=params["reg_alpha"],
                reg_lambda=params["reg_lambda"],
                max_bin=127,
                force_col_wise=True,
                scale_pos_weight=spw,
                random_state=seed + fold_idx * 10 + j,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(
                X_f_tr,
                y_f_tr[:, j],
                eval_set=[(X_f_va, y_f_va[:, j])],
                callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)],
            )
            oof[va_i, j] = clf.predict_proba(X_f_va)[:, 1]
            if return_val_test:
                val_p[:, j] += clf.predict_proba(X_va)[:, 1] / len(cv_splits)
                te_p[:, j] += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
    return oof, val_p, te_p


def run_xgb_cv(
    params: dict,
    fold_data: list,
    cv_splits: list,
    y_tr: np.ndarray,
    n_val: int,
    n_test: int,
    seed: int,
    return_val_test: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    n_labels = y_tr.shape[1]
    oof = np.zeros_like(y_tr, dtype=np.float64)
    val_p = np.zeros((n_val, n_labels), dtype=np.float64) if return_val_test else None
    te_p = np.zeros((n_test, n_labels), dtype=np.float64) if return_val_test else None

    for fold_idx, (tr_i, va_i) in enumerate(cv_splits):
        X_f_tr, X_f_va, X_va, X_te, _ = fold_data[fold_idx]
        y_f_tr, y_f_va = y_tr[tr_i], y_tr[va_i]
        for j in range(n_labels):
            pos_cnt = max(int(y_f_tr[:, j].sum()), 1)
            spw = min(int((y_f_tr[:, j] == 0).sum()) / pos_cnt, params["spw_cap"])
            clf = XGBClassifier(
                n_estimators=400,
                tree_method="hist",
                max_depth=params["max_depth"],
                learning_rate=params["learning_rate"],
                min_child_weight=params["min_child_weight"],
                subsample=params["subsample"],
                colsample_bytree=params["colsample_bytree"],
                reg_alpha=params["reg_alpha"],
                reg_lambda=params["reg_lambda"],
                scale_pos_weight=spw,
                eval_metric="logloss",
                early_stopping_rounds=35,
                random_state=seed + fold_idx * 10 + j,
                n_jobs=4,
            )
            clf.fit(X_f_tr, y_f_tr[:, j], eval_set=[(X_f_va, y_f_va[:, j])], verbose=False)
            oof[va_i, j] = clf.predict_proba(X_f_va)[:, 1]
            if return_val_test:
                val_p[:, j] += clf.predict_proba(X_va)[:, 1] / len(cv_splits)
                te_p[:, j] += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
    return oof, val_p, te_p


def run_hgb_cv(
    params: dict,
    fold_data: list,
    cv_splits: list,
    y_tr: np.ndarray,
    n_val: int,
    n_test: int,
    seed: int,
    return_val_test: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    n_labels = y_tr.shape[1]
    oof = np.zeros_like(y_tr, dtype=np.float64)
    val_p = np.zeros((n_val, n_labels), dtype=np.float64) if return_val_test else None
    te_p = np.zeros((n_test, n_labels), dtype=np.float64) if return_val_test else None

    for fold_idx, (tr_i, va_i) in enumerate(cv_splits):
        X_f_tr, X_f_va, X_va, X_te, _ = fold_data[fold_idx]
        y_f_tr = y_tr[tr_i]
        for j in range(n_labels):
            clf = HistGradientBoostingClassifier(
                max_iter=300,
                max_leaf_nodes=params["max_leaf_nodes"],
                learning_rate=params["learning_rate"],
                min_samples_leaf=params["min_samples_leaf"],
                l2_regularization=params["l2_regularization"],
                class_weight="balanced",
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20,
                random_state=seed + fold_idx * 10 + j,
            )
            clf.fit(X_f_tr, y_f_tr[:, j])
            oof[va_i, j] = clf.predict_proba(X_f_va)[:, 1]
            if return_val_test:
                val_p[:, j] += clf.predict_proba(X_va)[:, 1] / len(cv_splits)
                te_p[:, j] += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
    return oof, val_p, te_p


def run_catboost_cv(
    params: dict,
    fold_data: list,
    cv_splits: list,
    y_tr: np.ndarray,
    n_val: int,
    n_test: int,
    seed: int,
    return_val_test: bool = False,
) -> Tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    n_labels = y_tr.shape[1]
    oof = np.zeros_like(y_tr, dtype=np.float64)
    val_p = np.zeros((n_val, n_labels), dtype=np.float64) if return_val_test else None
    te_p = np.zeros((n_test, n_labels), dtype=np.float64) if return_val_test else None

    for fold_idx, (tr_i, va_i) in enumerate(cv_splits):
        X_f_tr, X_f_va, X_va, X_te, _ = fold_data[fold_idx]
        y_f_tr, y_f_va = y_tr[tr_i], y_tr[va_i]
        for j in range(n_labels):
            pos_cnt = max(int(y_f_tr[:, j].sum()), 1)
            spw = min(int((y_f_tr[:, j] == 0).sum()) / pos_cnt, params["spw_cap"])
            clf = CatBoostClassifier(
                iterations=350,
                depth=params["depth"],
                learning_rate=params["learning_rate"],
                l2_leaf_reg=params["l2_leaf_reg"],
                border_count=64,
                scale_pos_weight=spw,
                eval_metric="Logloss",
                early_stopping_rounds=35,
                random_seed=seed + fold_idx * 10 + j,
                thread_count=4,
                verbose=0,
                allow_writing_files=False,
            )
            clf.fit(X_f_tr, y_f_tr[:, j], eval_set=(X_f_va, y_f_va[:, j]), verbose=False)
            oof[va_i, j] = clf.predict_proba(X_f_va)[:, 1]
            if return_val_test:
                val_p[:, j] += clf.predict_proba(X_va)[:, 1] / len(cv_splits)
                te_p[:, j] += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
    return oof, val_p, te_p


def main() -> None:
    t0 = time.time()
    cfg, df_tr, df_va, df_te, labels, _f144, _fall = load_cohort_and_splits()
    seed = cfg["project"]["random_seed"]
    set_seed(seed)

    tables_dir = resolve_path(cfg, "tables_dir")
    models_dir = resolve_path(cfg, "models_dir") / "ml_v2"
    preds_dir = resolve_path(cfg, "predictions_dir") / "ml_v2"
    for d in [tables_dir, models_dir, preds_dir]:
        d.mkdir(parents=True, exist_ok=True)

    with open(models_dir / "phase1_winning_features.json", "r", encoding="utf-8") as f:
        p1 = json.load(f)
    win_name = p1["winning_feature_set"]
    win_cols = p1["input_cols"]
    top_k = p1["top_k_lgbm"]
    print(f"Phase 2 using winning feature set from Phase 1: {win_name} (cols={len(win_cols)}, top_k={top_k})")

    # Add row-wise engineered features if present in winning set
    if any(c.startswith("ENG_") for c in win_cols):
        df_tr, _ = add_ecg_domain_features(df_tr)
        df_va, _ = add_ecg_domain_features(df_va)
        df_te, _ = add_ecg_domain_features(df_te)

    cv_splits = make_patient_grouped_cv(df_tr, labels, n_splits=5, seed=seed)
    y_tr = df_tr[labels].values
    y_va = df_va[labels].values

    print("Preparing leakage-free fold matrices...")
    fold_data = prepare_fold_matrices(df_tr, df_va, df_te, y_tr, win_cols, cv_splits, top_k, seed)
    # Persist per-fold selected columns for Phase 3 consistency (zero leakage)
    with open(models_dir / "phase2_selected_cols_by_fold.json", "w", encoding="utf-8") as f:
        json.dump([fd[4] for fd in fold_data], f, indent=2)
    print(f"Saved per-fold selected columns ({[len(fd[4]) for fd in fold_data]}) for Phase 3 reuse.")

    sampler = optuna.samplers.TPESampler(seed=seed)
    best_params: Dict[str, dict] = {}
    results = []

    def record_model(model_name: str, params: dict, runner_fn) -> None:
        oof_p, val_p, te_p = runner_fn(params, fold_data, cv_splits, y_tr, len(df_va), len(df_te), seed, True)
        save_predictions_csv(preds_dir / f"{model_name}_oof_predictions.csv", df_tr, labels, oof_p)
        save_predictions_csv(preds_dir / f"{model_name}_val_predictions.csv", df_va, labels, val_p)
        save_predictions_csv(preds_dir / f"{model_name}_test_predictions.csv", df_te, labels, te_p)

        t_oof = find_optimal_thresholds(y_tr, oof_p, labels)
        m_oof = evaluate_multilabel_probs(y_tr, oof_p, labels, thresholds=t_oof)
        m_val = evaluate_multilabel_probs(y_va, val_p, labels, thresholds=t_oof)
        results.append({
            "model": model_name,
            "feature_set": win_name,
            "n_features": int(np.round(np.mean([len(fd[4]) for fd in fold_data]))),
            "oof_macro_auroc": m_oof["macro_auroc"],
            "oof_macro_ap": m_oof["macro_ap"],
            "oof_macro_f1": m_oof["macro_f1"],
            "oof_macro_brier": m_oof["macro_brier"],
            "oof_micro_ap": m_oof["micro_ap"],
            "val_macro_auroc": m_val["macro_auroc"],
            "val_macro_ap": m_val["macro_ap"],
            "val_macro_f1": m_val["macro_f1"],
            "val_macro_brier": m_val["macro_brier"],
            "val_micro_ap": m_val["micro_ap"],
        })
        best_params[model_name] = params
        print(
            f"  [SAVED {model_name}] OOF AUROC={m_oof['macro_auroc']:.4f} AP={m_oof['macro_ap']:.4f} "
            f"F1={m_oof['macro_f1']:.4f} | VAL AUROC={m_val['macro_auroc']:.4f} AP={m_val['macro_ap']:.4f} "
            f"F1={m_val['macro_f1']:.4f}"
        )

    # 1. LightGBM (8 Optuna trials, full 5-fold CV)
    ts = time.time()
    print("\n[1/4] Tuning LightGBM (8 trials)...")
    study_lgb = optuna.create_study(direction="maximize", sampler=sampler)
    def obj_lgb(trial: optuna.Trial) -> float:
        p = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 40),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "spw_cap": trial.suggest_float("spw_cap", 5.0, 25.0),
        }
        oof, _, _ = run_lgbm_cv(p, fold_data, cv_splits, y_tr, len(df_va), len(df_te), seed, False)
        return _macro_ap(y_tr, oof)
    study_lgb.optimize(obj_lgb, n_trials=8, show_progress_bar=False)
    print(f"  Best LightGBM OOF Macro-AP={study_lgb.best_value:.4f} in {time.time() - ts:.1f}s")
    record_model("LightGBM", study_lgb.best_params, run_lgbm_cv)

    # 2. XGBoost (8 Optuna trials, full 5-fold CV)
    ts = time.time()
    print("\n[2/4] Tuning XGBoost (8 trials)...")
    study_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 1))
    def obj_xgb(trial: optuna.Trial) -> float:
        p = {
            "max_depth": trial.suggest_int("max_depth", 3, 7),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
            "spw_cap": trial.suggest_float("spw_cap", 5.0, 25.0),
        }
        oof, _, _ = run_xgb_cv(p, fold_data, cv_splits, y_tr, len(df_va), len(df_te), seed, False)
        return _macro_ap(y_tr, oof)
    study_xgb.optimize(obj_xgb, n_trials=8, show_progress_bar=False)
    print(f"  Best XGBoost OOF Macro-AP={study_xgb.best_value:.4f} in {time.time() - ts:.1f}s")
    record_model("XGBoost", study_xgb.best_params, run_xgb_cv)

    # 3. HistGradientBoosting (6 Optuna trials, full 5-fold CV)
    ts = time.time()
    print("\n[3/4] Tuning HistGradientBoosting (6 trials)...")
    study_hgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 2))
    def obj_hgb(trial: optuna.Trial) -> float:
        p = {
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 40),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-2, 10.0, log=True),
        }
        oof, _, _ = run_hgb_cv(p, fold_data, cv_splits, y_tr, len(df_va), len(df_te), seed, False)
        return _macro_ap(y_tr, oof)
    study_hgb.optimize(obj_hgb, n_trials=6, show_progress_bar=False)
    print(f"  Best HGB OOF Macro-AP={study_hgb.best_value:.4f} in {time.time() - ts:.1f}s")
    record_model("HistGradientBoosting", study_hgb.best_params, run_hgb_cv)

    # 4. CatBoost (4 compact Optuna trials, full 5-fold CV)
    ts = time.time()
    print("\n[4/4] Tuning CatBoost (4 trials)...")
    study_cat = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 3))
    def obj_cat(trial: optuna.Trial) -> float:
        p = {
            "depth": trial.suggest_categorical("depth", [4, 6]),
            "learning_rate": trial.suggest_categorical("learning_rate", [0.03, 0.05, 0.08]),
            "l2_leaf_reg": trial.suggest_categorical("l2_leaf_reg", [3.0, 6.0, 10.0]),
            "spw_cap": trial.suggest_categorical("spw_cap", [10.0, 20.0]),
        }
        oof, _, _ = run_catboost_cv(p, fold_data, cv_splits, y_tr, len(df_va), len(df_te), seed, False)
        return _macro_ap(y_tr, oof)
    study_cat.optimize(obj_cat, n_trials=4, show_progress_bar=False)
    print(f"  Best CatBoost OOF Macro-AP={study_cat.best_value:.4f} in {time.time() - ts:.1f}s")
    record_model("CatBoost", study_cat.best_params, run_catboost_cv)

    with open(models_dir / "phase2_best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    res_df = pd.DataFrame(results).sort_values("oof_macro_ap", ascending=False)
    out_csv = tables_dir / "ml_v2_phase2_gbdt_cv_val.csv"
    res_df.to_csv(out_csv, index=False)

    print(f"\nPhase 2 complete in {time.time() - t0:.1f}s")
    print(res_df[["model", "oof_macro_auroc", "oof_macro_ap", "oof_macro_f1", "val_macro_auroc", "val_macro_ap", "val_macro_f1"]].to_string(index=False))
    print(f"Saved: {out_csv} (Test Fold 10 predictions saved silently, NOT evaluated).")


if __name__ == "__main__":
    main()
