"""Phase 1: Patient-Grouped 5-Fold CV Feature Representation Benchmark.

STRICT ISOLATION: Test Fold 10 is NEVER evaluated or inspected in this script.
All selections are made using OOF (Folds 1-8) and checked on Val (Fold 9).
"""

from __future__ import annotations

import json
import time
import warnings
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

from src.ml_v2.data_cv import (
    FoldPreprocessor,
    add_ecg_domain_features,
    evaluate_multilabel_probs,
    find_optimal_thresholds,
    load_cohort_and_splits,
    make_patient_grouped_cv,
)
from src.utils import resolve_path, set_seed


def eval_feature_set_cv(
    name: str,
    cols: List[str],
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    labels: List[str],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    seed: int,
    top_k_lgbm: int | None = None,
) -> List[Dict[str, object]]:
    y_tr = df_tr[labels].values
    y_va = df_va[labels].values

    oof_lr = np.zeros_like(y_tr, dtype=np.float64)
    val_lr = np.zeros_like(y_va, dtype=np.float64)
    oof_lgb = np.zeros_like(y_tr, dtype=np.float64)
    val_lgb = np.zeros_like(y_va, dtype=np.float64)

    n_selected_list = []

    for fold_idx, (tr_i, va_i) in enumerate(cv_splits):
        df_f_tr = df_tr.iloc[tr_i]
        df_f_va = df_tr.iloc[va_i]
        y_f_tr = y_tr[tr_i]
        y_f_va = y_tr[va_i]

        # Fit strictly inside fold for GBDT
        prep_raw = FoldPreprocessor(scale=False)
        X_f_tr_raw = prep_raw.fit_transform(df_f_tr, cols)
        X_f_va_raw = prep_raw.transform(df_f_va)
        X_va_raw = prep_raw.transform(df_va)

        # Optional inside-fold Top-K selection using LightGBM gain importances summed over labels
        if top_k_lgbm is not None and X_f_tr_raw.shape[1] > top_k_lgbm:
            imp_sum = np.zeros(X_f_tr_raw.shape[1], dtype=np.float64)
            for j in range(len(labels)):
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
                sel_clf.fit(X_f_tr_raw, y_f_tr[:, j])
                imp_sum += sel_clf.booster_.feature_importance(importance_type="gain")
            top_idx = np.argsort(imp_sum)[::-1][:top_k_lgbm]
            selected_cols = [prep_raw.valid_cols_[k] for k in top_idx]
            X_f_tr_raw = X_f_tr_raw[:, top_idx]
            X_f_va_raw = X_f_va_raw[:, top_idx]
            X_va_raw = X_va_raw[:, top_idx]
        else:
            selected_cols = prep_raw.valid_cols_

        n_selected_list.append(len(selected_cols))

        # Scaled version for Logistic Regression (fit strictly inside fold)
        prep_sc = FoldPreprocessor(scale=True, clip_val=10.0)
        X_f_tr_sc = prep_sc.fit_transform(df_f_tr, selected_cols)
        X_f_va_sc = prep_sc.transform(df_f_va)
        X_va_sc = prep_sc.transform(df_va)

        # Model 1: Logistic Regression OvR
        for j in range(len(labels)):
            lr = LogisticRegression(
                C=0.1,
                class_weight="balanced",
                max_iter=1500,
                solver="lbfgs",
                random_state=seed,
            )
            lr.fit(X_f_tr_sc, y_f_tr[:, j])
            oof_lr[va_i, j] = lr.predict_proba(X_f_va_sc)[:, 1]
            val_lr[:, j] += lr.predict_proba(X_va_sc)[:, 1] / len(cv_splits)

        # Model 2: LightGBM OvR baseline
        for j in range(len(labels)):
            pos_cnt = max(int(y_f_tr[:, j].sum()), 1)
            spw = min(int((y_f_tr[:, j] == 0).sum()) / pos_cnt, 15.0)
            clf = lgb.LGBMClassifier(
                n_estimators=220,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=15,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.6,
                max_bin=127,
                force_col_wise=True,
                reg_alpha=0.1,
                reg_lambda=1.0,
                scale_pos_weight=spw,
                random_state=seed + fold_idx * 10 + j,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(
                X_f_tr_raw,
                y_f_tr[:, j],
                eval_set=[(X_f_va_raw, y_f_va[:, j])],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
            oof_lgb[va_i, j] = clf.predict_proba(X_f_va_raw)[:, 1]
            val_lgb[:, j] += clf.predict_proba(X_va_raw)[:, 1] / len(cv_splits)

    rows = []
    avg_n_feats = int(np.round(np.mean(n_selected_list)))
    for model_name, oof_p, val_p in [
        ("LogisticRegression", oof_lr, val_lr),
        ("LightGBM_Base", oof_lgb, val_lgb),
    ]:
        t_oof = find_optimal_thresholds(y_tr, oof_p, labels)
        m_oof = evaluate_multilabel_probs(y_tr, oof_p, labels, thresholds=t_oof)
        m_val = evaluate_multilabel_probs(y_va, val_p, labels, thresholds=t_oof)
        rows.append({
            "feature_set": name,
            "n_features": avg_n_feats,
            "model": model_name,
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
    return rows


def main() -> None:
    t0 = time.time()
    cfg, df_tr, df_va, _df_te_unused, labels, f144, fall = load_cohort_and_splits()
    seed = cfg["project"]["random_seed"]
    set_seed(seed)

    tables_dir = resolve_path(cfg, "tables_dir")
    models_dir = resolve_path(cfg, "models_dir") / "ml_v2"
    tables_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Create 5-fold patient-grouped CV strictly on Train (Folds 1-8)
    cv_splits = make_patient_grouped_cv(
        df_tr,
        labels,
        n_splits=5,
        seed=seed,
        save_summary_path=tables_dir / "ml_v2_cv_folds_summary.csv",
    )
    print(f"Created 5-fold StratifiedGroupKFold (Train N={len(df_tr)}, Val N={len(df_va)}). Test Fold 10 isolated.")

    # Stateless row-wise domain features
    df_tr_eng, eng_cols = add_ecg_domain_features(df_tr)
    df_va_eng, _ = add_ecg_domain_features(df_va)
    print(f"Engineered {len(eng_cols)} domain ECG features (row-wise, zero leakage).")

    st_only_cols = [c for c in fall if "ST_" in c]
    f_204 = sorted(list(set(f144) | set(st_only_cols)))
    f_demo = fall + ["age", "sex"]
    f_eng = f_demo + eng_cols

    feature_sets = [
        ("F1_Original_144", f144, None),
        ("F2_144_plus_ST", f_204, None),
        ("F3_All_12SL", fall, None),
        ("F4_All_12SL_plus_Demo", f_demo, None),
        ("F5_All_12SL_plus_DomainEng", f_eng, None),
        ("F6_DomainEng_Top300_LGBM", f_eng, 300),
    ]

    all_rows = []
    for name, cols, top_k in feature_sets:
        ts = time.time()
        print(f"\nEvaluating {name} (input cols={len(cols)}, top_k={top_k})...")
        rows = eval_feature_set_cv(name, cols, df_tr_eng, df_va_eng, labels, cv_splits, seed, top_k_lgbm=top_k)
        all_rows.extend(rows)
        for r in rows:
            print(
                f"  [{r['model']}] OOF AUROC={r['oof_macro_auroc']:.4f} AP={r['oof_macro_ap']:.4f} "
                f"F1={r['oof_macro_f1']:.4f} | VAL AUROC={r['val_macro_auroc']:.4f} AP={r['val_macro_ap']:.4f}"
            )
        print(f"  Done in {time.time() - ts:.1f}s")

    res_df = pd.DataFrame(all_rows)
    out_csv = tables_dir / "ml_v2_phase1_feature_benchmark.csv"
    res_df.to_csv(out_csv, index=False)

    # Select winning feature set by LightGBM_Base OOF Macro-AP
    lgb_df = res_df[res_df["model"] == "LightGBM_Base"].sort_values("oof_macro_ap", ascending=False)
    best_fs = str(lgb_df.iloc[0]["feature_set"])
    best_map = {
        "F1_Original_144": f144,
        "F2_144_plus_ST": f_204,
        "F3_All_12SL": fall,
        "F4_All_12SL_plus_Demo": f_demo,
        "F5_All_12SL_plus_DomainEng": f_eng,
        "F6_DomainEng_Top300_LGBM": f_eng,
    }
    winner_meta = {
        "winning_feature_set": best_fs,
        "top_k_lgbm": 300 if best_fs == "F6_DomainEng_Top300_LGBM" else None,
        "n_input_cols": len(best_map[best_fs]),
        "input_cols": best_map[best_fs],
        "eng_cols": eng_cols,
        "oof_macro_ap": float(lgb_df.iloc[0]["oof_macro_ap"]),
        "oof_macro_auroc": float(lgb_df.iloc[0]["oof_macro_auroc"]),
        "val_macro_ap": float(lgb_df.iloc[0]["val_macro_ap"]),
        "val_macro_auroc": float(lgb_df.iloc[0]["val_macro_auroc"]),
    }
    with open(models_dir / "phase1_winning_features.json", "w", encoding="utf-8") as f:
        json.dump(winner_meta, f, indent=2)

    print(f"\nPhase 1 complete in {time.time() - t0:.1f}s")
    print(f"Winning feature set by OOF Macro-AP: {best_fs} (OOF AP={winner_meta['oof_macro_ap']:.4f}, VAL AP={winner_meta['val_macro_ap']:.4f})")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
