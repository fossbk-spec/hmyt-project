"""Phase 3: Long-Tail Tabular DL (ResidualMLP, Tab-AMTL) & Multi-Label Dependency (Classifier Chains, Stacking).

STRICT ISOLATION: Test Fold 10 predictions are SAVED for Phase 6, NEVER evaluated or inspected here.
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
from sklearn.model_selection import GroupKFold

from src.ml_v2.data_cv import (
    FoldPreprocessor,
    LABELS_DESC_FREQ,
    add_ecg_domain_features,
    evaluate_multilabel_probs,
    find_optimal_thresholds,
    get_anatomy_targets,
    load_cohort_and_splits,
    make_patient_grouped_cv,
    save_predictions_csv,
)
from src.ml_v2.tabular_dl import train_one_fold_amtl, train_one_fold_mlp
from src.utils import resolve_path, set_seed

warnings.filterwarnings("ignore")


def prepare_scaled_folds(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    df_te: pd.DataFrame,
    cols_by_fold: List[List[str]],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    folds = []
    for f_idx, (tr_i, va_i) in enumerate(cv_splits):
        prep = FoldPreprocessor(scale=True, clip_val=10.0)
        X_f_tr = prep.fit_transform(df_tr.iloc[tr_i], cols_by_fold[f_idx])
        X_f_va = prep.transform(df_tr.iloc[va_i])
        X_va = prep.transform(df_va)
        X_te = prep.transform(df_te)
        folds.append((X_f_tr, X_f_va, X_va, X_te))
    return folds


def run_lgbm_classifier_chain(
    df_tr: pd.DataFrame,
    df_va: pd.DataFrame,
    df_te: pd.DataFrame,
    cols_by_fold: List[List[str]],
    labels: List[str],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    lgb_params: dict,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frequency-ordered Classifier Chain with inner patient-grouped OOF probabilities (zero leakage)."""
    chain_order = [l for l in LABELS_DESC_FREQ if l in labels]
    label_to_idx = {l: i for i, l in enumerate(labels)}
    y_tr = df_tr[labels].values
    groups_tr = df_tr["patient_id"].values

    oof_all = np.zeros_like(y_tr, dtype=np.float64)
    val_all = np.zeros((len(df_va), len(labels)), dtype=np.float64)
    te_all = np.zeros((len(df_te), len(labels)), dtype=np.float64)

    for fold_idx, (tr_i, va_i) in enumerate(cv_splits):
        prep = FoldPreprocessor(scale=False)
        X_f_tr_base = prep.fit_transform(df_tr.iloc[tr_i], cols_by_fold[fold_idx])
        X_f_va_base = prep.transform(df_tr.iloc[va_i])
        X_va_base = prep.transform(df_va)
        X_te_base = prep.transform(df_te)

        y_f_tr = y_tr[tr_i]
        y_f_va = y_tr[va_i]
        g_f_tr = groups_tr[tr_i]

        # Inner 2-fold GroupKFold inside fold-train to generate leak-free chained predictions
        inner_gkf = list(GroupKFold(n_splits=2).split(X_f_tr_base, groups=g_f_tr))

        # Store previous predictions to append as features
        prev_tr_oof = []
        prev_fva = []
        prev_va = []
        prev_te = []

        for step, lbl in enumerate(chain_order):
            j = label_to_idx[lbl]
            if step == 0:
                X_tr_aug = X_f_tr_base
                X_fva_aug = X_f_va_base
                X_va_aug = X_va_base
                X_te_aug = X_te_base
            else:
                X_tr_aug = np.hstack([X_f_tr_base] + prev_tr_oof)
                X_fva_aug = np.hstack([X_f_va_base] + prev_fva)
                X_va_aug = np.hstack([X_va_base] + prev_va)
                X_te_aug = np.hstack([X_te_base] + prev_te)

            pos_cnt = max(int(y_f_tr[:, j].sum()), 1)
            spw = min(int((y_f_tr[:, j] == 0).sum()) / pos_cnt, lgb_params["spw_cap"])

            # Inner OOF prediction for this label (used by subsequent labels only)
            inner_oof = np.zeros((len(tr_i), 1), dtype=np.float32)
            for in_idx, (itr, iva) in enumerate(inner_gkf):
                iclf = lgb.LGBMClassifier(
                    n_estimators=150,
                    num_leaves=lgb_params["num_leaves"],
                    learning_rate=0.06,
                    min_child_samples=lgb_params["min_child_samples"],
                    subsample=lgb_params["subsample"],
                    subsample_freq=1,
                    colsample_bytree=lgb_params["colsample_bytree"],
                    reg_alpha=lgb_params["reg_alpha"],
                    reg_lambda=lgb_params["reg_lambda"],
                    max_bin=127,
                    force_col_wise=True,
                    scale_pos_weight=spw,
                    random_state=seed + fold_idx * 100 + step * 10 + in_idx,
                    n_jobs=4,
                    verbose=-1,
                )
                iclf.fit(
                    X_tr_aug[itr],
                    y_f_tr[itr, j],
                    eval_set=[(X_tr_aug[iva], y_f_tr[iva, j])],
                    callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
                )
                inner_oof[iva, 0] = iclf.predict_proba(X_tr_aug[iva])[:, 1]

            # Fit full outer-fold classifier for this chain step
            clf = lgb.LGBMClassifier(
                n_estimators=500,
                num_leaves=lgb_params["num_leaves"],
                learning_rate=lgb_params["learning_rate"],
                min_child_samples=lgb_params["min_child_samples"],
                subsample=lgb_params["subsample"],
                subsample_freq=1,
                colsample_bytree=lgb_params["colsample_bytree"],
                reg_alpha=lgb_params["reg_alpha"],
                reg_lambda=lgb_params["reg_lambda"],
                max_bin=127,
                force_col_wise=True,
                scale_pos_weight=spw,
                random_state=seed + fold_idx * 100 + step,
                n_jobs=4,
                verbose=-1,
            )
            clf.fit(
                X_tr_aug,
                y_f_tr[:, j],
                eval_set=[(X_fva_aug, y_f_va[:, j])],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )

            p_fva = clf.predict_proba(X_fva_aug)[:, 1].astype(np.float32).reshape(-1, 1)
            p_va = clf.predict_proba(X_va_aug)[:, 1].astype(np.float32).reshape(-1, 1)
            p_te = clf.predict_proba(X_te_aug)[:, 1].astype(np.float32).reshape(-1, 1)

            oof_all[va_i, j] = p_fva[:, 0]
            val_all[:, j] += p_va[:, 0] / len(cv_splits)
            te_all[:, j] += p_te[:, 0] / len(cv_splits)

            prev_tr_oof.append(inner_oof)
            prev_fva.append(p_fva)
            prev_va.append(p_va)
            prev_te.append(p_te)

    return oof_all, val_all, te_all


def run_multilabel_stacking(
    base_models: List[str],
    preds_dir,
    y_tr: np.ndarray,
    labels: List[str],
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Train cross-label L2 LogisticRegression meta-learner over all 9 * M base probabilities."""
    def load_stack(split: str) -> np.ndarray:
        mats = []
        for m in base_models:
            df_p = pd.read_csv(preds_dir / f"{m}_{split}_predictions.csv")
            p = np.clip(df_p[[f"prob_{l}" for l in labels]].values, 1e-5, 1.0 - 1e-5)
            # Logit transform provides cleaner linear meta-space for probabilities
            logit_p = np.log(p / (1.0 - p))
            mats.append(logit_p)
        return np.hstack(mats)

    X_oof = load_stack("oof")
    X_val = load_stack("val")
    X_te = load_stack("test")

    best_c_per_lbl: Dict[str, float] = {}
    meta_oof = np.zeros_like(y_tr, dtype=np.float64)
    meta_val = np.zeros((X_val.shape[0], len(labels)), dtype=np.float64)
    meta_te = np.zeros((X_te.shape[0], len(labels)), dtype=np.float64)

    c_grid = [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
    from sklearn.metrics import average_precision_score

    for j, lbl in enumerate(labels):
        best_ap = -1.0
        best_c = 0.05
        best_oof_j = None
        best_val_j = None
        best_te_j = None

        for c_val in c_grid:
            oof_j = np.zeros(len(y_tr), dtype=np.float64)
            val_j = np.zeros(X_val.shape[0], dtype=np.float64)
            te_j = np.zeros(X_te.shape[0], dtype=np.float64)
            for tr_i, va_i in cv_splits:
                clf = LogisticRegression(
                    C=c_val,
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=seed,
                )
                clf.fit(X_oof[tr_i], y_tr[tr_i, j])
                oof_j[va_i] = clf.predict_proba(X_oof[va_i])[:, 1]
                val_j += clf.predict_proba(X_val)[:, 1] / len(cv_splits)
                te_j += clf.predict_proba(X_te)[:, 1] / len(cv_splits)
            ap = average_precision_score(y_tr[:, j], oof_j)
            if ap > best_ap:
                best_ap = ap
                best_c = c_val
                best_oof_j, best_val_j, best_te_j = oof_j, val_j, te_j

        best_c_per_lbl[lbl] = best_c
        meta_oof[:, j] = best_oof_j
        meta_val[:, j] = best_val_j
        meta_te[:, j] = best_te_j

    return meta_oof, meta_val, meta_te, best_c_per_lbl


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
    with open(models_dir / "phase2_best_params.json", "r", encoding="utf-8") as f:
        p2_params = json.load(f)

    win_name = p1["winning_feature_set"]
    win_cols = p1["input_cols"]
    if any(c.startswith("ENG_") for c in win_cols):
        df_tr, _ = add_ecg_domain_features(df_tr)
        df_va, _ = add_ecg_domain_features(df_va)
        df_te, _ = add_ecg_domain_features(df_te)

    cv_splits = make_patient_grouped_cv(df_tr, labels, n_splits=5, seed=seed)
    sel_cols_path = models_dir / "phase2_selected_cols_by_fold.json"
    if sel_cols_path.exists():
        with open(sel_cols_path, "r", encoding="utf-8") as f:
            cols_by_fold: List[List[str]] = json.load(f)
    else:
        cols_by_fold = [win_cols for _ in cv_splits]

    y_tr = df_tr[labels].values.astype(np.float32)
    y_va = df_va[labels].values.astype(np.float32)
    y_anat_tr, anat_names, anat_groups = get_anatomy_targets(y_tr, labels, cfg)
    print(f"Phase 3 using feature set: {win_name} (per-fold cols={[len(c) for c in cols_by_fold]}). Anatomy regions: {anat_names}")

    print("Preparing leakage-free scaled folds for PyTorch Tabular DL...")
    scaled_folds = prepare_scaled_folds(df_tr, df_va, df_te, cols_by_fold, cv_splits)

    results = []

    def record(name: str, group: str, oof_p: np.ndarray, val_p: np.ndarray, te_p: np.ndarray, extra: str = "") -> Dict[str, float]:
        save_predictions_csv(preds_dir / f"{name}_oof_predictions.csv", df_tr, labels, oof_p)
        save_predictions_csv(preds_dir / f"{name}_val_predictions.csv", df_va, labels, val_p)
        save_predictions_csv(preds_dir / f"{name}_test_predictions.csv", df_te, labels, te_p)

        t_oof = find_optimal_thresholds(y_tr.astype(int), oof_p, labels)
        m_oof = evaluate_multilabel_probs(y_tr.astype(int), oof_p, labels, thresholds=t_oof)
        m_val = evaluate_multilabel_probs(y_va.astype(int), val_p, labels, thresholds=t_oof)
        row = {
            "model": name,
            "group": group,
            "notes": extra,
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
        }
        results.append(row)
        print(
            f"  [SAVED {name}] OOF AUROC={m_oof['macro_auroc']:.4f} AP={m_oof['macro_ap']:.4f} "
            f"F1={m_oof['macro_f1']:.4f} Brier={m_oof['macro_brier']:.4f} | "
            f"VAL AUROC={m_val['macro_auroc']:.4f} AP={m_val['macro_ap']:.4f} F1={m_val['macro_f1']:.4f}"
        )
        return row

    # PART A: Long-tail loss comparison on ResidualTabularMLP
    print("\n=== Part A: Long-Tail Losses on ResidualTabularMLP ===")
    loss_scores = {}
    for model_name, loss_name in [
        ("MLP_WeightedBCE", "weighted_bce"),
        ("MLP_Focal", "focal"),
        ("MLP_ASL", "asl"),
    ]:
        ts = time.time()
        oof = np.zeros_like(y_tr, dtype=np.float64)
        val_p = np.zeros((len(df_va), len(labels)), dtype=np.float64)
        te_p = np.zeros((len(df_te), len(labels)), dtype=np.float64)
        ep_list = []
        for f_idx, (tr_i, va_i) in enumerate(cv_splits):
            X_f_tr, X_f_va, X_va, X_te = scaled_folds[f_idx]
            p_o, p_v, p_t, bep = train_one_fold_mlp(
                X_f_tr, y_tr[tr_i], X_f_va, y_tr[va_i], X_va, X_te,
                loss_name=loss_name, seed=seed + f_idx * 17,
            )
            oof[va_i] = p_o
            val_p += p_v / len(cv_splits)
            te_p += p_t / len(cv_splits)
            ep_list.append(bep)
        r = record(model_name, "PartA_LossComparison", oof, val_p, te_p, f"loss={loss_name}, avg_best_ep={np.mean(ep_list):.1f}, {time.time()-ts:.1f}s")
        loss_scores[loss_name] = r["oof_macro_ap"]

    best_loss = max(loss_scores, key=loss_scores.get)
    print(f"\nBest long-tail loss by OOF Macro-AP: {best_loss} (AP={loss_scores[best_loss]:.4f})")

    # PART B: Anatomy-Aware Tabular MTL (Tab-AMTL) Ablation
    print("\n=== Part B: Anatomy-Aware Tabular MTL Ablation ===")
    amtl_configs = [
        ("TabAMTL_L_MI_only", 0.0, 0.0),
        ("TabAMTL_plus_Anat", 0.3, 0.0),
        ("TabAMTL_Full", 0.3, 0.2),
    ]
    for model_name, lam_anat, lam_cons in amtl_configs:
        ts = time.time()
        oof = np.zeros_like(y_tr, dtype=np.float64)
        val_p = np.zeros((len(df_va), len(labels)), dtype=np.float64)
        te_p = np.zeros((len(df_te), len(labels)), dtype=np.float64)
        ep_list = []
        for f_idx, (tr_i, va_i) in enumerate(cv_splits):
            X_f_tr, X_f_va, X_va, X_te = scaled_folds[f_idx]
            p_o, p_v, p_t, bep = train_one_fold_amtl(
                X_f_tr, y_tr[tr_i], y_anat_tr[tr_i], X_f_va, y_tr[va_i], X_va, X_te,
                anat_groups=anat_groups, loss_name=best_loss,
                lambda_anat=lam_anat, lambda_cons=lam_cons,
                seed=seed + 100 + f_idx * 17,
            )
            oof[va_i] = p_o
            val_p += p_v / len(cv_splits)
            te_p += p_t / len(cv_splits)
            ep_list.append(bep)
        record(model_name, "PartB_TabAMTL_Ablation", oof, val_p, te_p, f"loss={best_loss}, lam_a={lam_anat}, lam_c={lam_cons}, avg_ep={np.mean(ep_list):.1f}, {time.time()-ts:.1f}s")

    # PART C1: Frequency-ordered Classifier Chain (LightGBM)
    print("\n=== Part C1: LGBM_ClassifierChain ===")
    ts = time.time()
    cc_oof, cc_val, cc_te = run_lgbm_classifier_chain(
        df_tr, df_va, df_te, cols_by_fold, labels, cv_splits, p2_params["LightGBM"], seed
    )
    record("LGBM_ClassifierChain", "PartC_MultiLabel", cc_oof, cc_val, cc_te, f"freq_desc_chain, inner_2fold_gkf, {time.time()-ts:.1f}s")

    # PART C2: Multi-Label Stacking Ensemble
    print("\n=== Part C2: MultiLabel_Stacking ===")
    ts = time.time()
    base_models = ["LightGBM", "XGBoost", "HistGradientBoosting", "CatBoost", "TabAMTL_Full", "LGBM_ClassifierChain"]
    st_oof, st_val, st_te, best_cs = run_multilabel_stacking(base_models, preds_dir, y_tr.astype(int), labels, cv_splits, seed)
    record("MultiLabel_Stacking", "PartC_MultiLabel", st_oof, st_val, st_te, f"base={len(base_models)}_models_logit_LR, {time.time()-ts:.1f}s")
    with open(models_dir / "stacking_meta_C.json", "w", encoding="utf-8") as f:
        json.dump({"base_models": base_models, "best_C_per_label": best_cs}, f, indent=2)

    res_df = pd.DataFrame(results).sort_values("oof_macro_ap", ascending=False)
    out_csv = tables_dir / "ml_v2_phase3_dl_multilabel_cv_val.csv"
    res_df.to_csv(out_csv, index=False)

    print(f"\nPhase 3 complete in {time.time() - t0:.1f}s")
    print(res_df[["model", "group", "oof_macro_auroc", "oof_macro_ap", "oof_macro_f1", "oof_macro_brier", "val_macro_auroc", "val_macro_ap", "val_macro_f1"]].to_string(index=False))
    print(f"Saved: {out_csv} (Test Fold 10 predictions saved silently, NOT evaluated).")


if __name__ == "__main__":
    main()
