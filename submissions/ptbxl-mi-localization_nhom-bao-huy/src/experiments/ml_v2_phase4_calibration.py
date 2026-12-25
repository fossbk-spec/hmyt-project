"""Phase 4: Post-Hoc Probability Calibration & Long-Tail Thresholding Comparison.

Fit strictly on OOF (Folds 1-8), evaluate strictly on Validation (Fold 9).
Apply calibration to Test (Fold 10) predictions silently for Phase 6 — NEVER evaluate Test here.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.ml_v2.data_cv import (
    evaluate_multilabel_probs,
    find_optimal_thresholds,
    load_cohort_and_splits,
    save_predictions_csv,
)
from src.utils import resolve_path, set_seed


def _to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_apply_platt(y_oof: np.ndarray, p_oof: np.ndarray, p_val: np.ndarray, p_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    c_oof = np.zeros_like(p_oof)
    c_val = np.zeros_like(p_val)
    c_te = np.zeros_like(p_te)
    for j in range(y_oof.shape[1]):
        l_oof = _to_logit(p_oof[:, j]).reshape(-1, 1)
        lr = LogisticRegression(C=1e3, solver="lbfgs")
        lr.fit(l_oof, y_oof[:, j])
        c_oof[:, j] = lr.predict_proba(l_oof)[:, 1]
        c_val[:, j] = lr.predict_proba(_to_logit(p_val[:, j]).reshape(-1, 1))[:, 1]
        c_te[:, j] = lr.predict_proba(_to_logit(p_te[:, j]).reshape(-1, 1))[:, 1]
    return c_oof, c_val, c_te


def fit_apply_isotonic(y_oof: np.ndarray, p_oof: np.ndarray, p_val: np.ndarray, p_te: np.ndarray, min_pos: int = 30) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    c_oof = np.zeros_like(p_oof)
    c_val = np.zeros_like(p_val)
    c_te = np.zeros_like(p_te)
    fallback_idx = []
    for j in range(y_oof.shape[1]):
        if int(y_oof[:, j].sum()) < min_pos:
            # Automatic fallback to Platt for ultra-rare labels
            l_oof = _to_logit(p_oof[:, j]).reshape(-1, 1)
            lr = LogisticRegression(C=1e3, solver="lbfgs")
            lr.fit(l_oof, y_oof[:, j])
            c_oof[:, j] = lr.predict_proba(l_oof)[:, 1]
            c_val[:, j] = lr.predict_proba(_to_logit(p_val[:, j]).reshape(-1, 1))[:, 1]
            c_te[:, j] = lr.predict_proba(_to_logit(p_te[:, j]).reshape(-1, 1))[:, 1]
            fallback_idx.append(str(j))
        else:
            iso = IsotonicRegression(y_min=1e-5, y_max=1.0 - 1e-5, out_of_bounds="clip")
            iso.fit(p_oof[:, j], y_oof[:, j])
            c_oof[:, j] = iso.predict(p_oof[:, j])
            c_val[:, j] = iso.predict(p_val[:, j])
            c_te[:, j] = iso.predict(p_te[:, j])
    return c_oof, c_val, c_te, fallback_idx


def fit_apply_temperature(y_oof: np.ndarray, p_oof: np.ndarray, p_val: np.ndarray, p_te: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    c_oof = np.zeros_like(p_oof)
    c_val = np.zeros_like(p_val)
    c_te = np.zeros_like(p_te)
    for j in range(y_oof.shape[1]):
        l_oof = _to_logit(p_oof[:, j])
        yt = y_oof[:, j]

        def nll(temp: float) -> float:
            q = np.clip(_sigmoid(l_oof / temp), 1e-7, 1.0 - 1e-7)
            return float(log_loss(yt, q))

        res = minimize_scalar(nll, bounds=(0.15, 10.0), method="bounded")
        t_opt = float(res.x)
        c_oof[:, j] = _sigmoid(l_oof / t_opt)
        c_val[:, j] = _sigmoid(_to_logit(p_val[:, j]) / t_opt)
        c_te[:, j] = _sigmoid(_to_logit(p_te[:, j]) / t_opt)
    return c_oof, c_val, c_te


def main() -> None:
    t0 = time.time()
    cfg, df_tr, df_va, df_te, labels, _f144, _fall = load_cohort_and_splits()
    set_seed(cfg["project"]["random_seed"])

    tables_dir = resolve_path(cfg, "tables_dir")
    models_dir = resolve_path(cfg, "models_dir") / "ml_v2"
    preds_dir = resolve_path(cfg, "predictions_dir") / "ml_v2"

    # Identify best single GBDT from Phase 2 (by OOF Macro-AP)
    p2_df = pd.read_csv(tables_dir / "ml_v2_phase2_gbdt_cv_val.csv").sort_values("oof_macro_ap", ascending=False)
    best_gbdt = str(p2_df.iloc[0]["model"])

    candidates = [best_gbdt, "TabAMTL_Full", "LGBM_ClassifierChain", "MultiLabel_Stacking"]
    # Also include second-best GBDT if distinct and strong
    if len(p2_df) > 1 and str(p2_df.iloc[1]["model"]) not in candidates:
        candidates.insert(1, str(p2_df.iloc[1]["model"]))

    print(f"Phase 4 calibrating candidates (OOF -> Val): {candidates}")

    y_tr = df_tr[labels].values
    y_va = df_va[labels].values

    rows = []
    locked_thresholds: Dict[str, Dict[str, Dict[str, float]]] = {}
    best_cal_per_model: Dict[str, str] = {}

    for model_name in candidates:
        p_oof = pd.read_csv(preds_dir / f"{model_name}_oof_predictions.csv")[[f"prob_{l}" for l in labels]].values
        p_val = pd.read_csv(preds_dir / f"{model_name}_val_predictions.csv")[[f"prob_{l}" for l in labels]].values
        p_te = pd.read_csv(preds_dir / f"{model_name}_test_predictions.csv")[[f"prob_{l}" for l in labels]].values

        c_platt = fit_apply_platt(y_tr, p_oof, p_val, p_te)
        c_iso_oof, c_iso_val, c_iso_te, iso_fb = fit_apply_isotonic(y_tr, p_oof, p_val, p_te, min_pos=30)
        c_temp = fit_apply_temperature(y_tr, p_oof, p_val, p_te)

        cal_methods = [
            ("Uncalibrated", p_oof, p_val, p_te, ""),
            ("Platt_Scaling", c_platt[0], c_platt[1], c_platt[2], ""),
            ("Isotonic_Regression", c_iso_oof, c_iso_val, c_iso_te, f"platt_fallback_idx={iso_fb}" if iso_fb else ""),
            ("Temperature_Scaling", c_temp[0], c_temp[1], c_temp[2], ""),
        ]

        locked_thresholds[model_name] = {}
        best_brier = 1e9
        best_cal_name = "Uncalibrated"
        best_val_p = p_val
        best_te_p = p_te

        for cal_name, co, cv, ct, note in cal_methods:
            t_oof = find_optimal_thresholds(y_tr, co, labels)
            t_val = find_optimal_thresholds(y_va, cv, labels)
            m_val_oof_t = evaluate_multilabel_probs(y_va, cv, labels, thresholds=t_oof)
            m_val_val_t = evaluate_multilabel_probs(y_va, cv, labels, thresholds=t_val)
            m_oof_oof_t = evaluate_multilabel_probs(y_tr, co, labels, thresholds=t_oof)

            rows.append({
                "model": model_name,
                "calibration": cal_name,
                "notes": note,
                "oof_macro_brier": m_oof_oof_t["macro_brier"],
                "oof_macro_ece": m_oof_oof_t["macro_ece"],
                "val_macro_auroc": m_val_oof_t["macro_auroc"],
                "val_macro_ap": m_val_oof_t["macro_ap"],
                "val_macro_brier": m_val_oof_t["macro_brier"],
                "val_macro_ece": m_val_oof_t["macro_ece"],
                "val_f1_oof_thresh": m_val_oof_t["macro_f1"],
                "val_f1_val_thresh": m_val_val_t["macro_f1"],
                "val_micro_f1_oof_thresh": m_val_oof_t["micro_f1"],
            })
            locked_thresholds[model_name][cal_name] = t_oof

            # Pick best calibration per model strictly by Validation Macro-Brier
            if m_val_oof_t["macro_brier"] < best_brier:
                best_brier = m_val_oof_t["macro_brier"]
                best_cal_name = cal_name
                best_val_p = cv
                best_te_p = ct

        best_cal_per_model[model_name] = best_cal_name
        # Save calibrated Val & Test predictions (Test saved silently, NOT evaluated)
        save_predictions_csv(preds_dir / f"{model_name}_calibrated_val_predictions.csv", df_va, labels, best_val_p)
        save_predictions_csv(preds_dir / f"{model_name}_calibrated_test_predictions.csv", df_te, labels, best_te_p)

    res_df = pd.DataFrame(rows)
    out_csv = tables_dir / "ml_v2_phase4_calibration_val.csv"
    res_df.to_csv(out_csv, index=False)

    with open(models_dir / "locked_oof_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(
            {"best_calibration_per_model": best_cal_per_model, "oof_thresholds": locked_thresholds},
            f,
            indent=2,
        )

    print(f"\nPhase 4 complete in {time.time() - t0:.1f}s")
    print(res_df[["model", "calibration", "val_macro_auroc", "val_macro_ap", "val_macro_brier", "val_macro_ece", "val_f1_oof_thresh", "val_f1_val_thresh"]].to_string(index=False))
    print(f"\nBest calibration per model (by Val Macro-Brier): {best_cal_per_model}")
    print(f"Saved: {out_csv} (Calibrated Test Fold 10 predictions saved silently, NOT evaluated).")


if __name__ == "__main__":
    main()
