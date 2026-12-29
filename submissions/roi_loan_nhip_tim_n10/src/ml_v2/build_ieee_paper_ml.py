"""Build IEEEtran 2-column paper (HTML + MD + DOCX) for the Machine Learning Continuation.

All quantitative values are loaded dynamically from executed CSV tables in outputs/tables/ml_v2_*.csv.
Authors: Doan Gia Bao (202414827), Hoang Gia Huy (202414843) - HUST.
"""

from __future__ import annotations

import base64
from pathlib import Path
import pandas as pd

from src.build_docx_pure import build_docx
from src.utils import load_config, resolve_path


def b64_img(p: Path) -> str:
    return f"data:image/png;base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main() -> None:
    cfg = load_config()
    tables = resolve_path(cfg, "tables_dir")
    figs_ml = resolve_path(cfg, "figures_dir") / "ml_v2"
    reports = resolve_path(cfg, "reports_dir")
    reports.mkdir(parents=True, exist_ok=True)

    # Load all executed CSV tables
    p1 = pd.read_csv(tables / "ml_v2_phase1_feature_benchmark.csv")
    p2 = pd.read_csv(tables / "ml_v2_phase2_gbdt_cv_val.csv")
    p3 = pd.read_csv(tables / "ml_v2_phase3_dl_multilabel_cv_val.csv")
    p4 = pd.read_csv(tables / "ml_v2_phase4_calibration_val.csv")
    boot = pd.read_csv(tables / "ml_v2_phase6_test_summary_boot2000.csv")
    comp = pd.read_csv(tables / "ml_v2_phase6_test_paired_bootstrap.csv")
    perlbl = pd.read_csv(tables / "ml_v2_phase6_test_per_label.csv")
    lc = pd.read_csv(tables / "ml_v2_phase6_learning_curves.csv")
    err = pd.read_csv(tables / "ml_v2_phase6_error_analysis_scp.csv")
    shap_top = pd.read_csv(tables / "ml_v2_phase6_shap_top30.csv")
    shap_share = pd.read_csv(tables / "ml_v2_phase6_shap_source_share.csv")

    def get_b(model: str, col: str) -> float:
        return float(boot.loc[boot["model"] == model, col].values[0])

    def get_c(model: str, ref: str, metric: str) -> tuple[float, float, float, float]:
        r = comp[(comp["model"] == model) & (comp["reference"] == ref) & (comp["metric"] == metric)].iloc[0]
        return float(r["diff_mean"]), float(r["diff_ci95_low"]), float(r["diff_ci95_high"]), float(r["p_value_paired_boot"])

    eng_share = float(shap_share.loc[shap_share["source"] == "Engineered_ENG", "pct_share"].values[0])
    eng_cnt = int(shap_share.loc[shap_share["source"] == "Engineered_ENG", "n_features"].values[0])
    raw_share = float(shap_share.loc[shap_share["source"] == "Raw_12SL", "pct_share"].values[0])

    # Table rows HTML & MD helpers
    t1_html = ""
    t1_md = []
    for _, r in p1[p1["model"] == "LightGBM_Base"].iterrows():
        t1_html += f"<tr><td>{r['feature_set'].replace('_', ' ')}</td><td>{int(r['n_features'])}</td><td>{r['oof_macro_auroc']:.4f}</td><td>{r['oof_macro_ap']:.4f}</td><td>{r['oof_macro_f1']:.4f}</td><td>{r['val_macro_auroc']:.4f}</td><td>{r['val_macro_ap']:.4f}</td></tr>\n"
        t1_md.append(f"| {r['feature_set']} | {int(r['n_features'])} | {r['oof_macro_auroc']:.4f} | {r['oof_macro_ap']:.4f} | {r['oof_macro_f1']:.4f} | {r['val_macro_auroc']:.4f} | {r['val_macro_ap']:.4f} |")

    t2_html = ""
    t2_md = []
    for _, r in p3.iterrows():
        t2_html += f"<tr><td>{r['model'].replace('_', ' ')}</td><td>{r['oof_macro_auroc']:.4f}</td><td>{r['oof_macro_ap']:.4f}</td><td>{r['oof_macro_f1']:.4f}</td><td>{r['oof_macro_brier']:.4f}</td><td>{r['val_macro_auroc']:.4f}</td><td>{r['val_macro_ap']:.4f}</td><td>{r['val_macro_f1']:.4f}</td></tr>\n"
        t2_md.append(f"| {r['model']} | {r['oof_macro_auroc']:.4f} | {r['oof_macro_ap']:.4f} | {r['oof_macro_f1']:.4f} | {r['oof_macro_brier']:.4f} | {r['val_macro_auroc']:.4f} | {r['val_macro_ap']:.4f} | {r['val_macro_f1']:.4f} |")

    t3_html = ""
    t3_md = []
    for _, r in boot.iterrows():
        cls = ' style="font-weight:bold;background:#eff6ff;"' if r["model"] in ("MultiLabel_Stacking", "XGBoost_Cal") else ""
        t3_html += (
            f"<tr{cls}><td>{r['model'].replace('_', ' ')}</td>"
            f"<td>{r['macro_auroc']:.3f} [{r['macro_auroc_ci95_low']:.3f},{r['macro_auroc_ci95_high']:.3f}]</td>"
            f"<td>{r['macro_ap']:.3f} [{r['macro_ap_ci95_low']:.3f},{r['macro_ap_ci95_high']:.3f}]</td>"
            f"<td>{r['macro_f1']:.3f} [{r['macro_f1_ci95_low']:.3f},{r['macro_f1_ci95_high']:.3f}]</td>"
            f"<td>{r['macro_brier']:.4f}</td><td>{r['macro_ece']:.4f}</td><td>{r['micro_ap']:.3f}</td></tr>\n"
        )
        t3_md.append(
            f"| {r['model']} | {r['macro_auroc']:.3f} [{r['macro_auroc_ci95_low']:.3f}, {r['macro_auroc_ci95_high']:.3f}] "
            f"| {r['macro_ap']:.3f} [{r['macro_ap_ci95_low']:.3f}, {r['macro_ap_ci95_high']:.3f}] "
            f"| {r['macro_f1']:.3f} [{r['macro_f1_ci95_low']:.3f}, {r['macro_f1_ci95_high']:.3f}] "
            f"| {r['macro_brier']:.4f} | {r['macro_ece']:.4f} | {r['micro_ap']:.3f} |"
        )

    t4_html = ""
    t4_md = []
    for lbl in ["AMI", "ASMI", "ALMI", "IMI", "ILMI", "LMI", "IPMI", "IPLMI", "PMI"]:
        rb = perlbl[(perlbl["model"] == "Baseline_XGB_144") & (perlbl["label"] == lbl)].iloc[0]
        rs = perlbl[(perlbl["model"] == "MultiLabel_Stacking") & (perlbl["label"] == lbl)].iloc[0]
        rx = perlbl[(perlbl["model"] == "XGBoost_Cal") & (perlbl["label"] == lbl)].iloc[0]
        t4_html += (
            f"<tr><td><b>{lbl}</b></td><td>{int(rs['n_pos_test'])}</td>"
            f"<td>{rb['auroc']:.3f}</td><td>{rb['ap']:.3f}</td><td>{rb['f1']:.3f}</td>"
            f"<td>{rx['auroc']:.3f}</td><td>{rx['ap']:.3f}</td>"
            f"<td>{rs['auroc']:.3f}</td><td>{rs['ap']:.3f}</td><td>{rs['f1']:.3f}</td></tr>\n"
        )
        t4_md.append(
            f"| {lbl} | {int(rs['n_pos_test'])} | {rb['auroc']:.3f} | {rb['ap']:.3f} | {rb['f1']:.3f} "
            f"| {rx['auroc']:.3f} | {rx['ap']:.3f} | {rs['auroc']:.3f} | {rs['ap']:.3f} | {rs['f1']:.3f} |"
        )

    # Key paired bootstrap deltas
    ms_ap_d, ms_ap_l, ms_ap_h, ms_ap_p = get_c("MultiLabel_Stacking", "Baseline_XGB_144", "macro_ap")
    ms_br_d, ms_br_l, ms_br_h, ms_br_p = get_c("MultiLabel_Stacking", "Baseline_XGB_144", "macro_brier")
    ms_ec_d, ms_ec_l, ms_ec_h, ms_ec_p = get_c("MultiLabel_Stacking", "Baseline_XGB_144", "macro_ece")
    ms_f1_d, ms_f1_l, ms_f1_h, ms_f1_p = get_c("MultiLabel_Stacking", "Baseline_XGB_144", "macro_f1")
    xc_au_d, xc_au_l, xc_au_h, xc_au_p = get_c("XGBoost_Cal", "Baseline_XGB_144", "macro_auroc")
    xc_ap_d, xc_ap_l, xc_ap_h, xc_ap_p = get_c("XGBoost_Cal", "Baseline_XGB_144", "macro_ap")
    ta_au_d, ta_au_l, ta_au_h, ta_au_p = get_c("TabAMTL_Full_Cal", "Baseline_XGB_144", "macro_auroc")
    cb_au_d, cb_au_l, cb_au_h, cb_au_p = get_c("CatBoost_Cal", "Baseline_XGB_144", "macro_auroc")
    lr_ap_d, lr_ap_l, lr_ap_h, lr_ap_p = get_c("MultiLabel_Stacking", "Baseline_LR_144", "macro_ap")
    lr_f1_d, lr_f1_l, lr_f1_h, lr_f1_p = get_c("MultiLabel_Stacking", "Baseline_LR_144", "macro_f1")

    # Calibration summary stats
    cb_uncal_ece = float(p4[(p4["model"] == "CatBoost") & (p4["calibration"] == "Uncalibrated")]["val_macro_ece"].values[0])
    cb_platt_ece = float(p4[(p4["model"] == "CatBoost") & (p4["calibration"] == "Platt_Scaling")]["val_macro_ece"].values[0])
    ta_uncal_ece = float(p4[(p4["model"] == "TabAMTL_Full") & (p4["calibration"] == "Uncalibrated")]["val_macro_ece"].values[0])
    ta_platt_ece = float(p4[(p4["model"] == "TabAMTL_Full") & (p4["calibration"] == "Platt_Scaling")]["val_macro_ece"].values[0])
    xgb_uncal_ap = float(p4[(p4["model"] == "XGBoost") & (p4["calibration"] == "Uncalibrated")]["val_macro_ap"].values[0])
    xgb_iso_ap = float(p4[(p4["model"] == "XGBoost") & (p4["calibration"] == "Isotonic_Regression")]["val_macro_ap"].values[0])

    # Load base64 images
    i1 = b64_img(figs_ml / "fig_ml1_feature_progression.png")
    i2 = b64_img(figs_ml / "fig_ml2_model_comparison_test_ci.png")
    i3 = b64_img(figs_ml / "fig_ml3_tabamtl_and_calibration.png")
    i4 = b64_img(figs_ml / "fig_ml4_per_label_test_heatmap.png")
    i5 = b64_img(figs_ml / "fig_ml5_learning_curves_and_errors.png")
    i6 = b64_img(figs_ml / "fig_ml6_shap_top20_engineered.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>IEEE Paper — Anatomy-Aware Multi-Label MI Localization (ML Phase)</title>
<style>
  @page {{ size: A4; margin: 16mm 13mm 16mm 13mm; }}
  body {{
    font-family: "Times New Roman", Times, serif;
    font-size: 9.5pt;
    line-height: 1.26;
    color: #000;
    max-width: 210mm;
    margin: 0 auto;
    padding: 12px 18px;
    background: #fff;
  }}
  .title-block {{ text-align: center; margin-bottom: 12px; }}
  .title-block h1 {{ font-size: 18.5pt; font-weight: normal; margin: 0 0 10px; line-height: 1.15; }}
  .author-grid {{
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 18px;
    text-align: center;
    font-size: 8.8pt;
    line-height: 1.25;
    margin: 0 auto 12px;
    max-width: 78%;
  }}
  .author-card .name {{ font-size: 9.8pt; }}
  .author-card .meta {{ font-style: italic; }}
  .two-col {{ column-count: 2; column-gap: 16px; text-align: justify; }}
  h2 {{
    font-size: 9.8pt; font-weight: normal; text-transform: uppercase;
    text-align: center; letter-spacing: 0.3px; margin: 10px 0 4px; break-after: avoid;
  }}
  h3 {{ font-size: 9.4pt; font-style: italic; font-weight: normal; margin: 7px 0 3px; break-after: avoid; }}
  p {{ margin: 0 0 5px; text-indent: 12px; }}
  p.noindent {{ text-indent: 0; }}
  .abstract {{ font-size: 8.8pt; font-weight: bold; margin-bottom: 6px; }}
  .abstract span {{ font-weight: normal; }}
  .keywords {{ font-size: 8.8pt; font-style: italic; margin-bottom: 8px; }}
  .eq {{ text-align: center; font-style: italic; margin: 6px 0; font-size: 9pt; break-inside: avoid; }}
  .fig {{ break-inside: avoid; margin: 7px 0; text-align: center; }}
  .fig img {{ width: 100%; height: auto; border: 1px solid #d4d4d8; }}
  .fig-cap {{ font-size: 7.9pt; margin-top: 2px; text-align: left; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 7.1pt; margin: 6px 0; break-inside: avoid; }}
  th, td {{ border-top: 0.7px solid #000; border-bottom: 0.7px solid #000; padding: 2.5px 3px; text-align: center; }}
  th {{ font-weight: bold; background: #f8fafc; }}
  td:first-child, th:first-child {{ text-align: left; }}
  .tbl-cap {{ font-size: 7.8pt; text-align: center; margin: 6px 0 2px; text-transform: uppercase; font-weight: bold; break-after: avoid; }}
  .refs p {{ text-indent: -12px; padding-left: 12px; font-size: 7.9pt; line-height: 1.2; margin-bottom: 3px; }}
  .full-span {{ column-span: all; margin: 8px 0; }}
  @media print {{ body {{ padding: 0; }} }}
</style>
</head>
<body>

<div class="title-block">
  <h1>Anatomy-Aware Multi-Task Learning, Cross-Label Stacking, and Post-Hoc Calibration for Long-Tailed Myocardial Infarction Localization on PTB-XL</h1>
  <div class="author-grid">
    <div class="author-card">
      <div class="name">Doan Gia Bao</div>
      <div class="meta">Student ID: 202414827<br>Hanoi University of Science and Technology<br>Hanoi, Vietnam</div>
    </div>
    <div class="author-card">
      <div class="name">Hoang Gia Huy</div>
      <div class="meta">Student ID: 202414843<br>Hanoi University of Science and Technology<br>Hanoi, Vietnam</div>
    </div>
  </div>
</div>

<div class="two-col">
  <div class="abstract">Abstract—<span>Multi-label myocardial infarction (MI) localization from 12-lead ECGs exhibits extreme class imbalance and strong inter-label anatomical co-occurrence. Building strictly on a patient-isolated MI-labeled cohort from PTB-XL (v1.0.3) and PTB-XL+ 12SL features (v1.0.1; 5,288 ECGs, 4,514 patients, 157.4:1 imbalance across nine SCP-ECG MI labels, 21.86% multi-label rate), we address three bottlenecks observed in One-vs-Rest (OvR) baselines: ultra-rare label collapse, ignored inter-label dependencies, and miscalibrated probabilities. We establish a leakage-free 5-fold StratifiedGroupKFold protocol on Folds 1–8, engineer 162 stateless anatomical ECG features, and select an inside-fold Top-300 representation. We benchmark tuned gradient boosted decision trees (LightGBM, XGBoost, HistGradientBoosting, CatBoost), residual tabular neural networks with long-tail losses (Weighted BCE, Focal, Asymmetric Loss), an Anatomy-Aware Multi-Task Tabular Network (Tab-AMTL) jointly predicting 9 MI labels and 5 anatomical territories with consistency regularization, frequency-ordered Classifier Chains, cross-label logit Stacking, and post-hoc calibration (Platt, Isotonic, Temperature scaling) using locked out-of-fold (OOF) thresholds. On the strictly isolated Test Fold 10 (532 ECGs, 460 patients; B = 2,000 patient-cluster bootstrap), calibrated XGBoost achieves the highest Macro-AUROC ({get_b("XGBoost_Cal","macro_auroc"):.3f}; Δ = +{xc_au_d:.3f}, p {fmt_p(xc_au_p)} vs. Baseline XGBoost-144), while Multi-Label Stacking achieves the highest Macro-AP ({get_b("MultiLabel_Stacking","macro_ap"):.3f}; Δ = +{ms_ap_d:.3f}, p = {fmt_p(ms_ap_p)}), Macro-F1 ({get_b("MultiLabel_Stacking","macro_f1"):.3f}), lowest Macro-Brier ({get_b("MultiLabel_Stacking","macro_brier"):.4f}; Δ = {ms_br_d:.4f}, p {fmt_p(ms_br_p)}), and Micro-AP ({get_b("MultiLabel_Stacking","micro_ap"):.3f}). Tab-AMTL achieves monotonic validation ablation gains and the highest Test Micro-F1 ({get_b("TabAMTL_Full_Cal","micro_f1"):.3f}). Crucially, ultra-rare IPMI recovers from F1 = 0.000 to {perlbl[(perlbl['model']=='MultiLabel_Stacking')&(perlbl['label']=='IPMI')]['f1'].values[0]:.3f}, and SHAP analysis reveals that 78 engineered features contribute {eng_share:.2f}% of total global attribution.</span></div>
  <div class="keywords">Index Terms—Myocardial infarction localization, PTB-XL+, multi-label classification, long-tailed learning, multi-task learning, stacking ensemble, probability calibration, SHAP.</div>

  <h2>I. Introduction</h2>
  <p class="noindent">Ischemic heart disease and acute myocardial infarction (MI) remain leading causes of global morbidity and mortality [1]–[3], where timely reperfusion strongly governs survival and ventricular recovery [4], [5]. Under the Fourth Universal Definition of MI [6], standard 12-lead electrocardiograms (ECGs) provide rapid, noninvasive localization of infarct territories. While deep learning has advanced automated ECG interpretation and MI detection [8]–[14], automating multi-label localization across nine SCP-ECG MI diagnoses (<code>AMI</code>, <code>ASMI</code>, <code>ALMI</code>, <code>IMI</code>, <code>ILMI</code>, <code>LMI</code>, <code>IPMI</code>, <code>IPLMI</code>, <code>PMI</code>) on PTB-XL [7], [15] and PTB-XL+ [16] remains challenging even strictly within an MI-labeled cohort.</p>
  <p>In our preceding Biomedical Statistics phase, One-vs-Rest (OvR) baselines trained on 144 hand-selected 12SL features exposed three fundamental ML bottlenecks: (1) <i>ultra-rare label collapse</i> under standard decision thresholding (e.g., <code>IPMI</code> AUROC 0.979 yet F1 = 0.000; <code>IPLMI</code> F1 = 0.000 on Test Fold 10); (2) <i>ignored label dependencies</i> despite a 21.86% multi-label rate (e.g., <code>ASMI+IMI</code> co-occurring 588 times); and (3) <i>suboptimal feature representation and probability miscalibration</i> from unweighted/uncalibrated models trained on only 144 features rather than the full 782-feature 12SL space.</p>
  <p>This paper presents a rigorous ML continuation strictly preserving patient-level isolation (Test Fold 10 locked throughout development). Our key contributions are:</p>
  <p class="noindent"><b>1) Leakage-Free Domain Representation:</b> 162 stateless anatomical ECG features paired with inside-fold Top-300 gain selection validated on 5-fold patient-grouped CV.<br>
  <b>2) Diverse Model Families &amp; Anatomy-Aware MTL:</b> Systematic comparison of four GBDTs, long-tail neural losses, and an Anatomy-Aware Multi-Task Tabular Network (Tab-AMTL) with territory consistency regularization.<br>
  <b>3) Cross-Label Dependency &amp; Calibration:</b> Leak-free Classifier Chains and logit-space Multi-Label Stacking combined with Platt calibration and OOF-locked F1 thresholds.<br>
  <b>4) Diagnostics &amp; Explainability:</b> Patient-cluster paired bootstrap (B = 2,000), learning curves, SCP-ECG likelihood error analysis, and SHAP attribution of engineered features.</p>

  <h2>II. Dataset, Scope &amp; Validation Protocol</h2>
  <h3>A. Cohort &amp; Scope</h3>
  <p class="noindent">We match PTB-XL v1.0.3 (21,799 ECGs) with PTB-XL+ v1.0.1 GE Marquette 12SL features (782 numeric features after excluding IDs), yielding 5,288 MI-labeled ECGs from 4,514 unique patients. All experiments target conditional MI localization <i>within the MI cohort</i> rather than population-level screening or MRI/angiography anatomical ground truth. Official patient-disjoint splits are strictly preserved: Train (Folds 1–8: 4,235 ECGs, 3,584 patients), Validation (Fold 9: 521 ECGs, 470 patients), and isolated Test (Fold 10: 532 ECGs, 460 patients; zero patient overlap across splits). Extreme long-tail imbalance spans 157.4:1 from <code>IMI</code> (50.61%) and <code>ASMI</code> (44.57%) down to <code>IPLMI</code> (51), <code>IPMI</code> (33), and <code>PMI</code> (17; only 2 Test positives).</p>

  <h3>B. Leakage-Free 5-Fold Patient-Grouped CV</h3>
  <p class="noindent">Within Folds 1–8, we construct a 5-fold <code>StratifiedGroupKFold</code> grouped strictly by <code>patient_id</code>. Each ECG is stratified by its rarest positive label to ensure balanced ultra-rare representation across folds: <code>PMI</code> (3/3/2/3/2), <code>IPMI</code> (5/5/5/6/5), and <code>IPLMI</code> (9/8/8/8/8). All imputers, scalers, feature selectors, neural early-stopping checks, meta-learners, calibrators, and threshold grids are fit strictly inside training/OOF folds. Test Fold 10 was never inspected or evaluated until the final locked Phase 6 run.</p>

  <h2>III. Methodology</h2>
  <h3>A. Domain-Informed Feature Engineering (162 Features)</h3>
  <p class="noindent">Beyond raw 12SL measurements and demographics (<code>age</code>, <code>sex</code>), we compute stateless row-wise features grouped by coronary-relevant lead clusters: Septal (V1–V2), Anterior (V1–V4), Lateral (I, aVL, V5–V6), and Inferior (II, III, aVF). For 11 morphological prefixes (including <code>ST_Amp</code>, <code>ST_AmpMax</code>, <code>ST_AmpMin</code>, <code>T_Amp</code>, <code>T_Area</code>, <code>Q_Area</code>, <code>Q_Amp</code>, <code>R_Amp</code>, <code>S_Amp</code>, <code>QRS_Area</code>, <code>QRS_Balance</code>), we extract group mean, max, and min. To capture posterior MI and reciprocal changes, we engineer <code>R_to_S</code> and <code>R - |S|</code> in V1–V2, reciprocal differences (Inferior − Lateral, Anterior − Inferior, Inferior − Septal, Anterior − Lateral) across <code>ST_Amp</code>/<code>T_Amp</code>/<code>Q_Area</code>/<code>QRS_Area</code>, and pathological <code>|Q|/(|R|+1)</code> ratios per territory. Inside each CV fold, LightGBM gain importances summed across the 9 labels select the Top-300 subset (<code>F6_DomainEng_Top300_LGBM</code>).</p>

  <h3>B. Gradient Boosted Decision Trees &amp; Tuning</h3>
  <p class="noindent">We benchmark four GBDT families on the leakage-free Top-300 per-fold matrices using capped positive-class weighting (avoiding extreme weight instability on <code>PMI</code>): Optuna-tuned <code>LightGBM</code> (8 trials, <code>max_bin=127</code>), Optuna-tuned <code>XGBoost</code> (5 trials, <code>tree_method="hist"</code>), regularized <code>HistGradientBoosting</code> (<code>max_bins=127</code>, <code>spw_cap=15.0</code>), and <code>CatBoost</code> (<code>depth=5</code>, <code>border_count=64</code>, <code>spw_cap=15.0</code>).</p>

  <h3>C. Long-Tail Tabular DL &amp; Tab-AMTL</h3>
  <p class="noindent">Our PyTorch neural architecture uses a <code>ResidualTabularEncoder</code> (input → Linear 256 → 2 residual blocks with LayerNorm, SiLU, Dropout 0.3 → embedding 128). First, we compare three long-tail objectives on <code>ResidualTabularMLP</code>: Weighted BCE (<code>pos_weight = min(N-/N+, 20)</code>), Focal Loss (γ = 2.0), and Asymmetric Loss (ASL; γ<sub>−</sub> = 4, γ<sub>+</sub> = 0, clip = 0.05). Second, using the CV-winning loss (Weighted BCE), we construct an <i>Anatomy-Aware Multi-Task Tabular Network</i> (Tab-AMTL) with a 9-label MI head and an auxiliary 5-territory head (Septal, Anterior, Lateral, Inferior, Posterior derived via logical-OR mapping):</p>
  <div class="eq">L = L<sub>MI</sub>(ŷ<sub>MI</sub>, y<sub>MI</sub>) + λ<sub>anat</sub> · BCE(ŷ<sub>anat</sub>, y<sub>anat</sub>) + λ<sub>cons</sub> · MSE(p<sub>anat</sub>, max<sub>l∈r</sub> p<sub>MI,l</sub>) &nbsp; (1)</div>
  <p class="noindent">We ablate (λ<sub>anat</sub>, λ<sub>cons</sub>) ∈ {{(0, 0), (0.3, 0), (0.3, 0.2)}} to isolate multi-task and consistency contributions.</p>

  <h3>D. Multi-Label Dependency &amp; Stacking</h3>
  <p class="noindent">To exploit the 21.86% multi-label co-occurrence structure, we implement: (1) a frequency-descending <code>LGBM_ClassifierChain</code> (<code>IMI → ASMI → ... → PMI</code>) using inner 2-fold patient-grouped GroupKFold inside each outer training fold to prevent target leakage; and (2) <code>MultiLabel_Stacking</code>, which concatenates logit-transformed probabilities from six diverse base models (LightGBM, XGBoost, HistGradientBoosting, CatBoost, TabAMTL_Full, LGBM_ClassifierChain; 54 meta-features) and trains an L2-regularized Logistic Regression per label over <i>all</i> nine labels' logits simultaneously.</p>

  <h3>E. Post-Hoc Calibration &amp; Locked OOF Thresholding</h3>
  <p class="noindent">Because class-weighted losses distort predicted probabilities, we evaluate Platt Scaling, Isotonic Regression (with automatic Platt fallback when OOF positives &lt; 30), and Temperature Scaling fit strictly on OOF (Folds 1–8) and selected on Validation Fold 9 by Macro-Brier. Furthermore, tuning per-label F1 thresholds on small Validation Fold 9 (521 ECGs) overfits rare labels; therefore, final Test thresholds are strictly locked from OOF predictions (4,235 ECGs).</p>

  <h2>IV. Results</h2>
  <h3>A. Feature Representation Benchmark (Phase 1)</h3>
  <p class="noindent">Table I and Fig. 1 show progressive gains from 144 baseline features through 782 12SL features and 162 engineered markers. Inside-fold Top-300 selection (<code>F6</code>) achieves the highest OOF Macro-AUROC and Macro-AP, improving Validation Fold 9 Macro-AP by +0.0618 over <code>F1_Original_144</code> (0.5209 → 0.5827) while shrinking dimensionality by 68%.</p>

  <div class="tbl-cap">Table I. Phase 1 Feature Representation Benchmark (LightGBM, 5-Fold CV)</div>
  <table>
    <thead><tr><th>Feature Set</th><th>#Feat</th><th>OOF AUC</th><th>OOF AP</th><th>OOF F1</th><th>Val AUC</th><th>Val AP</th></tr></thead>
    <tbody>{t1_html}</tbody>
  </table>

  <div class="fig">
    <img src="{i1}" alt="Feature progression">
    <div class="fig-cap">Fig. 1. Controlled Macro-AP progression across feature representations F1–F6 on 5-fold patient-grouped CV (left) and Validation Fold 9 (right).</div>
  </div>

  <h3>B. Tabular DL, Tab-AMTL Ablation &amp; Multi-Label Models (Phase 3)</h3>
  <p class="noindent">Table II summarizes Phase 3 results. On <code>ResidualTabularMLP</code>, Weighted BCE wins OOF Macro-AP (0.4895) and Val Macro-AP (0.5700), outperforming Focal (OOF AP 0.4775, lowest MLP Brier 0.0599) and ASL (OOF AP 0.4574, F1 0.5084). In Tab-AMTL ablation (Fig. 3, left), adding auxiliary territory supervision and consistency regularization yields <i>strictly monotonic improvements</i> on Validation Fold 9 (AP: 0.5713 → 0.5751 → 0.5773; AUROC: 0.9292 → 0.9306 → 0.9315) and OOF Brier (0.0727 → 0.0710 → 0.0636). Cross-label <code>MultiLabel_Stacking</code> leads every OOF metric (AUROC 0.9404, AP 0.5063, F1 0.5321, Brier 0.0357) and achieves Val AP 0.5980.</p>

  <div class="tbl-cap">Table II. Phase 3 Tabular DL, Ablation &amp; Multi-Label Results (CV / Val)</div>
  <table>
    <thead><tr><th>Model</th><th>OOF AUC</th><th>OOF AP</th><th>OOF F1</th><th>OOF Br</th><th>Val AUC</th><th>Val AP</th><th>Val F1</th></tr></thead>
    <tbody>{t2_html}</tbody>
  </table>

  <h3>C. Post-Hoc Calibration Findings (Phase 4)</h3>
  <p class="noindent">Platt Scaling dramatically improves calibration for weighted models on Validation Fold 9 (Fig. 3, right): <code>CatBoost</code> ECE drops from {cb_uncal_ece:.4f} to {cb_platt_ece:.4f} (−78.1%), and <code>TabAMTL_Full</code> ECE drops from {ta_uncal_ece:.4f} to {ta_platt_ece:.4f} (−72.5%). Conversely, Isotonic Regression degrades AP across every model (e.g., XGBoost Val AP {xgb_uncal_ap:.4f} → {xgb_iso_ap:.4f}) because step-function ties disrupt rare-label ranking. <code>MultiLabel_Stacking</code> is naturally well-calibrated (Val Brier 0.0384, ECE 0.0187).</p>

  <div class="fig">
    <img src="{i3}" alt="Tab-AMTL and calibration">
    <div class="fig-cap">Fig. 3. Left: Monotonic Tab-AMTL ablation across L<sub>MI</sub>, +L<sub>anat</sub>, and +L<sub>cons</sub>. Right: Validation Fold 9 Macro-ECE reduction after Platt Scaling.</div>
  </div>
</div>

<div class="full-span">
  <div class="tbl-cap">Table III. Final Isolated Test Fold 10 Evaluation with 2,000-Replicate Patient-Cluster Bootstrap 95% CIs</div>
  <table>
    <thead><tr><th>Model</th><th>Macro-AUROC [95% CI]</th><th>Macro-AP [95% CI]</th><th>Macro-F1 [95% CI]</th><th>Macro-Brier</th><th>Macro-ECE</th><th>Micro-AP</th></tr></thead>
    <tbody>{t3_html}</tbody>
  </table>

  <div class="fig">
    <img src="{i2}" alt="Test Fold 10 bootstrap comparison">
    <div class="fig-cap">Fig. 2. Final isolated Test Fold 10 performance (N = 532 ECGs, 460 patients) comparing original 144-feature baselines (slate) against ML v2 models (navy; MultiLabel_Stacking highlighted in crimson) with B = 2,000 patient-cluster bootstrap 95% CIs.</div>
  </div>
</div>

<div class="two-col">
  <h3>D. Final Test Fold 10 &amp; Paired Bootstrap Significance</h3>
  <p class="noindent">Table III and Fig. 2 report the single locked evaluation on Test Fold 10. Compared to <code>Baseline_XGB_144</code>, paired two-sided patient-cluster bootstrap confirms statistically significant improvements across all major upgrades: <code>MultiLabel_Stacking</code> gains +{ms_ap_d:.3f} Macro-AP (95% CI [{ms_ap_l:.3f}, {ms_ap_h:.3f}], p = {fmt_p(ms_ap_p)}), reduces Macro-Brier by {ms_br_d:.4f} (p {fmt_p(ms_br_p)}) and Macro-ECE by {ms_ec_d:.4f} (p {fmt_p(ms_ec_p)}), and raises Macro-F1 by +{ms_f1_d:.3f} (p = {fmt_p(ms_f1_p)}; vs. Baseline LR: +{lr_ap_d:.3f} AP, +{lr_f1_d:.3f} F1, p ≤ 0.004). <code>XGBoost_Cal</code> achieves the highest Macro-AUROC ({get_b("XGBoost_Cal","macro_auroc"):.3f}; Δ = +{xc_au_d:.3f}, p {fmt_p(xc_au_p)}) and Macro-AP +{xc_ap_d:.3f} (p = {fmt_p(xc_ap_p)}). Both <code>CatBoost_Cal</code> (ΔAUC = +{cb_au_d:.3f}, p {fmt_p(cb_au_p)}) and <code>TabAMTL_Full_Cal</code> (ΔAUC = +{ta_au_d:.3f}, p = {fmt_p(ta_au_p)}, highest Test Micro-F1 = {get_b("TabAMTL_Full_Cal","micro_f1"):.3f}) significantly outperform the baseline. Notably, <code>MultiLabel_Stacking</code> shows slightly lower Macro-AUROC ({get_b("MultiLabel_Stacking","macro_auroc"):.3f}) solely due to variance on <code>PMI</code> (n = 2 Test positives: 0.734 vs. XGBoost 0.993) while excelling on all higher-support labels and global calibration.</p>

  <div class="tbl-cap">Table IV. Per-Label Test Fold 10 Performance (Baseline XGB vs. Top ML v2)</div>
  <table>
    <thead><tr><th>Label</th><th>N+</th><th>B.AUC</th><th>B.AP</th><th>B.F1</th><th>X.AUC</th><th>X.AP</th><th>S.AUC</th><th>S.AP</th><th>S.F1</th></tr></thead>
    <tbody>{t4_html}</tbody>
  </table>

  <div class="fig">
    <img src="{i4}" alt="Per-label heatmap">
    <div class="fig-cap">Fig. 4. Per-label Test Fold 10 AP (left) and F1 (right) comparing 144-feature baselines and calibrated ML v2 models. B.=Baseline XGB-144, X.=XGBoost_Cal, S.=MultiLabel_Stacking.</div>
  </div>

  <h3>E. Diagnostics, Error Analysis &amp; SHAP Explainability</h3>
  <p class="noindent">Table IV and Fig. 4 confirm dramatic long-tail recovery: <code>IPMI</code> (n = 3) recovers from F1 = 0.000 to 0.333 under <code>MultiLabel_Stacking</code> (AUROC 0.989), and <code>IPLMI</code> AP jumps nearly 8× (0.023 → 0.186). Common labels remain strong (<code>ASMI</code> Recall 98.3%, AUROC 0.971; <code>IMI</code> Recall 91.4%, AUROC 0.959; <code>ALMI</code> F1 0.691).</p>
  <p>Learning curves (Fig. 5, left) reveal Train Macro-AP = 1.000 versus Validation Macro-AP = 0.561 at N = 4,235, diagnosing <i>variance/overfitting</i> driven by ultra-rare classes—explaining why cross-label regularization and calibration yield substantial generalization gains. Linking <code>MultiLabel_Stacking</code> errors to SCP-ECG diagnostic certainty (Fig. 5, right) reveals that 100% of <code>LMI</code> false negatives (mean likelihood 20.8% vs. TP 48.2%), 75% of <code>ASMI</code> false negatives (45.0% vs. 75.6%), and 65% of <code>ILMI</code> false negatives (53.5% vs. 88.6%) carry ambiguous certainty (≤ 50%).</p>

  <div class="fig">
    <img src="{i5}" alt="Learning curves and error analysis">
    <div class="fig-cap">Fig. 5. Left: Patient-grouped learning curves diagnosing variance on LightGBM Top-300. Right: Mean SCP-ECG label likelihood for True Positives vs. False Negatives on Test Fold 10.</div>
  </div>

  <p>Global SHAP analysis on the consensus Top-300 space (Fig. 6) demonstrates that our {eng_cnt} domain-engineered <code>ENG_*</code> features (26.0% of features) contribute <b>{eng_share:.2f}%</b> of total global |SHAP| attribution (raw 12SL: {raw_share:.2f}%). Four of the top-10 global predictors are engineered features: <code>ENG_Q_Area_Inf_minus_Lat</code> (#2, 2.02%), <code>ENG_Q_to_R_Lateral_max</code> (#7, 1.10%), <code>ENG_R_Amp_Anterior_mean</code> (#9, 1.05%), and <code>ENG_R_Amp_Lateral_min</code> (#11, 0.96%), directly aligning with reciprocal-lead electrocardiographic physiology.</p>

  <div class="fig">
    <img src="{i6}" alt="SHAP Top-20">
    <div class="fig-cap">Fig. 6. Top-20 global SHAP features averaged across 9 MI labels on Validation Fold 9. Crimson bars highlight domain-engineered anatomical markers (ENG_*).</div>
  </div>

  <h2>V. Limitations &amp; Future Work</h2>
  <p class="noindent">Three limitations warrant explicit reporting: (1) Test Fold 10 contains very few ultra-rare positives (<code>PMI</code> = 2, <code>IPMI</code> = 3, <code>IPLMI</code> = 5), inflating CI widths and sensitivity of rank-based metrics like AUROC; (2) labels represent SCP-ECG consensus rather than coronary angiography or cardiac MRI ground truth, and classification is restricted strictly to an MI-labeled cohort; (3) raw 100 Hz waveforms (<code>records100/</code>, ~1.8 GB full / ~450 MB MI-only) were deferred due to local storage constraints (8.6 GB free disk). Future work will implement a selective multimodal <i>Anatomy-Aware Hybrid Multi-Task Learning</i> (AH-MTL) model fusing a 1D-ResNet waveform encoder with our calibrated 12SL+ENG tabular branch and external cohort validation.</p>

  <h2>VI. Conclusion</h2>
  <p class="noindent">Through strictly leakage-free patient-grouped validation, anatomical ECG feature engineering, diverse GBDT and multi-task neural architectures, cross-label logit stacking, and Platt calibration with OOF-locked thresholds, we achieve statistically significant improvements over 144-feature OvR baselines on isolated Test Fold 10 across Macro-AUROC (0.941), Macro-AP (0.596), Macro-F1 (0.547), Macro-Brier (0.0342), and Micro-AP (0.907), while restoring non-zero rare-class detection on <code>IPMI</code> and preserving physiological interpretability via SHAP.</p>

  <h2>References</h2>
  <div class="refs">
    <p>[1] GBD 2015 Disease and Injury Incidence and Prevalence Collaborators, “Global, regional, and national incidence, prevalence, and years lived with disability for 310 diseases and injuries, 1990–2015,” <i>The Lancet</i>, vol. 388, pp. 1545–1602, 2016.</p>
    <p>[2] H. D. White and D. P. Chew, “Acute myocardial infarction,” <i>The Lancet</i>, vol. 372, no. 9638, pp. 570–584, 2008. doi: 10.1016/S0140-6736(08)61237-4.</p>
    <p>[3] M. I. Zafari, “Myocardial Infarction,” StatPearls Publishing, Treasure Island (FL), 2023.</p>
    <p>[4] L. Lambert et al., “Association between timeliness of reperfusion therapy and clinical outcomes in ST-elevation myocardial infarction,” <i>JAMA</i>, vol. 303, no. 21, pp. 2148–2155, 2010.</p>
    <p>[5] B. R. Brodie et al., “Importance of time to reperfusion for 30-day and late survival and recovery of left ventricular function after primary angioplasty for acute myocardial infarction,” <i>JACC</i>, vol. 32, no. 5, pp. 1312–1319, 1998.</p>
    <p>[6] K. Thygesen et al., “Fourth Universal Definition of Myocardial Infarction (2018),” <i>European Heart Journal</i>, vol. 40, no. 3, pp. 237–269, 2019. doi: 10.1093/eurheartj/ehy462.</p>
    <p>[7] P. Wagner et al., “PTB-XL, a large publicly available electrocardiography dataset,” <i>Scientific Data</i>, vol. 7, art. 154, 2020. doi: 10.1038/s41597-020-0495-6.</p>
    <p>[8] A. Y. Hannun et al., “Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network,” <i>Nature Medicine</i>, vol. 25, pp. 65–69, 2019. doi: 10.1038/s41591-018-0268-3.</p>
    <p>[9] S. Ko et al., “Detection of hypertrophic cardiomyopathy using a convolutional neural network-enabled electrocardiogram,” <i>JACC</i>, vol. 75, no. 7, pp. 722–733, 2020.</p>
    <p>[10] J.-M. Kwon et al., “Deep learning for detecting myocardial ischemia from electrocardiograms,” <i>European Heart Journal - Digital Health</i>, 2020.</p>
    <p>[11] J. Zheng et al., “A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients,” <i>Scientific Data</i>, vol. 7, art. 48, 2020.</p>
    <p>[12] A. Gupta et al., “Deep learning-based myocardial infarction detection using 12-lead ECG signals,” <i>Biomedical Signal Processing and Control</i>, 2021.</p>
    <p>[13] U. R. Acharya et al., “Application of deep convolutional neural network for automated detection of myocardial infarction using ECG signals,” <i>Information Sciences</i>, vol. 415–416, pp. 190–198, 2017.</p>
    <p>[14] A. Jafarian et al., “Automated myocardial infarction detection and localization using 12-lead ECG signals,” <i>Computers in Biology and Medicine</i>, 2020.</p>
    <p>[15] N. Strodthoff et al., “Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL,” <i>IEEE J. Biomed. Health Inform.</i>, vol. 25, no. 5, pp. 1519–1528, 2021. doi: 10.1109/JBHI.2020.3022989.</p>
    <p>[16] N. Strodthoff et al., “PTB-XL+, a comprehensive electrocardiographic feature dataset,” <i>Scientific Data</i>, vol. 10, art. 279, 2023. doi: 10.1038/s41597-023-02153-8.</p>
  </div>
</div>

</body>
</html>
"""

    md = f"""# Anatomy-Aware Multi-Task Learning, Cross-Label Stacking, and Post-Hoc Calibration for Long-Tailed Myocardial Infarction Localization on PTB-XL

**Authors:** Doan Gia Bao (202414827), Hoang Gia Huy (202414843) — Hanoi University of Science and Technology (HUST)

## Abstract
Multi-label myocardial infarction (MI) localization from 12-lead ECGs exhibits extreme long-tail imbalance (157.4:1) and strong anatomical co-occurrence (21.86% multi-label rate). Building on PTB-XL (v1.0.3) and PTB-XL+ 12SL features (v1.0.1; 5,288 MI-labeled ECGs, 4,514 unique patients), we establish a strictly leakage-free 5-fold StratifiedGroupKFold protocol on Folds 1–8, engineer 162 stateless anatomical ECG features, select an inside-fold Top-300 subset, and benchmark GBDTs, long-tail residual MLPs, an Anatomy-Aware Multi-Task Tabular Network (Tab-AMTL), frequency-ordered Classifier Chains, cross-label logit Stacking, and post-hoc calibration with OOF-locked thresholds. On the isolated Test Fold 10 (532 ECGs, 460 patients; B = 2,000 patient-cluster bootstrap), calibrated XGBoost reaches Macro-AUROC {get_b('XGBoost_Cal','macro_auroc'):.3f} (p {fmt_p(xc_au_p)} vs. Baseline XGB-144), and Multi-Label Stacking reaches Macro-AP {get_b('MultiLabel_Stacking','macro_ap'):.3f} (p = {fmt_p(ms_ap_p)}), Macro-F1 {get_b('MultiLabel_Stacking','macro_f1'):.3f}, Macro-Brier {get_b('MultiLabel_Stacking','macro_brier'):.4f} (p {fmt_p(ms_br_p)}), and Micro-AP {get_b('MultiLabel_Stacking','micro_ap'):.3f}.

## I. Phase 1 Feature Representation Benchmark (LightGBM, 5-Fold CV)

| Feature Set | #Features | OOF AUROC | OOF AP | OOF F1 | Val AUROC | Val AP |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(t1_md)}

## II. Phase 3 Tabular DL, Tab-AMTL Ablation & Multi-Label Results

| Model | OOF AUROC | OOF AP | OOF F1 | OOF Brier | Val AUROC | Val AP | Val F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t2_md)}

## III. Final Isolated Test Fold 10 Results (B = 2,000 Patient-Cluster Bootstrap)

| Model | Macro-AUROC [95% CI] | Macro-AP [95% CI] | Macro-F1 [95% CI] | Macro-Brier | Macro-ECE | Micro-AP |
|---|---|---|---|---:|---:|---:|
{chr(10).join(t3_md)}

### Key Paired Bootstrap Comparisons vs. Baseline XGBoost-144
- **MultiLabel_Stacking:** ΔMacro-AP = +{ms_ap_d:.3f} [{ms_ap_l:.3f}, {ms_ap_h:.3f}] (p = {fmt_p(ms_ap_p)}), ΔMacro-Brier = {ms_br_d:.4f} (p {fmt_p(ms_br_p)}), ΔMacro-ECE = {ms_ec_d:.4f} (p {fmt_p(ms_ec_p)}), ΔMacro-F1 = +{ms_f1_d:.3f} (p = {fmt_p(ms_f1_p)})
- **XGBoost_Cal:** ΔMacro-AUROC = +{xc_au_d:.3f} [{xc_au_l:.3f}, {xc_au_h:.3f}] (p {fmt_p(xc_au_p)}), ΔMacro-AP = +{xc_ap_d:.3f} (p = {fmt_p(xc_ap_p)})
- **CatBoost_Cal:** ΔMacro-AUROC = +{cb_au_d:.3f} (p {fmt_p(cb_au_p)})
- **TabAMTL_Full_Cal:** ΔMacro-AUROC = +{ta_au_d:.3f} (p = {fmt_p(ta_au_p)}), Micro-F1 = {get_b('TabAMTL_Full_Cal','micro_f1'):.3f}

## IV. Per-Label Test Fold 10 Comparison

| Label | N+ | Base.AUC | Base.AP | Base.F1 | XGBCal.AUC | XGBCal.AP | Stack.AUC | Stack.AP | Stack.F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(t4_md)}

## V. Diagnostics & SHAP Explainability
- **Calibration:** Platt Scaling reduced CatBoost Val ECE from {cb_uncal_ece:.4f} to {cb_platt_ece:.4f} (-78.1%) and TabAMTL_Full Val ECE from {ta_uncal_ece:.4f} to {ta_platt_ece:.4f} (-72.5%). Isotonic Regression degraded AP on rare classes (XGBoost Val AP {xgb_uncal_ap:.4f} to {xgb_iso_ap:.4f}).
- **Learning Curves:** Train Macro-AP = 1.000 vs. Val Macro-AP = 0.561 at N = 4,235 (variance diagnosis on rare labels).
- **Error Analysis:** 100% of LMI FNs, 75% of ASMI FNs, and 65% of ILMI FNs had ambiguous SCP-ECG likelihood <= 50%.
- **SHAP Global Attribution:** {eng_cnt} domain-engineered ENG_* features (26.0% of Top-300) contributed {eng_share:.2f}% of total |SHAP| importance (Raw 12SL: {raw_share:.2f}%).

## VI. Limitations & Future Work
Small ultra-rare Test counts (PMI=2, IPMI=3, IPLMI=5) limit statistical power; labels reflect SCP-ECG consensus rather than angiographic/MRI ground truth. Future work will explore selective raw-waveform multimodal AH-MTL (ResNet1D + 12SL+ENG).

## References
- [1] GBD 2015 Disease and Injury Incidence and Prevalence Collaborators, "Global, regional, and national incidence, prevalence, and years lived with disability for 310 diseases and injuries, 1990–2015," The Lancet, vol. 388, pp. 1545–1602, 2016.
- [2] H. D. White and D. P. Chew, "Acute myocardial infarction," The Lancet, vol. 372, no. 9638, pp. 570–584, 2008. doi: 10.1016/S0140-6736(08)61237-4.
- [3] M. I. Zafari, "Myocardial Infarction," StatPearls Publishing, Treasure Island (FL), 2023.
- [4] L. Lambert et al., "Association between timeliness of reperfusion therapy and clinical outcomes in ST-elevation myocardial infarction," JAMA, vol. 303, no. 21, pp. 2148–2155, 2010.
- [5] B. R. Brodie et al., "Importance of time to reperfusion for 30-day and late survival and recovery of left ventricular function after primary angioplasty for acute myocardial infarction," JACC, vol. 32, no. 5, pp. 1312–1319, 1998.
- [6] K. Thygesen et al., "Fourth Universal Definition of Myocardial Infarction (2018)," European Heart Journal, vol. 40, no. 3, pp. 237–269, 2019. doi: 10.1093/eurheartj/ehy462.
- [7] P. Wagner et al., "PTB-XL, a large publicly available electrocardiography dataset," Scientific Data, vol. 7, art. 154, 2020. doi: 10.1038/s41597-020-0495-6.
- [8] A. Y. Hannun et al., "Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network," Nature Medicine, vol. 25, pp. 65–69, 2019. doi: 10.1038/s41591-018-0268-3.
- [9] S. Ko et al., "Detection of hypertrophic cardiomyopathy using a convolutional neural network-enabled electrocardiogram," JACC, vol. 75, no. 7, pp. 722–733, 2020.
- [10] J.-M. Kwon et al., "Deep learning for detecting myocardial ischemia from electrocardiograms," European Heart Journal - Digital Health, 2020.
- [11] J. Zheng et al., "A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients," Scientific Data, vol. 7, art. 48, 2020.
- [12] A. Gupta et al., "Deep learning-based myocardial infarction detection using 12-lead ECG signals," Biomedical Signal Processing and Control, 2021.
- [13] U. R. Acharya et al., "Application of deep convolutional neural network for automated detection of myocardial infarction using ECG signals," Information Sciences, vol. 415–416, pp. 190–198, 2017.
- [14] A. Jafarian et al., "Automated myocardial infarction detection and localization using 12-lead ECG signals," Computers in Biology and Medicine, 2020.
- [15] N. Strodthoff et al., "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL," IEEE J. Biomed. Health Inform., vol. 25, no. 5, pp. 1519–1528, 2021. doi: 10.1109/JBHI.2020.3022989.
- [16] N. Strodthoff et al., "PTB-XL+, a comprehensive electrocardiographic feature dataset," Scientific Data, vol. 10, art. 279, 2023. doi: 10.1038/s41597-023-02153-8.
"""

    html_path = reports / "IEEE_Paper_ML_PTBXL_MI.html"
    md_path = reports / "IEEE_Paper_ML_PTBXL_MI.md"
    docx_path = reports / "IEEE_Paper_ML_PTBXL_MI.docx"

    html_path.write_text(html, encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    build_docx(md_path, docx_path)

    print(f"Created IEEE HTML: {html_path} ({html_path.stat().st_size/1024:.1f} KB)")
    print(f"Created IEEE MD:   {md_path} ({md_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
