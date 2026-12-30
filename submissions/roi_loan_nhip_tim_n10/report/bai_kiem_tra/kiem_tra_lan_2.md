# Progress Test 2 — `N10` — `roi_loan_nhip_tim` (`ptbxl-mi-localization`)

- **Fork:** `https://github.com/giabao1005z-cloud/hmyt-project-N10` · **Branch:** `Phân-loại-đa-nhãn-rối-loạn-nhịp-tim-từ-ECG-12-chuyển-đạo_10`
- **Members (student ID or alias) and roles:**
  - `202414827` — Data Steward, cohort QC, literature search (Papers #1–#6), domain feature engineering (`ENG_*`), GBDT baselines & tuning, bootstrap/error analysis
  - `202414843` — Literature review (Papers #7–#11), gaps & PROBAST+AI appraisal, PyTorch `Tab-AMTL`, Classifier Chain, `MultiLabel_Stacking`, calibration & reporting

## A. Literature review and research gaps

### A1. Search strategy

| Source | Keywords / query | Year range | No. of hits | No. kept |
|---|---|---|---:|---:|
| PubMed / PMC | `("PTB-XL" OR "12-lead ECG") AND ("myocardial infarction" OR "localization") AND "deep learning"` | 2020–2023 | `[Verify exact hit count on PubMed]` | 6 |
| IEEE Xplore | `"PTB-XL" AND ("benchmark" OR "ECG analysis") AND "deep learning"` | 2020–2023 | `[Verify exact hit count on IEEE Xplore]` | 1 |
| Google Scholar / Crossref | `"PTB-XL+" OR "MCA-net myocardial infarction" OR "Grad-CAM myocardial infarction ECG"` | 2020–2023 | `[Verify exact hit count on Scholar]` | 4 |

**Inclusion / exclusion criteria:**
- *Inclusion:* Peer-reviewed Q1/Q2 journal articles (2020–2023) with verifiable DOIs covering 12-lead ECG datasets, ECG deep learning benchmarks, PTB-XL/PTB-XL+, or MI detection/localization/XAI.
- *Exclusion:* Non-peer-reviewed preprints (arXiv-only), non-ECG modalities, studies without clear dataset descriptions, or unresolvable DOIs.

### A2. Literature matrix (≥ 10 papers)

| # | Paper (authors, year) | DOI / link | Dataset (n, source) | Method | Main result (metric, value) | External validation? (yes / no) | Main limitation |
|---|---|---|---|---|---|---|---|
| 1 | Wagner et al., 2020 | `10.1038/s41597-020-0495-6` | PTB-XL (21,837 ECGs / 18,885 pts, PhysioNet) | Dataset descriptor & SCP-ECG ontology | N/A — resource paper; defines official `strat_fold` `[Verify PDF]` | No (dataset descriptor) | SCP-ECG labels lack MRI/angiographic ground truth; German 1989–1996 cohort |
| 2 | Strodthoff et al., 2021 | `10.1109/JBHI.2020.3022989` | PTB-XL (21,837 ECGs / 18,885 pts) | 1D CNN benchmarks (`xresnet1d101`, `inception1d`) | Macro-AUC ~0.925–0.934 (all/diag/subdiag/superdiag) `[Verify Table II PDF]` | No (internal `strat_fold=10`) | Global macro-AUC masks rare MI-subclass F1 collapse; no post-hoc calibration |
| 3 | Strodthoff et al., 2023 | `10.1038/s41597-023-02153-8` | PTB-XL+ (21,799 ECGs; 12SL, Uni-G, ECGDeli) | Commercial/open ECG feature extraction | Feature benchmark & SNOMED mappings `[Verify PDF Table]` | No (aligned w/ PTB-XL) | Lead-level 12SL features lack LOINC codes; shares ECG source with labels |
| 4 | Ribeiro et al., 2020 | `10.1038/s41467-020-15432-4` | CODE telehealth (2.3M+ 12-lead ECGs) | End-to-end 1D ResNet | Cardiologist-level F1 / sens / spec on 6 abnormalities `[Verify PDF]` | No (private test set) | Targets 6 general abnormalities (not 9-label MI localization); private data |
| 5 | Ko et al., 2020 | `10.1016/j.jacc.2019.12.030` | Mayo Clinic HCM cohort (12-lead ECG) | CNN classifier | High AUC for HCM detection `[Verify exact value PDF]` | No (single center) | Binary HCM task; not multi-label MI localization |
| 6 | Cho, Kwon et al., 2020 | `10.1038/s41598-020-77599-6` | Multicenter hospital MI ECG cohort | Deep learning AI algorithm (6-/12-lead) | High MI detection AUC / sensitivity `[Verify PDF]` | Yes (multicenter `[Verify PDF]`) | Binary MI vs non-MI only; private hospital data |
| 7 | Zheng et al., 2020 | `10.1038/s41597-020-0386-x` | Chapman-Shaoxing (10,646 pts, 12-lead ECG) | Curated arrhythmia database descriptor | N/A — resource paper (11 rhythms) `[Verify PDF]` | No (dataset descriptor) | Arrhythmia-focused; lacks MI localization labels & 12SL tabular features |
| 8 | Śmigiel et al., 2021 | `10.3390/e23091121` | PTB-XL (21,837 ECGs, 5 superclasses) | CNN + entropy/QRS features | High superclass accuracy/AUC `[Verify exact Table PDF]` | No (internal `strat_fold`) | Coarse 5-superclass classification, not 9-label MI localization |
| 9 | Mehari & Strodthoff, 2022 | `10.1016/j.compbiomed.2021.105114` | PTB-XL + Chapman/Ningbo 12-lead ECGs | Self-supervised learning (1D waveforms) | Improved label efficiency `[Verify exact Table PDF]` | Yes (cross-dataset transfer) | High compute cost; does not solve rare-class thresholding/calibration |
| 10 | Jahmunah et al., 2022 | `10.1016/j.compbiomed.2022.105550` | PTB Diagnostic ECG DB (beats) | DenseNet / CNN + Grad-CAM | High reported MI accuracy/sensitivity `[Verify PDF]` | No (internal beat/record) | Smaller DB; beat-level splitting risks intra-patient leakage |
| 11 | Pan et al., 2022 | `10.1016/j.compbiomed.2022.106199` | PTB-XL + PTB (12-lead ECGs) | MCA-net (multi-task channel attention CNN) | Multi-task MI detection & location gains `[Verify PDF]` | No / verify PTB transfer `[Verify PDF]` | Waveform-only; lacks tabular 12SL calibration (CITL/slope) & SHAP audit |

### A3. Research gaps

| ID | Gap (1–2 sentences) | Evidence (# in A2) | How your project addresses it |
|---|---|---|---|
| G1 | Prior ECG benchmarks aggregate macro-AUC over 71 statements or 5 superclasses, masking severe F1 collapse on ultra-rare MI localization labels (`IPMI`, `IPLMI`, `PMI` under 157.4:1 imbalance). | #2, #8, #9 | Uses `StratifiedGroupKFold` stratified by rarest label, capped class weighting (`spw_cap=15`), OOF-locked F1 thresholds, and evaluates per-label AP/F1/bootstrap CIs (`IPMI` F1 recovered `0.000 -> 0.333`). |
| G2 | Existing MI localization networks ignore explicit cross-label co-occurrence (`21.86%` multi-label; `ASMI+IMI` = 588) and omit probability calibration (`CITL`, calibration slope, ECE, Brier) on standardized 12SL features. | #2, #3, #11 | Implements `Tab-AMTL` (9 MI labels + 5 anatomical territories + consistency MSE), leak-free `LGBM_ClassifierChain`, logit-space `MultiLabel_Stacking`, and Platt scaling (CITL `-0.021`, Slope `1.089`). |
| G3 | Beat/record-level evaluations in prior MI studies risk intra-patient leakage, and many models lack quantitative feature-level explainability tied to ECG physiology. | #1, #10 | Enforces patient-disjoint `strat_fold` + `assert` checks (`src/ml_v2/data_cv.py:76-78,109`), inside-fold preprocessing/selection, SHAP attribution (`28.01%` from engineered `ENG_*`), and `scp_codes` error analysis. |

### A4. PROBAST+AI appraisal of the most important paper in A2

**Paper #:** `#2` — Strodthoff et al., 2021 (`IEEE JBHI`, `10.1109/JBHI.2020.3022989`) · **Why this paper:** Foundational PTB-XL benchmark defining the official 10-fold patient-disjoint evaluation protocol and macro-AUC metrics used across all subsequent PTB-XL MI localization literature.

| Domain | Risk of bias (low / high / unclear) | Justification (quote or page number in the paper) |
|---|---|---|
| Participants and data sources | **Low** (benchmark) / **Unclear** (clinical transportability) | Uses curated public PTB-XL dataset (21,837 ECGs, 18,885 patients, Germany 1989–1996) with documented metadata and official patient-disjoint `strat_fold` `[Verify exact p./§II in PDF]`. |
| Predictors | **Low** | Raw 12-lead 10-s ECG waveforms sampled uniformly (100/500 Hz) with no post-recording future variables `[Verify exact §II-III in PDF]`. |
| Outcome | **Unclear** | SCP-ECG diagnostic statements annotated by 1–2 cardiologists from the same ECG waveform; no independent angiographic/MRI reference standard `[Verify PDF]`. |
| Analysis | **Low** (splitting) / **Unclear** (calibration & rare subclasses) | Uses patient-disjoint folds and term-centric macro-AUC to reduce majority-class dominance `[Verify Table II PDF]`, but does not report calibration curves/CITL/slope, clinical utility, or rare MI-subclass F1 collapse. |

**Applicability to your team's problem:** **High relevance for splitting protocol and macro ranking benchmark**, but **limited direct metric comparability** because Paper #2 classifies 5–71 labels across all 21,837 ECGs using raw waveforms, whereas our task localizes 9 MI labels strictly inside the MI cohort (5,288 ECGs) using tabular 12SL + `ENG_*` features.

## B. Results and timeline

### B1. Current results

| Model | Evaluation set (split method, n) | Main metric (value, 95% CI) | Secondary metrics | Source of numbers |
|---|---|---|---|---|
| `Baseline_LR_144` (Milestone 2) | Test Fold 10 (patient-disjoint, n=532 / 460 pts) | Macro-AP `0.410 (95% CI 0.364–0.532)` | AUROC `0.833`, F1 `0.408`, Brier `0.0809`, CITL `-1.336`, Slope `0.633` | `outputs/tables/ml_v2_phase6_test_summary_boot2000.csv` |
| `Baseline_XGB_144` (Milestone 2) | Test Fold 10 (n=532 / 460 pts) | Macro-AP `0.522 (95% CI 0.455–0.630)` | AUROC `0.910`, F1 `0.503`, Brier `0.0455`, CITL `-0.772` | `outputs/tables/ml_v2_phase6_test_summary_boot2000.csv` |
| `XGBoost_Cal` (Milestone 3, Top-300 + Platt) | Test Fold 10 (n=532 / 460 pts) | Macro-AP `0.587 (95% CI 0.521–0.699)` | AUROC **`0.941`**, F1 `0.494`, Brier `0.0357`, CITL `-0.053`, Slope `1.030` | `outputs/tables/ml_v2_phase6_test_summary_boot2000.csv` |
| `TabAMTL_Full_Cal` (Milestone 3, Proposed NN) | Test Fold 10 (n=532 / 460 pts) | Macro-AP `0.576 (95% CI 0.510–0.695)` | AUROC `0.928`, F1 `0.530`, **Micro-F1 `0.812`**, Brier `0.0374` | `outputs/tables/ml_v2_phase6_test_summary_boot2000.csv` |
| **`MultiLabel_Stacking`** (Milestone 3, Champion) | Test Fold 10 (n=532 / 460 pts) | Macro-AP **`0.596 (95% CI 0.532–0.720)`** | AUROC `0.912`, **F1 `0.547`**, **Brier `0.0342`**, **Micro-AP `0.907`**, **CITL `-0.021`**, **Slope `1.089`**, `IPMI` F1 `0.333` | `outputs/tables/ml_v2_phase6_test_summary_boot2000.csv`, `ml_v2_phase6_calibration_slope_citl.csv` |

### B2. Ablation (Milestone 3 — Validation Fold 9 & OOF CV, Test Fold 10 remained locked)

| Configuration (component removed / changed) | Main metric (Val Macro-AP) | Difference vs full model | Source |
|---|---:|---:|---|
| Feature: `F1_Original_144` (LightGBM Base) | `0.5209` | `-0.0618` | `outputs/tables/ml_v2_phase1_feature_benchmark.csv` |
| Feature: `F3_All_12SL` (782 features) | `0.5506` | `-0.0321` | `outputs/tables/ml_v2_phase1_feature_benchmark.csv` |
| Feature: `F6_DomainEng_Top300_LGBM` (**full winning**) | **`0.5827`** | `0.0000` | `outputs/tables/ml_v2_phase1_feature_benchmark.csv` |
| `TabAMTL_L_MI_only` (λ_anat=0, λ_cons=0) | `0.5713` | `-0.0060` | `outputs/tables/ml_v2_phase3_dl_multilabel_cv_val.csv` |
| `TabAMTL_plus_Anat` (λ_anat=0.3, λ_cons=0) | `0.5751` | `-0.0022` | `outputs/tables/ml_v2_phase3_dl_multilabel_cv_val.csv` |
| `TabAMTL_Full` (λ_anat=0.3, λ_cons=0.2) (**full NN**) | **`0.5773`** | `0.0000` | `outputs/tables/ml_v2_phase3_dl_multilabel_cv_val.csv` |
| Calibration: `CatBoost` Uncalibrated → Platt (Val ECE) | `0.0782` → **`0.0172`** | **`-0.0611` (-78.1%)** | `outputs/tables/ml_v2_phase4_calibration_val.csv` |
| Calibration: `XGBoost` Uncalibrated → Isotonic (Val AP) | `0.5582` → `0.5138` | `-0.0443` (ties hurt ranking!) | `outputs/tables/ml_v2_phase4_calibration_val.csv` |

### B3. Comparison with the literature

- **Vs. Paper #2 (`Strodthoff et al., 2021`, `xresnet1d101`/`inception1d`):** Paper #2 reports macro-AUC ~`0.925–0.934` on PTB-XL across 5–71 classes, while our `XGBoost_Cal` achieves Macro-AUROC `0.941` (`MultiLabel_Stacking` Macro-AP `0.596`, Micro-AP `0.907`). **Why this comparison is NOT directly fair:** (1) Different label sets & denominators (our cohort contains only 5,288 MI-labeled ECGs for 9-label localization, vs. all 21,837 ECGs); (2) Different modality (12SL tabular + `ENG_*` features vs. raw 100/500 Hz waveforms).
- **Vs. Paper #3 (`Strodthoff et al., 2023`, PTB-XL+):** Uses the same GE Marquette 12SL feature bank (`v1.0.1`), validating the soundness of our tabular input representation. **Unfair dimension:** Our pipeline adds 162 engineered anatomical `ENG_*` markers, cross-label stacking, and OOF-locked calibration targeted specifically at MI sub-localization.
- **Vs. Paper #11 (`Pan et al., 2022`, MCA-net):** Also uses multi-task learning for MI detection and localization on PTB-XL. **Unfair dimension:** MCA-net operates end-to-end on raw 12-lead waveforms (and combines PTB + PTB-XL), whereas our `Tab-AMTL` operates on tabular 12SL features under strict single-dataset patient-disjoint splits due to local disk limits (`8.57 GB` free).

### B4. Timeline to completion

| Task | Owner (student ID / role) | Milestone | Planned date | Status (evidence) |
|---|---|---|---|---|
| Cohort curation (`5,288`), EDA, `144`-feature baselines | `202414827` (Data Steward) | M2 | `[FILL M2 DATE]` | **Done** (`cohort_unimputed.csv`, `ml_baseline_results.csv`) |
| 5-fold `StratifiedGroupKFold`, `162` `ENG_*`, `Top-300` | `202414827` (Tabular ML) | M3 week 10 | `2026-12-22` | **Done** (`ml_v2_phase1_feature_benchmark.csv`) |
| 4 GBDTs (`LightGBM`, `XGBoost`, `HGB`, `CatBoost`) | `202414827` (Tabular ML) | M3 week 10 | `2026-12-22` | **Done** (`ml_v2_phase2_gbdt_cv_val.csv`) |
| `ResidualMLP`, `Tab-AMTL` ablation, Chain, Stacking | `202414843` (DL Lead) | M3 week 10 | `2026-12-22` | **Done** (`ml_v2_phase3_dl_multilabel_cv_val.csv`) |
| Calibration (`Platt`/`Isotonic`/`Temp`), OOF thresholds, CITL/Slope | `202414843` (DL Lead) | M4 week 12 | `2026-12-22` | **Done** (`ml_v2_phase4_calibration_val.csv`, `ml_v2_phase6_calibration_slope_citl.csv`) |
| Test Fold 10 eval, Bootstrap `B=2,000`, SHAP, Error Analysis | `202414827`, `202414843` | M4 week 12 | `2026-12-22` | **Done** (`ml_v2_phase6_*.csv`, `fig_ml1..6.png`) |
| IEEE Paper, 17-slide PPTX, Transcript, `bai_kiem_tra/` | `202414843` (Reporting) | Final week 15 | `2026-12-22` | **Done** (`reports/`, `slides/`, `report/bai_kiem_tra/`) |
| Fix `age==300.0` sentinel, pin `requirements.txt==`, add `references.bib` & DCA | `202414827`, `202414843` | Final week 15 | `[FILL FINAL DATE]` | **Not started** (tracked in B5 & KT3 E3) |

### B5. Risks / blockers / questions for the instructor

- **Risk 1 — Ultra-rare test support:** `PMI` has only `2` Test positives (`IPMI=3`, `IPLMI=5`); `MultiLabel_Stacking` Macro-AUROC (`0.912`) trails `XGBoost_Cal` (`0.941`) solely due to `PMI` (`0.734` vs `0.993`). *Question:* Should Final PR emphasize repeated multi-seed nested CV alongside the official `strat_fold=10` holdout?
- **Risk 2 — Raw waveform storage constraint:** Free disk on `C:` is `8.57 GB`, deferring full `records100/` (~1.8 GB). Selective MI-only download (~450 MB) is planned only if required for `AH-MTL`.
- **Risk 3 — Unrecoded HIPAA sentinel `age==300.0`:** Discovered in `117/5,288` ECGs (`2.21%`) prior to `StandardScaler` (`data_cv.py:216-218`); planned recode (`-> 90` + `age_ge90` flag) before Final.

## C. Self-assessment against the FAIR, TRIPOD+AI, PROBAST+AI appendix

### C1. FAIR — data

| Item | Answer | Evidence |
|---|---|---|
| Source, version, download date; checksum of training file | PTB-XL `v1.0.3` + PTB-XL+ `v1.0.1` (PhysioNet, Germany 1989–1996); download date `[FILL ORIGINAL DOWNLOAD DATE]`. SHA-256: `ptbxl_database.csv` `7600de9c1b27d181...`, `12sl_features.csv` `cd805ec672c305d0...`, `cohort_unimputed.csv` `56e863f2451c301c...` | `report/bai_kiem_tra/dmp.json`, `kiem_tra_lan_3.md` D4 |
| Licence / DUA; basis for being allowed to use the data | Open access PhysioNet **CC-BY-4.0**; no restricted DUA required; proper attribution to [1], [3] | `dmp.json` (`license_ref`), `phu_luc_fair_datasheet.md` |
| Datasheet: population, inclusion/exclusion, variables, units, limitations | Complete 7-section Gebru et al. Datasheet incl. exact `21,799 -> 5,288` flow, units (`mV`, `mV*ms`, `ms`, `bpm`), partial LOINC, `age==300.0` & limitations | `report/bai_kiem_tra/phu_luc_fair_datasheet.md` §3 |
| No patient identifiers | Pseudonymous `patient_id` from source; no raw patient rows or student full names committed in `bai_kiem_tra/` | `report/bai_kiem_tra/README.md`, `dmp.json` |

### C2. Reporting guideline

- **Your research question:** Can anatomical domain features, multi-task neural learning (`Tab-AMTL`), cross-label logit stacking, and post-hoc calibration improve long-tailed 9-label MI localization within an MI-labeled 12SL ECG cohort?
- **Matching reporting guideline:** **TRIPOD+AI** (Collins et al., 2024) — chosen because the study develops and internally validates a multi-label diagnostic prediction model (not an independent reference-standard accuracy test for STARD-AI, nor an early live deployment study for DECIDE-AI).
- **Checklist items met / total; items still missing:** Per Appendix §9.1, we do **not** convert items to a compliance percentage. Full 27-item + 13-item Abstract breakdown is attached in `report/bai_kiem_tra/tripod_ai_checklist.md` & `report/TRIPOD_FAIR_PROBAST_PTBXL_MI.docx`. Missing/partial items: subgroup fairness (age/sex), Decision Curve Analysis (net benefit), formal Riley sample-size calculation, study registration number, pinned `requirements.txt`, and `references.bib`.
- **Outcome, label, prediction time T0, variables available at T0:** Outcome = 9 binary SCP-ECG MI labels (`AMI`..`PMI`). **`T0`** = time of the standard 10-second 12-lead ECG recording (`recording_date`). All predictors (`782` 12SL features, `162` stateless `ENG_*`, `age`, `sex`) are available immediately at `T0`.

### C3. PROBAST+AI — self-appraisal of your project

| Domain | Risk of bias (low / high / unclear) | Evidence in the repo (`file:line`) | What you will do to reduce the risk |
|---|---|---|---|
| Participants and data sources | **Unclear / Some concerns** (internal); **High** (external clinical applicability) | `outputs/tables/eda_cohort_flow.csv` (MI-only German cohort 1989–1996) | Clearly scope claims to MI-cohort internal benchmark; pursue external validation cohort if expanding beyond coursework. |
| Predictors | **Some concerns** | `src/ml_v2/data_cv.py:216-218` (`age==300.0` in 117 records unrecoded before `StandardScaler`) | Recode `age=300.0 -> 90` + add `age_ge90` binary flag and run sensitivity comparison before Final PR. |
| Outcome (watch for incorporation bias) | **High** (structural) | `configs/config.yaml:29-44`; `ml_v2_phase6_error_analysis_scp.csv` (`100%` LMI FNs have likelihood `<=50%`) | Shared 10-s ECG source between 12SL features and human SCP-ECG labels creates structural circularity; explicitly state limitation & avoid MRI/angiographic claims. |
| Analysis (patient-level split, fit on train only, sample size, missing data) | **Some concerns** | `src/ml_v2/data_cv.py:76-78,109,200-227`; `ml_v2_phase6_calibration_slope_citl.csv` | Leakage-free CV, Platt calibration (CITL `-0.021`, Slope `1.089`), OOF-locked thresholds, `B=2,000` bootstrap are strong; remaining risks are `PMI=2` Test scarcity and missing DCA. |

**Applicability (population, setting where the model would be used):** Limited to retrospective MI-labeled ECG localization research; **not** directly applicable to general screening or Vietnamese clinical triage without external validation and regulatory/IRB review.

### C4. Quick checklist (Appendix §7)

| Item | Met / Not yet | Evidence |
|---|---|---|
| Datasheet | **Met** | `report/bai_kiem_tra/phu_luc_fair_datasheet.md` §3 |
| Data version + checksum | **Met** | SHA-256 for 5 CSVs in `dmp.json` & `kiem_tra_lan_3.md` D4 |
| No identifiers; basis for data use | **Met** | PhysioNet `CC-BY-4.0`, MSSV-only inside `bai_kiem_tra/` |
| Correct reporting guideline + completed checklist | **Met** | `tripod_ai_checklist.md` (27 + 13 items) & `TRIPOD_FAIR_PROBAST_PTBXL_MI.docx` |
| Outcome, label, T0 defined | **Met** | `configs/config.yaml:29-44`; `kiem_tra_lan_3.md` A2 |
| Patient-level split; preprocessing fit on train only | **Met** | `src/ml_v2/data_cv.py:76-78,109,200-227` |
| Logistic regression baseline | **Met** | `Baseline_LR_144` in `ml_v2_phase6_test_summary_boot2000.csv` |
| AUC + calibration (curve, CITL, slope) + Brier, with 95% CI | **Met** *(CI for CITL/slope not yet computed)* | `ml_v2_phase6_test_summary_boot2000.csv` + `ml_v2_phase6_calibration_slope_citl.csv` (`fig_ml3`) |
| Is the sample size sufficient; applicability limits | **Not yet** *(rare labels underpowered)* | Honestly documented: `PMI=13/2`, `IPMI=26/3`, `IPLMI=41/5` are underpowered; applicability limits stated in C3 & Paper §V |

## D. AI use declaration

| Tool | Used for which part | How the team verified the output |
|---|---|---|
| Antigravity (AI Coding Assistant) | Pipeline code (`src/ml_v2/`, `experiments/ml_v2_*.py`), performance optimization (`n_jobs=4`, `spw_cap=15`, vectorized bootstrap), IEEE paper / PPTX / Transcript builders, and draft KT1/KT2/KT3 Markdown/DOCX/maDMP files. | Executed all scripts locally and inspected stdout logs; verified 0 NaNs across macro CSV columns, exact row counts across 46 prediction CSVs, zero patient overlap via `assert`, and web-verified all 11 DOIs (external PDF page/table numbers flagged `[Verify PDF]` rather than guessed). |
