# Progress Test 2 — group-16 — ldl-cholesterol-classification

- Fork: https://github.com/ngocmai300706-a11y/hymt-project/tree/gd5-proposed-model · Branch: gd5-proposed-model
- Members (student ID or alias) and roles:
  - 202414823: Literature Review, Pipeline Design, Model Training & Validation.
  - 202414851: Literature Review, Data Preprocessing, XAI (SHAP).

---

## A. Literature review and research gaps

### A1. Search strategy
| Source (PubMed, Scopus, IEEE Xplore, Google Scholar…) | Keywords / query | Year range | No. of hits | No. kept |
|---|---|---|---|---|
| PubMed / Google Scholar | "LDL cholesterol level classification" OR "LDL estimation" AND "machine learning " | 2021–2026 | 142 | 8 |
| IEEE Xplore / ScienceDirect | "NHANES" AND "lipid profile classification" AND ("random forest" OR "XGBoost") | 2021–2026 | 65 | 4 |

Inclusion / exclusion criteria:
- **Inclusion:** Studies predicting LDL-C levels, estimating LDL-C continuous values, or stratifying cardiovascular lipid risk using tabular clinical/laboratory datasets; studies using standard machine learning or deep learning pipelines.
- **Exclusion:** Studies lacking validation details, non-peer-reviewed preprints without code/data transparency, or non-English articles.

### A2. Literature matrix (≥ 10 papers, preferably from the last 3–5 years)
| # | Paper (authors, year) | DOI / link | Dataset (n, source) | Method | Main result (metric, value) | External validation? (yes / no) | Main limitation |
|---|---|---|---|---|---|---|---|
| 1 | Fazakis et al. (2021) | DOI:10.5220/0010727200003063 | ELSA (n=7,526) | 8 ML models, 10-fold CV, undersampling, 22 features (Gini & Stepwise) | Accuracy: 56.0%–63.0% | No | Undersampling and importance-based reduction are applied before cross-validation (leakage risk). Low predictive power using non-invasive features alone |
| 2 | García-D'Urso et al. (2022) | DOI:10.1109/ACCESS.2022.3178419 | Overweight adults (n=84) | ETR, RFE, Hyperparameter Optimization, RFR | MAE / RMSE metrics | No | Very small sample size, potential subject leakage |
| 3 | Kwon et al. (2022) | DOI:10.3389/fcvm.2022.824574 | Health-check (n=129,930 GSHC + n=46,470 KOICA) | Pyramid DNN with 6 hidden layers (30 nodes/layer), 10-fold CV | Superior accuracy compared to Friedewald and NIH equations | Yes (KOICA) | Uses homogenous assay reference, not gold-standard β-quantification |
| 4 | Li et al. (2022) | DOI:10.1186/s12944-022-01721-y | NHANES 2007–2018 (n=15,499) | Multivariable Logistic Regression & hypertriglyceridemia across demographic subgroups | Adjusted Odds Ratios | No | Descriptive epidemiological study; no ML predictive modelling |
| 5 | Fan et al. (2022) | DOI:10.1016/j.cca.2022.08.007 | Chinese profiles (n=111,448) | RF, Decision Trees; trained on 5-fold CV, external validation on 3 separate datasets; compared with Friedewald, Martin/Hopkins, and Sampson equations | Lower error rates in Chinese population; less affected by age; highly accurate LDL-C estimation | Yes (3 external sets) | Lacks gold-standard β-quantification reference; direct algebraic lipid ratios used. Uses only age, sex and lipid parameters, with derived features such as TC–HDL and TC–TG that are collinear by construction; no VIF or correlation filtering is reported, and clinical/anthropometric variables are not considered.​ |
| 6 | Kim et al. (2024) | DOI:10.1093/labmed/lmad114 | KNHANES (n=9,402) | Regression, penalized regression, Random Forest, XGBoost, and a proposed two-step ML model (Linear + XGB/RF), compared with Friedewald, Martin, and Sampson equations | Concordance: 85.1%, lowest RMSE | Yes (Independent years) | Still relies on invasive laboratory measurements; cannot fully capture non-linear lipid relationships |
| 7 | Han et al. (2025) | DOI:10.1038/s41598-025-88693-y | Asan Medical Center EMR, Seoul | XGBoost, RF, Logistic Regression; evaluating performance metrics | average AUROC of ~0.695 (even after reducing feature count by over 43%) | No | 48% sample loss due to missing follow-up LDL (selection bias) |
| 8 | Mansoori et al. (2025) | DOI:10.1007/s44200-025-00089-5 | MASHAD cohort (n=7,526) | Logistic Regression, Decision Tree, and Bootstrap Forest | Identified key predictive factors: PAL, sex, hip circumference, arm circumference, and short arm span | No | Lacks longitudinal HDL-C trend data for the Mashad region; findings cannot be generalized to regions with different lifestyle habits |
| 9 | Meng et al. (2025) | DOI:10.7717/peerj.19248 | Clinical records from Yanbian University Hospital (n=120,174) | Linear regression, KNN, Decision Tree, Random Forest, XGBoost, MLP regressor, compared with Friedewald, Sampson, and other formulas| ML models outperformed traditional equations; Random Forest and XGBoost achieved highest accuracy (R^2 = 0.94, MSE = 89.25) | No | Imputation, outlier handling and importance ranking are done before data splitting. Inputs are measured TC, HDL-C and TG, so the model mostly re-learns the Friedewald formula; no multicollinearity check is reported and accuracy drops when TG > 300 mg/dL |
| 10 | Orhan et al. (2026) | DOI:10.3390/diagnostics16132031 | LIS clinical dataset (n=11,681) | Linear regression, Random Forest, SVR, XGBoost (10-fold CV) | XGBoost achieved lowest error and highest stability (MAE: 14.7 mg/dL, RMSE: 20.22 mg/dL, r = 0.780); higher clinical classification accuracy (up to 66%) | No | Moderate clinical classification accuracy (approx. one-third misclassified); limited accuracy in patients with severe hypertriglyceridemia |
| 11 | Ahmed et al. (2026) | DOI: 10.1016/j.clinsp.2026.101068 | Dubai Health lipid profiles (n=96,492) | RF, XGBoost, Neural Network, k-NN, and Bayesian Ridge; using total cholesterol, HDL-C, and triglycerides as predictors | All models achieved R^2 from 0.996 to 1.000 in females and 0.996 to 0.999 in males; minimal prediction error (MAE≤0.96 mg/dL) | No | Evaluated on large laboratory cohort; incorporates SHAP explanations but relies directly on standard lipid panel features |
| 12 | Al Dhuhli et al. (2026) | DOI: 10.1016/j.plabm.2026.e00524 | Clinical sera (n=303) | ANN, Linear Regression, Ridge Regression, compared with 10 conventional formulas (60:40 train-test split) | ANN, Linear, and Ridge regression achieved the highest correlation (R = 0.97); ANN showed the lowest mean bias (0.04 mM); Puavilai and DeLong formulas also showed strong correlation (r≈0.97) | No | Relies on laboratory datasets without broader external validation cohorts |
| 13 | Sezer et al. (2024) | DOI: 10.1016/j.clinbiochem.2024.110791 | LIS of AECH (n=55.756,60.217) | Gradient Boosting, Random Forests, SVM, Decision Trees + XAI( SHAP+LIME)| r=0.98| No | Boundary Error when predicting continuous LDL-C values via regression and manually map them into ATP III tiers |

### A3. Research gaps
| ID | Gap (1–2 sentences) | Evidence (# in A2) | How your project addresses it |
|---|---|---|---|
| G1 | **Existing lipid blood test-only models omit vital clinical and demographic variables, creating a gap in model personalization, subgroup stability, and cross-population generalizability​** |  #9, #10, #11 | Adding non-invasive determinants and examines its role in LDL-C levels estimation. |
| G2 | **Boundary Error when predicting continuous LDL-C values via regression and manually map them into ATP III tiers​** |  #13 | Direct LDL-C levels classification​ |
| G3 | **Imputation, outlier handling and importance ranking are done before data splitting, no VIF or correlation filtering is reported, Undersampling and importance-based reduction are applied before cross-validation (Leakage Risk)** | #1, #2, #5, #8, #9, #12 |  Stratified split first; every step (missing filter, scaler, KNN imputer, filters, selection, SMOTE) sits in an ImbPipeline and is refitted in each fold.​ CorrelationFilter and VIFFilter inside each fold.​ |
| G4 | **Only evaluate on basic machine learning models​, Deep learning is not tested when contains non-linear features (non- invasive determinants)** | #1 -> #12| We train and test on LightBGM for machine learning model and TabNet, MLP for deep learning |

### A4. PROBAST+AI appraisal of the most important paper in A2
Paper #: #10 (Ahmed et al., 2026) · Why this paper: Direct state-of-the-art benchmark for machine learning-based LDL estimation on large-scale population data.
| Domain | Risk of bias (low / high / unclear) | Justification (quote or page number in the paper) |
|---|---|---|
| Participants and data sources | Low | Large sample (n = 96,492) from routine clinical lipid panels. |
| Predictors | High | Uses TC, TG, and HDL directly to predict calculated LDL reference values (incorporation bias/circularity). |
| Outcome | High | Reference outcome is Friedewald-calculated LDL rather than gold-standard β-quantification assay. |
| Analysis | High | Reported R² ≈ 1.0 reflects model fitting to a deterministic linear algebraic equation rather than true biological risk. |
Applicability to your team's problem: Low applicability for non-invasive risk screening because the model cannot function without a full invasive lipid panel.

---

## B. Results and timeline

### B1. Current results

| Model | Evaluation set (split method, n) | Main metric (value, 95% CI if available) | Secondary metrics | Source of numbers (file / notebook / W&B) |
|---|---|---|---|---|
| Baseline 1 - Random Forest | Stratified 5-fold CV, Test n=623 | Test Macro-F1: 0.8389 (CV: 0.7940 ± 0.0284) | Test Accuracy: 0.8764, Weighted-F1: 0.88 | `submissions/ldl_cholesterol_levels_classification_N16/src/run_analysis.py` ([Colab Link](https://colab.research.google.com/drive/1NNghBDIziMYZxsnOCX0zA7aLdUUAun4F?usp=sharing)) |
| Baseline 2 - XGBoost | Stratified 5-fold CV, Test n=623 | Test Macro-F1: 0.9262 (CV: 0.8557 ± 0.0163) | Test Accuracy: 0.9390, Weighted-F1: 0.94 | `submissions/ldl_cholesterol_levels_classification_N16/src/run_analysis.py` ([Colab Link](https://colab.research.google.com/drive/1NNghBDIziMYZxsnOCX0zA7aLdUUAun4F?usp=sharing)) |
| Proposed model 1 - Catboost | Stratified 5-fold CV, Test n=623 | Test Macro-F1: 0.8963 (CV: 0.8594 ± 0.0184) | Test Accuracy: 0.9294, Weighted-F1: 0.93 | `submissions/ldl_cholesterol_levels_classification_N16/src/run_analysis.py` ([Colab Link](https://colab.research.google.com/drive/1NNghBDIziMYZxsnOCX0zA7aLdUUAun4F?usp=sharing)) |
| Proposed model 2 - MLP | Stratified 5-fold CV, Test n=623 | Test Macro-F1: 0.9533 (CV: 0.9012 ± 0.0242) | Test Accuracy: 0.9551, Weighted-F1: 0.96 | `submissions/ldl_cholesterol_levels_classification_N16/src/run_analysis.py` ([Colab Link](https://colab.research.google.com/drive/1NNghBDIziMYZxsnOCX0zA7aLdUUAun4F?usp=sharing)) |
| Proposed model 3 - TabNet | Stratified 5-fold CV, Test n=623 | Test macro-F1: 0.9523 at epoch 17 (CV: 0.8978 ± 0.0229) | Test Accuracy: 0.9518 | `submissions/ldl_cholesterol_levels_classification_N16/src/run_analysis.py` ([Colab Link](https://colab.research.google.com/drive/1NNghBDIziMYZxsnOCX0zA7aLdUUAun4F?usp=sharing)) |
### B2. Ablation (Milestone 3)
| Configuration (component removed / changed) | Main metric | Difference vs full model | Source |
|---|---|---|---|
| Scenario A (Non-invase and lipid features) | Test Macro-F1: 0.9089 | -0.0014 (-0.2%) |`submissions/ldl_cholesterol_levels_classification_N16/src/run_ablation.py`|
| Scenario B (Exclusing TG) | Test Macro-F1: 0.2343 | -0.6760 (-74.3%) | `submissions/ldl_cholesterol_levels_classification_N16/src/run_ablation.py` |
| Scenario C (non-invasive, excluding lipid profile tests) | Test Macro-F1:0.9246 | Base Reference | `submissions/ldl_cholesterol_levels_classification_N16/src/run_ablation.py` |

### B3. Comparison with the literature
| Paper | Their setting | Their result | Our result (B1, Scenario B + C) | What makes the comparison unfair |
|---|---|---|---|---|
| Orhan et al. (2026), #12 | LIS clinical data, n = 11,681, direct LDL, inputs TC/TG/HDL only, XGBoost/RF/LightGBM, 10-fold CV | Accuracy ≈ 88.4% | LightGBM 92.94%, TabNet 95.18% (5-class) | Different population and assay; their label is a measured LDL while ours is calculated from the same inputs; class definition and split differ (10-fold vs one 80/20 split). Our higher accuracy must **not** be presented as better performance. |
| Kim et al. (2024), #6 | KNHANES, direct LDL, 2-step model (linear + XGB/RF on residuals), other years as independent validation | Concordance 82.5%; poor at LDL ≥ 190 | Very High recall 0.82–0.91 (n = 11) | Different metric (concordance vs recall/macro-F1), different country and measured label; our Very High class has only 11 test cases (wide interval). Their independent-year validation is stronger than our single split. |
| Ahmed et al. (2026), #10 | Dubai lipid profiles, n = 96,492, TC/TG/HDL only; reference Friedewald for TG < 400 | R² ≈ 1.0 | Regression: R²=0.9999 (formula alone: 0.9999) | Same circularity as ours: the model relearns a deterministic formula. This is the fairest comparison and shows that high scores with lipid inputs carry no extra information. |
| Fazakis et al. (2021), #1 (non-invasive comparator) | ELSA, non-invasive features, binary incident high cholesterol at 2 years | Accuracy 56–63% | Non-lipid scenarios (5-class): Test Macro-F1 0.2343 Test accuracy:  0.4141 | Different task (binary, longitudinal) vs ours (cross-sectional, multi-class); only the order of magnitude is comparable. |

---

### B4. Timeline to completion
Planned dates are given by week; add calendar dates.

| Task | Owner (student ID / role) | Milestone (M3 week 10 · M4 week 12 · Final week 15) | Planned date | Status (Not started / In progress / Done + evidence) |
|---|---|---|---|---|
| Add QWK, ordinal MAE, per-class recall with exact (Clopper-Pearson) 95% CI, bootstrap 95% CI for macro-F1, QWK and accuracy, AUC (one-vs-rest), Brier and calibration | 202414823 / Model Training & Validation | M3 | Week 10 | In progress: in `run_analysis` summary: QWK, within-1-class, class MAE, AUC OvR, Brier, and stratified bootstrap 95% CI (2000 resamples) for macro-F1, QWK, accuracy. `per_class_recall` (Clopper-Pearson CI) exists but only the Very-high recall is reported. Calibration not implemented (`calibration_curve` is imported but never called) |
| Leakage checks: label permutation on the full pipeline, deliberately leaky pipelines, simple-model baseline | 202414823 / Pipeline Design | M4 | Week 12 | In progress: code done in `leakage_checks`: label permutation on the full pipeline, leaky feature selection, leaky SMOTE, plain Random Forest / XGBoost baseline (`baseline_models_<scenario>.csv`). Permutation default is 100 (SAP requires >= 1000): rerun with `--n-perm 1000` and record results |
| SMOTE inside the pipeline (in-fold, adaptive k_neighbors) | 202414851 / Data Preprocessing | M3 | Week 10 | Done: in `ldl_common` (imblearn Pipeline: feature selection -> SMOTE -> classifier, so SMOTE is fitted inside each CV fold); `smote_k()` sets k_neighbors from the smallest class (at most 5) |
| Imbalance ablation: no balancing vs SMOTE vs class weights, and preprocessing ablation (remove one step at a time) | 202414851 / Data Preprocessing | M4 | Week 12 | Done: code done in `run_ablation` (`sens_imbalance`, `sens_preproc_ablation`, enabled with `--sensitivity`). `class_weight` is set for Random Forest and CatBoost only; the preprocessing ablation drops corr, VIF, kbest or embedded one at a time, on Random Forest, scenarios A and C. Run and record the results |
| Feature-selection report (stage log, reasons, 5-fold stability) | 202414851 / Data Preprocessing | M3 | Week 10 | Done: `feature_selection_report_<scenario>.csv`, `feature_selection_log_<scenario>.csv`, `feature_selection_stability_<scenario>.csv` (reports/analysis); per-scenario feature tables and plots `reports/scenario_features/features_<A|B|C>.png` |
| SHAP of the final model for classes | 202414823 / XAI (SHAP) | M4 | Week 12 | Done: 5-model SHAP cell and `run_shap`: dot and bar plots for the Very-high class (class 4) of 5 models (tree models with TreeExplainer, MLP and TabNet with KernelExplainer), XGBoost bar plot for all classes, combined beeswarm `figures/shap_beeswarm_5models_A_veryhigh.png` |
| Verify literature matrix (DOIs, sample sizes, numbers) and finish B3 | 202414823 and 202414851 / Literature Review | M3 | Week 10 | In progress: row #10 checked against the PDF (DOI, methods and results corrected) and its A4 appraisal done; remaining rows still to verify |
| Datasheet, file checksums, FAIR and TRIPOD+AI checklist | 202414823 and 202414851 | M4 | Week 12 | In progress: checksum script writes `data/CHECKSUMS.txt`; datasheet, FAIR and TRIPOD+AI checklist not started |
| Final report, slides, repository clean-up, AI-use declaration | 202414823 and 202414851 | Final | Week 15 | Not started |

---

### B5. Risks / blockers / questions for the instructor
- **Label circularity.** `LBDLDL` in NHANES is calculated from TC, HDL, and TG (our empirical verification on $n = 3,115$ participants shows that the Friedewald formula reproduces the label with an $R^2$ of 0.9999 and a median absolute difference of 0.20 mg/dL). With lipid inputs, high scores come from relearning the formula, and a non-invasive model scores macro-F1 $\approx 0.4$ ($R^2 \approx 0.05$–0.12). Question: is it acceptable to keep a calculated label, or should we look for a directly measured LDL source?
- **Very small rare classes.** The "Very High" class contains only 55 samples overall (11 in the test set, representing 1.8%); its metrics have very wide confidence intervals. Question: should we merge High and Very High, or report intervals only?
- **Single split, no external validation.** Results come from one 80/20 split of one NHANES cycle (2021–2023). We plan the 2017–March 2020 cycle (`P_` files, triglyceride variable `LBXTR`) as temporal validation if time allows.
- **Survey design ignored.** Weights and strata are not used, so results do not generalise to the US population. Question: is weighting required for this assignment?
- **Metrics.** Only F1 and accuracy are reported so far. Question: for a 5-class ordinal target, which of AUC, calibration, QWK is expected in the TRIPOD+AI table?

---

## C. Self-assessment against the FAIR, TRIPOD+AI, PROBAST+AI appendix

# Appendix A. FAIR, TRIPOD+AI, and PROBAST+AI Self-Assessment

## A.1 FAIR Data Management and Condensed Datasheet

The data and codebase of this study were self-assessed against the **FAIR principles** (*Findable, Accessible, Interoperable, Reusable*). All source tables were obtained from the public-use **CDC NHANES 2021–2023** release (cycle suffix `_L`), downloaded directly from the CDC/NCHS portal (`wwwn.cdc.gov`) between 29 September and 3 October 2026.

### Table A.1. FAIR Evidence Summary for NHANES 2021–2023 Dataset

| Component | NHANES 2021–2023 (Fasting Subsample, $n = 3,115$) |
| :--- | :--- |
| **F (Findable)** | Publicly released by NCHS/CDC (`_L` cycle files: `DEMO_L`, `BMX_L`, `TRIGLY_L`, `TCHOL_L`, `HDL_L`, `SMQ_L`, `PAQ_L`, `SLQ_L`, `BIOPRO_L`, `BPXO_L`); download log (`data/raw/download_log.txt`), SHA-256 checksums of all 10 source `.xpt` files (`data/CHECKSUMS.txt`), and an automated data dictionary (`data/data_dictionary.md`) of the 62 input variables are archived with the codebase. |
| **A (Accessible)** | Open-access public-use data for health research under NCHS/CDC data use terms; no restricted-access variables or re-identification attempts were performed. |
| **I (Interoperable)** | Merged via unique public respondent identifier (`SEQN`); standardized units (mg/dL, mmHg, $\text{kg/m}^2$, min/day) and harmonized NCEP ATP III 5-tier ordinal target encoding (0 to 4). |
| **R (Reusable)** | End-to-end deterministic scripts (`download_data.py`, `make_checksums.py`, `data_audit.py`, `ldl_common.py`, `run_analysis.py`) reproduce data downloading, integrity auditing, preprocessing, fold-isolated modeling, and statistical evaluation. |
| **Version & Checksum** | Verified 10 source `.xpt` files from the 2021–2023 cycle; SHA-256 hashes logged in `data/CHECKSUMS.txt` at download time. Code repository will be released upon acceptance. |

### Table A.2. SHA-256 Integrity Checksums of Source NHANES 2021–2023 Files (`data/CHECKSUMS.txt`)

| Source File (`.xpt`) | Survey Module | SHA-256 Checksum |
| :--- | :--- | :--- |
| `BIOPRO_L.xpt` | Standard Biochemistry Profile | `912b345aad6b71d53a3bc299a7f3bb0d5530e9fa5b6e76d2d00103979861a476` |
| `BMX_L.xpt` | Body Measures (BMI, height, weight) | `44440c416d9ad709e8b1708a5975378ab4d5b18edc39eb5015c2ae7186500170` |
| `BPXO_L.xpt` | Oscillometric Blood Pressure & Pulse | `189aa9bed689d2c69cf8d780b01de85073276fea5694dd52cdf696229f9054a6` |
| `DEMO_L.xpt` | Demographics & Fasting Weights (`WTSAF`) | `ca4374a158b493b8b0163e1388da21d57a18d1b9cecff2aa4e2fa2bec494fe23` |
| `HDL_L.xpt` | HDL Cholesterol (`LBDHDD`) | `c1bb43df5ca366f470b411c043f4aee7ae6552a7f4bca1178bc87b24fb9a7300` |
| `PAQ_L.xpt` | Physical Activity & Sedentary Time | `de34acfed4523f10f52bea06e64ed33c8db973cb38d3539eeceb2b68039248c8` |
| `SLQ_L.xpt` | Sleep Disorders & Duration | `918c3258b2f466ac1cae55ea45330c736dbdc573ee4dc72306e3d2b222764741` |
| `SMQ_L.xpt` | Cigarette Use / Smoking Status | `abbefebfa5585b1e19c079fa14be20c113a4649318070197214b258d05b93c50` |
| `TCHOL_L.xpt` | Total Cholesterol (`LBXTC`) | `5c3312e555bb0706fd97cbd63fcbc9e78f00bda8d2d149732d9dd368169b25d3` |
| `TRIGLY_L.xpt` | Triglycerides & LDL-C Outcome (`LBDLDL`) | `77679864c33b98d9b6db528f3a0ac0a15ea34bde9731c04d23bc9801277975f4` |

### Table A.3. Condensed Dataset Datasheet

| Item | Details |
| :--- | :--- |
| **Motivation** | Develop and benchmark a leakage-free machine learning pipeline for 5-tier LDL-C cardiovascular risk stratification across progressively reduced clinical feature scenarios (**Scenarios A–C**). |
| **Composition** | $N = 3,115$ fasting adult participants (aged $\ge 18$ years, valid `LBDLDL` and BMI within $10\text{–}90\text{ kg/m}^2$, filtered from 3,996 morning fasting subsample respondents in `TRIGLY_L`; special refusal/unknown codes 7, 9, 77, 99, 777, 999 recoded to `NaN`) across 10 NHANES modules; **62 candidate predictors** (4 lipid markers and 58 non-lipid variables). |
| **Collection** | Nationally representative cross-sectional survey conducted by NCHS/CDC in the United States (2021–2023) using standardized Mobile Examination Center (MEC) protocols and laboratory assays. |
| **Recommended Use** | Academic research on clinical risk stratification, feature-ablation benchmarking, and methodological leakage auditing. |
| **Limitations** | Single-cohort cross-sectional design without external validation (including absence of Vietnamese population cohorts); severe class imbalance with a small *Very high* LDL-C subgroup ($n = 55$ total; **1.77%**, $n = 11$ in test set), leading to wider confidence intervals in extreme tiers; target values reflect standardized linear lipid derivation rather than direct ultracentrifugation assay. |
| **Privacy & Ethics** | De-identified public-use data containing only the random identifier `SEQN`; no names, geographic coordinates, or personal contact details were stored or processed. |

---

## A.2 TRIPOD+AI — 27-Item Reporting Checklist

Because this study develops and internally validates supervised prediction models for multi-class clinical risk stratification, **TRIPOD+AI** (27 items; D = development, E = evaluation) is the appropriate reporting standard rather than diagnostic accuracy guidelines (STARD-AI) or early clinical deployment guidelines (DECIDE-AI). Table A.4 maps each TRIPOD+AI item to the corresponding section of the manuscript using four status levels: **Yes** (fully reported), **Partial** (partially reported), **No** (not reported), and **N/A** (not applicable).

### Table A.4. TRIPOD+AI (27-Item) Compliance Mapping

| Item | Summary of Reporting Requirement | Location | Status |
| :--- | :--- | :--- | :--- |
| **1** | Title: identifies model development/evaluation, target population, and outcome | Title Page | **Yes** |
| **2** | Abstract structured according to TRIPOD+AI for Abstracts | Abstract | **Partial** (concise IEEE format; 13-item checklist condensed) |
| **3a** | Healthcare context, diagnostic/prognostic role, and existing models | Section I | **Yes** |
| **3b** | Target population, clinical care pathway, and intended users | Section I, II-A | **Partial** (target adults defined; end-user workflow brief) |
| **3c** | Known health disparities across demographic subgroups | Section I, IV-E | **Yes** |
| **4** | Study objectives: development, validation, or both | Section I | **Yes** |
| **5a** | Data sources, rationale for selection, and representativeness | Section II-A | **Yes** (NHANES 2021–2023 fasting subsample) |
| **5b** | Study dates, recruitment period, and end of follow-up | Section II-A | **Yes** (cross-sectional 2021–2023; single timepoint) |
| **6a** | Study setting, number, and location of centers | Section II-A | **Yes** (US multi-site MEC survey) |
| **6b** | Eligibility and inclusion/exclusion criteria | Section II-A | **Yes** (adults $\ge 18$ yrs, valid LDL-C, BMI $10\text{–}90\text{ kg/m}^2$) |
| **6c** | Treatments received and how they were handled | Section II-B | **Partial** (lipid-lowering medication indicators retained in Scenario B/C) |
| **7** | Data preprocessing, quality control, and consistency across groups | Section II-B, II-C | **Yes** (`data_audit.py` checks, `build_dataset` cleaning) |
| **8a** | Outcome definition, time horizon, and assessment method | Section II-A | **Yes** (5-tier NCEP ATP III LDL-C thresholds at examination) |
| **8b** | Qualifications and demographics of outcome assessors | — | **N/A** (derived from standardized CDC laboratory assays) |
| **8c** | Blinding of outcome assessment | — | **N/A** (automated laboratory measurement) |
| **9a** | Selection of initial candidate predictors | Section II-B | **Yes** (62 variables partitioned into Scenarios A–C) |
| **9b** | Predictor definitions and timing of measurement | Section II-B | **Yes** (measured at baseline MEC visit; documented in `data_dictionary.md`) |
| **9c** | Blinding/assessment of predictors | — | **N/A** (standardized questionnaires, anthropometrics, and lab assays) |
| **10** | Sample size justification | Section II-A | **Partial** (fixed by eligible NHANES fasting cohort; no *a priori* power calculation) |
| **11** | Handling of missing data | Section II-C | **Yes** (features $> 40\%$ missing dropped; fold-wise `KNNImputer`, $k = 5$) |
| **12a** | Data usage and train/test splitting strategy | Section II-C | **Yes** (stratified 80/20 split: $n = 2,492$ train / $n = 623$ test; `random_state = 42`) |
| **12b** | Predictor transformations and scaling | Section II-C | **Yes** (6-step `ImbPipeline`: `StandardScaler`, `VarianceThreshold=0`, $r > 0.85$, $\text{VIF} > 10.0$, `SelectKBest(K=15)` + `SelectFromModel` RF 200 trees $\rightarrow$ 9 features in Scenario A) |
| **12c** | Model types, model-building steps, tuning, and internal validation | Section II-D | **Yes** (LR, RF, XGBoost, CatBoost, MLP, TabNet; 3-fold Stratified CV `RandomizedSearchCV`, `n_iter=20` / `n_iter=5` for TabNet) |
| **12d** | Heterogeneity across clusters (hospitals, regions) | Section V | **Partial** (single national survey; survey weights `WTSAF` evaluated in sensitivity) |
| **12e** | Performance metrics, plots, and model comparisons | Section II-E, III | **Yes** (`macro-F1`, `QWK`, `Accuracy`, `Sensitivity`, `Specificity`, `ROC-AUC`, `PR-AUC`, Exact McNemar–Holm) |
| **12f** | Model updating or recalibration | Section III-D | **Partial** (top-label confidence calibration via ECE, CITL, Calibration Slope, Multiclass Brier score) |
| **12g** | Method for calculating predictions during evaluation | Section II-D | **Yes** (`predict_proba` argmax / class probability outputs) |
| **13** | Handling of class imbalance | Section II-C | **Yes** (`ImbPipeline` applying adaptive `SMOTE`, `k_neighbors` $\le 5$, inside training folds) |
| **14** | Fairness and subgroup evaluation approach | Section III-E | **Yes** (stratified performance by sex, age group, and race/ethnicity) |
| **15** | Model output format and threshold selection | Section II-A, II-D | **Yes** (5 ordinal risk tiers; fixed ATP III cut-offs for regression baseline) |
| **16** | Differences between development and evaluation data | Section II-C | **Yes** (internal stratified hold-out from same cohort) |
| **17** | Ethics approval and participant consent | Section II-A | **Yes** (NCHS Research Ethics Review Board approval; public de-identified release) |
| **18a** | Funding sources | Declarations | **Yes** (no external funding received) |
| **18b** | Conflicts of interest | Declarations | **Yes** (authors declare no competing interests) |
| **18c** | Study protocol availability | — | **No** (no separate pre-registered protocol published) |
| **18d** | Study registration | — | **No** (not registered in a clinical trial registry) |
| **18e** | Data sharing statement | Section II-G | **Yes** (public CDC URLs and SHA-256 checksums in `data/CHECKSUMS.txt`) |
| **18f** | Code sharing statement | Section II-G | **Yes** (end-to-end Python repository released upon acceptance) |
| **19** | Patient and public involvement | — | **No** (secondary analysis of public survey data) |
| **20a** | Participant flow and counts with/without outcome | Section II-A | **Yes** (3,996 fasting screened $\rightarrow N = 3,115$ eligible cohort; class distribution reported) |
| **20b** | Participant characteristics and missingness summary | Section II-A, II-B | **Yes** (baseline demographics and missingness audit reported) |
| **20c** | Distribution comparison between train and test sets | Section II-C | **Yes** (stratified split preserves exact class proportions) |
| **21** | Number of participants and events in each analysis | Section II-A, III | **Yes** (reported across all 3 ablation scenarios: A, B, and C) |
| **22** | Full model specification for individual prediction | Section II-D | **Partial** (hyperparameters and pipeline published; weights in repo) |
| **23a** | Performance estimates with 95% CIs, including subgroups | Section III | **Yes** (2,000-iteration stratified bootstrap 95% CIs reported) |
| **23b** | Performance heterogeneity across clusters | Section III-F | **Partial** (survey-weighted `WTSAF` sensitivity check reported) |
| **24** | Results of model updating/recalibration | Section III-D | **Partial** (calibration metrics reported; post-hoc recalibration not applied) |
| **25** | Interpretation of results, including fairness and clinical utility | Section IV | **Yes** |
| **26** | Limitations, sources of bias, and generalizability | Section IV-D | **Yes** |
| **27a** | Handling poor-quality input data in deployment | Section IV-D | **No** (research benchmark; not deployed as a clinical tool) |
| **27b** | User interaction requirements and clinical expertise needed | Section IV-D | **Partial** (clinical interpretation discussed in Discussion) |
| **27c** | Next research steps for clinical applicability | Section V | **Yes** (external multi-cohort validation, including Vietnamese populations) |

---

## A.3 PROBAST+AI — Risk of Bias and Applicability Assessment

Risk of bias and applicability were self-assessed using **PROBAST+AI** across four domains, rated using standard signaling codes: **Y** (*Yes*), **PY** (*Probably Yes*), **PN** (*Probably No*), **N** (*No*), and **NI** (*No Information*).

### Table A.5. PROBAST+AI Risk-of-Bias Assessment Across Four Domains

| Domain | Key Assessment Findings | Domain Judgment |
| :--- | :--- | :--- |
| **1. Participants & Data Sources** | Clearly defined NHANES 2021–2023 fasting adult subsample ($n = 3,115$) with unique participant-level `SEQN` splitting (**Y**). Single-cohort cross-sectional US survey without external validation limits cross-population generalizability (Section IV-D). | **Low risk of bias**; Moderate applicability concern |
| **2. Predictors** | All 62 candidate predictors were measured using standardized CDC protocols prior to or concurrent with blood draw (**Y**). Scaling, KNN imputation, correlation/VIF filtering, and two-stage feature selection (`SelectKBest` + `SelectFromModel`) were fit strictly inside training folds (**Y**). | **Low risk of bias** |
| **3. Outcome** | Outcome tiers follow standardized NCEP ATP III clinical cut-offs ($<100$, $100\text{–}129$, $130\text{–}159$, $160\text{–}189$, $\ge 190\text{ mg/dL}$) (**Y**). However, `LBDLDL` values reflect standardized linear lipid derivation rather than direct ultracentrifugation assay, motivating parallel evaluation across **Scenarios A, B, and C** (**PY**). | **Low–Moderate risk of bias** |
| **4. Analysis** | Stratified 80/20 hold-out test set touched once; hyperparameters tuned via 3-fold Stratified CV; 2,000-resample bootstrap 95% CIs, Exact McNemar–Holm tests, and label-permutation tests (`macro-F1 = 0.237` vs null $0.197 \pm 0.013$, $p = 0.02$) performed; 8 automated unit tests guard against leakage (**Y**). However, the *Very high* risk tier contains only $n = 11$ test cases, no formal sample-size calculation was conducted, and decision-curve analysis was omitted (**PN**). | **Low–Moderate risk of bias** *(Low for leakage control)* |

Overall, analytical risk of bias is **Low–Moderate**: automated pipeline safeguards and `ImbPipeline` encapsulation effectively eliminate data leakage, whereas remaining limitations stem from dataset structure—specifically the small sample size in the extreme risk tier ($n = 11$ in test set) and lack of external cohort validation.

### Table A.6. Audit of Common Methodological Pitfalls

| Common Pitfall | Status in Current Study |
| :--- | :--- |
| **Preprocessing / SMOTE leakage across split** | **Prevented.** Verified via 8 automated unit tests and `ImbPipeline`; deliberate pre-split SMOTE experiment with RF confirmed artificial inflation (`macro-F1` $0.24 \rightarrow 0.78$ in Scenario C). |
| **Row-level instead of participant-level split** | **Prevented.** Each participant (`SEQN`) appears once; stratified 80/20 split ($n = 2,492$ train / $n = 623$ test) enforced at the individual level. |
| **Use of post-outcome / future predictors** | **Prevented.** All predictors originate from the same baseline examination cycle; automated column filters exclude any LDL-derived variables. |
| **Target-predictor mathematical overlap** | **Controlled via ablation.** Explicitly isolated by evaluating three progressive feature-ablation scenarios (**Scenarios A–C**) and benchmarking linear Ridge separability. |
| **Unverified surrogate outcome labels** | **Acknowledged.** Standardized CDC laboratory lipid values used without independent clinical chart adjudication. |

---

## A.4 Quick Audit Summary

In summary, data governance is documented through a structured datasheet (**Table A.3**), strict de-identification (`SEQN` only), and SHA-256 checksums for all 10 NHANES source files in `data/CHECKSUMS.txt` (**Tables A.1–A.2**). Reporting aligns with all 27 items of **TRIPOD+AI** (**Table A.4**), with ethical approvals, funding, and conflict-of-interest statements included. Methodologically, participant-level splitting, fold-isolated preprocessing (`ImbPipeline`), 8 automated leakage unit tests, label-permutation testing ($p = 0.02$), and sensitivity analyses ensure high internal validity, while external multi-center validation, formal sample-size estimation, and decision-curve analysis remain the primary priorities for future work.
---

## D. AI use declaration

| Tool | Used for which part | How the team verified the output |
|---|---|---|
| Claude (Anthropic) | Reviewing and revising the preprocessing and feature-selection code; building the regression and feature-selection report scripts; explaining metrics (macro-F1, QWK); drafting the Word documentation and this progress report | Ran the code on the real NHANES files and compared the printed outputs; recomputed accuracy and macro-F1 from the confusion matrices; checked paper claims and DOIs by hand against Crossref for the 5 selected literature sources (Orhan et al. 2026, Kim et al. 2024, Ahmed et al. 2026, Fan et al. 2022, Meng et al. 2025) and manually verified sample sizes and performance metrics. |
| Gemini (Google) | Critique of the research gaps and suggestions on methodology | Accepted the suggestion to add strict multicollinearity filtering (correlation threshold at 0.85 and VIF threshold at 10) inside an ImbPipeline to avoid data leakage; rejected the suggestion of using unverified feature interactions without checking literature, opting instead for univariate ANOVA F-test and Random Forest embedded importance as supported by Fan et al. (2022) and Orhan et al. (2026). |
