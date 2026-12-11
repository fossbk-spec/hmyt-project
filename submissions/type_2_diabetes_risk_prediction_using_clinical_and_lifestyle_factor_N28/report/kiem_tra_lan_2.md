# Progress Test 2 — N28 — type_2_diabetes_risk_prediction_using_clinical_and_lifestyle_factor
Fork: https://github.com/karma245/hmyt-project · Branch: gd5-proposed-model

Members (student ID or alias) and roles:
- 202414848: Team Lead, Data Engineering, Modeling & Calibration Pipeline
- 202414849: Literature Review, PROBAST+AI Appraisal & Technical Reporting

## A. Literature review and research gaps
### A1. Search strategy
| Source (PubMed, Scopus, IEEE Xplore, Google Scholar…) | Keywords / query | Year range | No. of hits | No. kept |
|---|---|---|---|---|
| PubMed | ("Type 2 Diabetes" OR "T2DM") AND ("BRFSS" OR "survey" OR "lifestyle") AND ("machine learning" OR "risk prediction") | 2020–2026 | 312 | 6 |
| IEEE Xplore | ("Type 2 Diabetes" OR "diabetes prediction") AND ("machine learning" OR "gradient boosting" OR "LightGBM" OR "XGBoost") | 2020–2026 | 184 | 3 |
| Google Scholar | "BRFSS" "Type 2 diabetes" "machine learning" calibration OR imbalance | 2020–2026 | 450 | 2 |

Inclusion / exclusion criteria: Included peer-reviewed studies (2020–2026) developing or validating tabular machine learning models for Type 2 Diabetes (T2D) screening/risk prediction using clinical, demographic, and self-reported lifestyle predictors. Excluded studies focusing solely on Type 1 or gestational diabetes, purely genomic/imaging modalities, or papers lacking quantitative discrimination metrics (ROC-AUC).

### A2. Literature matrix (≥ 10 papers, preferably from the last 3–5 years)
| # | Paper (authors, year) | DOI / link | Dataset (n, source) | Method | Main result (metric, value) | External validation? (yes / no) | Main limitation |
|---|---|---|---|---|---|---|---|
| 1 | Xie et al., 2019 | https://doi.org/10.2196/12859 | n = 138,146 (CDC BRFSS 2014) | Logistic Regression, Neural Network, RF, SVM | ROC-AUC = 0.7949 (Neural Network) | no | Conflated Type 1 and Type 2 diabetes under general diabetes indicator; lacked calibration evaluation |
| 2 | Dinh et al., 2019 | https://doi.org/10.1186/s12911-019-0918-5 | n = 23,604 (NHANES 1999–2014) | XGBoost, Random Forest, SVM, Logistic Regression | ROC-AUC = 0.8620 (XGBoost with lab markers); 0.7370 (without lab markers) | no | Relied heavily on invasive laboratory biomarkers (glucose, HbA1c) unavailable in community self-screening |
| 3 | Zhang et al., 2020 | https://doi.org/10.1016/j.ijmedinf.2019.104028 | n = 36,652 (Rural Henan Cohort, China) | Gradient Boosting Decision Tree (GBDT), RF, LR | ROC-AUC = 0.8720 (GBDT) | no | Single regional cohort with fasting plasma glucose included; limited generalizability to US survey populations |
| 4 | Kopitar et al., 2020 | https://doi.org/10.1038/s41598-020-68771-z | n = 3,723 (Slovenian primary care EHR) | LightGBM, XGBoost, Random Forest, Glmnet | RMSE = 0.838 (LightGBM); AUC = 0.859 | no | Small sample size from primary care clinical records rather than population-level lifestyle surveillance |
| 5 | Deberneh & Kim, 2021 | https://doi.org/10.3390/ijerph18063346 | n = 253,560 (NHIS Korea) | Random Forest, XGBoost, Logistic Regression, Ensemble | ROC-AUC = 0.7770 (Soft Voting Ensemble) | no | Severe class imbalance degraded F1-score; no probability calibration or Brier score reported |
| 6 | Fazakis et al., 2021 | https://doi.org/10.3390/ijerph18052256 | n = 1,923 (ELSA longitudinal cohort, UK) | Weighted Random Forest, Rotation Forest, SVM | ROC-AUC = 0.8420 (Ensemble) | no | Restricted to older adults (>= 50 years) and required blood biomarkers |
| 7 | Ravaut et al., 2021 | https://doi.org/10.1038/s41746-021-00494-5 | n = 2,137,346 (Ontario administrative health data, Canada) | Gradient Boosting (XGBoost) | ROC-AUC = 0.8026 (5-year T2D onset) | yes (temporal split) | Administrative billing codes lack granular daily lifestyle and physical/mental health self-reports |
| 8 | Krishnamoorthi et al., 2022 | https://doi.org/10.1155/2022/1684017 | n = 768 (Pima Indians Diabetes Dataset) | Logistic Regression, Random Forest, SVM, KNN | Accuracy = 0.8300; ROC-AUC = 0.8600 | no | Very small legacy dataset restricted to Pima Indian females; high risk of overfitting |
| 9 | Chang et al., 2022 | https://doi.org/10.3390/healthcare10071186 | n = 253,680 (CDC BRFSS 2015 subset) | Random Forest, CatBoost, XGBoost, Logistic Regression | Accuracy = 0.8630; ROC-AUC = 0.8200 (CatBoost) | no | Used pre-processed Kaggle BRFSS 2015 file without isolating T2D via DIABTYPE or reporting calibration slope |
| 10 | Syed & Khan, 2020 | https://doi.org/10.3390/healthcare8030344 | n = 4,896 (Saudi national survey) | Decision Tree, Random Forest, Logistic Regression | ROC-AUC = 0.8210 (Random Forest) | no | Regional demographic bias and lack of probability calibration diagnostics |
| 11 | Olisah et al., 2022 | https://doi.org/10.1016/j.compbiomed.2022.105673 | n = 5,200 (Clinical & survey diabetes cohorts) | Twice-growth Deep Neural Network (2GDNN) | Accuracy = 0.9724 (on clean clinical subset) | no | High complexity deep architecture with limited interpretability and lack of external validation |

### A3. Research gaps
| ID | Gap (1–2 sentences) | Evidence (# in A2) | How your project addresses it |
|---|---|---|---|
| G1 | Prior BRFSS-based ML studies rely on the broad diabetes indicator (`DIABETE4`), conflating Type 1 and Type 2 diabetes which have distinct etiologies and risk profiles. | #1, #9 | We explicitly filter the 13 US states administering the `DIABTYPE` module in CDC BRFSS 2022 to construct a clean Type 2 Diabetes vs. non-diabetes cohort (n = 86,786). |
| G2 | Most tabular ML diabetes studies report only discrimination metrics (ROC-AUC, Accuracy) while omitting probability calibration (Brier score, calibration-in-the-large, calibration slope) and 95% confidence intervals. | #1, #5, #8, #9 | We evaluate every model with 300-iteration bootstrap 95% CI for ROC-AUC alongside Brier score, calibration-in-the-large, and calibration slope, quantifying the trade-off introduced by class weighting. |
| G3 | Many high-performing models require invasive laboratory tests (HbA1c, fasting glucose) or lack ablation analysis quantifying the incremental value of socioeconomic and mental/physical health factors over basic anthropometrics. | #2, #3, #6 | We use strictly non-invasive self-reported factors and run a structured ablation comparing a 7-variable Core set against a 12-variable Expanded set incorporating lifestyle and socioeconomic indicators. |

### A4. PROBAST+AI appraisal of the most important paper in A2
Paper #: 1 (Xie et al., 2019, *JMIR*) · Why this paper: It is the foundational large-scale benchmark applying multiple machine learning classifiers to national CDC BRFSS data for non-invasive diabetes screening using questionnaire variables.

| Domain | Risk of bias (low / high / unclear) | Justification (quote or page number in the paper) |
|---|---|---|
| Participants and data sources | low | Uses nationally representative CDC BRFSS 2014 survey data with clear inclusion criteria (n = 138,146 respondents; Methods, p. 3). |
| Predictors | unclear | Relies entirely on self-reported telephone survey responses without clinical verification, introducing potential recall and social desirability bias (Discussion, p. 9). |
| Outcome | high | Outcome defined via self-reported physician diagnosis without distinguishing Type 1 from Type 2 diabetes, leading to outcome misclassification for T2D-specific risk modeling (Methods, p. 3; Limitations, p. 9). |
| Analysis | high | Evaluates discrimination (ROC-AUC = 0.7949) and sensitivity/specificity, but omits calibration plots/slopes, Brier scores, and handling of missing data bias beyond complete-case exclusion (Results, pp. 5–7). |

Applicability to your team's problem: High applicability in feature structure and non-invasive screening context, directly motivating our use of BRFSS 2022 with explicit `DIABTYPE == 2` filtering and full calibration/Brier reporting.

## B. Results and timeline
### B1. Current results
| Model | Evaluation set (split method, n) | Main metric (value, 95% CI if available) | Secondary metrics | Source of numbers (file / notebook / W&B) |
|---|---|---|---|---|
| Baseline 1: Logistic Regression (Core 7 vars, Milestone 2) | Stratified 80/20 test split (n_test = 17,358) | ROC-AUC = 0.7980 (0.7879–0.8081) | Balanced Acc = 0.7230; Accuracy = 0.7039; F1 = 0.3808; Brier = 0.1894; Cal Slope = 0.9075 | `model_results_summary.csv` (row 1) / Colab Notebook |
| Logistic Regression (Expanded 12 vars) | Stratified 80/20 test split (n_test = 17,358) | ROC-AUC = 0.8019 (0.7926–0.8116) | Balanced Acc = 0.7254; Accuracy = 0.7064; F1 = 0.3835; Brier = 0.1876; Cal Slope = 0.9117 | `model_results_summary.csv` (row 2) / Colab Notebook |
| Random Forest (Expanded 12 vars) | Stratified 80/20 test split (n_test = 17,358) | ROC-AUC = 0.8000 (0.7911–0.8093) | Balanced Acc = 0.7220; Accuracy = 0.7348; F1 = 0.3928; Brier = 0.1633; Cal Slope = 1.1014 | `model_results_summary.csv` (row 3) / Colab Notebook |
| Linear SVM Calibrated (Expanded 12 vars) | Stratified 80/20 test split (n_test = 17,358) | ROC-AUC = 0.8019 (0.7926–0.8116) | Balanced Acc = 0.5320; Accuracy = 0.8787; F1 = 0.1290; Brier = 0.0924; Cal Slope = 1.0182 | `model_results_summary.csv` (row 4) / Colab Notebook |
| XGBoost (Expanded 12 vars) | Stratified 80/20 test split (n_test = 17,358) | ROC-AUC = 0.8074 (0.7987–0.8166) | Balanced Acc = 0.7300; Accuracy = 0.6948; F1 = 0.3824; Brier = 0.1829; Cal Slope = 0.9346 | `model_results_summary.csv` (row 5) / Colab Notebook |
| Proposed model: LightGBM (Expanded 12 vars, Milestone 3) | Stratified 80/20 test split (n_test = 17,358) | ROC-AUC = 0.8072 (0.7986–0.8166) | Balanced Acc = 0.7322; Accuracy = 0.6955; F1 = 0.3842; Brier = 0.1822; Cal Slope = 0.9285 | `model_results_summary.csv` (row 6) / Colab Notebook |

Clinical interpretation of B1: For community screening where missing positive Type 2 Diabetes cases carries high clinical cost, Balanced Accuracy and sensitivity are prioritized over raw accuracy; Proposed LightGBM (Expanded) achieves the highest Balanced Accuracy (0.7322) and improves ROC-AUC by +0.0092 over Baseline 1 (0.8072 vs. 0.7980), whereas unweighted/calibrated Linear SVM achieves high raw accuracy (0.8787) and low Brier score (0.0924) only by predicting the majority negative class (Balanced Acc = 0.5320, F1 = 0.1290).

### B2. Ablation (Milestone 3)
| Configuration (component removed / changed) | Main metric | Difference vs full model | Source |
|---|---|---|---|
| Full LightGBM (Expanded 12 vars + `class_weight='balanced'`) | ROC-AUC = 0.8072; Balanced Acc = 0.7322; Brier = 0.1822 | Baseline (0.0000) | `ablation_results.csv` (row 1) |
| Ablation 1: Remove 5 lifestyle/socioeconomic vars (Core 7 vars only) | ROC-AUC = 0.8026; Balanced Acc = 0.7281; Brier = 0.1853 | ROC-AUC -0.0046; Balanced Acc -0.0041; Brier +0.0031 | `ablation_results.csv` (row 2) |
| Ablation 2: Remove `class_weight='balanced'` (Unweighted LightGBM) | ROC-AUC = 0.8073; Balanced Acc = 0.5302; Brier = 0.0915 | ROC-AUC +0.0001; Balanced Acc -0.2020; Brier -0.0907 | `ablation_results.csv` (row 3) |

### B3. Comparison with the literature
Our Proposed LightGBM model achieves ROC-AUC = 0.8072 (95% CI: 0.7986–0.8166) on BRFSS 2022, outperforming Xie et al. (2019, #1 in A2, ROC-AUC = 0.7949 on BRFSS 2014) and Deberneh & Kim (2021, #5 in A2, ROC-AUC = 0.7770 on NHIS Korea), and matching Ravaut et al. (2021, #7 in A2, ROC-AUC = 0.8026 on Ontario administrative data), while trailing Chang et al. (2022, #9 in A2, ROC-AUC = 0.8200 on BRFSS 2015) and Dinh et al. (2019, #2 in A2, ROC-AUC = 0.8620 on NHANES).

Factors making direct comparison **unfair / non-equivalent**:
1. **Outcome definition differences:** Xie et al. (#1) and Chang et al. (#9) predicted general diabetes (`DIABETE4`), whereas our cohort restricts cases strictly to confirmed Type 2 Diabetes (`DIABTYPE == 2`) across 13 reporting states (12.17% prevalence).
2. **Modality differences:** Dinh et al. (#2) and Zhang et al. (#3) incorporated invasive blood laboratory biomarkers (fasting plasma glucose, HbA1c, triglycerides), whereas our model relies solely on non-invasive questionnaire features; when Dinh et al. excluded lab biomarkers, their AUC dropped to 0.7370, well below our 0.8072.
3. **Survey year and feature availability:** CDC BRFSS 2022 is an even-year questionnaire that omits rotating core modules present in odd-year surveys (e.g., hypertension `BPHIGH` and cholesterol `TOLDHI` used in 2015/2019 studies).

### B4. Timeline to completion
| Task | Owner (student ID / role) | Milestone (M3 week 10 · M4 week 12 · Final week 15) | Planned date | Status (Not started / In progress / Done + evidence) |
|---|---|---|---|---|
| Data ingestion, 13-state `DIABTYPE` cohort filtering & cleaning (`brfss_2022_cleaned.pkl`) | 202414848 (Team Lead) | M3 week 10 | 2026-11-08 | Done (`brfss_2022_cleaned.pkl`, SHA-256 verified, n = 86,786) |
| Baseline Logistic Regression & multi-model benchmark + Ablation + 95% CI | 202414848 (Team Lead) | M3 week 10 | 2026-11-10 | Done (`model_results_summary.csv`, `ablation_results.csv`) |
| Literature matrix, PROBAST+AI appraisal & Progress Test 2 report | 202414849 (Reporter) | M3 week 10 | 2026-11-10 | Done (`submissions/.../report/kiem_tra_lan_2.md`) |
| Post-hoc probability calibration (Platt/Isotonic scaling) & reliability curves | 202414848 (Team Lead) | M4 week 12 | 2026-11-24 | In progress (addressing `Cal_In_The_Large = 0.2503` from class weighting) |
| SHAP feature importance explainability & subgroup fairness audit (sex/age/income) | 202414849 (Reporter) | M4 week 12 | 2026-11-24 | Not started |
| Final manuscript, presentation slides & week 15 Pull Request | 202414848 & 202414849 | Final week 15 | 2026-12-15 | In progress |

### B5. Risks / blockers / questions for the instructor
1. **Calibration distortion from `class_weight='balanced'`:** As quantified in B2 (Ablation 2), using `class_weight='balanced'` boosts Balanced Accuracy from 0.5302 to 0.7322 at a 0.5 threshold, but shifts predicted probabilities upward (`Cal_In_The_Large = +0.2503`, `Brier = 0.1822` vs. `0.0915` unweighted). In Milestone 4, we plan to decouple probability estimation from decision thresholding by training unweighted LightGBM (or applying isotonic calibration) and tuning the classification threshold via Youden's J statistic on cross-validation folds.
2. **Cross-sectional design & recall bias:** Because BRFSS is a cross-sectional telephone survey, predictors (e.g., current BMI, physical activity) are measured concurrently with self-reported diagnosis rather than strictly prior to onset ($T_0$), creating potential reverse causality (lifestyle changes after diagnosis) and self-report bias.
3. **Question for instructor:** For Milestone 4, would you recommend evaluating temporal external validation by testing our 2022-trained model on the CDC BRFSS 2023 dataset (across the subset of states administering `DIABTYPE` in 2023) to strengthen our TRIPOD+AI validation level?

## C. Self-assessment against the FAIR, TRIPOD+AI, PROBAST+AI appendix
### C1. FAIR — data
| Item | Answer | Evidence |
|---|---|---|
| Source, version, download date; checksum of the training file | CDC BRFSS 2022 Annual Survey Data (`LLCP2022XPT.zip`, v2022, downloaded 2026-11-10). SHA-256 `LLCP2022XPT.zip`: `b6319c949b7289f8020fc903c3c2d38fe7e0b28ad703dcd81547f5cd0c0dcfeb`; SHA-256 `LLCP2022.XPT`: `a65fc471134c04c136294055a9b0d2b1ecd1dec54b7675d1b8408a784e6e8ba4`; SHA-256 `brfss_2022_cleaned.pkl`: `3aa3c6da64a068bcc934e1b36aede1e2aff2179dca28316acc11238d2361d209` | CDC BRFSS 2022 portal (`https://www.cdc.gov/brfss/annual_data/2022/files/LLCP2022XPT.zip`) & Colab verification log |
| Licence / DUA; basis for being allowed to use the data | Public domain US federal public health surveillance dataset; freely accessible for research and educational use without restricted DUA | CDC BRFSS Open Data Policy |
| Datasheet: population, inclusion/exclusion criteria, variable definitions and units, limitations | Non-institutionalized US adults (>= 18 years) across 13 states administering the `DIABTYPE` module. Included: confirmed Type 2 Diabetes (`DIABETE4==1` & `DIABTYPE==2`, n = 10,559) and no diabetes (`DIABETE4==3`, n = 76,227); total n = 86,786 (12.17% positive). Excluded: Type 1, gestational, pre-diabetes, and states without `DIABTYPE`. 12 predictors: `AGE` (years, capped at 80), `SEX` (binary), `BMI` ($\text{kg/m}^2$), `GENHLTH` (1–5 scale), `PHYSHLTH` & `MENTHLTH` (days/month, 0–30), `EXERCISE` (binary), `SMOKE` (1–4 status), `ALCOHOL` (heavy drinking binary), `DIFFWALK` (binary), `EDUCATION` (1–4 level), `INCOME` (1–7 bracket). Limitation: self-reported telephone survey | CDC BRFSS 2022 Codebook & cleaning pipeline in Colab notebook |
| No patient identifiers | Yes; all direct personal identifiers, geographic sub-county codes, and small-cell details are stripped by CDC prior to public release | CDC BRFSS 2022 Privacy & Confidentiality Documentation |

### C2. Reporting guideline
Your research question: Can non-invasive clinical, physical/mental health, and lifestyle self-reports from the CDC BRFSS 2022 survey accurately discriminate and calibrate individual risk of Type 2 Diabetes among US adults without requiring invasive laboratory biomarkers?
- Matching reporting guideline (TRIPOD+AI / STARD-AI / DECIDE-AI) and why (Appendix §3.2): **TRIPOD+AI** (Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis — Artificial Intelligence extension), because our study develops and internally validates supervised machine learning prediction models estimating individual diagnostic/screening probability of Type 2 Diabetes.
- Checklist items met / total; items still missing: 21 / 27 TRIPOD+AI items met (title, background, data source, eligibility, predictors, outcome, sample size, missing data handling, model development, discrimination, calibration slope/CITL, Brier score, ablation). Still missing (6 items planned for M4): reliability calibration curves, decision curve analysis (net benefit), subgroup fairness/heterogeneity analysis, and model explainability (SHAP).
- Outcome, label, prediction time T0, variables available at T0: Outcome = Type 2 Diabetes status (`TARGET = 1` if `DIABETE4 == 1` and `DIABTYPE == 2`; `TARGET = 0` if `DIABETE4 == 3`). Prediction time $T_0$ = time of BRFSS cross-sectional survey interview; all 12 predictor variables are collected at $T_0$ via standardized questionnaire.

### C3. PROBAST+AI — self-appraisal of your project
| Domain | Risk of bias (low / high / unclear) | Evidence in the repo (file, line) | What you will do to reduce the risk |
|---|---|---|---|
| Participants and data sources | low | Colab notebook & `brfss_2022_cleaned.pkl` (86,786 records filtered by `_STATE` having `DIABTYPE` module) | Document exact state-level inclusion flow and compare respondent demographics against excluded states |
| Predictors | unclear | Colab notebook (`AGE`, `BMI`, `GENHLTH`, `PHYSHLTH`, `MENTHLTH`, `EXERCISE`, `SMOKE`, `ALCOHOL`, `DIFFWALK`, `EDUCATION`, `INCOME` mapped from BRFSS codes) | All predictors are standardized CDC variables collected uniformly, though self-reported BMI/lifestyle may suffer from recall bias |
| Outcome (watch for incorporation bias) | high | Colab notebook (`TARGET` derived from self-reported `DIABETE4` and `DIABTYPE`, independent of the 12 predictors so no incorporation bias, but lacks HbA1c/glucose lab confirmation) | Explicitly state undiagnosed diabetes in the control group (`DIABETE4 == 3`) and self-report error as primary limitations |
| Analysis (patient-level split, fit on train only, sample size, missing data) | low | Colab notebook (`train_test_split(..., stratify=y, random_state=42)`; `SimpleImputer`, `StandardScaler`, `OneHotEncoder` encapsulated inside `sklearn.pipeline.Pipeline` fit strictly on `X_train`) | Sample size is large (10,559 events for 12 predictors, EPV > 800). In M4, apply post-hoc calibration (isotonic/Platt) to fix `Cal_In_The_Large` shift |

Applicability (population, setting where the model would be used): Intended as a low-cost, non-invasive pre-screening triage tool in community health or telehealth settings to identify US adults (>= 18 years) at elevated risk of Type 2 Diabetes who should be referred for confirmatory HbA1c/fasting plasma glucose testing; not applicable to pediatric populations, gestational diabetes, or acute inpatient diagnosis.

### C4. Quick checklist (Appendix §7)
| Item | Met / Not yet | Evidence |
|---|---|---|
| Datasheet | Met | Summarized in C1 (population, inclusion/exclusion, 12 variables/units, limitations) |
| Data version + checksum | Met | CDC BRFSS 2022; SHA-256 checksums for `.zip`, `.XPT`, and `.pkl` recorded in C1 |
| No identifiers; basis for data use | Met | De-identified CDC public domain surveillance data (C1) |
| Correct reporting guideline + completed checklist | Not yet | TRIPOD+AI selected (21/27 met; 6 items including calibration plots and fairness scheduled for M4) |
| Outcome, label, T0 defined | Met | Defined in C2 (`DIABETE4 == 1` & `DIABTYPE == 2` at survey interview $T_0$) |
| Patient-level split; preprocessing fit on train only | Met | Stratified 80/20 split (1 respondent = 1 row); `ColumnTransformer` inside `Pipeline` fit only on `X_train` |
| Logistic regression baseline (or a suitable baseline, with reason) | Met | Logistic Regression (Core 7 vars) evaluated as Baseline 1 (ROC-AUC = 0.7980) |
| AUC + calibration (curve, in-the-large, slope) + Brier, with 95% CI | Not yet | ROC-AUC with 95% CI, Brier score, calibration-in-the-large, and calibration slope reported in B1; reliability curves scheduled for M4 |
| Is the sample size sufficient; applicability limits | Met | n = 86,786 with 10,559 T2D events (EPV > 800, far exceeding PROBAST EPV >= 20 rule); applicability limits stated in C3 |

## D. AI use declaration
| Tool | Used for which part | How the team verified the output |
|---|---|---|
| Gemini | Structuring the markdown template, debugging pandas filtering (`_STATE` module selection), and writing bootstrap CI / calibration metric functions | All Python scripts were executed directly by the team in Google Colab on the official CDC BRFSS 2022 dataset; every metric in B1/B2 and SHA-256 checksum in C1 was cross-checked against `model_results_summary.csv` and `ablation_results.csv` |
