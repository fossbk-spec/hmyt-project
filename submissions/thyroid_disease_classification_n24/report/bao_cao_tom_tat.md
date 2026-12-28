# An Explainable Clinical Decision Support System for Three-Class Hypothyroidism Classification Using Machine Learning, Rule-Based Reasoning, and Retrieval-Augmented Generation

- **Course:** ET4248 — Machine Learning in Healthcare (Class `176060`)
- **Group:** `n24` (`202414878`, `202414880`)
- **Full IEEE Manuscript:** [`N24_Final_Thyroid_CDSS_Report.docx`](N24_Final_Thyroid_CDSS_Report.docx) / [`N24_Final_Thyroid_CDSS_Report.pdf`](N24_Final_Thyroid_CDSS_Report.pdf)

---

# Abstract

Diagnostic evaluation of thyroid dysfunction from biochemical serum panels is severely challenged by extreme class imbalance, incomplete laboratory profiles, and diagnostic blindspots between primary and central hypothyroidism. In this work, we developed and verified **Thyroid-CDSS**, an explainable clinical decision support prototype for three-class hypothyroidism classification (`negative`, `compensated hypothyroid`, `primary hypothyroid`) on the UCI Allhypo corpus (`2,751` deduplicated development records and `972` isolated held-out test records; `secondary hypothyroid` $N=2$ excluded from statistical modeling and routed to a safety guardrail). Using strictly isolated per-fold preprocessing (`KNNImputer` $k=5$ in $\ln(\text{TSH})+z$-score space, logarithmic skew transformation, standardization, and `class_weight="balanced"`), the deployed `TH2` `HistGradientBoostingClassifier` (21 clinical features without administrative `*_measured` flags) achieved **99.59%** accuracy, **99.85%** macro-recall (95% CI: `99.70–99.96%`), **98.19%** macro-F1 (95% CI: `96.35–99.57%`), **99.78%** OvR PR-AUC (95% CI: `99.37–100.00%`), and **99.98%** OvR ROC-AUC (95% CI: `99.95–100.00%`) on the held-out test set, achieving **100.0%** sensitivity on both minority classes (`40/40` compensated, `31/31` primary) and **99.86%** macro-specificity (`100.00%` negative, `99.68%` compensated, `99.89%` primary). Exact `TreeSHAP` attributions, 9 digitized Quinlan `C5.0` rules, `DEC-004` central hypothyroidism safety override, and Hybrid RAG (`ChromaDB` + `BM25`) with `Gemini 3.1 Flash-Lite` (plus 7-point `ResponseValidator` and deterministic fallback) are integrated in a local FastAPI + Zero-npm SPA system.

**Index Terms:** *Hypothyroidism, Clinical Decision Support System, Machine Learning, Explainable Artificial Intelligence, Retrieval-Augmented Generation.*

---

# I. Introduction

Hypothyroidism is a prevalent endocrine disorder characterized by insufficient thyroid hormone production. On routine screening panels, extreme class imbalance (over 92% negative cases) creates asymmetric clinical error costs: False Negatives (FN) miss overt primary or compensated hypothyroidism and delay levothyroxine therapy, whereas False Positives (FP) trigger unnecessary repeat testing and specialist referrals. Given an input vector $X$ of biochemical assays (`TSH`, `TT4`, `FTI`, `T3`, `T4U`), demographics (`age`, `sex`), and clinical history flags, the objective is to predict $Y \in \{\text{negative}, \text{compensated hypothyroid}, \text{primary hypothyroid}\}$ while flagging suspected central hypothyroidism (`TSH <= 6.0` with low `TT4` or `FTI`) outside the 3-class ML scope.

---

# Related Work

A structured comparison of 13 peer-reviewed studies and benchmarks reviewed for problem formulation and baseline benchmarking is summarized below (including dataset scale, validation protocol, methods, results, XAI, and technical limitations):

| Author, Year | Dataset | Method | Result | XAI | Technical Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Hu et al., 2022 [@hu2022thyroid] | 176,727 subjects (4 hospitals) | CatBoost, ANN, SVM, LR, RF | AUROC 90.9% (ext. 94.0%) | Tree SHAP | Single-country tertiary hospitals; lacks autoantibody titers; retrospective EHR |
| Akter & Mustafa, 2024 [@akter2024thyroid] | UCI thyroid variant (6,916 rows) | XGBoost, RF, AdaBoost + SMOTE-ENN | Acc 99.13%, F1 0.9915 | SHAP, LIME | Resampling applied before train/test partitioning (leakage risk); binary label only |
| Topşir et al., 2025 [@topsir2025thyroid] | UCI 3-class subset (7,200 rows) | RF, XGBoost, KNN, KAN + CTGAN | RF+GAN Acc 0.9949, F1 0.9800 | Feature imp. | Potential GAN mode collapse; fold isolation of synthetic generator unspecified |
| Dablain et al., 2023 [@dablain2023deepsmote] | Tabular benchmarks incl. Thyroid | DeepSMOTE | Macro-F1 0.741 → 0.884 | t-SNE latent | High computational cost; sensitive to autoencoder reconstruction tuning |
| Gu et al., 2026 [@gu2026rai] | 550 thyroid cancer patients | ANN, LR, RF, XGBoost | ANN AUC 0.932, Acc 0.873 | ANN weights, DCA | Single medical center; small sample size; lacks external validation |
| Lu et al., 2025 [@lu2025graves] | 1,292 Graves' disease patients | RF, LightGBM, CatBoost, SVM | RF AUC 0.950 (ext. 0.924) | SHAP waterfall | Retrospective single-ethnicity cohort; external AUC degradation |
| Shen et al., 2026 [@shen2026gestational] | 407 pregnant women | Lasso, LightGBM, XGBoost, LR, RF | Lasso AUC 0.918, Acc 0.835 | SHAP, PDP | Small cohort; trimester-specific reference ranges need external calibration |
| Zhang et al., 2026 [@zhang2026ultrasound] | 390 thyroid ultrasound images | ResNet50 + CatBoost | Acc 0.8718, AUC 0.9038 | Grad-CAM | Small sample; imaging modality only; operator-dependent acquisition |
| Hu et al., 2026 [@hu2026hashimoto] | 1,750 Hashimoto's patients | RF-6, XGBoost, LightGBM, SVM | AUC 0.872 test (0.823 ext.) | SHAP, nomogram | Retrospective EHR; lacks longitudinal antibody trajectories |
| Arik & Pfister, 2021 [@arik2021tabnet] | Standard tabular benchmarks | TabNet | Forest Cover Acc 96.99% | Feature masks | Sensitive to sparsity coefficients; slower convergence on smaller tables |
| Guleria et al., 2022 [@guleria2022hypothyroidism] | WEKA hypothyroid (3,772 rows) | Naive Bayes, J48, RF, ANN | DT 99.58%, RF 99.31% | None | Accuracy-centered; failed on secondary class; no patient-level deduplication |
| Saleem et al., 2026 [@saleem2026ensemble] | Private cohort (1,394 rows) | Soft-voting (SVM, RF, GB) | Acc 88%, Macro-F1 0.87 | Feature imp. | Support discrepancies; no external validation; omits compensated class |
| Seelam, 2023 [@seelam2023hypothyroid] | UCI Hypothyroid (3,772 rows) | DT, LR, Gaussian NB | DT 99.87%, NB 45.96% | None | Collapses labels into binary target; single split without CV |

---

# II. Methodology

1. **Dataset & Leakage Control:** Official UCI Allhypo train (`data/allhypo.data`, 2,800 raw rows) and held-out test (`data/allhypo.test`, 972 rows) partitions [@dua2019uci]. `StatelessCleaner` removes `secondary hypothyroid` ($N=2$ in train, $N=0$ in test), sets implausible `age` outside $[0, 110]$ to `NaN`, drops empty `TBG`/`TBG_measured`/`FTI_measured`, and removes 47 exact duplicate training rows, yielding `2,751` development rows (`2,541` negative, `147` compensated, `63` primary).
2. **Fold-Isolated Preprocessing & Feature Sets:** `ThyroidPreprocessor` wraps `KNNImputerWrapper` ($k=5$, distance-weighted in $\ln(\text{TSH})+z$-score space), `SkewTransform` ($\ln(\text{TSH})$), and `StandardScaler` inside `sklearn.pipeline.Pipeline`, fitted strictly within each fold of 15-fold `RepeatedStratifiedKFold` (`5` splits × `3` repeats, `random_state=42`). Two feature sets are compared in an ablation study: **TH1** (25 features including 4 `*_measured` flags) vs. **TH2** (21 pure clinical features dropping the 4 administrative flags).
3. **Models, XAI, Rules & RAG-LLM:** `HistGradientBoostingClassifier` and `RandomForestClassifier` trained with `class_weight="balanced"`; local explanations via `shap.TreeExplainer` (`tree_path_dependent`, raw log-odds) [@lundberg2017shap]; 9 digitized Quinlan `C5.0` rules [@quinlan1987simplifying] with `DEC-004` central hypothyroidism safety warning [@persani2018eta]; and Hybrid RAG (`ChromaDB` + `BM25`) [@lewis2020rag] paired with `Gemini 3.1 Flash-Lite`, 7-point `ResponseValidator`, and deterministic `TemplateExplainer` fallback.

---

# III. Results

### A. 15-Fold Cross-Validation & Held-Out Test Performance (`N = 972`)

Metrics below correspond directly to `src/machine_learning/artifacts/test_results.json`:

| Feature Set | Model | Accuracy (%) | Macro-Recall (%) | Macro-F1 (%) | OvR PR-AUC (%) | Recall Comp. (%) | Recall Prim. (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TH1 (25 feat.) | HistGradientBoosting | 99.7942 | 99.926 | 99.0223 | 99.6176 | 100.0 | 100.0 |
| TH1 (25 feat.) | RandomForest | 99.3827 | 99.778 | 97.2597 | 99.9197 | 100.0 | 100.0 |
| **TH2 (21 feat.)** | **HistGradientBoosting** | **99.5885** | **99.852** | **98.1919** | **99.7774** | **100.0** | **100.0** |
| TH2 (21 feat.) | RandomForest | 99.2798 | 99.741 | 96.8676 | 99.1277 | 100.0 | 100.0 |

- **Specificity (One-vs-Rest on Held-Out Test, derived from `confusion_matrix` in `test_results.json`):** For the deployed **TH2 HistGradientBoosting** model (`confusion_matrix = [[897, 3, 1], [0, 40, 0], [0, 0, 31]]`), per-class Specificity (TNR) is **100.00%** for `negative` (`71/71`), **99.68%** for `compensated hypothyroid` (`929/932`), and **99.89%** for `primary hypothyroid` (`940/941`), yielding a **99.86%** macro-specificity (and `99.93%` for TH1 HGB, `99.79%` for TH1 RF, `99.75%` for TH2 RF).
- **95% Bootstrap Confidence Intervals (`B = 2000`, `calibration_and_ci_results.json`) for TH2 HGB:** Macro-Recall `99.85% (95% CI: 99.70–99.96%)`, Macro-F1 `98.19% (95% CI: 96.35–99.57%)`, OvR PR-AUC `99.78% (95% CI: 99.37–100.00%)`, OvR ROC-AUC `99.98% (95% CI: 99.95–100.00%)`.
- **Calibration Analysis:** Held-out multiclass Brier score is `0.008257` (vs. `0.138377` null baseline), with calibration slopes `< 1.0` (`0.457` negative, `0.483` compensated, `0.544` primary) due to `class_weight="balanced"` log-odds shifting; out-of-fold Platt scaling analysis is documented in `src/machine_learning/eval_posthoc_calibration.py`.

---

# Discussion

1. **Ablation & Shortcut Mitigation (TH1 vs. TH2):** Dropping the 4 administrative `*_measured` indicators reduced held-out Macro-F1 by only `0.83` percentage points (`99.02%` vs. `98.19%`) while preventing administrative shortcut learning when deploying to clinical workflows.
2. **Error Analysis & Rule Provenance:** On the held-out test set, TH2 HGB produced zero False Negatives on both disease classes (`40/40` compensated, `31/31` primary) and only `4` False Positives (`3` negative → compensated, `1` negative → primary) near borderline TSH/FTI thresholds. Historical audit further established an `88.5%` training overlap between Quinlan's 1987 rule corpus and UCI Allhypo, confirming that `C5.0` rules serve as an audit baseline rather than an independent clinical gold standard.
3. **Limitations:** (i) Garvan referral cohort bias (higher prevalence than primary screening); (ii) absence of unique `patient_id` keys in the public UCI dataset (11 test records share identical rounded feature vectors with train records); (iii) uncalibrated raw `predict_proba()` outputs under `class_weight="balanced"`; (iv) `secondary hypothyroid` ($N=2$) handled strictly via `DEC-004` safety override; and (v) investigational research prototype status — not validated for autonomous clinical diagnosis.

---

# IV. Conclusion

Thyroid-CDSS demonstrates high sensitivity (`100.0%` minority recall) and full mathematical interpretability (`TreeSHAP` additivity residual `< 1e-13`) on the UCI Allhypo benchmark while enforcing zero-leakage preprocessing, deterministic `C5.0`/`DEC-004` clinical safety guardrails, and grounded RAG explanations.

---

# AI and AI-Assisted Technologies Disclosure

Google Gemini (`gemini-3.1-flash-lite`) is used exclusively inside the clinical narrative layer (`src/llm/`) grounded on local Hybrid RAG passages and audited by a 7-point `ResponseValidator`; it never overrides ML predictions or `DEC-004` safety alerts. Claude, ChatGPT, and Antigravity assisted with code modularization, debugging, and manuscript/formatting verification. Complete prompt logs are recorded in `docs/ai_disclosure_log.md`. The authors verified all code and outputs and assume 100% responsibility for this work.

---

# CRediT Author Contributions

- **202414878:** Conceptualization, Methodology, Software, Validation, Formal analysis, Writing – original draft (`50%`).
- **202414880:** Data curation, Investigation, Software, Visualization, Writing – review & editing (`50%`).

---

# References

Full bibliographic records with verified DOIs and URLs are provided in [`references.bib`](references.bib) and Sections IV of [`N24_Final_Thyroid_CDSS_Report.docx`](N24_Final_Thyroid_CDSS_Report.docx) ([1]–[18]).
