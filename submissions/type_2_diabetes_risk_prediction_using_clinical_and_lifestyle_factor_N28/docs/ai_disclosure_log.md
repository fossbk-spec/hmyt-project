# AI Disclosure Log — Group N28

**Project:** Type 2 Diabetes Risk Prediction Using Clinical and Lifestyle Factors (CDC BRFSS 2022)  
**Course:** ET4248E — Machine Learning in Healthcare (Class 176060)  
**Group Members:** Đinh Việt Khởi (202414848), Đặng Vũ Khánh Linh (202414849)  
**Advisor:** PhD. Hoàng Quang Huy  

---

## 1. Purpose of AI Tool Usage
During the execution of this academic project, generative AI assistants (Google Gemini) were used strictly as **productivity, formatting, and code-review aids**. All analytical decisions, clinical domain filtering rules, model training executions, numerical outputs, and final scientific interpretations were independently verified and executed by the authors.

## 2. Detailed Log of AI-Assisted Tasks

| Date | Stage | AI Tool Used | Specific Assistance & Prompt Scope | Human Verification & Action Taken |
| :--- | :--- | :--- | :--- | :--- |
| Nov 2026 | Data Exploration & Preprocessing | Google Gemini | Assisted in structuring `scikit-learn` `ColumnTransformer` pipelines and verifying CDC BRFSS 2022 variable recoding rules (`7, 9, 77, 99` $\rightarrow$ `NaN`) to prevent target leakage. | Authors manually audited the official CDC 2022 Codebook, wrote and executed the pipeline in `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb`, and verified cohort counts ($N = 86,786$). |
| Dec 2026 | Model Evaluation & Diagnostics | Google Gemini | Helped debug Python plotting syntax for 1,000-iteration bootstrap confidence intervals, probability calibration curves, ablation tables, and SHAP beeswarm plots. | Authors executed all experiments deterministically (`RANDOM_STATE = 42`) and cross-checked every metric against `model_results_summary.csv` and `ablation_results.csv`. |
| Dec 2026 | IEEE Report & Standards Alignment | Google Gemini | Assisted in formatting LaTeX/IEEE manuscript structure, BibTeX entries (`references.bib`), `data/datasheet.md`, and mapping items for TRIPOD+AI and PROBAST+AI self-assessments. | Authors reviewed every checklist item against actual experimental outputs, removed non-executed methods (e.g., SMOTE), and ensured strict consistency across report, slides, and repository files. |

## 3. Academic Integrity Statement
No fabricated data, synthetic results, or unverified citations were generated or retained. Every number, figure, and reference reported in the manuscript and repository is directly reproducible from `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb`.
