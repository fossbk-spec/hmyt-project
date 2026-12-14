# Datasheet for Dataset: Sanitized CDC BRFSS 2022 Type 2 Diabetes Cohort (Group N28)

## 1. Motivation
* **For what purpose was the dataset created?**
  This analytical dataset was curated and sanitized by Group N28 (Machine Learning in Healthcare — ET4248E, Hanoi University of Science and Technology) to develop and evaluate a reproducible, zero-leakage machine learning pipeline for non-invasive community screening of Type 2 Diabetes (T2D) using clinical, lifestyle, and socioeconomic indicators.
* **Who created the dataset and on behalf of which entity?**
  * **Primary Source:** U.S. Centers for Disease Control and Prevention (CDC), Population Health Surveillance Branch — *2022 Behavioral Risk Factor Surveillance System (BRFSS)*.
  * **Sanitized Analytical Subset & Preprocessing Pipeline:** Group N28 — Đinh Việt Khởi (MSSV: 202414848) and Đặng Vũ Khánh Linh (MSSV: 202414849), School of Electrical and Electronic Engineering (SEEE), HUST, under the supervision of Ph.D. Hoàng Quang Huy.
* **Who funded the creation of the dataset?**
  The underlying 2022 BRFSS survey was funded and administered by the U.S. CDC in collaboration with U.S. state and territorial health departments. The analytical curation was conducted as non-funded academic coursework for ET4248E.

---

## 2. Composition
* **What do the instances that comprise the dataset represent?**
  Each instance represents a unique, non-institutionalized adult respondent ($\ge 18$ years old) residing in one of the 13 U.S. jurisdictions that administered the optional Diabetes Classification Module (`DIABTYPE`) during the 2022 BRFSS telephone survey.
* **How many instances are there in total?**
  * **Working Raw BRFSS Reference File:** $356,158$ respondent records across $284$ raw variables (filtered from the full 2022 BRFSS release).
  * **Final Sanitized Analytical Cohort:** $N = 86,786$ eligible adults across $12$ non-invasive predictors plus $1$ binary target label (`target_type2`).
  * **Class Distribution (Imbalance Ratio $1 : 7.22$):**
    * **Class 0 (No Diagnosed Diabetes):** $76,227$ records ($87.83\%$)
    * **Class 1 (Diagnosed Type 2 Diabetes):** $10,559$ records ($12.17\%$)
  * **Deterministic Stratified Partition (`random_state = 42`):**
    * **Training Set ($80\%$):** $n = 69,428$ ($60,981$ Class 0; $8,447$ Class 1)
    * **Held-Out Test Set ($20\%$):** $n = 17,358$ ($15,246$ Class 0; $2,112$ Class 1)
* **What data does each instance consist of?**
  Tabular structured survey responses standardized according to the official CDC BRFSS 2022 Codebook, partitioned into two nested predictor sets for ablation analysis:
  1. **Core Feature Set (7 predictors):**
     * `BMI`: Computed Body Mass Index ($\text{kg/m}^2$, continuous numerical)
     * `AGE`: Standardized adult age bracket (`AGE_GROUP` / `_AGEG5YR`, ordinal/categorical)
     * `SEXVAR`: Biological sex of respondent (binary/categorical)
     * `SMOKE100`: Lifetime smoking status — smoked at least 100 cigarettes (binary/categorical)
     * `EXERANY2`: Participation in physical activity or exercise outside regular job in the past 30 days (binary/categorical)
     * `EDUCATION`: Highest educational attainment level (`_EDUCAG`, ordinal/categorical)
     * `INCOME`: Annual household income bracket (`_INCOMG1`, ordinal/categorical)
  2. **Additional Concurrent Health & Access Predictors (5 predictors — forming the Expanded 12-feature set):**
     * `GENHLTH`: Self-rated general health status from 1 (Excellent) to 5 (Poor)
     * `PHYSHLTH`: Number of days during the past 30 days when physical health was not good (0–30 days)
     * `MENTHLTH`: Number of days during the past 30 days when mental health was not good (0–30 days)
     * `MEDCOST1`: Could not see a doctor in the past 12 months because of cost (binary/categorical)
     * `CHECKUP1`: Length of time since last routine medical checkup (ordinal/categorical)
  3. **Binary Target Variable (`target_type2`):**
     * `Y = 1` (Type 2 Diabetes): Respondents answering `DIABETE4 = 1` ("Yes") AND `DIABTYPE = 2` ("Type 2").
     * `Y = 0` (No Diabetes): Respondents answering `DIABETE4 = 3` ("No").
* **Are any subpopulations or records excluded?**
  Yes. To eliminate clinical confounding and target leakage:
  * Jurisdictions not administering the optional `DIABTYPE` module in 2022 were excluded.
  * Respondents with Type 1 diabetes (`DIABTYPE = 1`), gestational diabetes only (`DIABETE4 = 2`), prediabetes/borderline status (`DIABETE4 = 4`), or missing/refused target responses (`7`, `9`, `NaN`) were excluded.
  * All direct diagnosis flags, insulin/oral diabetes medication indicators, and post-diagnosis clinical exam variables (e.g., HbA1c checks, eye/foot exams) were strictly removed from the feature matrix.
* **Is any information missing from individual instances?**
  BRFSS special refusal/unknown codes (`7`, `9`, `77`, `99`) in predictor columns were recoded to `NaN` prior to splitting. Missing values are imputed strictly inside a `scikit-learn` `ColumnTransformer` fitted only on the Training partition ($n = 69,428$): median imputation for continuous numerical variables and most-frequent imputation for categorical variables.
* **Does the dataset contain data that might be considered confidential or offensive?**
  No. The dataset is fully de-identified by the U.S. CDC prior to public release, stripping all direct personal identifiers (names, phone numbers, exact street addresses, SSNs).

---

## 3. Collection Process
* **How was the data associated with each instance acquired?**
  Data were collected by state health departments and the U.S. CDC via Computer-Assisted Telephone Interviewing (CATI) across both landline and cellular telephone frames using random-digit-dialing (RDD) sampling.
* **Over what timeframe was the data collected?**
  Interviews were conducted continuously throughout calendar year 2022 (January 1, 2022 – December 31, 2022).
* **Were any ethical review processes conducted?**
  The U.S. CDC BRFSS protocol is approved as public health surveillance and released as de-identified Public Domain data. Secondary analysis of de-identified public CDC BRFSS records is exempt from Institutional Review Board (IRB) review.

---

## 4. Preprocessing, Cleaning, and Labeling
* **Was any preprocessing/cleaning/labeling of the data done?**
  Yes. All steps are implemented deterministically in `src/Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` (`random_state = 42`):
  1. Automated download and extraction of the official CDC 2022 XPT archive (`LLCP2022XPT.zip`).
  2. Filtering to the 13 `DIABTYPE`-participating jurisdictions and constructing the binary T2D outcome (`Y in {0, 1}`).
  3. Recoding BRFSS missingness codes (`7, 9, 77, 99`) to `NaN` and removing post-diagnosis leakage features.
  4. Stratified 80/20 train-test split (`n_train = 69,428`, `n_test = 17,358`) performed **before** any imputation, scaling (`StandardScaler`), or encoding (`OneHotEncoder`) to ensure zero data leakage.
  5. Class imbalance ($1:7.22$) addressed via cost-sensitive class weighting (`class_weight='balanced'`) during model training without synthetic oversampling (no SMOTE on test or validation folds).

---

## 5. Uses and Limitations
* **Has the dataset been used for any tasks already?**
  Used in Group N28's benchmark study comparing Logistic Regression (Core 7 & Expanded 12), Random Forest, Linear SVM (Calibrated), XGBoost, and LightGBM on held-out test discrimination, calibration, ablation, and SHAP explainability.
* **What are the known limitations and biases?**
  1. **Cross-Sectional Self-Report:** Captures prevalent self-reported diagnosis at interview rather than longitudinal incident diabetes onset, without laboratory HbA1c or fasting plasma glucose confirmation (undiscovered T2D cases may exist in Class 0).
  2. **Geographic Coverage:** Restricted to the 13 U.S. states/territories administering the optional `DIABTYPE` module in 2022.
  3. **Unweighted Sample Estimates:** Survey design weights (`_LLCPWT`) were not applied during model fitting; reported metrics reflect unweighted analytical sample performance.
  4. **Concurrent Behavioral Indicators:** Self-rated health (`GENHLTH`), `CHECKUP1`, and `BMI` reflect status at interview and may include post-diagnosis medical or lifestyle adjustments.

---

## 6. Distribution and Maintenance
* **How will the dataset be distributed?**
  * **Raw Public Source:** U.S. CDC 2022 BRFSS Survey Data and Documentation (`https://www.cdc.gov/brfss/annual_data/annual_2022.html`, direct archive `https://www.cdc.gov/brfss/annual_data/2022/files/LLCP2022XPT.zip`).
  * **Reproducible Sanitization Code:** Hosted in Group N28's submission directory (`src/Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb`) in the `hmyt-project` repository (Pull Request #35).
* **Dataset Version, Download Date & Checksum Verification (per Instructor Review):**
  * **Official Release Version:** CDC BRFSS 2022 Annual Survey Data (`LLCP2022XPT.zip`, ASCII/SAS Transport XPT format, published August 2023).
  * **Acquisition / Download Date:** November 2026 (automated retrieval via official CDC archive URL in `src/Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb`).
  * **Cryptographic Integrity Checksum (SHA-256 / MD5):** Computed dynamically at runtime upon downloading `LLCP2022XPT.zip` in Cell 1 of `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` (`hashlib.sha256` / `hashlib.md5`) to verify bit-level integrity against archive truncation before XPT extraction.
* **License / Terms of Use:**
  The underlying CDC BRFSS 2022 dataset is a work of the U.S. Federal Government in the **Public Domain** (CC0 / unrestricted public access). Group N28's preprocessing scripts and documentation are released under the repository's open academic license (MIT).
