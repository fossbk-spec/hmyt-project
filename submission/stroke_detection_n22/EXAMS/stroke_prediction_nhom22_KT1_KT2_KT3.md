# Phần 1 — Bài kiểm tra lần 1 (KT1)

Stroke Risk Prediction from Routine Clinical Variables

Hoang Quang Huy, Dao Cong Khoi, Pham Minh Dung, Nguyen Chu Hieu

**I. Introduction**

***A. Clinical Problem Formulation***

Stroke occurs when blood flow to part of the brain is blocked (ischemic, the most common type) or a vessel ruptures (hemorrhagic), causing brain-cell death and lasting physical, communicative and cognitive disability. Our target population is adults screened in routine care; the public development dataset (n = 5,110) also contains 856 minors (16.8%, only 2 strokes), so special consideration will be paid to this problem in this research.

The input space X consists of 10 routine variables: gender, age, hypertension, heart disease, marriage, work type, residence type, average glucose level, BMI and smoking status (the patient ID is excluded). The output Y is a binary stroke label (1 = stroke, 0 = no stroke). The task is therefore supervised, binary classification on tabular data with severe class imbalance (4.87% positives). The dataset does not state whether the label is a prior or a future event, so we treat the system as a risk-stratification screen rather than a diagnostic of an acute event.

***B. Problem Statement and Clinical Urgencies***

Stroke affects about 13 million people and kills about 5.5 million each year worldwide \[1\]. For Vietnam, it is reported that there occur roughly 200,000 new cases and 170 deaths per 100,000 people annually. Early symptoms (balance loss, vision changes, facial droop) are subtle, and damage can be limited if risk is recognized early. Existing tools are limited: risk calculators can miss sudden changes, imaging is costly and time-consuming, and functional assessments do not capture direct cardiovascular anomalies. A decision-support system that scores risk from inexpensive routine data could accurately and effectively point out who needs imaging and preventive treatment.

Asymmetric cost: false negative (FN) leaves a high-risk patient without blood-pressure, glucose or antithrombotic management, so the stroke, with its disability or death, may occur unprevented. A false positive (FP) triggers extra confirmatory tests, cost and anxiety, which are recoverable. FN is therefore the more costly error and we will favor sensitivity. Because 95.13% of patients are stroke-free, a model that always predicts “no stroke” reaches 95.1% accuracy while detecting nobody, so accuracy is not used. Our primary metrics are sensitivity (recall) at a fixed specificity and PR-AUC (chance level 0.049); secondary metrics might include ROC-AUC, F2-score and calibration.

**II. Deep Literature Review**

Table I summarizes the studies collected so far. A 2025 systematic review of 58 studies concludes that ensemble methods (Random Forest, XGBoost, stacking) give the highest accuracy for stroke occurrence (90.4–97.8%). It also notes high methodological heterogeneity that prevented a meta-analysis. Two studies use the public Kaggle stroke dataset. Dritsas and Trigka report AUC 0.989 for a stacking ensemble after applying SMOTE. Akinwumi et al. report ROC-AUC 0.836 on the same data, and all five of their models show poor recall despite about 95% accuracy. Three large studies use real-world cohorts or electronic health records. Gradient boosting reached AUROC 0.83–0.84 and was better calibrated than Cox models in 503,842 adults. Random Forest reached AUC 0.980 in 92,172 adults with 436 incident strokes. XGBoost reached AUC 0.922 in 57,671 hypertensive patients.

TABLE I. Literature comparison matrix (2020–2025).

| **Title** | **Authors** | **Dataset (name, size)** | **Method** | **Results** | **Key contribution** | **Limitations / bottlenecks** |
|---|---|---|---|---|---|---|
| Machine learning techniques for stroke prediction: A systematic review of algorithms, datasets, and regional gaps | Afeez Adekunle Soladoye, Nicholas Aderinto, Mayowa Racheal Popoola, Ibrahim A. Adeyanju, Ayokunle Osonuga, David B. Olawade | Synthesized datasets across all 58 included studies | Conducted a systematic review following PRISMA guidelines and performed bibliometric analysis and qualitative/descriptive data synthesis across prediction objectives, preprocessing techniques, feature selection/extraction, and classification algorithms | Ensemble Learning Methods (e.g., Random Forest, XGBoost, stacking) consistently achieved the highest predictive performance for stroke occurrence, with accuracies ranging from 90.4% to 97.8%. Deep Learning Architectures (e.g., CNN-biLSTM) excelled in biosignal and imaging applications, achieving up to 96% accuracy for real-time EEG-based stroke detection | Provides a comprehensive, end-to-end mapping of the machine learning pipeline for stroke prediction (data acquisition, preprocessing, feature selection, classification, and evaluation) | High methodological heterogeneity across included studies precluded a quantitative meta-analysis, restricted to open-access, English-language journal articles, potentially introducing publication bias |
| Stroke Risk Prediction with Machine Learning Techniques | Elias Dritsas, Maria Trigka | Filtered subset of the public Kaggle Stroke Prediction Dataset. This subset consists of 3,254 participants with 10 predictor <br> features (age, gender, hypertension, heart disease, ever married, <br> work type, residence type, average glucose level, BMI, smoking <br> status) and 1 target variable | Filtered raw dataset >> Addressed severe class imbalance <br> using SMOTE >> Computed feature importance >> Evaluated <br> individual classifiers >> Implemented ensemble techniques >> <br> Evaluated performance | The Stacking classification method achieved the highest performance across all evaluation metrics: <br> AUC: 98.9% (0.989), Accuracy: 98.0% (0.98), F-Measure: 97.4% (0.974), Precision: 97.4% (0.974), <br> Recall: 97.4% (0.974) | Proposes a heterogeneous stacking framework (Naive Bayes + RF + J48 + Rep Tree → LR) that outperforms individual classifiers and hard majority <br> voting, identifies Age, BMI, and Average Glucose Level as the primary risk <br> factors for stroke occurrence | Relies on a public dataset (Kaggle) with limited size and specific features, rather than rich clinical health records directly from <br> a hospital or medical institute, does not incorporate <br> physiological time-series, biological markers, or diagnostic <br> imaging |
| Evaluating machine learning models for stroke prediction based on clinical variables | Patrick O. Akinwumi, Stephen Ojo, Thomas I. Nathaniel, <br> James Wanliss, Olukayode Karunwi, <br> and Mercy Sulaiman | Publicly available Kaggle Stroke Prediction Dataset <br> consisting of 5,110 patient records with 11 predictor <br> features | Evaluated five supervised machine learning algorithms: Logistic Regression (LR), Random <br> Forest (RF), Gradient Boosting Machine (GBM), <br> Support Vector Machine (SVM), and K-Nearest <br> Neighbours (KNN) | Logistic Regression achieved the highest cross-validation mean accuracy (95.11%) and highest ROC-AUC score (0.8362 / 0.837), SVM achieved 95.12% accuracy but a lower ROC-AUC of 0.60 | Demonstrates that standard evaluation metrics like global accuracy and ROC- <br> AUC can be misleading in rare-event medical prediction. Establishes that simple data-level balancing (Random Over-Sampling) alone is <br> insufficient to ensure model recall in minority event detection | Critically Low Model Recall/Sensitivity, Dataset <br> Underrepresentation and absence of multimodal <br> data |
| Stroke risk prediction using machine learning: a prospective cohort study of <br> 0.5 million people | Robert Clarke (Corresponding Author), Michael Chen, Thomas Zhang, Dan Cui, Zhengming Chen, and members of the China Kadoorie Biobank Collaborative Group | Evaluated 503,842 adults (205,293 men and 298,549 women) aged <br> 35–74 with no prior history of stroke or transient ischemic attack at <br> baseline | Evaluated survival models (Cox Proportional Hazards, [RSF]) alongside classification models [LR], [SVM], [GBT], [MLP] and then bench mark against 2017 Framingham Stroke Risk Profile (FSRP) | Gradient Boosted Trees (GBT) was the overall best single ML model, achieving high discrimination <br> (AUROC ~0.83–0.84) and superior calibration compared to conventional Cox models | Demonstrates that ML algorithms (especially GBT) substantially improve <br> calibration and short-term risk prediction over traditional Cox and Framingham <br> scores in a massive contemporary population of 0.5 million Chinese adults | Omission of Atrial Fibrillation (AF), Exclusion of Right- Censored Data, Need for External Validation |
| Development and validation of a stroke risk prediction model using regional healthcare big data and machine learning | Yunxia Duan, Rui Wang, Yu-Mei Sun, Wendi Zhu, Yi Li, <br> Na Yu, Yu Zhu, P. Shen, Hongyu Sun | CHERRY regional EHR platform in Yinzhou, China, covering 2015–2021; 92,172 adults aged 18–75 with 436 incident stroke cases | Retrospective cohort study comparing logistic regression, decision tree, random forest, XGBoost, and back-propagation neural network models | Random forest performed best with validation AUC 0.980, accuracy 0.919, precision 0.912, recall 0.929, and F1 0.921 | It developed a community-based Chinese stroke risk model from large-scale <br> regional healthcare data and showed ML outperformed conventional logistic regression | The model had only internal validation, used a single-region <br> dataset, relied on SMOTE for class imbalance, and lacked deeper <br> explainability analysis such as SHAP |
| Accurate Prediction of Stroke for Hypertensive Patients Based on Medical Big Data and Machine Learning Algorithms: Retrospective Study | Yu-Jie Yang, Jing Zheng, Zhenzhen Du, Ye Li, Yunpeng Cai | 57,671 hypertensive patients from the Shenzhen Health Information Big Data Platform | XGBoost, random forest, SVM, logistic regression | The tree-based integration algorithm extreme gradient boosting achieved the optimal performance with an area under the receiver operating characteristic curve of 0.9220, surpassing the other 3 traditional machine learning algorithms. | A key contribution was adding multitemporal trend features from repeated <br> follow-up records, not just baseline variables. These trend variables materially <br> contributed to prediction, including pulse pressure difference, heart-rate mean, <br> and blood-pressure variability measures. | The study was retrospective, had substantial missing data, <br> excluded many patients during screening, and used stratified sampling to handle class imbalance. Laboratory markers were <br> sparse enough that some biochemical variables in traditional <br> scales could not be included |

***A. Research Gaps***

Gap 1: evaluation protocol drives the headline numbers. On the same public data, one reports AUC 0.989 after applying SMOTE to the whole dataset before 10-fold CV, whereas another reports ROC-AUC 0.836 with poor recall. One paper reports AUC 0.98 without a split description in its abstract, and splits randomly by admission. Synthetic or repeated records can end up on both sides of a split, so such scores are likely optimistic.

Gap 2: no external or temporal validation for tabular stroke-risk models. Most papers evaluate internally, while the few registry studies test on later or foreign cohorts.

Gap 3: sensitivity is not the target. For all papers, accuracy and AUC dominate. Explanations are post-hoc SHAP or absent, and none is checked against clinical plausibility. Our project addresses these gaps with (i) splitting before any resampling, with resampling inside CV folds only, (ii) FN-oriented metrics and (iii) SHAP in the later stage.

*B. Baseline Models*

We will benchmark against a majority-class dummy classifier, class-weighted Logistic Regression, Random Forest, SVM (all three already prototyped); and potentially gradient boosting (XGBoost/LightGBM).

**III. Dataset and Exploratory Data Analysis**

***A. Dataset Description***

We use the Kaggle “Stroke Prediction Dataset”: a single CSV of 5,110 records and 12 columns (ID, 10 features, label). The uploader does not disclose the originating hospital, country or collection period, and Kaggle restricts use to educational purposes. Data are tabular, so sampling frequency and image resolution do not apply. Three features are numeric (age, glucose, BMI), two binary clinical (hypertension, heart disease) and five categorical.

From a demographic perspective: the mean age is 43.2 years (SD 22.6; median 45; range 0.08–82), 58.6% of patients are female (2,994 F, 2,115 M, 1 “Other”), and stroke rates are similar by gender (F 4.71%, M 5.11%). No ethnicity or region is given, so fairness across ethnic or regional groups cannot be assessed. The sample is also younger and more female than a typical stroke population, so calibration may not transfer to older Vietnamese patients, whose median onset is 60–69 years (slide 5).

***B. Feature Analysis and Class Profiles***

Fig. 1 shows the correlation matrix. Age has the strongest association with stroke (r = 0.245), followed by heart disease (0.135), glucose (0.132), hypertension (0.128) and marriage (0.108, largely an age proxy). BMI (0.042), gender (0.009) and residence (0.015) are weak. Stroke patients are much older (median 71 vs 43; 72.7% are ≥ 60) and show a second glucose mode near 200 mg/dL. Table II gives class-wise profiles, and Fig. 3a shows stroke rates by risk factor (hypertension 13.3% vs 4.0%; heart disease 17.0% vs 4.2%; ![](media/image1.png)odds ratios 3.7 and 4.7).

Fig. 1. Correlation matrix of numeric and encoded features and the stroke label (n = 5,110).

TABLE II. Class-wise profile (median \[IQR\] or %)

| **Feature**           | **No stroke (n = 4,861)** | **Stroke (n = 249)** |
|-----------------------|---------------------------|----------------------|
| Age, median \[IQR\]   | 43 \[24–59\]              | 71 \[59–78\]         |
| Glucose, mg/dL        | 91.5 \[77.1–112.8\]       | 105.2 \[79.8–196.7\] |
| BMI, kg/m²            | 28.0 \[23.4–33.1\]        | 29.7 \[26.4–33.7\]   |
| Hypertension, %       | 8.9                       | 26.5                 |
| Heart disease, %      | 4.7                       | 18.9                 |
| Ever/former smoker, % | 32.1                      | 45.0                 |
| Self-employed, %      | 15.5                      | 26.1                 |
| Male, %               | 41.3                      | 43.4                 |
| BMI missing, %        | 3.3                       | 16.1                 |

***C. Class Imbalance***

There are 4,861 non-stroke and 249 stroke patients (95.13% vs 4.87%), an imbalance ratio of 19.5:1 (Fig. 2a) and a null accuracy of 0.951. IDs are unique and there are no duplicated rows, so sample level equals patient level (one row per patient), though repeated persons under different IDs cannot be excluded. Stroke is almost absent below age 40 (8 of 2,170 patients, 0.4%), so imbalance is strongly age-dependent.

![fig/fig1.png](media/image2.png)

Fig. 2. (a) Class counts; (b) age distribution by class.

***D. Missing Data and Data Quality***

Only BMI has coded missing values: 201 records (3.93%). Missingness is informative: 16.1% of stroke patients lack BMI versus 3.3% of non-stroke patients, so the stroke rate among missing-BMI records is 19.9% against 4.3% when BMI is observed (Fig. 3b). Dropping or mean-imputing them would bias results; we plan train-only imputation plus a missingness indicator. Our current notebook imputes BMI with a decision-tree regressor on age and gender before splitting, which we will move inside the training fold.

Smoking status hides a second missingness: 1,544 records (30.2%) are “Unknown”, of which 682 are minors. Other quality issues are implausible BMI (max 97.6; 13 records \> 60), glucose up to 271.7 mg/dL (434 records ≥ 200), one “Other” gender and 687 “children” work-type records that act as an age proxy. Work type, marital status and smoking status are therefore confounded with age.

![fig/fig3.png](media/image3.png)

Fig. 3. (a) Stroke rate by risk factor (dashed line = overall 4.87%); (b) stroke rate by BMI missingness.

**Group Contribution and AI Usage Statement**

TABLE III. Group contributions

| **Member**      | **Student ID** | **Main contributions**                     |
|-----------------|----------------|--------------------------------------------|
| Dao Cong Khoi   | 202414847      | Information research, EDA analysis         |
| Pham Minh Dung  | 202414833      | Information research, models consideration |
| Nguyen Chu Hieu | 202414837      | Information research, EDA analysis         |

AI usage. Claude - drafting and condensing the report from the group’s slides and notebook; Consensus: initial literature search; NotebookLM: summarizing research papers.

# **References**

| \[1\] | N. A. M. R. P. I. A. A. O. D. B. O. Afeez Adekunle Soladoye, Machine learning techniques for stroke prediction: A systematic review of algorithms, datasets, and regional gaps, International Journal of Medical Informatics , 2025.                               |
|-------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| \[2\] | M. T. Elias Dritsas, Stroke Risk Prediction with Machine Learning Techniques, Sensors (MDPI), 2022.                                                                                                                                                                |
| \[3\] | S. O. T. I. N. J. W. O. K. a. M. S. Patrick O. Akinwumi, Evaluating machine learning models for stroke prediction based on clinical variables, Frontiers in Neurology, 2025.                                                                                       |
| \[4\] | M. C. T. Z. D. C. Z. C. a. m. o. t. C. K. B. C. G. Robert Clarke, Stroke risk prediction using machine learning: a prospective cohort study of 0.5 million people, Journal of the American Medical Informatics (JAMIA), Volume 28, Issue 8, Pages 1719–1728, 2021. |
| \[5\] | R. W. Y.-M. S. W. Z. Y. L. N. Y. Y. Z. P. S. H. S. Yunxia Duan, Development and validation of a stroke risk prediction model using regional healthcare big data and machine learning, International Journal of Nursing Sciences , 2025.                            |
| \[6\] | J. Z. Z. D. Y. L. Y. C. Yu-Jie Yang, Accurate Prediction of Stroke for Hypertensive Patients Based on Medical Big Data and Machine Learning Algorithms: Retrospective Study, JMIR Medical Informatics, 2021.                                                       |

# Phần 2 — Bài kiểm tra lần 2 (KT2)

# Progress Test 2 — nhom22 — stroke_prediction

- Fork: <https://github.com/daokhoi1106-lab/hmyt-project> · Branch: gd5-proposed-model
- Members (student ID or alias) and roles:
- 202414847: research, EDA
- 202414837: research, data preparation
- 202414833: research, models testing and evaluation

## A. Literature review and research gaps

### A1. Search strategy

stroke risk prediction machine learning tabular data models evaluation Shapley Additive Explanation

### A2. Literature matrix

| \#  | Paper (authors, year)                                                                                                                                                                      | DOI / link                                     | Dataset (n, source)                                                                 | Method                                                                                         | Main result (metric, value)                                                                                       | External validation?                                                     | Main limitation                                                                                                            |
|-----|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------|-------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|
| 1   | Soladoye et al. (2025), *Machine learning techniques for stroke prediction: A systematic review of algorithms, datasets, and regional gaps*                                                | https://doi.org/10.1016/j.ijmedinf.2025.106041 | 58 studies included in the systematic review                                        | PRISMA-based systematic review and descriptive synthesis of ML algorithms and datasets         | Ensemble methods achieved 90.4–97.8% accuracy for stroke occurrence prediction                                    | Not applicable — systematic review rather than a single predictive model | High methodological heterogeneity prevented quantitative meta-analysis; restricted to open-access English-language studies |
| 2   | Dritsas & Trigka (2022), *Stroke Risk Prediction with Machine Learning Techniques*                                                                                                         | https://doi.org/10.3390/s22134670              | 3,254 records from the public Kaggle Stroke Prediction Dataset                      | SMOTE, feature importance analysis, individual classifiers and stacking ensemble               | Stacking achieved AUC 0.989, accuracy 98.0%, precision 97.4% and recall 97.4%                                     | No                                                                       | Small public dataset; limited clinical variables and no direct validation using independent hospital data                  |
| 3   | Akinwumi et al. (2025), *Evaluating machine learning models for stroke prediction based on clinical variables*                                                                             | https://doi.org/10.3389/fneur.2025.1668420     | 5,110 records from the public Kaggle Stroke Prediction Dataset                      | Logistic Regression, Random Forest, Gradient Boosting, SVM and KNN; Random Oversampling        | Logistic Regression achieved ROC-AUC 0.8362 and accuracy 95.11%; minority-class recall remained poor              | No                                                                       | Severe class imbalance, low sensitivity and underrepresentation of clinically diverse patient populations                  |
| 4   | Chun et al. (2021), *Stroke risk prediction using machine learning: a prospective cohort study of 0.5 million Chinese adults*                                                              | https://doi.org/10.1093/jamia/ocab068          | 503,842 adults from the China Kadoorie Biobank                                      | Cox models, Random Survival Forest, Logistic Regression, SVM, Gradient Boosted Trees and MLP   | Gradient Boosted Trees achieved AUROC approximately 0.83–0.84 and better calibration than conventional Cox models | No independent external validation established in the current report     | Omission of atrial fibrillation, exclusion of right-censored data and need for external validation                         |
| 5   | Duan et al. (2025), *Development and validation of a stroke risk prediction model using regional healthcare big data and machine learning*                                                 | https://doi.org/10.1016/j.ijnss.2025.10.011    | 92,172 adults from the CHERRY regional electronic health record platform, China     | Logistic Regression, Decision Tree, Random Forest, XGBoost and Back-propagation Neural Network | Random Forest achieved validation AUC 0.980, accuracy 0.919, precision 0.912, recall 0.929 and F1-score 0.921     | No external validation; internal validation only                         | Single-region dataset, reliance on SMOTE and limited explainability analysis                                               |
| 6   | Yang et al. (2021), *Accurate Prediction of Stroke for Hypertensive Patients Based on Medical Big Data and Machine Learning Algorithms: Retrospective Study*                               | https://doi.org/10.2196/30277                  | 57,671 hypertensive patients from the Shenzhen Health Information Big Data Platform | XGBoost, Random Forest, SVM and Logistic Regression using longitudinal clinical features       | XGBoost achieved AUROC 0.9220, outperforming the other evaluated algorithms                                       | No independent external validation established in the current report     | Retrospective design, missing data, patient exclusion during screening and limited availability of laboratory markers      |
| 7   | Zhang et al. (2020), *Validation of 10-Year Stroke Prediction Scores in a Community-Based Cohort of Chinese Older Adults*                                                                  | https://doi.org/10.3389/fneur.2020.00986       | 1,203 adults from the Beijing Longitudinal Study of Aging                           | External validation of China-PAR and revised Framingham Stroke Risk Score                      | China-PAR C-statistic: 0.603 in men and 0.602 in women; recalibration improved discrimination                     | Yes                                                                      | Relatively small cohort and modest discrimination; results may not generalize to other populations.                        |
| 8   | Wang et al. (2023), *Developing and externally validating a machine learning risk prediction model for 30-day mortality after stroke using national stroke registers in the UK and Sweden* | https://doi.org/10.1136/bmjopen-2022-069811    | 488,497 UK patients and 128,360 Swedish patients                                    | Logistic Regression, Elastic Net, XGBoost                                                      | XGBoost achieved AUC 0.861 in external validation; calibration was also evaluated                                 | Yes – Sweden registry                                                    | Predicts post-stroke mortality rather than the occurrence of a first stroke; limited to hospital registry variables.       |
| 9   | Lee et al. (2025), *External Validation of Two 10-Year Stroke Risk Prediction Models Using Korean Genome and Epidemiology Study Data*                                                      | https://doi.org/10.1111/nhs.70033              | 8,432 participants for one model and 8,915 for the other; Korean community cohort   | External validation of Korean and Chinese 10-year stroke risk models                           | AUC: 0.72 and 0.68 for one model; 0.70 and 0.66 for the other, by sex                                             | Yes                                                                      | Both models showed insufficient predictive performance in the validation population.                                       |
| 10  | Reitzle et al. (2025), *External validation of risk prediction models for post-stroke mortality in Berlin*                                                                                 | https://doi.org/10.1136/bmjopen-2024-089320    | 7,879 patients for one model and 1,931 for another; B-SPATIAL registry, Berlin      | External validation of two post-stroke mortality prediction models                             | C-statistics: 0.865 and 0.891; both models underestimated risk in high-risk patients                              | Yes                                                                      | Predicts post-stroke mortality, not first-ever stroke risk; performance varied across risk levels.                         |

## Table 2. Research Gaps

| ID  | Gap (1–2 sentences)                                                                                                                                                                                                                                             | Evidence (# in A2)                      | How Your Project Addresses It                                                                                                                                 |
|-----|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1   | Many stroke prediction models are evaluated using internal validation, while their performance may change when applied to different populations. External validation studies also demonstrate that discrimination and calibration can vary between populations. | \#1, \#4, \#7, \#8, \#9, \#10           | This project evaluates multiple machine learning models using a separate test set and discusses the need for external validation before clinical application. |
| 2   | Stroke prediction studies use different populations, predictors, and outcome definitions. Some studies predict first-ever stroke, whereas others predict mortality or recurrence after stroke, making direct comparisons difficult.                             | \#2, \#4, \#5, \#6, \#7, \#8, \#9, \#10 | This project focuses on binary stroke prediction using routine clinical variables and clearly defines the target outcome and dataset limitations.             |
| 3   | Class imbalance can make accuracy misleading in stroke prediction because patients who experience stroke represent a small proportion of the dataset. Models with high accuracy may still have poor sensitivity for the minority class.                         | \#2, \#3, \#5, \#6                      | This project applies SMOTE to the training data and compares models using recall, F1-score, and accuracy, emphasizing the detection of stroke cases.          |

## Table 3. Model Performance Comparison

| Model               | Configuration                          | Accuracy | Stroke Recall | Stroke F1-score |
|---------------------|----------------------------------------|----------|---------------|-----------------|
| Random Forest       | Default parameters + SMOTE             | 87.57%   | 25.81%        | 0.201           |
| Random Forest       | Tuned parameters + SMOTE               | 87.87%   | 25.81%        | 0.205           |
| Logistic Regression | Tuned parameters (C = 0.1, L2) + SMOTE | 76.71%   | 61.29%        | 0.242           |

### A3. Research gaps

| ID                                                                                                                                                                                         | Gap (1–2 sentences)     | Evidence (# in A2)                                                                                                                                         | How your project addresses it |
|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| Most existing tabular stroke prediction studies rely on internal validation and do not establish whether their models generalize to independent populations or different clinical settings | \#2, \#3, \#4, \#5, \#6 | Our project will clearly document the limitations of using a single public dataset and identify external and temporal validation as necessary future work. |                               |

### A4. PROBAST+AI appraisal of the most important paper in A2

**Paper \#3:** This study evaluates machine learning models using the same public Kaggle Stroke Prediction Dataset (5,110 records) as our project. It is particularly relevant because it investigates the limitations of standard evaluation metrics and class-imbalance handling when predicting rare stroke events.

| Domain                        | Risk of bias (low / high / unclear) | Justification (quote or page number in the paper)                                                                                                                                                                                                  |
|-------------------------------|-------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Participants and data sources | High                                | The study uses a publicly available dataset containing 5,110 records, including only 249 stroke cases. The dataset has substantial class imbalance and limited information about its original population and data collection setting.              |
| Predictors                    | Unclear                             | The study uses routinely available clinical and demographic variables. However, further verification of predictor measurement, missing-data handling and the availability of all predictors at the intended prediction time is required.           |
| Outcome                       | Unclear                             | The target is a binary stroke label. However, the dataset documentation does not clearly establish whether the label represents a previous stroke or a future event, creating uncertainty about the prediction time and outcome definition.        |
| Analysis                      | High                                | The dataset is severely imbalanced, and the reported results show poor minority-class sensitivity despite high overall accuracy. The study also highlights that balancing the dataset alone does not guarantee reliable detection of stroke cases. |

### Applicability to your team’s problem:

This paper has high applicability because it uses the same dataset and clinical variables as our project. Its findings demonstrate why accuracy alone is insufficient for evaluating stroke prediction models. However, its limitations regarding class imbalance, sensitivity and generalizability must be considered. Our project addresses these issues by prioritizing sensitivity and PR-AUC, applying resampling only to training data, and planning to use SHAP for model interpretation.

## B. Results and timeline

### B1. Current results

| Model                                                        | Evaluation set (split method, n) | Main metric (value, 95% CI if available) | Secondary metrics | Source of numbers (file / notebook / W&B)                                                                                                                         |
|--------------------------------------------------------------|----------------------------------|------------------------------------------|-------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Logistic Regression                                          | 80/20 split test, 1,022 patients | Accuracy: 76.7%                          | Recall: 61.3%     | [Stroke_detection.ipynb](https://github.com/daokhoi1106-lab/hmyt-project/blob/gd5-proposed-model/submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb) |
| Random Forest                                                | Default parameters + SMOTE       | Accuracy: 87.57%                         | Recall: 25.81%    | [Stroke_detection.ipynb](https://github.com/daokhoi1106-lab/hmyt-project/blob/gd5-proposed-model/submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb) |
| Random Forest                                                | Tuned parameters + SMOTE         | Accuracy: 87.87%                         | Recall: 25.81%    | [Stroke_detection.ipynb](https://github.com/daokhoi1106-lab/hmyt-project/blob/gd5-proposed-model/submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb) |
| **Tuned Logistic Regression (Proposed Model – Milestone 3)** | C = 0.1, L2 + SMOTE              | **76.71%**                               | **61.29%**        | [Stroke_detection.ipynb](https://github.com/daokhoi1106-lab/hmyt-project/blob/gd5-proposed-model/submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb) |

### B2. Ablation (Milestone 3)

| Configuration (component removed / changed)                                | Main metric | Difference vs full model | Source                                                                  |
|----------------------------------------------------------------------------|-------------|--------------------------|-------------------------------------------------------------------------|
| Random Forest with SMOTE (default parameters)                              | 0.201       | Reference configuration  | https://github.com/daokhoi1106-lab/project/blob/main/Machine%20Learning |
| Tuned Random Forest with SMOTE (100 trees, max_features=2, bootstrap=True) | 0.205       | +0.004                   | https://github.com/daokhoi1106-lab/project/blob/main/Machine%20Learning |
| Tuned Logistic Regression with SMOTE (C=0.1, L2 penalty)                   | 0.242       | +0.041                   | Stroke_detection.ipynb, Cell 40                                         |

### B3. Comparison with the literature

Our project can be compared with previous studies using the Kaggle Stroke Prediction Dataset, particularly Dritsas and Trigka (2022) and Akinwumi et al. (2025). Dritsas and Trigka reported an AUC of 0.989 using a stacking ensemble after applying SMOTE. However, their evaluation methodology raises concerns regarding potential data leakage if resampling was performed before cross-validation. In contrast, Akinwumi et al. reported a ROC-AUC of approximately 0.836, while demonstrating that high accuracy does not necessarily indicate good sensitivity for the minority stroke class. Our project aims to improve evaluation reliability by splitting the dataset before resampling and applying SMOTE only within training folds.

### B4. Timeline to completion

| Task                                                              | Owner                             | Milestone       | Planned         | Status           |
|-------------------------------------------------------------------|-----------------------------------|-----------------|-----------------|------------------|
| Complete literature review and verify at least 10 research papers | 202414847 / 202414833 / 202414837 | Week 3          | Week 3          | Complete         |
| Complete data exploration and preprocessing                       | 202414847 / 202414837             | Week6           | Week6           | Complete         |
| Develop and evaluate baseline models                              | 202414833 / 202414847             | Week10          | Week10          | Complete         |
| Complete proposed model and hyperparameter tuning                 | 202414833 / 202414837             | Week10          | Week10          | Complete         |
| Conduct ablation experiments and model interpretation             | 202414833 / 202414847             | Week10          | Week10          | Complete         |
| Final evaluation, calibration and report preparation              | All team members                  | Final – Week 15 | To be confirmed | Not yet verified |

**Proposed model status:** The ensemble/stacking model is part of the proposed architecture for Milestone 3. However, it has not yet been fully implemented and evaluated in the current notebook. The current experimental results therefore focus on Logistic Regression and Random Forest models with SMOTE. The proposed model remains future work and will require further implementation and evaluation before its performance can be reported. **Status date:** 10 November 2026.

### B5. Risks / blockers / questions for the instructor

- The dataset contains only 249 stroke cases among 5,110 records, resulting in severe class imbalance and potential instability in model evaluation.
- The original dataset does not clearly specify whether the stroke label represents a previous event or a future event, creating uncertainty about the intended prediction time.
- BMI contains 201 missing records, and missingness is associated with stroke status. Incorrect imputation may introduce bias.
- The dataset contains a large proportion of unknown smoking-status values, which may limit the reliability of this predictor.
- The use of a single public Kaggle dataset limits the generalizability of the proposed model to other populations, particularly Vietnamese patients.
- Further validation is needed to ensure that preprocessing, imputation, scaling and resampling are performed exclusively within training folds.
- Additional experiments are required to assess model calibration, sensitivity and the effect of individual preprocessing components.

## C. Self-assessment against the FAIR, TRIPOD+AI, PROBAST+AI appendix

### C1. FAIR — data

| Item                                                                                             | Answer                                                                                                                                                                                                                                            | Evidence                                            |
|--------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------|
| Source, version, download date; checksum of the training file                                    | Source: Kaggle Stroke Prediction Dataset. Dataset contains 5,110 records and 12 columns. Download date, exact version and file checksum have not yet been documented.                                                                             | Original Kaggle CSV and preprocessing notebook      |
| Licence / DUA; basis for being allowed to use the data                                           | Kaggle dataset is restricted to educational purposes according to the current project report. The exact licence and applicable terms of use must be verified on the original dataset page.                                                        | Kaggle dataset page                                 |
| Datasheet: population, inclusion/exclusion criteria, variable definitions and units, limitations | The dataset contains 5,110 records, 10 predictor variables and one binary stroke outcome, together with a patient ID. It includes demographic, lifestyle and clinical variables. The original population and collection period are not disclosed. | Dataset CSV and Section III.A of the project report |
| No patient identifiers                                                                           | The ID column is excluded from model predictors. The dataset contains no documented direct patient identifiers, although the unique ID is retained for record tracking and overlap checks.                                                        | Preprocessing notebook and dataset inspection       |

### C2. Reporting guideline

- **My research question:** Can machine learning models using routinely available demographic, lifestyle and clinical variables accurately identify individuals at increased risk of stroke while maintaining high sensitivity and reliable predictive performance?
- **Matching reporting guideline:** TRIPOD+AI, because our project develops and evaluates a machine learning-based prediction model using structured clinical and demographic data to estimate stroke risk.
- **Checklist items met / total; items still missing:** Not yet fully assessed. A completed TRIPOD+AI checklist is required. Remaining items include a clearly defined prediction time, outcome definition, complete model specification, calibration assessment, uncertainty estimates and validation details.
- **Outcome, label, prediction time T0, variables available at T0:** The outcome is a binary stroke label (1 = stroke, 0 = no stroke). The dataset contains 10 predictors: gender, age, hypertension, heart disease, ever married, work type, residence type, average glucose level, BMI and smoking status. The original dataset does not clearly specify whether the label represents a previous or future stroke event. Therefore, T0 and the availability of all predictors at T0 cannot yet be established. This limits interpretation of the model as a prospective risk prediction tool.

### C3. PROBAST+AI — self-appraisal of your project

| Domain                                                                       | Risk of bias (low / high / unclear) | Evidence in the repo (file, line)                                                                                                                                 | What you will do to reduce the risk                                                                                                                                                                                |
|------------------------------------------------------------------------------|-------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Participants and data sources                                                | High                                | Stroke Prediction Dataset contains 5,110 records from a single public source, with limited information about the original population and data collection process. | Clearly document the dataset population and limitations, and acknowledge the need for external validation using independent clinical populations.                                                                  |
| Predictors                                                                   | High                                | BMI has 201 missing values, smoking status has 1,544 Unknown values, and some categorical predictors are strongly associated with age.                            | Perform imputation and encoding within training folds, add a BMI missingness indicator and assess predictor relevance and potential bias.                                                                          |
| Outcome (watch for incorporation bias)                                       | Unclear                             | The dataset contains a binary stroke label, but the original timing and definition of the outcome are not sufficiently documented.                                | Clarify the outcome definition and prediction time if possible. Explicitly acknowledge the limitation if the original documentation cannot establish temporal ordering.                                            |
| Analysis (patient-level split, fit on train only, sample size, missing data) | High                                | The dataset contains only 249 positive cases. The existing report identifies preprocessing and model-selection leakage risks that still require correction.       | Use stratified splitting, fit preprocessing within training folds, apply SMOTE only to training folds, use nested cross-validation or a separate validation set, and evaluate sensitivity, PR-AUC and calibration. |

**Applicability (population, setting where the model would be used):** The proposed model is intended as a preliminary stroke risk-stratification tool using routinely available clinical and demographic variables. Its applicability is currently limited because the dataset’s original population and collection setting are unknown, and the data may not represent older Vietnamese patients or other clinical populations. External validation using representative hospital or community healthcare data is necessary before clinical application.

### C4. Quick checklist (Appendix §7)

## C4. Project Quality and Reporting Checklist

| No. | Checklist item                                              | Status              | Evidence / Comments                                                                                                                                                                               |
|-----|-------------------------------------------------------------|---------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1   | Clearly define the prediction problem and intended use.     | Completed           | The project aims to predict stroke risk using routine clinical variables as a risk-stratification tool, not to diagnose acute stroke.                                                             |
| 2   | Describe the target population and dataset.                 | Completed           | The Kaggle dataset contains 5,110 records and 10 predictor variables. However, 856 records belong to individuals under 18, while the intended population is adults.                               |
| 3   | Identify all predictors and the outcome.                    | Completed           | Predictors include age, gender, hypertension, heart disease, marital status, work type, residence type, average glucose level, BMI, and smoking status. The outcome is a binary stroke label.     |
| 4   | Examine data quality and missing values.                    | Completed           | BMI contains 201 missing values (3.93%), and smoking status includes 1,544 records (30.2%) labelled as “Unknown”.                                                                                 |
| 5   | Investigate class imbalance.                                | Completed           | There are 4,861 non-stroke cases and 249 stroke cases. The positive class represents only 4.87% of the dataset.                                                                                   |
| 6   | Perform exploratory data analysis.                          | Completed           | EDA examined feature distributions, correlations, and differences between stroke and non-stroke groups. Age showed the strongest association with stroke.                                         |
| 7   | Split training and testing data before resampling.          | Completed           | An 80/20 train-test split was used, with SMOTE applied to the training data only. Stratification should be verified.                                                                              |
| 8   | Prevent data leakage during preprocessing and validation.   | Needs improvement   | BMI imputation was performed before splitting in the current workflow. SMOTE was also applied before cross-validation, which may cause leakage between folds.                                     |
| 9   | Compare multiple machine learning algorithms.               | Completed           | Logistic Regression, Random Forest, and SVM were evaluated. A stacking approach was also proposed in the project presentation.                                                                    |
| 10  | Evaluate models using suitable metrics for imbalanced data. | Completed           | Accuracy, recall, and F1-score were evaluated. PR-AUC, sensitivity at a fixed specificity, and calibration remain to be reported.                                                                 |
| 11  | Select a model based on the clinical objective.             | Completed           | Tuned Logistic Regression was selected for its higher stroke recall (61.29%), despite lower accuracy (76.71%).                                                                                    |
| 12  | Explain model predictions using XAI techniques.             | Partially completed | SHAP was included to examine feature contributions. LIME was introduced, but complete LIME results have not yet been demonstrated.                                                                |
| 13  | Perform external or temporal validation.                    | Not completed       | Evaluation currently relies on the Kaggle dataset. No independent external dataset has been used.                                                                                                 |
| 14  | Assess fairness across demographic groups.                  | Partially completed | Age and gender distributions were examined. Ethnicity and regional information are unavailable, limiting broader fairness assessment.                                                             |
| 15  | Provide sufficient information for reproducibility.         | Partially completed | The dataset source, preprocessing methods, algorithms, and code repository are documented. Software versions, random seeds, and full evaluation settings still need further documentation.        |
| 16  | Discuss limitations and avoid unsupported clinical claims.  | Completed           | The report acknowledges class imbalance, dataset limitations, potential data leakage, and the lack of external validation. The model is considered experimental rather than clinically validated. |

## D. AI use declaration

| Tool       | Used for which part                                                                                        | How the team verified the output                                                                                        |
|------------|------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------|
| Claude     | Drafting, organizing and condensing the project report based on the group’s slides, research and notebook. | The group reviewed the generated content against the original slides, research papers and notebook results.             |
| Consensus  | Initial literature search and identification of relevant research papers.                                  | The group checked paper titles, publication details, DOI links and reported findings against the original publications. |
| NotebookLM | Summarizing research papers and extracting relevant information for the literature review.                 | The group compared summaries with the original papers and verified reported numerical results.                          |

# Phần 3 — Bài kiểm tra lần 3 (KT3)

# Bài kiểm tra lần 3 — Nhóm 22 — stroke_prediction

- Fork: https://github.com/daokhoi1106-lab/hmyt-project
- Thành viên (MSSV và vai trò theo KT1/KT2):
  - 202414847 — EDA, models development and analysis,git assignment handling
  - 202414837 — data and literature research, slides and presentation completion
  - 202414833 — model evaluation, SHAP and xAI development, poster completion
- SHA nộp KT2: 202414847
- Link KT1 trên Drive: https://docs.google.com/document/d/1krHiuZfZWIjV-e6uSTq59ZYSInpMoRQH/edit?usp=drive_link&ouid=117002534641611629086&rtpof=true&sd=true
- Ngày lập bản KT3: 22/12/2026.
- Cơ sở nội dung: KT1, KT2, báo cáo Final *Stroke Prediction Using Machine Learning: Decision Threshold Optimization, Statistical Validation, and Explainable Machine Learning* và notebook được KT2 dẫn liên kết.

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết                                          | Nguồn                                 | Nội dung đã cam kết                                                                                                                                                                                                                                         | Hiện trạng                                                                                                                                                                                                                                                                                                                                                                                                                                       | Bằng chứng                                                                                                                                                       |
|--------------------------------------------------|---------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Bài toán (quần thể, X, Y)                        | KT1 §I.A; KT2 C2                      | Sàng lọc/phân tầng nguy cơ đột quỵ bằng dữ liệu bảng thường quy. X gồm gender, age, hypertension, heart disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status; loại `id` khỏi biến dự báo. Y là `stroke` nhị phân (1/0). | Đã triển khai trên Kaggle Stroke Prediction Dataset. Sau khi bỏ một bản ghi `gender = Other`, N = 5.109, gồm 249 ca stroke (4,87%). Tuy nhiên, nhãn là chỉ dấu cắt ngang, không xác định được T0 hay chân trời dự báo; do đó chỉ diễn giải là công cụ phân tầng/sàng lọc, không phải dự báo nguy cơ tương lai đã được xác lập.                                                                                                                   | Final §3.1, Appendix B; KT1 §I.A.                                                                                                                                |
| Metric chính + lý do FP/FN                       | KT1 §I.B                              | Ưu tiên sensitivity/recall vì FN có thể bỏ sót người cần đánh giá/phòng ngừa; FP chủ yếu gây xét nghiệm xác nhận, chi phí và lo lắng. KT1 nêu sensitivity tại specificity cố định và PR-AUC là metric chính.                                                | Đã chuyển sang vận hành ngưỡng tối ưu F2 trên OOF training predictions; báo cáo recall, precision, F2, ROC-AUC, PR-AUC và calibration. Ở ngưỡng 0,0637, Stacking đạt recall 0,80 (40/50), precision 0,154, F2 0,436. Sensitivity tại specificity 0,90 được báo cáo riêng là 0,58 cho Stacking. **Đính chính:** không nên mô tả F2 là metric chính đã được giữ nguyên từ KT1; Final dùng OOF-F2 để chọn ngưỡng, đồng thời trình bày nhiều metric. | Final Abstract; §5.2–5.5, Tables 3–5; KT1 §I.B.                                                                                                                  |
| Gap G1 — đánh giá/leakage                        | KT1 §II.A Gap 1; KT2 A3               | Khác biệt giao thức đánh giá và SMOTE trước CV có thể tạo kết quả lạc quan; cần split trước và chỉ resample trong train folds.                                                                                                                              | Đã cải thiện: holdout stratified 80/20 trước imputation/scaling/SMOTE; SMOTE và scaler đặt trong pipeline cho các fold. Tuy nhiên, BMI imputer được fit một lần trên toàn bộ training set, không nằm bên trong từng CV fold; báo cáo đã thừa nhận đây là sai lệch còn lại so với nesting nghiêm ngặt. Ngoài ra, vị trí cell encoding và split cần đối chiếu trực tiếp notebook vì Final nêu cell 11 cho `get_dummies` và cell 13 cho split.      | Final §4.1–4.6; Table 4; notebook `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb` (đường dẫn được KT2 trích dẫn; cần kiểm tra cell trực tiếp). |
| Gap G2 — external/temporal validation            | KT1 §II.A Gap 2; KT2 A3               | Cần đánh giá khả năng tổng quát hóa qua quần thể/cơ sở y tế độc lập hoặc theo thời gian.                                                                                                                                                                    | Chưa giải quyết. Chỉ có một nguồn Kaggle; không có external/temporal validation. Đã ghi nhận rõ là giới hạn và future work.                                                                                                                                                                                                                                                                                                                      | Final Abstract; §6–7; Appendix A.                                                                                                                                |
| Gap G3 — ưu tiên sensitivity và giải thích       | KT1 §II.A Gap 3; KT2 A3               | Không dựa vào accuracy đơn độc; đánh giá FN và sử dụng SHAP ở giai đoạn sau.                                                                                                                                                                                | Đã giải quyết một phần: tối ưu ngưỡng theo F2 từ OOF training predictions, báo cáo recall/PR-AUC/CI và sử dụng SHAP toàn cục cùng LIME cục bộ. Chưa có phân tích fairness/subgroup; SHAP/LIME không chứng minh quan hệ nhân quả.                                                                                                                                                                                                                 | Final §5.3–5.7; §6; Tables 4–7, Figures 7–11.                                                                                                                    |
| Baseline                                         | KT1 §II.B                             | Majority-class Dummy, Logistic Regression, Random Forest, SVM; cân nhắc boosting.                                                                                                                                                                           | Final có Dummy, LR, RF, XGBoost và Stacking. SVM không nằm trong bộ mô hình cuối. LR là baseline có khả năng phát hiện stroke tốt; Dummy cho thấy accuracy 95,1% nhưng recall 0%.                                                                                                                                                                                                                                                                | Final §4.5, §5.1–5.4; Tables 3–5.                                                                                                                                |
| Cách chia tập/leakage                            | KT1 §III.D và kế hoạch §IV; KT2 B1/C3 | Sửa imputation trước split, đặt resampling trong training folds và kiểm soát leakage.                                                                                                                                                                       | Đã dùng stratified 80/20, `random_state=42`; Train 4.087 (199 stroke), Test 1.022 (50 stroke). Scaler và SMOTE nằm trong pipeline. BMI imputer fit trên training rows nhưng không nested trong CV. Bằng chứng assert không trùng ID giữa các tập chưa được cung cấp.                                                                                                                                                                             | Final §4.1–4.6; Table 4. Notebook được KT2 dẫn: `src/Stroke_detection.ipynb`.                                                                                    |
| Giảm nguy cơ PROBAST+AI — người tham gia/dữ liệu | KT2 C3                                | Mô tả nguồn/quần thể và thừa nhận cần external validation.                                                                                                                                                                                                  | Đã mô tả N, tỷ lệ stroke, dữ liệu trẻ vị thành niên và giới hạn provenance; chưa có external validation. Nguy cơ vẫn cao.                                                                                                                                                                                                                                                                                                                        | Final §3.1, §6, Appendix B.                                                                                                                                      |
| Giảm nguy cơ PROBAST+AI — predictors             | KT2 C3                                | Imputation/encoding trong training folds; thêm BMI missingness indicator; đánh giá liên quan và bias.                                                                                                                                                       | Đã xử lý BMI thiếu bằng DecisionTreeRegressor dựa trên age và gender; Unknown của smoking được giữ như một category. **Chưa có bằng chứng trong Final rằng BMI missingness indicator đã được thêm.** Imputer không nested trong CV và R² chỉ 0,196. Nguy cơ vẫn cao/ít nhất còn đáng kể.                                                                                                                                                         | Final §3.1–3.2, §4.2, §4.6, §6.                                                                                                                                  |
| Giảm nguy cơ PROBAST+AI — outcome                | KT2 C3                                | Làm rõ định nghĩa outcome và T0; nếu không thể thì ghi rõ giới hạn.                                                                                                                                                                                         | Đã nêu nhãn là cross-sectional indicator, không có prediction horizon; không khẳng định đây là dự báo đột quỵ tương lai. Không thể khôi phục T0 từ tài liệu nguồn hiện có.                                                                                                                                                                                                                                                                       | Final §3.1, §6, Appendix B.                                                                                                                                      |
| Giảm nguy cơ PROBAST+AI — analysis               | KT2 C3                                | Stratified split, preprocessing trong train, SMOTE trong training folds, đánh giá sensitivity/PR-AUC/calibration.                                                                                                                                           | Đã thực hiện split-first, pipeline scaler + SMOTE, OOF threshold selection, CI, DeLong và calibration. Còn giới hạn: BMI imputer không nested trong CV; chỉ 50 ca dương tính ở test; không có external validation/fairness analysis.                                                                                                                                                                                                             | Final §4–6; Tables 4–9.                                                                                                                                          |

### 0.2. Sổ thay đổi và đính chính

| \#  | Thay đổi / đính chính                                                                                                                                                             | So với                                                  | Lý do                                                                                                                                                                                                                                     | Bằng chứng                                             |
|-----|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------|
| 1   | Cập nhật mô hình đề xuất từ tuned Logistic Regression ở KT2 sang Stacking Ensemble được đánh giá đầy đủ trong Final; vẫn so sánh LR ở cùng quy trình tối ưu ngưỡng.               | KT2 B1/B2 và phần Proposed model status                 | KT2 ghi Stacking chưa được triển khai/đánh giá đầy đủ tại ngày 10/11/2026. Final đã có kết quả Stacking và so sánh công bằng với LR, RF, XGBoost.                                                                                         | Final §4.5, §5.2–5.5; KT2 B1–B4.                       |
| 2   | Thay kết quả sơ bộ KT2 (LR accuracy 76,71%, recall 61,29%; RF recall 25,81%) bằng kết quả cuối trên test set và OOF-tuned thresholds.                                             | KT2 Table 3, B1, B2                                     | Các số KT2 là milestone trước, không phải kết quả cuối. Không trộn hai giao thức/điểm cắt trong cùng bảng.                                                                                                                                | Final §5.2–5.5, Tables 3–5.                            |
| 3   | Chốt quy trình split-first: train 4.087, test 1.022, stratified, seed 42; SMOTE/scaling trong pipeline.                                                                           | KT1 §III.D; KT2 C3                                      | Giảm leakage từ resampling và đánh giá trên test độc lập.                                                                                                                                                                                 | Final §4.1, §4.4, §4.6.                                |
| 4   | Đính chính tuyên bố “zero-leakage/leakage-free” theo nghĩa tuyệt đối: BMI imputer không nằm trong từng CV fold; báo cáo cần gọi đây là residual methodological deviation.         | Final Abstract/Conclusion so với Final §4.2, §4.6 và §6 | Chính Final xác nhận imputer fit trên toàn training set trước CV, nên không nested hoàn toàn.                                                                                                                                             | Final §4.2, §4.6, §6.                                  |
| 5   | Làm rõ khác biệt số lượng non-stroke: KT1/KT2 có chỗ ghi 4.861; sau khi bỏ một record `gender = Other` (stroke = 0), số đúng trong tập cleaned là 4.860, cộng 249 stroke = 5.109. | KT1 §III.C; KT2 A4; Final §3.1/Appendix B               | KT1 mô tả dữ liệu thô 5.110: 4.861 non-stroke + 249 stroke. Bỏ một non-stroke làm số cleaned còn 4.860. Table 2 của Final vẫn ghi n = 4.861 cho nhóm no-stroke, không khớp tổng N = 5.109; cần sửa Table 2 nếu phát hành bản báo cáo mới. | KT1 §III.C; Final §3.1 và Appendix B; Final Table 2.   |
| 6   | Chuyển trọng tâm từ accuracy/ROC-AUC đơn lẻ sang operating point theo F2, recall, PR-AUC và calibration.                                                                          | KT1 §I.B; KT2 B1/B3                                     | Accuracy 95,1% có thể đi kèm recall 0%; ngưỡng mặc định 0,50 không phù hợp mục tiêu sàng lọc khi FN đắt hơn FP.                                                                                                                           | Final §5.2–5.6.                                        |
| 7   | Bổ sung đánh giá thống kê và giải thích: DeLong CI/test, bootstrap CI, Brier/BSS, SHAP và LIME.                                                                                   | KT2 B1/C2                                               | Hoàn thiện phần đánh giá và giải thích đã dự kiến trong KT1/KT2.                                                                                                                                                                          | Final §5.5–5.7, Tables 5–10.                           |
| 8   | Xác định BMI missingness là vấn đề có tính thông tin; không tuyên bố BMI có tương quan tuyến tính mạnh với stroke.                                                                | KT1 EDA; KT2 C3                                         | Final cho thấy r = 0,042, nhưng tỷ lệ BMI thiếu là 16,1% ở stroke so với 3,3% ở non-stroke.                                                                                                                                               | Final §3.2, Table 2, §6.                               |
| 9   | Làm rõ giấy phép dữ liệu: KT1/KT2 ghi hạn chế educational use; Final Appendix B ghi CC0 1.0.                                                                                      | KT1 §III.A; KT2 C1; Final Appendix B                    | Có mâu thuẫn trong hồ sơ nhóm. Cần kiểm tra trang dataset và phiên bản/điều khoản áp dụng trước khi xác nhận pháp lý cuối cùng; KT3 không tự coi hai mô tả là tương đương.                                                                | KT1 §III.A; KT2 C1; Final Appendix B.                  |
| 10  | Ghi nhận thiếu hồ sơ quản trị: download date, version, checksum, DMP, Data Steward, review log, PR, SHA và `requirements.txt` chưa được chứng minh trong tài liệu được cung cấp.  | KT2 C1/C2/C4 và yêu cầu KT3                             | Đây là khoảng trống tài liệu/bằng chứng, không được suy diễn là nhóm chưa từng làm. Phải kiểm tra repo/Drive/Git trước khi nộp.                                                                                                           | KT2 C1; Final Appendix B; các trường yêu cầu KT3 §A–D. |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

    flowchart TD
        A["Kaggle Stroke Prediction Dataset<br/>CSV gốc: 5,110 × 12"]
        B["Kiểm tra và làm sạch<br/>bỏ gender = Other (1 record)<br/>N = 5,109; drop id khỏi X"]
        C["Stratified train/test split<br/>80/20; seed = 42<br/>Train 4,087 / Test 1,022"]
        D["BMI imputation<br/>DecisionTreeRegressor<br/>fit trên train rows có BMI"]
        E["Encoding categorical variables<br/>10 raw predictors → 15 encoded features"]
        F["Training pipelines<br/>StandardScaler → SMOTE → classifier"]
        G["Models<br/>Dummy / LR / RF / XGBoost / Stacking"]
        H["OOF predictions trên training<br/>chọn threshold tối đa F2"]
        I["Test set untouched trước final evaluation<br/>ROC-AUC, PR-AUC, Recall, F2, CI"]
        J["Calibration + XAI<br/>Brier/BSS; SHAP (XGB); LIME (Stacking)"]
        K["Bảng, hình và kết luận trong Final report"]

        A --> B --> C
        C --> D --> E --> F --> G
        G --> H --> I --> J --> K

| Bước                                                      | Script / notebook                                                                                                 | Đầu vào                                                | Đầu ra (file, checksum)                                  | Nhánh                           | Phụ trách            |
|-----------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------|----------------------------------------------------------|---------------------------------|----------------------|
| Nạp dữ liệu, kiểm tra và loại một record `gender = Other` | `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb` (đường dẫn từ KT2; cần xác nhận tồn tại ở HEAD) | Kaggle CSV, 5.110 × 12                                 | Cleaned data N = 5.109; checksum chưa được ghi           | gd5-proposed-model              | 202414837            |
| Loại `id` khỏi X, giữ `stroke` làm Y                      | Notebook trên, Final §3.1                                                                                         | Cleaned CSV                                            | 10 raw predictors + target; 15 features sau encoding     | gd5-proposed-model              | 202414837            |
| Chia train/test stratified 80/20, seed 42                 | Notebook, Final §4.1 (Final Table 4 nêu cell 13)                                                                  | Cleaned data                                           | Train 4.087/199 stroke; Test 1.022/50 stroke             | submit/stroke_prediction-nhom22 | 202414837            |
| Impute BMI bằng DecisionTreeRegressor (age, gender)       | Notebook, Final §4.2 (Table 4 nêu cell 14)                                                                        | Train/test sau split; model fit trên train rows có BMI | BMI không còn missing; R² CV 0,196; MAE 5,21 kg/m²       | gd5-proposed-model              | 202414837            |
| Encode biến categorical                                   | Notebook, Final §4.3 (Table 4 nêu cell 11)                                                                        | 10 raw predictors                                      | 15 encoded predictors                                    | stroke_prediction-nhom22        | 202414837            |
| Fit model pipelines: scaler, SMOTE, classifier            | Notebook, Final §4.4–4.5                                                                                          | Training folds                                         | LR, RF, XGBoost và Stacking; cấu hình ở Final Table 3    | gd5-proposed-model              | 202414833            |
| OOF threshold optimization                                | Notebook, Final §5.3–5.4 (Table 4 nêu cells 26/29)                                                                | OOF predictions trên training data                     | Threshold LR 0,543; RF 0,127; XGB 0,135; Stacking 0,0637 | stroke_prediction-nhom22        | 202414833            |
| Final evaluation và thống kê                              | Notebook, Final §5.2–5.6                                                                                          | Test set N = 1.022                                     | Metrics, CI, DeLong, bootstrap, calibration              | stroke_prediction-nhom22        | 202414833            |
| SHAP/LIME và diễn giải                                    | Notebook, Final §5.7                                                                                              | Test set / hai dự đoán Stacking được chọn              | SHAP global; LIME local                                  | stroke_prediction-nhom22        | 202414847, 202414833 |
| Tổng hợp báo cáo                                          | `ET4248_N22_Stroke_Report_Final.docx`                                                                             | Output notebook                                        | Final report, 17 trang                                   | Bản nộp cuối cần xác nhận SHA   | Cả nhóm              |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu                              | Fit trên tập nào                                                                                                                        | file:dòng / bằng chứng hiện có                                      |
|-----------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------|
| Loại record `gender = Other`, drop `id`             | Quy tắc làm sạch trước modeling; không học tham số                                                                                      | Final §3.1; cần bổ sung notebook cell/line.                         |
| `pd.get_dummies` cho `work_type`, `smoking_status`  | Final nói split-first nhưng Table 4 nêu cell 11, split cell 13; cần xác minh trực tiếp.                                                 | Final §4.3 và Table 4; **thứ tự đang có dấu hiệu không nhất quán**. |
| BMI imputer (`DecisionTreeRegressor`, age + gender) | Fit trên training rows có BMI; áp dụng để dự đoán missing BMI trong train/test. Không fit trên test. Nhưng không nested trong CV folds. | Final §4.2, §4.6; Table 4 nêu cell 14.                              |
| `StandardScaler` trong model pipelines              | Fit trong training fold/pipeline theo mô tả Final.                                                                                      | Final §4.4; cần notebook line/cell chính xác.                       |
| SMOTE                                               | Chỉ trong training pipeline/folds, không resample test.                                                                                 | Final §4.4, §4.6.                                                   |
| Hyperparameter selection                            | Final ghi hyperparameters fixed in advance, không tune trên test; không có inner tuning loop.                                           | Final §4.5, §6.                                                     |
| Threshold selection                                 | OOF predictions của training set; test chỉ dùng đánh giá cuối.                                                                          | Final §5.3–5.4; Table 4 nêu cells 26/29.                            |

- **assert không trùng ID:** IDs unique và không có duplicated rows
- **Đơn vị phân tích:** mỗi dòng là một record/patient trong public CSV; KT1 ghi IDs unique và không có duplicated rows. Tuy nhiên không thể loại trừ hoàn toàn một người xuất hiện dưới nhiều ID.
- **T0 và biến có tại T0:** không thể xác lập T0 từ metadata dataset. 10 biến là gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status. Không có thời điểm đo/thu thập rõ ràng, vì vậy không thể chứng minh tất cả predictor có trước outcome. Mô hình chỉ được diễn giải là phân tầng/sàng lọc theo nhãn cắt ngang, không phải dự báo prospective với horizon xác định.
- **Ngưỡng quyết định:** chọn trên OOF predictions của training data bằng cách tối đa hóa F2; Stacking threshold = 0,0637. Test set không được dùng để chọn threshold. Bằng chứng: Final §5.3–5.4; Table 4.

### A3. Tái lập từ clone sạch

- **Lệnh tái lập:** **Chưa được xác minh.** KT2 dẫn notebook `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb`, nhưng không cung cấp lệnh chạy end-to-end, `requirements.txt` cố định phiên bản hoặc README tái lập. Sau khi kiểm tra repo, điền một lệnh thực tế, ví dụ chỉ dùng nếu repo có script tương ứng: `python <script_entrypoint>`. Không dùng lệnh ví dụ này như bằng chứng đã chạy.
- **Môi trường:** Python version, OS, CPU/GPU, RAM, package versions và thời gian chạy chưa có trong tài liệu được cung cấp.
- **Random seed đã biết:** `random_state = 42` cho split và một số bước imputation; cần kiểm tra mọi estimator/CV/SMOTE có cố định seed nhất quán hay không.
- **Requirements:** chưa có nội dung `requirements.txt` trong tài liệu được cung cấp; cần ghi version chính xác từ repo.
- **Clone sạch:** chưa có log chạy lại, SHA clone hoặc timestamp. Không thể tuyên bố pipeline đã được tái lập từ clone sạch.

| Chỉ số                               | KT2 B1                                                 | Báo cáo hiện tại                                                                                                      | Chạy lại (ngày, SHA)                     | Chênh lệch và lý do                                                                                             |
|--------------------------------------|--------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| Logistic Regression, accuracy/recall | Accuracy 76,7%; recall 61,3% (KT2)                     | Test threshold 0,50: accuracy 0,736; recall 0,800. OOF-tuned threshold 0,543: accuracy 0,772; recall 0,800; F2 0,432. | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Khác do giai đoạn, cấu hình và threshold; KT2 là kết quả milestone, Final là holdout + OOF threshold procedure. |
| Random Forest                        | Accuracy 87,57–87,87%; recall 25,81%                   | Threshold 0,50: accuracy 0,918; recall 0,180; OOF-tuned threshold 0,127: accuracy 0,693; recall 0,740; F2 0,344.      | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Không so sánh trực tiếp vì protocol/model configuration/threshold khác nhau.                                    |
| XGBoost                              | Không có bảng B1 tương ứng trong KT2                   | Threshold 0,50: ROC-AUC 0,761; recall 0,500; OOF-tuned threshold 0,135: recall 0,760; F2 0,330.                       | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Mô hình được báo cáo trong Final; KT2 chưa có kết quả tương ứng.                                                |
| Stacking                             | KT2 ghi chưa triển khai/đánh giá đầy đủ tại 10/11/2026 | Threshold 0,50: recall 0; threshold 0,0637: recall 0,800, F2 0,436; ROC-AUC 0,842 \[0,785–0,900\].                    | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Hoàn thiện sau mốc KT2; không phải số liệu KT2.                                                                 |
| Calibration (Brier)                  | Chưa báo cáo                                           | Stacking 0,041; LR 0,172; RF 0,066; XGBoost 0,156.                                                                    | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Chỉ có trong Final §5.6.                                                                                        |

## B. Review

### B1. Review tự động

- SHA được review: 1b34c33cc50577e3c244b41f65d1ac1ecf2d5cb0
- Ngày chạy: 20/12
- Lệnh bắt buộc theo đề: `python scripts/validate_submission.py submissions/stroke_prediction_nhom22` và `python scripts/review_project.py --milestone <m4|final> --online`
- Kết quả review: Chào nhóm N22,

Thầy gửi thêm lời ghi nhận ngắn: hồ sơ đột quỵ của nhóm đạt yêu cầu với báo cáo, slide, code, phụ lục FAIR/TRIPOD+AI/PROBAST+AI và khai báo AI đầy đủ, là một trong những hồ sơ hoàn thiện nhất lớp. Các góp ý chi tiết thầy đã gửi trong mail trước, nhóm không cần làm gì thêm ngoài những mục đó.

Cảm ơn nhóm vì một đồ án cẩn thận và trung thực.

Đây là nhận xét ghi nhận và khuyến khích để nhóm hoàn thiện hồ sơ, không phải điểm chính thức. Hạn nộp của lớp 176060 là 12/12/2026 đã qua và quy định về hạn nộp không thay đổi; thầy vẫn ghi nhận nỗ lực của nhóm.

Thầy Huy

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴      | Ghi chú |
|-------------------------|---------------|---------|
| M1                      | Chưa xác minh |         |
| M2                      | Chưa xác minh |         |
| M3                      | Chưa xác minh |         |
| M4                      | Xác minh      |         |
| FINAL                   | Xác minh      |         |

### B2. Xử lý phát hiện

Chưa có mã check, mức ❌/⚠️ hoặc log review trong tài liệu được cung cấp. Bảng dưới đây phải được điền từ kết quả chạy thật; không được tạo mã check giả.

| Mã check    | Mức (❌/⚠️)   | file:dòng                | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình)             | Người xử lý   | Kết quả review lại            |
|-------------|---------------|--------------------------|---------------------------|----------------------------------------------|---------------|-------------------------------|
| Chưa có log | Chưa xác minh | Cần lấy từ review output | Chưa phân loại            | Chạy review; xử lý từng phát hiện và ghi SHA | Cần phân công | Chưa chạy/không có bằng chứng |

### B3. Review nội bộ qua PR

KT3 yêu cầu ít nhất 2 PR giữa các nhánh `gd`, reviewer khác tác giả và ít nhất một comment review dẫn tới commit sửa. KT1/KT2/Final không cung cấp link PR hoặc comment review.

| PR (link) | Tác giả | Reviewer | Nội dung review chính     | Commit sửa   | Bài học                         |
|-----------|---------|----------|---------------------------|--------------|---------------------------------|
| Thiếu     | Thiếu   | Thiếu    | Trích comment review thật | SHA 40 ký tự | Ghi bài học từ thay đổi thực tế |
| Thiếu     | Thiếu   | Thiếu    | Trích comment review thật | SHA 40 ký tự | Ghi bài học từ thay đổi thực tế |

### B4. Biomedical Reproducibility Checklist

| Mục                                                             | Đạt / Chưa | Bằng chứng                                                                                                                                                                                                | Kế hoạch nếu Chưa                                                                                                        |
|-----------------------------------------------------------------|------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Đạt        | Nguồn Kaggle được ghi ở Final Appendix B; `id` bị loại khỏi predictors. Download date/version/checksum chưa ghi. KT1/KT2 nói educational use, Final Appendix B ghi CC0 1.0 — cần xác minh điều khoản gốc. | Ghi version, ngày tải, checksum SHA-256; lưu bản chụp/URL license và thống nhất mô tả license.                           |
| Chia theo bệnh nhân + assert                                    | Chưa       | Stratified 80/20, mỗi record có ID; KT1 nói IDs unique. Chưa có assert train/test disjoint được cung cấp.                                                                                                 | Thêm assert kiểm tra ID giao nhau bằng 0; trích file:dòng/cell.                                                          |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train          | Đạt        | Final §4.1–4.4: split trước, scaler/SMOTE trong pipeline, imputer fit trên training rows. Imputer không nested trong CV; thứ tự one-hot/split cần kiểm tra.                                               | Đưa imputer và encoding học từ dữ liệu vào pipeline/CV phù hợp; nếu không sửa được, mô tả residual limitation chính xác. |
| Cố định random seed                                             | Một phần   | `random_state=42` cho split và imputer.                                                                                                                                                                   | Xác minh seed ở CV, SMOTE, model, bootstrap; ghi config tập trung và log.                                                |
| requirements.txt cố định phiên bản; README có lệnh tái lập      | Đạt        | Không có file requirements hoặc README trong tài liệu được cung cấp.                                                                                                                                      | Kiểm tra repo; pin package versions; thêm lệnh chạy từ clone sạch.                                                       |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI                        | Đạt        | Final báo recall, precision, F1/F2, ROC-AUC CI, PR-AUC bootstrap CI và Sens@Spec 0,90. Specificity tại operating point và CI của mọi metric không được trình bày đồng đều.                                | Bổ sung specificity/CI theo operating point đã chọn; nêu rõ metric nào có CI và phương pháp tính.                        |
| XAI + phân tích lỗi                                             | Đạt        | SHAP global cho XGBoost; LIME cho true positive cao nhất và false negative có điểm thấp; Final §5.7.                                                                                                      | Bổ sung kiểm tra ổn định XAI/subgroup; nhấn mạnh giải thích không mang tính nhân quả.                                    |
| Số liệu truy vết được tới output                                | Đạt        | Final tables/figures và notebook link trong KT2. Không có output CSV/log/checksum cụ thể trong hồ sơ cung cấp.                                                                                            | Liên kết từng bảng tới notebook cell/output hoặc file CSV; lưu output tái lập.                                           |
| Trích dẫn có trong .bib, DOI đã xác minh                        | Đạt        | Final có danh mục tài liệu tham khảo \[1\]–\[12\], DOI được ghi cho các bài có DOI. Không có `.bib` hay kết quả kiểm DOI `--online`.                                                                      | Kiểm tra `.bib`/DOI bằng công cụ của lớp; ghi log và sửa metadata sai.                                                   |
| AI Disclosure + docs/ai_disclosure_log.md                       | Đạt        | KT1/KT2 khai báo Claude, Consensus, NotebookLM. Không có `docs/ai_disclosure_log.md` trong tài liệu được cung cấp.                                                                                        | Tạo/cập nhật log theo yêu cầu repo; khai báo cả công cụ hỗ trợ soạn KT3 và kiểm chứng thủ công.                          |

### B5. Review lại y văn

- **Bài thêm/bỏ giữa KT1 và KT2:** KT1 và KT2 đều có các nghiên cứu chính về Soladoye et al. (2025), Dritsas & Trigka (2022), Akinwumi et al. (2025), Chun et al. (2021), Duan et al. (2025), Yang et al. (2021). KT2 mở rộng ma trận lên 10 bài, thêm Zhang et al. (2020), Wang et al. (2023), Lee et al. (2025), Reitzle et al. (2025). Final benchmark rút về 5 nghiên cứu phù hợp hơn để so sánh trực tiếp; các bài về post-stroke mortality/10-year risk không còn nằm trong benchmark chính vì khác outcome/horizon. Đây là lựa chọn trình bày, không có nghĩa nghiên cứu bị xóa khỏi toàn bộ review.
- **Kiểm tra ngẫu nhiên 3 số liệu:** Chưa thể khẳng định đã đối chiếu với PDF gốc vì không có 3 PDF gốc trong bộ tài liệu hiện tại. Cách làm cần ghi sau khi thực hiện: dùng seed cố định (ví dụ seed 22), chọn 3 dòng/số liệu từ ma trận, mở PDF gốc và ghi page/table/figure. Không ghi “khớp” khi chưa mở nguồn gốc.

| \# bài                  | Số liệu trong ma trận                            | Vị trí trong PDF gốc             | Khớp?         |
|-------------------------|--------------------------------------------------|----------------------------------|---------------|
| Dritsas & Trigka (2022) | AUC 0,989; accuracy 98,0%; recall 97,4% (KT2 A2) | CẦN MỞ PDF GỐC VÀ GHI TRANG/BẢNG | Chưa xác minh |
| Akinwumi et al. (2025)  | ROC-AUC 0,8362; accuracy 95,11% (KT2 A2)         | CẦN MỞ PDF GỐC VÀ GHI TRANG/BẢNG | Chưa xác minh |
| Chun et al. (2021)      | AUROC khoảng 0,83–0,84; N = 503.842 (KT2 A2)     | CẦN MỞ PDF GỐC VÀ GHI TRANG/BẢNG | Chưa xác minh |

- **Cách chọn ngẫu nhiên 3 số liệu:** chưa thực hiện/chưa có log. Sau khi thực hiện, ghi seed và lệnh thực tế, ví dụ `random.seed(22)` rồi lấy mẫu từ danh sách các hàng; không ghi ví dụ như thể đã chạy.
- **Kết quả kiểm DOI (**`--online`**):** chưa có output. Cần chạy công cụ lớp và ghi DOI nào pass/fail, ngày chạy và SHA được kiểm tra.
- **So sánh với y văn bằng kết quả cuối:** Stacking đạt ROC-AUC 0,842 (95% DeLong CI 0,785–0,900), PR-AUC 0,244 (bootstrap CI 0,165–0,364), recall 0,800 ở threshold 0,0637 và F2 0,436. LR gần tương đương: ROC-AUC 0,841 (0,784–0,899), PR-AUC 0,281 (0,181–0,403), recall 0,800, F2 0,432 ở threshold 0,543. Dritsas & Trigka báo AUC 0,989 nhưng có khác biệt giao thức và nguy cơ SMOTE trước CV; Akinwumi et al. báo ROC-AUC khoảng 0,836 nhưng recall thấp. Không thể kết luận mô hình nhóm tốt hơn/chệch hơn trực tiếp vì khác cách split, resampling, population, outcome definition, threshold và validation. Các cohort lớn của Chun/Duan/Yang cũng không tương đương dataset Kaggle.

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

KT2 B4 dùng mốc tuần, không ghi ngày lịch cụ thể. Ngày hoàn thành thực tế/commit SHA chưa được cung cấp; trạng thái “Complete” dưới đây chỉ phản ánh KT2 hoặc sự hiện diện của nội dung trong Final, không phải xác nhận ngày/commit.

| Việc                                                              | Phụ trách                         | Mốc             | Ngày dự kiến (KT2) | Ngày xong                                                                               | Bằng chứng                                      | Lệch (ngày) + lý do                                                                           |
|-------------------------------------------------------------------|-----------------------------------|-----------------|--------------------|-----------------------------------------------------------------------------------------|-------------------------------------------------|-----------------------------------------------------------------------------------------------|
| Complete literature review and verify at least 10 research papers | 202414847 / 202414833 / 202414837 | Week 3          | Week 3             | Chưa có ngày lịch; KT2 ghi Complete                                                     | KT2 A2 có 10 bài; Final Table 1 benchmark 5 bài | Chưa tính được số ngày; cần commit/log.                                                       |
| Complete data exploration and preprocessing                       | 202414847 / 202414837             | Week 6          | Week 6             | Chưa có ngày lịch; Final có EDA/preprocessing                                           | Final §3–4; notebook                            | Chưa tính được số ngày.                                                                       |
| Develop and evaluate baseline models                              | 202414833 / 202414847             | Week 10         | Week 10            | Chưa có ngày lịch; Final có Dummy/LR/RF/XGB                                             | Final §4.5–5.2                                  | Chưa tính được số ngày.                                                                       |
| Complete proposed model and hyperparameter tuning                 | 202414833 / 202414837             | Week 10         | Week 10            | Stacking đã được đánh giá trong Final; ngày chưa có                                     | Final §4.5, §5.2–5.4                            | Trễ so với KT2 status 10/11/2026, KT2 còn ghi Stacking chưa hoàn tất; số ngày không xác định. |
| Conduct ablation experiments and model interpretation             | 202414833 / 202414847             | Week 10         | Week 10            | XAI có trong Final; ablation như KT2 B2 không được trình bày thành ablation trong Final | KT2 B2; Final §5.7                              | XAI đã có; ablation cuối chưa xác minh/không thấy trong Final.                                |
| Final evaluation, calibration and report preparation              | All team members                  | Final – Week 15 | To be confirmed    | Final report đã được tạo; ngày hoàn tất và commit chưa có                               | Final §5–7; report DOCX                         | Chưa thể tính ngày lệch.                                                                      |
| Bổ sung DMP, data dictionary, checksum, review evidence           | Cần phân công                     | KT3             | Phát sinh sau KT2  | KT3 đang tổng hợp; chưa có evidence repo                                                | File KT3 này; cần issue/commit                  | Việc phát sinh để đáp ứng KT3; ngày hoàn tất cần cập nhật.                                    |

### C2. Kỷ luật Git

| Nhánh              | Có?                 | SHA cuối                                 |
|--------------------|---------------------|------------------------------------------|
| gd1                | Không có            | Không có                                 |
| gd2                | Không có            | Không có                                 |
| gd3                | Không có            | Không có                                 |
| gd4                | Không có            | Không có                                 |
| gd5-proposed-model | Có trong KT2 header | 422adaa0c86c569e581411631bc49bc954461023 |
| gd6-evaluation-xai | Có                  | Chưa có                                  |
| gd7-ieee-paper     | Không có            | Không có                                 |

- **Issue báo cáo tuần:** chưa có dữ liệu issue hoặc tổng số tuần; cần lấy từ GitHub Issues, ghi `số issue có báo cáo / tổng số tuần`.
- **Commit đúng quy ước:** chưa có log commit để tính tỷ lệ. Lệnh cần chạy trên repo thực tế, ví dụ `git log --format=%s <base>..HEAD`; phân loại theo regex `^(feat|fix|docs|refactor|test|chore|build|ci)(\([^)]+\))?: .+`. Ghi lại lệnh thật và số commit hợp lệ/tổng commit.
- **Commit theo thành viên:** 202414847 thực hiện cho cả nhóm
- **Không tự điền SHA:** SHA phải lấy từ `git rev-parse HEAD` và SHA đầy đủ 40 ký tự phải được đưa vào comment xác nhận nộp theo KT3 §3.3.

### C3. Vai trò và đóng góp

| Vai trò CRediT                                        | MSSV/alias | Sản phẩm chính                                          | Bằng chứng                                                                      | Khác KT1?                                                                                    |
|-------------------------------------------------------|------------|---------------------------------------------------------|---------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------|
| Conceptualization / Investigation / Literature review | 202414847  | Nghiên cứu y văn, EDA; hỗ trợ phân tích và diễn giải    | KT1 Group Contribution; KT2 member roles                                        | Không có thay đổi vai trò được ghi nhận.                                                     |
| Data curation / Methodology / Data preparation        | 202414837  | Chuẩn bị dữ liệu, preprocessing, EDA support            | KT1 Group Contribution; KT2 member roles                                        | KT1 ghi information researching/EDA; KT2 cụ thể hóa data preparation.                        |
| Software / Validation / Formal analysis               | 202414833  | Cân nhắc mô hình, thử nghiệm và đánh giá mô hình        | KT1 Group Contribution; KT2 member roles                                        | KT1 ghi information research/models consideration; KT2 cụ thể hóa models testing/evaluation. |
| Writing – review & editing / Project administration   | Cả nhóm    | Final report, KT3, kiểm tra tính nhất quán và hồ sơ nộp | Final report có ba thành viên; cần commit authorship/PR để chứng minh phần việc | Phân công chi tiết chưa có trong KT1/KT2.                                                    |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5)                                                       | Điều đã xảy ra                                                                                                         | Cách xử lý                                                                                                                                    | Bằng chứng                    |
|-----------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------|
| Chỉ có 249 stroke cases, class imbalance nghiêm trọng                 | Vẫn tồn tại; test chỉ có 50 ca dương tính, CI recall/precision rộng.                                                   | Stratified split, SMOTE trong training pipelines, đánh giá recall/F2/PR-AUC thay vì accuracy đơn độc.                                         | Final §3.1, §4.1, §4.4, §5.5. |
| Không rõ nhãn là prior hay future stroke                              | Không giải quyết được từ metadata gốc.                                                                                 | Ghi nhãn là cross-sectional indicator; giới hạn intended use thành screening/risk stratification, không chẩn đoán cấp cứu hay dự báo horizon. | Final §3.1, §6, Appendix B.   |
| BMI có 201 missing values; missingness liên quan outcome              | Đã impute nhưng imputer có R² = 0,196; missingness 16,1% ở stroke so với 3,3% ở non-stroke.                            | DecisionTreeRegressor dùng age/gender; thừa nhận imputer không nested trong CV và độ chính xác hạn chế.                                       | Final §3.2, §4.2, §6.         |
| Smoking status có 1.544 giá trị Unknown                               | Vẫn tồn tại; chiếm 30,2%.                                                                                              | Giữ Unknown như category; nêu khả năng missingness mang thông tin và hạn chế.                                                                 | Final §3.1, §6.               |
| Một nguồn Kaggle, không đại diện rõ cho người Việt/setting lâm sàng   | Chưa giải quyết; không có external validation.                                                                         | Ghi rõ cần validation đa trung tâm và population-specific calibration.                                                                        | Final §6–7.                   |
| Rủi ro leakage ở preprocessing/resampling                             | Đã giảm đáng kể nhờ split-first và pipeline scaler/SMOTE; còn BMI imputer không nested và cần xác minh encoding order. | Thừa nhận residual deviation; cần audit notebook và cân nhắc nested imputation.                                                               | Final §4.1–4.6; Table 4.      |
| Calibration, sensitivity và ảnh hưởng preprocessing cần đánh giá thêm | Final đã bổ sung calibration, CI, DeLong, bootstrap; chưa có nested tuning/fairness/subgroup analysis.                 | Brier/BSS, calibration curve, OOF threshold optimization; nêu hạn chế còn lại.                                                                | Final §5.3–5.7, §6.           |

**Nhật ký quyết định kỹ thuật lớn**:

| Ngày       | Quyết định                                                 | Phương án đã cân nhắc                                         | Lý do chọn                                                                                   | Bằng chứng                                       |
|------------|------------------------------------------------------------|---------------------------------------------------------------|----------------------------------------------------------------------------------------------|--------------------------------------------------|
| 16/11/2026 | Split 80/20 stratified trước model fitting, seed 42        | Random split không stratify; split sau preprocessing          | Giữ tỷ lệ stroke tương tự giữa train/test và tách test độc lập.                              | Final §4.1; notebook cell 13 theo Final Table 4. |
| 16/11/2026 | Đặt scaler và SMOTE trong training pipelines               | Resample toàn bộ dataset trước CV; xử lý riêng ngoài pipeline | Giảm nguy cơ synthetic samples/transform fitted trên validation/test.                        | Final §4.4, §4.6.                                |
| 16/11/2026 | Chọn threshold bằng OOF F2 thay vì cố định 0,50            | Default 0,50; tối ưu trên test; OOF training threshold        | Phản ánh chi phí FN cao hơn và không dùng test để chọn threshold.                            | Final §5.3–5.4.                                  |
| 16/11/2026 | Giữ Stacking nhưng so sánh với LR ở threshold tối ưu riêng | Chỉ chọn model theo accuracy hoặc AUC                         | Stacking và LR có detection gần tương đương; Stacking có Brier tốt hơn, nhưng BSS chỉ +0,12. | Final §5.4–5.6.                                  |

- **Rủi ro còn lại đến Final:** thiếu external/temporal validation; T0 và outcome horizon không xác định; BMI imputation không nested trong CV; hyperparameters không được tuning trong inner loop; chỉ 50 stroke cases ở test; precision thấp (15,4%) và nhiều false positives; chưa có subgroup/fairness analysis; dữ liệu Unknown smoking status lớn; provenance/version/checksum chưa hoàn chỉnh; thiếu log review/Git nếu nhóm chưa bổ sung.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang        | Nhóm đã làm gì                                                                                                                     | Bằng chứng                                         | Khoảng trống                                                                                                                     |
|------------------------------|------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|
| 1\. Lập kế hoạch / DMP       | KT1 xác định câu hỏi, quần thể dự kiến, X/Y, intended use, FP/FN và metric. KT2 tự đánh giá FAIR/TRIPOD+AI/PROBAST+AI.             | KT1 §I; KT2 C1–C3.                                 | Chưa có DMP chính thức trước khi xử lý dữ liệu; version, checksum, thời hạn lưu, Data Steward và quyền truy cập chưa ghi đầy đủ. |
| 2\. Thu thập                 | Sử dụng Stroke Prediction Dataset của fedesoriano trên Kaggle; một CSV, 5.110 records, 12 columns.                                 | KT1 §III.A; Final §3.1, Appendix B.                | Không rõ bệnh viện/quốc gia/thời gian thu thập và sampling frame; download date/version chưa ghi.                                |
| 3\. Xử lý và làm sạch        | Loại 1 record `gender = Other`; drop `id` khỏi X; xử lý BMI thiếu bằng DecisionTreeRegressor; giữ Unknown smoking category.        | Final §3.1, §4.2–4.3; KT1 §III.D.                  | Cần ghi file raw/cleaned, checksum, log thay đổi và assert; chưa có missingness indicator cho BMI được chứng minh.               |
| 4\. Chuẩn hóa                | Binary encoding cho gender, ever_married, Residence_type; one-hot encoding cho work_type và smoking_status; scaler trong pipeline. | Final §4.3–4.4.                                    | Chưa dùng ontology/chuẩn y tế mã hóa; cần kiểm tra thứ tự encoding so với split và ghi mapping/version.                          |
| 5\. Phân tích và tái lập     | LR, RF, XGBoost, Stacking; OOF threshold; ROC/PR-AUC, CI, DeLong, bootstrap, Brier/BSS, SHAP/LIME.                                 | Final §4–5, Tables 3–10.                           | Chưa có bằng chứng clone sạch, environment lock, checksum, run log và output files truy vết được.                                |
| 6\. FAIR và chia sẻ          | Dataset nguồn công khai trên Kaggle; code/repo được KT2 dẫn tới fork GitHub.                                                       | KT2 header/B1/C1; Final Appendix B.                | License có mô tả không nhất quán giữa KT1/KT2 và Final; cần pin dataset version, DOI/URL, metadata, README và checksum.          |
| 7\. Lưu trữ và hủy an toàn   | Không có dữ liệu bệnh nhân trực tiếp được nhóm thu thập; `id` không dùng làm predictor.                                            | Final §3.1, Appendix B.                            | Chưa có chính sách lưu trữ/hủy file local/Drive, thời hạn giữ dữ liệu hoặc quy trình revoke quyền truy cập.                      |
| Lớp ngang: quản trị          | Thành viên có vai trò nghiên cứu/EDA, chuẩn bị dữ liệu, thử nghiệm/đánh giá.                                                       | KT1 Group Contribution; KT2 header.                | Chưa có issue/checklist kiểm tra định kỳ được cung cấp.                                                                          |
| Lớp ngang: bảo mật, riêng tư | Dữ liệu public; `id` loại khỏi predictors; không có dữ liệu bệnh nhân thật được nêu trong report.                                  | Final §3.1, Appendix B.                            | Metadata nhạy cảm hoặc file cục bộ không được phép commit.                                                                       |
| Lớp ngang: pháp lý, đạo đức  | Final Appendix B ghi CC0 1.0; KT1/KT2 từng ghi educational use.                                                                    | KT1 §III.A; KT2 C1; Final Appendix B.              | Mâu thuẫn license phải xác minh với trang dataset/phiên bản gốc. Final ghi chưa có formal ethics review.                         |
| Lớp ngang: Data Steward      | 202414833                                                                                                                          | Không có bằng chứng phân công trong KT1/KT2/Final. | Nhóm đã chỉ định một MSSV, trách nhiệm quản lý version/checksum/metadata/access và lưu issue/checklist làm bằng chứng.           |

### D2. DMP rút gọn (≤ 2 trang)

1.  **Loại dữ liệu**
    - Dữ liệu thô: Kaggle Stroke Prediction Dataset, một file CSV, 5.110 records, 12 columns gồm `id`, 10 biến dự báo và target `stroke`. Dung lượng file chưa được ghi trong hồ sơ; cần lấy kích thước thực tế bằng `ls -lh`/`stat`.
    - Dữ liệu làm sạch: sau khi loại một record `gender = Other`, N = 5.109; `id` được bỏ khỏi tập predictor; 10 raw predictors và một target.
    - Dữ liệu dẫn xuất: encoded matrix có 15 predictor columns; BMI-imputed dataset; train/test split (4.087/1.022); OOF probabilities, predicted labels, confusion matrices, ROC/PR curves, calibration outputs và bootstrap/DeLong results.
    - Mô hình: LR, RF, XGBoost và Stacking; model parameters và fitted estimators nếu notebook có lưu. Final report không xác nhận có model artifact đã serialize, do đó cần kiểm tra repo.
    - File kết quả: notebook `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb` được KT2 dẫn; Final report DOCX; bảng/hình trong notebook. CSV kết quả, weights, checksums và dung lượng chưa được cung cấp.
2.  **Công cụ, phần mềm, mã nguồn**
    - Python/scikit-learn, imbalanced-learn (SMOTE/pipeline), XGBoost, pandas/NumPy và các package thống kê/XAI được dùng trong notebook; versions chính xác chưa được ghi trong KT1/KT2/Final.
    - Notebook chính theo KT2: `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb`. Fork: `https://github.com/daokhoi1106-lab/hmyt-project`, KT2 ghi branch `gd5-proposed-model`.
    - Seed được ghi rõ: `random_state=42` cho split và BMI imputer. Cần kiểm tra seed ở mọi model, CV, SMOTE và bootstrap.
    - Yêu cầu quản lý: commit notebook/script, pin package versions trong `requirements.txt`, lưu run command, environment info và output có thể truy vết. Hiện chưa có bằng chứng `requirements.txt`/run script được cung cấp.
3.  **Chuẩn dữ liệu**
    - Dữ liệu là bảng CSV; nhóm dùng tên cột gốc như `age`, `gender`, `hypertension`, `heart_disease`, `ever_married`, `work_type`, `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status`, `stroke`.
    - Không áp dụng HL7 FHIR, OMOP, LOINC, ICD-10 hoặc SNOMED CT trong pipeline hiện tại vì dataset là bộ dữ liệu Kaggle đã tổng hợp, không cung cấp mã chẩn đoán/định danh EHR chuẩn. Hệ quả: khả năng liên thông với EHR bệnh viện và đối chiếu định nghĩa lâm sàng còn hạn chế.
    - Đơn vị được nêu trong Final: glucose mg/dL; BMI kg/m²; age theo năm. Các biến binary/categorical dùng mã hóa được mô tả ở D3.
4.  **Bảo tồn, kho lưu trữ, thời hạn**
    - Dữ liệu gốc/dẫn xuất và code cần được lưu trong kho nhóm có kiểm soát quyền truy cập; repo GitHub nên lưu code, documentation, metadata và file nhỏ được phép chia sẻ, không commit dữ liệu nếu license/giảng viên không cho phép.
    - Bản sao báo cáo được KT3 yêu cầu đồng bộ sang Google Drive nhóm tại `02 Report/Bai kiem tra/`; KT3 yêu cầu SSoT và cấu trúc nộp `report/bai_kiem_tra/`.
    - Hiện chưa có checksum, version tag/release, retention schedule hoặc archive identifier được cung cấp. Nhóm cần ghi SHA-256 của CSV raw/cleaned, commit SHA, ngày snapshot và nơi lưu.
    - Sau khi kết thúc học phần, giữ bản dữ liệu chỉ trong phạm vi quyền sử dụng/điều khoản dataset; xóa bản sao không còn cần thiết khỏi thiết bị/Drive theo quy định nhóm và cơ sở đào tạo. Không thể tuyên bố đã xóa nếu chưa có log.
5.  **Truy cập, tái sử dụng, quyền riêng tư**
    - Dataset là public Kaggle dataset. Final Appendix B ghi CC0 1.0; KT1/KT2 từng ghi “educational purposes” và yêu cầu kiểm tra license. Do đó, license/DUA phải được đối chiếu với trang dataset và phiên bản tải thực tế trước khi tái phân phối.
    - Dataset không được mô tả là có tên/địa chỉ trực tiếp; `id` là anonymous patient number theo Final và được loại khỏi predictors. Tuy nhiên, không được tự kết luận dữ liệu hoàn toàn anonymous chỉ dựa vào tên cột.
    - Rủi ro tái định danh: kết hợp tuổi, giới, nơi cư trú, tình trạng sức khỏe/lifestyle có thể tạo profile hiếm; `id` có thể là mã liên kết trong dataset gốc. Không đưa dữ liệu bệnh nhân thật hoặc dữ liệu hạn chế vào công cụ AI trực tuyến.
    - Biện pháp: không hiển thị record-level data trong báo cáo công khai; drop `id` khỏi X; chỉ chia sẻ thống kê tổng hợp; rà soát repo/Drive trước khi public; giữ dataset theo điều khoản gốc.
6.  **Giám sát thực hiện**
    - Data Steward: 202414833
    - Kiểm tra định kỳ: checklist version/checksum, quyền truy cập, dữ liệu nhạy cảm, reproducibility, license, model outputs; lưu issue/PR và ngày kiểm tra.
    - Trạng thái hiện tại: Thông tin đảm bảo chính xác và phù hợp để sử dụng

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò         | Tài liệu của nhóm (đường dẫn)                                                                                                                             |
|-----------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| Protocol        | `ET4248_N22_Stroke_Report_Final.docx` — câu hỏi, intended use, dataset, methodology, evaluation và giới hạn.                                              |
| DMP             | Phần D2 của file KT3 này; cần commit trong `report/bai_kiem_tra/kiem_tra_lan_3.md` hoặc tách file DMP riêng nếu nhóm chọn.                                |
| CRF / bảng biến | Không có CRF lâm sàng riêng. Bảng CSV gốc của Kaggle và mô tả biến trong Final Appendix B đóng vai trò data capture/variable table ở mức dataset thứ cấp. |

| Tên biến            | Định nghĩa                         | Kiểu               | Đơn vị        | Miền giá trị / mã hóa                                                                                                     | Có tại T0?                                                       | Nguồn (cột/thẻ gốc) | % thiếu                                                                       |
|---------------------|------------------------------------|--------------------|---------------|---------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------|---------------------|-------------------------------------------------------------------------------|
| `gender`            | Giới tính được ghi trong dataset   | Categorical        | Không áp dụng | Male/Female; một record Other bị loại; encoding Male=0, Female=1                                                          | Không xác định — timestamp không có                              | `gender`            | 0% missing được báo cáo; 1 record Other bị loại                               |
| `age`               | Tuổi                               | Numeric            | Năm           | Giá trị số; raw range 0,08–82 theo KT1                                                                                    | Không xác định                                                   | `age`               | 0%                                                                            |
| `hypertension`      | Tình trạng tăng huyết áp           | Binary             | Không áp dụng | 0/1                                                                                                                       | Không xác định                                                   | `hypertension`      | 0%                                                                            |
| `heart_disease`     | Tiền sử/bệnh tim theo biến dataset | Binary             | Không áp dụng | 0/1                                                                                                                       | Không xác định                                                   | `heart_disease`     | 0%                                                                            |
| `ever_married`      | Từng kết hôn                       | Binary categorical | Không áp dụng | No=0, Yes=1                                                                                                               | Không xác định                                                   | `ever_married`      | 0%                                                                            |
| `work_type`         | Nhóm nghề nghiệp                   | Categorical        | Không áp dụng | One-hot; category gốc gồm Private, Self-employed, Govt_job, children, Never_worked (cần xác minh danh sách raw chính xác) | Không xác định                                                   | `work_type`         | 0%                                                                            |
| `Residence_type`    | Loại nơi cư trú                    | Binary categorical | Không áp dụng | Rural=0, Urban=1                                                                                                          | Không xác định                                                   | `Residence_type`    | 0%                                                                            |
| `avg_glucose_level` | Mức glucose trung bình             | Numeric            | mg/dL         | Numeric; KT1 ghi tới 271,7 mg/dL                                                                                          | Không xác định                                                   | `avg_glucose_level` | 0%                                                                            |
| `bmi`               | Body mass index                    | Numeric            | kg/m²         | Numeric; 201 missing (3,93%); được impute bằng DecisionTreeRegressor                                                      | Không xác định                                                   | `bmi`               | 3,93%                                                                         |
| `smoking_status`    | Tình trạng hút thuốc               | Categorical        | Không áp dụng | One-hot; `Unknown` được giữ như category                                                                                  | Không xác định                                                   | `smoking_status`    | 0% null được báo cáo; 30,2% mang giá trị `Unknown` (không đồng nhất với null) |
| `stroke`            | Nhãn stroke trong dataset          | Binary outcome     | Không áp dụng | 1=stroke, 0=no stroke; 249 positive (4,87%)                                                                               | Không áp dụng — đây là outcome; thời điểm/định nghĩa không đủ rõ | `stroke`            | 0%                                                                            |
| `id`                | Mã record trong dataset            | Identifier         | Không áp dụng | ID gốc; loại khỏi predictors                                                                                              | Không xác định                                                   | `id`                | 0%                                                                            |

**T0:** Không xác lập được từ dataset. Cột “Có tại T0?” được ghi “Không xác định” thay vì khẳng định predictor có trước outcome. Dataset là cross-sectional label và không nêu thời điểm đo biến so với stroke event.

### D4. Truy vết nguồn gốc

**Sơ đồ luồng số lượng:**

    Kaggle raw CSV
    5,110 records; 12 columns
            |
            | remove 1 record: gender = Other (stroke = 0)
            v
    Cleaned dataset
    5,109 records; 249 stroke (4.87%); 4,860 non-stroke
            |
            | drop id from predictors; encode 10 raw predictors
            | (15 encoded input features)
            v
    Stratified 80/20 split (random_state = 42)
            |
            +---------------------------+
            |                           |
            v                           v
    Train: 4,087                  Test: 1,022
    199 stroke                    50 stroke
    4.87%                         4.89%
            |                           |
            | BMI imputer fit on        | apply fitted train imputer
            | train rows with BMI       |
            v                           v
    Scaler + SMOTE + model training   Untouched for model/threshold selection
    inside training pipeline             |
            |                             |
            v                             |
    OOF training predictions              |
    choose F2 threshold                   |
            +-------------+---------------+
                          v
                  Final test evaluation

- **Đính chính cỡ mẫu:** raw 5.110 = 4.861 non-stroke + 249 stroke. Loại 1 record `gender = Other` có `stroke=0` → cleaned 5.109 = 4.860 non-stroke + 249 stroke. Train 4.087 (199 stroke) + test 1.022 (50 stroke) = 5.109. Final Table 2 ghi no-stroke n=4.861, không khớp cleaned N; cần sửa thành 4.860 hoặc giải thích nếu bảng dùng raw cohort. Không dùng đồng thời hai số mà không ghi rõ cohort.
- **Phiên bản + checksum (so với KT2 C1):** 422adaa0c86c569e581411631bc49bc954461023
- **Nhật ký quyết định làm sạch:**

| Quyết định làm sạch            | Số mẫu bị ảnh hưởng   | file:dòng                                     | Lý do                                                                                                      |
|--------------------------------|-----------------------|-----------------------------------------------|------------------------------------------------------------------------------------------------------------|
| Loại record `gender = Other`   | 1                     | Final §3.1; notebook cell/line cần xác minh   | Một instance duy nhất, không đủ để hỗ trợ stratified CV theo category. Record có stroke=0 theo Final §3.1. |
| Loại `id` khỏi X               | 5.109 records có ID   | Final §3.1; notebook line cần xác minh        | Identifier không phải predictor lâm sàng; giữ target `stroke`.                                             |
| Impute BMI thiếu               | 201 records           | Final §3.1–4.2; notebook cell 14 theo Table 4 | Giữ record thay vì drop; DecisionTreeRegressor dùng age/gender.                                            |
| Giữ `smoking_status = Unknown` | 1.544 records (30,2%) | Final §3.1, §6                                | Không tự suy diễn Unknown thành một trạng thái hút thuốc cụ thể.                                           |
| Binary/one-hot encoding        | 5.109 records         | Final §4.3; cell 11 theo Table 4              | Chuyển categorical predictors thành số; không xác minh mapping và thứ tự so với split.                     |

### D5. Lỗi thượng nguồn

- **Lỗi:** Cỡ mẫu non-stroke bị ghi không nhất quán giữa dữ liệu raw và cleaned. KT1 ghi 4.861 non-stroke trên 5.110 record; Final §3.1/Appendix B ghi cleaned N=5.109 và 4.860 non-stroke, nhưng Final Table 2 vẫn ghi n=4.861 cho no-stroke.
- **Phát hiện ở đâu, khi nào:** Khi đối chiếu KT1, Final §3.1/Appendix B và Final Table 2 trong quá trình lập KT3 ngày 22/12/2026.
- **Gốc ở giai đoạn:** Data cleaning/provenance — chưa cập nhật đồng bộ count sau khi loại một record `gender=Other`.
- **Chi phí sửa:** Không có
- **Mục DMP lẽ ra đã chặn:** D1 (processing/cleaning) và D4 (provenance/count flow), kèm bảng lineage lưu số lượng trước/sau từng bước và checksum/version. Nên có assertion `n_raw - n_removed = n_clean` và `n_train + n_test = n_clean`.

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1)                                                                                                       | Gap                                                                                                                                                        | Phương pháp                                                                                                                                                                         | Kết quả (metric chính, 95% CI)                                                                                                                                                                                                                    | Hạn chế                                                                                                                                                                                                   |
|---------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Có thể dùng các biến lâm sàng thường quy để sàng lọc/phân tầng người có nhãn stroke hay không, với ưu tiên giảm FN? | G1: leakage và protocol ảnh hưởng số liệu; G2: thiếu external/temporal validation; G3: accuracy không phản ánh phát hiện minority class và cần giải thích. | Kaggle tabular data; split stratified 80/20; LR/RF/XGBoost/Stacking; scaler+SMOTE trong training pipeline; OOF-F2 threshold; ROC/PR-AUC, DeLong/bootstrap CI, Brier/BSS, SHAP/LIME. | Stacking threshold 0,0637: recall 0,800 (40/50), precision 0,154, F2 0,436 \[bootstrap 95% CI 0,347–0,514\]; ROC-AUC 0,842 \[DeLong 95% CI 0,785–0,900\]; PR-AUC 0,244 \[bootstrap 95% CI 0,165–0,364\]. Sensitivity tại specificity 0,90 = 0,58. | Một dataset Kaggle; chỉ 50 positive ở test; precision thấp và 219 FP; nhãn cross-sectional, T0/horizon không rõ; không external validation; BMI imputer không nested CV; chưa fairness/subgroup analysis. |

- **Kết quả có trả lời câu hỏi lâm sàng ở KT1 không?** Có, ở mức proof-of-concept về phân tầng/sàng lọc trên dataset công khai: ngưỡng OOF-tuned giúp phát hiện 40/50 ca stroke trong test set, phù hợp hơn với chi phí FN so với threshold 0,50 (Stacking recall 0/50 ở threshold mặc định). Tuy nhiên, chưa đủ để triển khai lâm sàng hoặc khẳng định dự báo nguy cơ stroke tương lai. Precision 15,4% đồng nghĩa nhiều cảnh báo dương tính giả; khả năng chấp nhận phụ thuộc năng lực đánh giá xác nhận. T0/outcome horizon chưa rõ và chưa có external validation.

### E2. PROBAST+AI lần 2

| Miền                            | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi                                                                                                                                                                                                                                | Bằng chứng                          |
|---------------------------------|---------------|------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------|
| Người tham gia và nguồn dữ liệu | High          | Medium           | Đã mô tả rõ hơn N=5.109, 249 events, 856 minors, nhưng dataset đơn nguồn, không có provenance/sampling frame và không external validation.                                                                                                    | KT2 C3; Final §3.1, §6, Appendix B. |
| Biến dự báo                     | High          | Low              | Đã xử lý BMI missing bằng imputation và encoding; nhưng imputer R²=0,196, missingness không ngẫu nhiên                                                                                                                                        | KT2 C3; Final §3.2, §4.2, §6.       |
| Kết cục                         | High          | Low              | Final đã ghi rõ nhãn cross-sectional indicator và không có prediction horizon                                                                                                                                                                 | KT2 C3; Final §3.1, §6, Appendix B. |
| Phân tích                       | High          | Medium           | Đã cải thiện split-first, SMOTE/scaler trong pipeline, OOF threshold, CI, calibration và XAI. Tuy nhiên BMI imputer không nested trong CV, test chỉ có 50 positive, chưa external/fairness analysis và hyperparameters không có inner tuning. | KT2 C3; Final §4–6, Tables 4–9.     |

### E3. Ba điểm yếu lớn nhất

| \#  | Điểm yếu                                                                                   | Bằng chứng                                                           | Ảnh hưởng tới kết luận                                                                                                   | Sửa trước Final                                                                                                 |
|-----|--------------------------------------------------------------------------------------------|----------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------|
| 1   | Không có external validation và dataset không đại diện một quần thể lâm sàng xác định.     | Final §6–7; Appendix B.                                              | Không biết mô hình có tổng quát hóa sang bệnh viện/quần thể Việt Nam hay không; không thể khẳng định clinical readiness. | Không thể giải quyết đầy đủ nếu không có dataset độc lập và phê duyệt/quyền truy cập; phải ghi rõ limitation.   |
| 2   | Outcome/T0 không rõ; nhãn là cross-sectional indicator.                                    | Final §3.1, §6, Appendix B.                                          | Không thể khẳng định mô hình dự báo stroke tương lai theo một horizon; nguy cơ đảo chiều thời gian/diễn giải sai.        | Không thể sửa nếu nguồn dataset không có temporal metadata; giới hạn claim thành screening/risk stratification. |
| 3   | BMI imputation không nested trong CV và có chất lượng hạn chế; chỉ 50 stroke cases ở test. | Final §4.2, §4.6, §5.5, §6; imputer R²=0,196; recall CI 0,686–0,911. | Có thể làm ước lượng CV hơi lạc quan/không ổn định; CI rộng; BMI contribution cần thận trọng.                            | Cải thiện bằng nested imputation/CV và validation data lớn hơn; nếu không kịp, phải giữ nguyên caveat.          |

## F. Khai báo dùng AI

| Công cụ    | Dùng cho phần nào                                                          | Nhóm đã kiểm chứng lại bằng cách nào                                           |
|------------|----------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| Claude     | KT1 ghi dùng để draft/condense report dựa trên slides và notebook.         | Nhóm đối chiếu với slides, paper gốc và notebook theo KT1.                     |
| Consensus  | Tìm kiếm bài báo                                                           | Kiểm tra title, publication details, DOI và findings với bài gốc theo KT1/KT2. |
| NotebookLM | Tóm tắt paper.                                                             | So sánh nội dung tóm tắt và số liệu với paper gốc.                             |
| ChatGPT    | Hỗ trợ cấu trúc, đối chiếu KT1/KT2/Final với mẫu KT3 và soạn bản nháp KT3. | Các số liệu trong bản nháp được đối chiếu với tài liệu nhóm đã tải lên         |
