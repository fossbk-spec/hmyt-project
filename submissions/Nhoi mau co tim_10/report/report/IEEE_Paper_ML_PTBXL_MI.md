# Anatomy-Aware Multi-Task Learning, Cross-Label Stacking, and Post-Hoc Calibration for Long-Tailed Myocardial Infarction Localization on PTB-XL

**Authors:** Doan Gia Bao (202414827), Hoang Gia Huy (202414843) — Hanoi University of Science and Technology (HUST)

## Abstract
Multi-label myocardial infarction (MI) localization from 12-lead ECGs exhibits extreme long-tail imbalance (157.4:1) and strong anatomical co-occurrence (21.86% multi-label rate). Building on PTB-XL (v1.0.3) and PTB-XL+ 12SL features (v1.0.1; 5,288 MI-labeled ECGs, 4,514 unique patients), we establish a strictly leakage-free 5-fold StratifiedGroupKFold protocol on Folds 1–8, engineer 162 stateless anatomical ECG features, select an inside-fold Top-300 subset, and benchmark GBDTs, long-tail residual MLPs, an Anatomy-Aware Multi-Task Tabular Network (Tab-AMTL), frequency-ordered Classifier Chains, cross-label logit Stacking, and post-hoc calibration with OOF-locked thresholds. On the isolated Test Fold 10 (532 ECGs, 460 patients; B = 2,000 patient-cluster bootstrap), calibrated XGBoost reaches Macro-AUROC 0.941 (p <0.001 vs. Baseline XGB-144), and Multi-Label Stacking reaches Macro-AP 0.596 (p = 0.011), Macro-F1 0.547, Macro-Brier 0.0342 (p <0.001), and Micro-AP 0.907.

## I. Phase 1 Feature Representation Benchmark (LightGBM, 5-Fold CV)

| Feature Set | #Features | OOF AUROC | OOF AP | OOF F1 | Val AUROC | Val AP |
|---|---:|---:|---:|---:|---:|---:|
| F1_Original_144 | 144 | 0.8935 | 0.4663 | 0.4871 | 0.9341 | 0.5209 |
| F2_144_plus_ST | 204 | 0.9204 | 0.4684 | 0.4779 | 0.9376 | 0.5327 |
| F3_All_12SL | 782 | 0.9019 | 0.4725 | 0.5011 | 0.9466 | 0.5506 |
| F4_All_12SL_plus_Demo | 784 | 0.9126 | 0.4679 | 0.4881 | 0.9394 | 0.5192 |
| F5_All_12SL_plus_DomainEng | 946 | 0.9184 | 0.4763 | 0.4982 | 0.9389 | 0.5580 |
| F6_DomainEng_Top300_LGBM | 300 | 0.9279 | 0.4772 | 0.4929 | 0.9401 | 0.5827 |

## II. Phase 3 Tabular DL, Tab-AMTL Ablation & Multi-Label Results

| Model | OOF AUROC | OOF AP | OOF F1 | OOF Brier | Val AUROC | Val AP | Val F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MultiLabel_Stacking | 0.9404 | 0.5063 | 0.5321 | 0.0357 | 0.9469 | 0.5980 | 0.5622 |
| MLP_WeightedBCE | 0.9160 | 0.4895 | 0.5051 | 0.0644 | 0.9269 | 0.5700 | 0.5098 |
| LGBM_ClassifierChain | 0.9273 | 0.4872 | 0.5102 | 0.0376 | 0.9350 | 0.5818 | 0.5527 |
| TabAMTL_L_MI_only | 0.9096 | 0.4852 | 0.5221 | 0.0727 | 0.9292 | 0.5713 | 0.5005 |
| TabAMTL_Full | 0.9031 | 0.4821 | 0.5139 | 0.0636 | 0.9315 | 0.5773 | 0.4930 |
| MLP_Focal | 0.9177 | 0.4775 | 0.5044 | 0.0599 | 0.9275 | 0.5507 | 0.4799 |
| TabAMTL_plus_Anat | 0.9084 | 0.4772 | 0.5139 | 0.0710 | 0.9306 | 0.5751 | 0.4990 |
| MLP_ASL | 0.9073 | 0.4574 | 0.5084 | 0.0832 | 0.9320 | 0.5673 | 0.5053 |

## III. Final Isolated Test Fold 10 Results (B = 2,000 Patient-Cluster Bootstrap)

| Model | Macro-AUROC [95% CI] | Macro-AP [95% CI] | Macro-F1 [95% CI] | Macro-Brier | Macro-ECE | Micro-AP |
|---|---|---|---|---:|---:|---:|
| Baseline_LR_144 | 0.833 [0.765, 0.897] | 0.410 [0.364, 0.532] | 0.408 [0.355, 0.454] | 0.0809 | 0.0874 | 0.678 |
| Baseline_RF_144 | 0.914 [0.881, 0.940] | 0.527 [0.456, 0.623] | 0.450 [0.393, 0.503] | 0.0436 | 0.0386 | 0.867 |
| Baseline_XGB_144 | 0.910 [0.868, 0.944] | 0.522 [0.455, 0.630] | 0.503 [0.403, 0.560] | 0.0455 | 0.0439 | 0.870 |
| Baseline_HGB_144 | 0.904 [0.868, 0.939] | 0.524 [0.457, 0.631] | 0.482 [0.376, 0.546] | 0.0444 | 0.0403 | 0.873 |
| LightGBM | 0.926 [0.890, 0.954] | 0.534 [0.466, 0.632] | 0.515 [0.418, 0.567] | 0.0367 | 0.0246 | 0.893 |
| XGBoost_Cal | 0.941 [0.909, 0.964] | 0.587 [0.521, 0.699] | 0.494 [0.411, 0.558] | 0.0357 | 0.0197 | 0.897 |
| CatBoost_Cal | 0.933 [0.903, 0.959] | 0.559 [0.496, 0.678] | 0.457 [0.409, 0.501] | 0.0365 | 0.0188 | 0.894 |
| TabAMTL_Full_Cal | 0.928 [0.897, 0.955] | 0.576 [0.510, 0.695] | 0.530 [0.410, 0.599] | 0.0374 | 0.0239 | 0.890 |
| LGBM_ClassifierChain_Cal | 0.911 [0.860, 0.957] | 0.542 [0.475, 0.649] | 0.514 [0.413, 0.569] | 0.0352 | 0.0180 | 0.901 |
| MultiLabel_Stacking | 0.912 [0.859, 0.963] | 0.596 [0.532, 0.720] | 0.547 [0.437, 0.627] | 0.0342 | 0.0200 | 0.907 |

### Key Paired Bootstrap Comparisons vs. Baseline XGBoost-144
- **MultiLabel_Stacking:** ΔMacro-AP = +0.082 [0.020, 0.175] (p = 0.011), ΔMacro-Brier = -0.0114 (p <0.001), ΔMacro-ECE = -0.0219 (p <0.001), ΔMacro-F1 = +0.047 (p = 0.180)
- **XGBoost_Cal:** ΔMacro-AUROC = +0.031 [0.017, 0.044] (p <0.001), ΔMacro-AP = +0.070 (p = 0.006)
- **CatBoost_Cal:** ΔMacro-AUROC = +0.023 (p <0.001)
- **TabAMTL_Full_Cal:** ΔMacro-AUROC = +0.019 (p = 0.026), Micro-F1 = 0.812

## IV. Per-Label Test Fold 10 Comparison

| Label | N+ | Base.AUC | Base.AP | Base.F1 | XGBCal.AUC | XGBCal.AP | Stack.AUC | Stack.AP | Stack.F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AMI | 35 | 0.916 | 0.526 | 0.490 | 0.935 | 0.621 | 0.943 | 0.643 | 0.582 |
| ASMI | 234 | 0.967 | 0.953 | 0.909 | 0.968 | 0.951 | 0.971 | 0.956 | 0.880 |
| ALMI | 27 | 0.957 | 0.641 | 0.607 | 0.973 | 0.638 | 0.977 | 0.715 | 0.691 |
| IMI | 267 | 0.946 | 0.950 | 0.852 | 0.956 | 0.958 | 0.959 | 0.962 | 0.878 |
| ILMI | 48 | 0.891 | 0.551 | 0.574 | 0.915 | 0.637 | 0.919 | 0.647 | 0.596 |
| LMI | 20 | 0.944 | 0.368 | 0.426 | 0.948 | 0.405 | 0.951 | 0.443 | 0.467 |
| IPMI | 3 | 0.979 | 0.168 | 0.000 | 0.983 | 0.370 | 0.989 | 0.311 | 0.333 |
| IPLMI | 5 | 0.635 | 0.023 | 0.000 | 0.800 | 0.091 | 0.764 | 0.186 | 0.000 |
| PMI | 2 | 0.955 | 0.520 | 0.667 | 0.993 | 0.611 | 0.734 | 0.504 | 0.500 |

## V. Diagnostics & SHAP Explainability
- **Calibration:** Platt Scaling reduced CatBoost Val ECE from 0.0782 to 0.0172 (-78.1%) and TabAMTL_Full Val ECE from 0.0663 to 0.0182 (-72.5%). Isotonic Regression degraded AP on rare classes (XGBoost Val AP 0.5582 to 0.5138).
- **Learning Curves:** Train Macro-AP = 1.000 vs. Val Macro-AP = 0.561 at N = 4,235 (variance diagnosis on rare labels).
- **Error Analysis:** 100% of LMI FNs, 75% of ASMI FNs, and 65% of ILMI FNs had ambiguous SCP-ECG likelihood <= 50%.
- **SHAP Global Attribution:** 78 domain-engineered ENG_* features (26.0% of Top-300) contributed 28.01% of total |SHAP| importance (Raw 12SL: 71.99%).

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
