# EEG-based classification of low vs high mental workload (Team N20)

## Final results · ET4248 · N20

**Can EEG distinguish rest from multitasking in a person the model has never seen?** On STEW, logistic regression reached **ROC-AUC 0.8877** (95% CI 0.850–0.922) and **balanced accuracy 0.8013**. The model distinguishes two task conditions. Driving performance and clinical utility remain untested.

[Report](report/N20_final_report.docx) · [Slides](slides/N20_EEG_Mental_Workload_slides_final.pptx) · [Poster](report/N20_Poster_GitHub.pdf) · [FAIR, TRIPOD+AI and PROBAST+AI](report/final_checklists.md) · [References](report/references.bib) · [Reproduction](#reproduce)

**Exam archive** · [Index](report/bai_kiem_tra/README.md) · [KT1](report/bai_kiem_tra/kiem_tra_lan_1.pdf) · [KT2](report/bai_kiem_tra/kiem_tra_lan_2.md) · [KT3](report/bai_kiem_tra/kiem_tra_lan_3.md) · [Issue #50](https://github.com/fossbk-spec/hmyt-project/issues/50)

The [submitted KT3 snapshot](https://github.com/Anhthoa110206/hmyt-project/tree/eb03e7b83662339e6728dc38ad6801765b938b97/submissions/eeg_mental_workload_n20/report/bai_kiem_tra/) stays at `eb03e7b83662339e6728dc38ad6801765b938b97`. This overview documents the subsequent final review.

### Main analysis and independent checks

| STEW evaluation | ROC-AUC (95% CI) | Balanced accuracy | High recall | False negatives / positives |
|---|---:|---:|---:|---:|
| [Original report, eight folds](results/b1_results_with_ci.csv) | 0.8877 (0.850–0.922) | 0.8013 | 0.8216 | 534 / 702 |
| [Feature-table check, eight fixed folds](report/evidence/scores.csv) | 0.8870 (0.851–0.922) | 0.8029 | 0.8223 | 532 / 694 |
| [Leave one subject out, 48 folds](report/evidence/ci.csv) | 0.8974 (0.862–0.931) | 0.8151 | 0.8326 | 501 / 649 |

The 84-feature model improved on the four-feature baseline (AUC 0.6495) and dummy prior (0.4862). In the [paired bootstrap](report/evidence/paired_delta.csv), adding three ratios changed AUC by −0.0027 (95% CI −0.0063 to 0.0003). The interval includes zero. A calibration slope of 0.5637 indicates overly extreme predictions.

All three rows pool out-of-fold predictions. The two eight-fold runs differ slightly even after pooling. The original per-window predictions are unavailable to resolve the discrepancy. The check starts from the feature CSV and uses [fixed test subjects](report/evidence/folds.csv). LOSO uses the same participants and provides internal validation only.

### What drove individual errors?

[Seven held-out examples](report/xai/README.md) cover three true positives, two false positives and two false negatives. In FP4, alpha at F8 helped push a resting window toward High. In FN6 the contribution was −3.44 log-odds and the classifier missed a High window. Eye movement and task differences can influence these signals. These selected cases illustrate model behavior, not causal effects or error frequencies.

![SHAP contributions for seven held-out EEG windows](report/xai/shap_cases.png)

[Case values](report/xai/shap_cases.csv) · [Explanation code](report/xai/check_xai.py)

### Driving simulator and N-back pilot

One participant completed six trials. The intended sequence was 0, 2, 2, 0, 0, 2-back. Timing was not independently confirmed by synchronized game logs.

| Analysis | Inputs and validation | ROC-AUC |
|---|---|---:|
| [Original pilot](results/lab_phase2/lab_classification.json) | 6 channels, 36 features, 30–170 s, 414 windows, pooled leave-one-trial-out | 0.8392 |
| [Additional pilot](report/evidence/pilot_run.txt) | 4 channels, 24 features, 60–170 s, 323 windows retained out of 324, mean of three held-out trial pairs | 0.9516 |
| [Exploratory transfer, KT3 §D5](report/bai_kiem_tra/kiem_tra_lan_3.md) | Fit on STEW and applied to this participant without refitting | 0.2131 |

The first two rows use different time intervals, channels and evaluation designs. Their difference cannot establish improvement. The low transfer AUC warrants checking labels, alignment and task differences before drawing conclusions. The six trials provide no estimate of performance on new drivers.

## Project overview

- **Topic:** EEG-Based Classification of Low vs. High Mental Workload Using Welch PSD Band-Power Features and Machine Learning with Subject-Independent Evaluation.
- **Application:** Model development and internal validation in healthy adults using the STEW dataset.
- **Team:** N20 — members 202414870 (leader), 202414866, 202414852.
- **Main model:** Logistic Regression using 84 log absolute and relative band-power features.
- **Frequency bands:**
  - Theta: 4–8 Hz
  - Alpha: 8–12 Hz
  - Beta: 12–30 Hz
- **EEG channels:** 14.

## Dataset and preprocessing

The STEW dataset contains recordings from 48 subjects, with 96 EEG files in total.

| Item | Result |
|---|---:|
| Number of subjects | 48 |
| Number of files | 96 |
| EEG channels | 14 |
| Recording duration per file | 150 seconds |
| Retained epochs | 6,198 |
| Low-workload epochs | 3,205 |
| High-workload epochs | 2,993 |
| Excluded epochs | 906 |
| NaN values | 0 |

### Signal processing

- Band-pass filtering: 1–40 Hz.
- Epoch length: 4 seconds.
- Epoch step: 2 seconds.
- Welch window: Hann.
- Welch window length: 1 second.
- Overlap: 50%.
- Frequency bands:
  - Theta: 4–8 Hz.
  - Alpha: 8–12 Hz.
  - Beta: 12–30 Hz.
- Relative band power was normalized by total power in the 1–30 Hz frequency range.

## Evaluation protocol

- **Validation:** 8-fold GroupKFold cross-validation grouped by subject.
- Subjects were separated between training and testing sets in each fold.
- Feature scaling was implemented inside the machine-learning Pipeline and fitted using training data only.
- This evaluation protocol was designed to prevent subject-level data leakage.
This study represents internal validation using the STEW dataset.
The results should not be interpreted as evidence of clinical
validity or generalization to real-world driving conditions.

## Model comparison

Results below are reported as mean ± standard deviation across the subject-independent evaluation folds.

The table below uses [fold means and standard deviations](results/pipeline/10_model_comparison.csv). It summarizes variation between folds. The report instead pools held-out predictions and uses 2,000 subject-level bootstrap resamples for confidence intervals.

| Model | Balanced Accuracy | Recall (High) | Precision (High) | Macro-F1 |
|---|---:|---:|---:|---:|
| Dummy (most frequent) | 84 | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.341 ± 0.007 |
| Logistic Regression | 84 | 0.803 ± 0.050 | 0.822 ± 0.072 | 0.787 ± 0.071 | 0.801 ± 0.052 |
| KNN (k=15) | 84 | 0.744 ± 0.059 | 0.788 ± 0.075 | 0.718 ± 0.073 | 0.742 ± 0.060 |
| SVM (RBF) | 84 | 0.788 ± 0.078 | 0.827 ± 0.095 | 0.762 ± 0.089 | 0.785 ± 0.078 |
| Random Forest | 84 | 0.802 ± 0.046 | 0.814 ± 0.078 | 0.788 ± 0.056 | 0.801 ± 0.046 |

## Extended evaluation

Additional evaluation metrics, including AUC, balanced accuracy,
recall, precision, Brier score, calibration metrics, and bootstrap
95% confidence intervals, are available in
`results/b1_results_with_ci.csv`.

For the proposed Logistic Regression model:

- AUC: 0.8877.
- AUC 95% CI: [0.850, 0.922].
- Brier score: 0.1434.
- Brier 95% CI: [0.115, 0.175].
-  Calibration in the large: -0.2654.
- Calibration slope: 0.5637.
- Calibration slope 95% CI: [0.458, 0.702].


## Ablation study

Logistic Regression was evaluated using different feature configurations.

| Feature set | Number of features | Balanced Accuracy | Recall (High) |
|---|---:|---:|---:|
| absolute (log) | 42 | 0.773 ± 0.052 | 0.788 ± 0.099 |
| relative | 42 | 0.773 ± 0.056 | 0.773 ± 0.070 |
| absolute + relative | 84 | 0.803 ± 0.050 | 0.822 ± 0.072 |
| abs + rel + ratios | 87 | 0.803 ± 0.048 | 0.823 ± 0.074 |
| regional (4 features) | 4 | 0.609 ± 0.087 | 0.564 ± 0.144 |

The original [pooled estimates](results/b2_ablation.csv) give the following band-specific comparisons. These are distinct from the fold means above.

| Configuration | ROC-AUC | Balanced accuracy |
|---|---:|---:|
| without theta (56) | 0.8369 | 0.7500 |
| without alpha (56) | 0.8764 | 0.7968 |
| without beta (56) | 0.8931 | 0.8071 |
| theta only (28) | 0.8893 | 0.8058 |
| without T7/T8/AF3/AF4/F7/F8 (48) | 0.8579 | 0.7874 |

The paired intervals for removing beta and retaining theta alone both include zero. Neither change has a demonstrated advantage over the full model.

See [fold summaries](results/pipeline/12_ablation_logreg.csv) and [pooled ablations](results/b2_ablation.csv) for the full configurations and metrics.

## Paired subject-level analysis

[Wilcoxon tests](results/paired_subject_tests.csv) compare conditions within participants. The p-values below are unadjusted.

Wilcoxon signed-rank tests were used to compare feature values between High and Low workload conditions.

| Feature | Median difference (High − Low) | Subjects increasing | p-value |
|---|---:|---:|---:|
| reg_frontal_theta | +0.1275 | 35/48 | 0.0022 |
| reg_parietal_alpha | -0.087 | 18/48 | 0.014 |
| reg_all_beta | +0.012 | 25/48 | 0.42 |
| ratio_TBR | +0.073 | 32/48 | 0.0041 |
| ratio_ABR | -0.059 | 17/48 | 0.0082 |
| reg_FT_PA_index | +0.309 | 37/48 | 5.8e-06 |

## Workload scores

Self-reported workload scores were available for 45 subjects.

- Rest condition: 1.80 ± 1.01.
- SIMKAP condition: 6.58 ± 1.42.

## Visualization of Results

![Result 1](results/ketqua.png)

![Result 2](results/ketqua2.png)

![Result 3](results/ketqua3.png)
Note: The model comparison table reports fold-level mean ± standard deviation, while the extended evaluation file contains additional aggregate metrics and confidence intervals. These metrics should be interpreted according to their respective evaluation procedures.

## Folder structure

- `report/bai_kiem_tra/kiem_tra_lan_2.md` — Progress Test 2.
- `report/datasheet_stew.md` — STEW dataset datasheet.
- `report/tripod_ai_checklist.md` — historical KT2 checklist. See the [final assessment](report/final_checklists.md).
- `report/references.bib` — BibTeX references (19 entries; every DOI checked against Crossref/DataCite on 2026-12-12).
- `slides/N20_EEG_Mental_Workload_slides_final.pptx` — Final presentation slides.
- `requirements.txt` — Pinned Python package versions.
- `src/analyze_lab_phase2.py`, `src/read_edf.py` — Phase 2 pilot lab recording (1 participant, 6 trials, 0-back vs 2-back while driving a simulator); results in `results/lab_phase2/`. The raw EDF files are not committed (the EDF header contains the participant name).
- `src/stew_pipeline.py` — Raw EEG processing, feature extraction, and model comparison.
- `src/STEW_pipeline_N20.ipynb` — Notebook version for Google Colab.
- `src/evaluate_extended.py` — Extended evaluation, including AUC, Brier score, calibration, bootstrap confidence intervals, and ablation analysis.
- `results/pipeline/` — Outputs generated by `stew_pipeline.py`.
- `results/` — Outputs generated by `evaluate_extended.py`.


## Reproduce

Run from `submissions/eeg_mental_workload_n20/` in a fresh environment. Download [STEW](https://doi.org/10.21227/44r8-ya50) with an IEEE account. Keep the ZIP and all generated participant-level outputs outside version control. Replace the input path below with the location on your computer. Use the [pinned environment](requirements.txt) for the main analysis.

```bash
python -m pip install -r requirements.txt
python src/stew_pipeline.py --data "STEW Dataset.zip" --out ../../../N20_run/pipeline
python src/evaluate_extended.py --features ../../../N20_run/pipeline/02_features_all_epochs.csv --out ../../../N20_run/results
```

Compare the generated B1 and B2 tables with [stored results](results/). The [Colab notebook](src/STEW_pipeline_N20.ipynb) is an alternative front end. The commands above use the Python scripts.

### Independent verification

The reference feature table has SHA-256 `8eaeecc5674a4997f8c56f268b7a12c215d48e8bc22a86b46816570ce24b5314`. Use a separate Python 3.12 environment and a disposable copy of the repository because the checks write next to their scripts. A different input hash will stop the check. Compare input versions before proceeding.

```bash
python -m pip install -r report/evidence/requirements.txt matplotlib==3.10.8
python report/evidence/check_stew.py ../../../N20_run/pipeline/02_features_all_epochs.csv
python report/xai/check_xai.py ../../../N20_run/pipeline/02_features_all_epochs.csv
```

[Verification notes and private pilot prerequisites](report/evidence/README.md) · [AI assistance log](docs/ai_disclosure_log.md)
