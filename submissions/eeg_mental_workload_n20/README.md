
# EEG-based classification of low vs high mental workload (Team N20)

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

Note on the two sources of numbers: this table (`results/pipeline/10_model_comparison.csv`) averages the metric over the 8 subject-level folds, so it differs slightly from the headline figures in `results/b1_results_with_ci.csv`, which are computed once on the pooled out-of-fold predictions with cluster-bootstrap 95% CIs (e.g. Logistic Regression balanced accuracy 0.803 fold mean vs 0.8013 pooled; precision (High) 0.787 vs 0.778). The report uses `results/b1_results_with_ci.csv` as its single source for the main results table.

| Model | Balanced Accuracy | Recall (High) | Precision (High) | Macro-F1 |
|---|---:|---:|---:|---:|
| Dummy (most frequent) | 0.500 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.341 ± 0.007 |
| Logistic Regression | 0.803 ± 0.050 | 0.822 ± 0.072 | 0.787 ± 0.071 | 0.801 ± 0.052 |
| KNN (k=15) | 0.744 ± 0.059 | 0.788 ± 0.075 | 0.718 ± 0.073 | 0.742 ± 0.060 |
| SVM (RBF) | 0.788 ± 0.078 | 0.827 ± 0.095 | 0.762 ± 0.089 | 0.785 ± 0.078 |
| Random Forest | 0.802 ± 0.046 | 0.814 ± 0.078 | 0.788 ± 0.056 | 0.801 ± 0.046 |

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
| Absolute (log) | 42 | 0.773 ± 0.052 | 0.788 ± 0.099 |
| Relative | 42 | 0.773 ± 0.056 | 0.773 ± 0.070 |
| Absolute + relative | 84 | 0.803 ± 0.050 | 0.822 ± 0.072 |
| Absolute + relative + ratios | 87 | 0.803 ± 0.048 | 0.823 ± 0.074 |
| Regional (4 features) | 4 | 0.609 ± 0.087 | 0.564 ± 0.144 |
| Theta only (absolute + relative) | 28 | 0.803 ± 0.053 | 0.794 ± 0.111 |
| Alpha only (absolute + relative) | 28 | 0.741 ± 0.044 | 0.734 ± 0.135 |
| Beta only (absolute + relative) | 28 | 0.741 ± 0.066 | 0.766 ± 0.070 |
| Absolute + relative, excluding selected channels | 48 | 0.781 ± 0.069 | 0.782 ± 0.089 |

## Paired subject-level analysis

Wilcoxon signed-rank tests were used to compare feature values between High and Low workload conditions.

| Feature | Median difference (High − Low) | Subjects increasing | p-value |
|---|---:|---:|---:|
| reg_frontal_theta | +0.127 | 35/48 | 0.0022 |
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

- `report/kiem_tra_lan_2.md` — Progress Test 2.
- `report/datasheet_stew.md` — STEW dataset datasheet.
- `report/tripod_ai_checklist.md` — TRIPOD+AI checklist.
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

1. Download the STEW dataset from IEEE DataPort (free IEEE account required):  
   https://ieee-dataport.org/open-access/stew-simultaneous-task-eeg-workload-dataset  
   DOI: 10.21227/44r8-ya50.

2. Install Python 3.10 or later and the pinned packages:

   `pip install -r requirements.txt`

3. Run the main pipeline:

   `python src/stew_pipeline.py --data "STEW Dataset.zip" --out results/pipeline`

   Alternatively, open `src/STEW_pipeline_N20.ipynb` in Google Colab and run all cells.

4. Run extended evaluation:

   `python src/evaluate_extended.py --features results/pipeline/02_features_all_epochs.csv --out results`

   The feature file `02_features_all_epochs.csv` is regenerated in step 3 and is not committed to this repository.

   SHA-256 of the team's feature file:

   `8eaeecc5674a4997f8c56f268b7a12c215d48e8bc22a86b46816570ce24b5314`
