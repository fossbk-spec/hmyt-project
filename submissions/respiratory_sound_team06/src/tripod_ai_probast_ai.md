# TRIPOD+AI checklist and PROBAST+AI appraisal — ICBHI device-generalization project

Project: Machine Learning-Based Classification of Respiratory Abnormalities from Lung Sound Signals (ICBHI 2017), team06.
Scope of this file: (Part 1) TRIPOD+AI reporting checklist; (Part 2) PROBAST+AI self-appraisal of our own project; (Part 3) PROBAST+AI appraisal of Koo et al. (2026) for A4.

> **How to read this file (delete before submitting).**
> - Status values: **Done** (evidence exists now), **Partly**, **Not yet** (planned for the final report), **N/A** (reason given).
> - Evidence paths are file or function names. Line numbers refer to `icbhi_train.py` v2 (582 lines, with AUC / Brier / calibration and `--no_specaugment`); `grep -n` them again if you edit the script.
> - `ĐIỀN` = the team must fill in. `KIỂM TRA` = must be verified against a source before submission.
> - Both frameworks were taken from the official papers: TRIPOD+AI (Collins et al., BMJ 2024; 27 main items, 52 subitems; D = development, E = evaluation) and PROBAST+AI (Moons et al., BMJ 2025; 16 development and 18 evaluation signalling questions).

## Our study in one paragraph (used for every answer below)

We **develop and evaluate** (D;E) four-class classifiers (Normal, Crackle, Wheeze, Both) of annotated respiratory cycles from ICBHI 2017 (920 recordings, 126 patients, 6,898 cycles, four stethoscope devices). Models: logistic regression, SVM and random forest on hand-crafted features; CNN and CRNN on log-Mel spectrograms. Main evaluation: leave-one-device-out (LODO) with patient-disjoint folds, plus the official split when its file is available. Main metric: ICBHI Score (Sp + Se)/2 with patient-level bootstrap CI. First results (`results.csv`, 1 seed, classical models only): LODO mean ICBHI Score logreg 36.5, SVM 46.4, RF 50.4, i.e., no model reliably beats the constant-"Normal" reference of 50.

---

## Part 1 — TRIPOD+AI checklist

| Item | Requirement (short) | Status | Where / evidence | Gap or note |
|---|---|---|---|---|
| 1 | Title identifies development/evaluation of a prediction model, target population, outcome | Not yet | Final report title | Use e.g. "Evaluating cross-device generalization of respiratory sound classifiers on ICBHI" |
| 2 | Abstract follows TRIPOD+AI for Abstracts | Not yet | Final report | Write the abstract with the TRIPOD+AI-for-Abstracts items |
| 3a | Healthcare context, rationale, existing models | Done | Slides 1–9; `kiem_tra_lan_2.md` A2, A3 | |
| 3b | Target population, intended purpose in care pathway, intended users | Partly | Slides Part I | State clearly: research benchmark for device robustness, **not** a deployed tool; users = researchers |
| 3c | Known health inequalities between sociodemographic groups | Not yet | — | ICBHI contains many children (≈ one third of patients are aged ≤ 12, `demographics_distribution.png`); discuss age and sex differences and any link to device |
| 4 | Whether the study develops, evaluates, or both | Done | `kiem_tra_lan_2.md` C2 | "Develops and evaluates (internally by device)" |
| 5a | Data sources for development and evaluation, rationale, representativeness | Done | R1 (Rocha et al. 2019); EDA `device_vs_label.png`, `lodo_feasibility.csv` | Representativeness is limited: device is confounded with patient cohort |
| 5b | Dates of data collection | Not yet | — | KIỂM TRA in Rocha et al. 2019 |
| 6a | Setting, number and location of centres | Partly | R1 | KIỂM TRA the centres and countries in Rocha et al. |
| 6b | Eligibility criteria | Partly | R1 | KIỂM TRA the original inclusion criteria; our own exclusions: cycles of patients present on both train and test device (11 / 115 / 226 / 60 cycles, `lodo_feasibility.csv`) |
| 6c | Treatments received and how handled | N/A | — | No treatment variable is used |
| 7 | Preprocessing and quality checks, and whether similar across groups | Done | `bandpass` L154 (50–1900 Hz, 4th-order Butterworth), `fix_length` L161 (tiling pad), `get_features` L186 (resample 4 kHz, zero-mean, optional peak norm, fixed 5.0 s) | Identical pipeline for all devices; no quality-check or dropped-recording step is reported — ĐIỀN if any |
| 8a | Outcome definition, time horizon, assessment method, rationale | Done | `load_cycles` L90–152; `kiem_tra_lan_2.md` C2 | Label from expert annotation of crackle/wheeze flags per cycle. Time horizon: N/A |
| 8b | If subjective, assessors' qualifications and demographics | Partly | R1 | KIỂM TRA in Rocha et al.; demographics of annotators likely not reported — write "not reported" |
| 8c | Actions to blind outcome assessment | Not yet | — | Not reported by the dataset; write "not reported" (see PROBAST+AI 3.3) |
| 9a | Choice of initial predictors and pre-selection (D) | Done | `cycle_features` L169–184 | Hand-crafted set chosen a priori (MFCC, delta, spectral); no data-driven pre-selection |
| 9b | Define all predictors, timing, blinding | Done | `cycle_features`, `get_features` | Predictors are audio-derived; timing relative to outcome: N/A (simultaneous) |
| 9c | If subjective, assessors' qualifications | N/A | — | Features are computed automatically |
| 10 | How study size was determined, why sufficient | Partly | `lodo_feasibility.csv`; `kiem_tra_lan_2.md` B5 | No formal sample-size calculation (dataset is fixed). Report per-fold counts and state explicitly that rare-class test folds are small |
| 11 | Missing data handling | Partly | `fix_length` L161–166 | Audio has no missing values; empty segments become zeros; report the number of such cycles — ĐIỀN |
| 12a | How data were partitioned (D) | Done | `make_folds` L222–243 (patient-disjoint LODO; official split from `ICBHI_challenge_train_test.txt`, obtained from the challenge page); `fit_predict_dl` L417 (15% patient-wise validation, `GroupShuffleSplit`) | Official split run: 4,131 train + 2,756 test cycles matched (11 train cycles unmatched). Patients 156 and 218 are in both sets; `run_official_disjoint.py` removes them from train (result pending) |
| 12b | Predictor handling: transformation, standardisation (D) | Done | `fit_predict_sklearn` L335 (`StandardScaler` fit on train only); `fit_predict_dl` (mean/std from the training part only) | |
| 12c | Model type, rationale, building steps, hyperparameter tuning, internal validation (D) | Partly | `fit_predict_sklearn` L330–353 (fixed hyperparameters), `build_net` L355, `fit_predict_dl` L403–475 (AdamW, weight decay 1e-4, SpecAugment, early stopping on validation macro-F1, patience 8) | Classical models are not tuned: say so. CNN/CRNN results not yet available |
| 12d | Heterogeneity across clusters (D;E) | Done | LODO per device in `results.csv`; bootstrap by patient `bootstrap_ci` L254 | Devices are the clusters |
| 12e | Performance measures, plots, rationale, model comparisons | Partly | `icbhi_metrics` L246, `evaluate` L301, `expand_proba` L268, `multiclass_brier` L276, `calibration_slope_abnormal` L284: ICBHI Score, Se, Sp, macro-F1, accuracy, per-class recall, AUC (macro one-vs-rest), Brier, calibration slope/intercept for every run | Still missing: calibration plot and CIs for AUC/Brier. Constant-"Normal" reference (= 50) is reported |
| 12f | Model updating from evaluation (E) | N/A | — | No model updating |
| 12g | How predictions were calculated for evaluation (E) | Done | `fit_predict_sklearn` (`predict`, `predict_proba`; SVM `probability=True`), `fit_predict_dl` (argmax of logits, softmax probabilities) | Class = argmax over four classes; probabilities feed AUC/Brier/calibration |
| 13 | Class-imbalance methods and recalibration | Partly | `class_weight="balanced"` (logreg, SVM, RF) L338–344; weighted cross-entropy in `fit_predict_dl` | Test sets are not resampled (good). Probabilities exist now but are **not recalibrated** (calibration slope 0.04–0.52 on the official split) |
| 14 | Approaches to model fairness and rationale | Not yet | `demographics.png` (age, sex) | Evaluation is by device only. Add per-sex and per-age-group (child/adult) performance, or state it as a limitation |
| 15 | Model output, classification rule, how thresholds were identified (D) | Done | argmax over four classes | No threshold tuning |
| 16 | Differences between development and evaluation data | Done | `lodo_feasibility.csv`, `device_spectrum_distance.csv`, `device_vs_label.png` | Device spectra and class mix differ strongly (Normal 44.2% on AKGC417L vs 66.9% on Litt3200) |
| 17 | Ethics body, consent or waiver | N/A | — | Secondary analysis of a public, de-identified dataset. Original ethics approval: KIỂM TRA in Rocha et al. |
| 18a | Funding and funder's role | Not yet | — | ĐIỀN (course project: state "none" if true) |
| 18b | Conflicts of interest | Not yet | — | ĐIỀN |
| 18c | Protocol access | Done | Course milestone plan; `kiem_tra_lan_2.md` | State "no registered protocol; the course project plan is in the repo" — ĐIỀN path |
| 18d | Registration | N/A | — | Not registered (not a clinical study) |
| 18e | Data sharing | Partly | `kiem_tra_lan_2.md` C1 | Public dataset; give source, version, checksum and licence. Licence: KIỂM TRA |
| 18f | Code sharing | Partly | Fork `MountTung/hmyt-project` (`src/`) | Make sure `icbhi_deep_eda.py`, `icbhi_train.py` and the exact command lines are in the repo |
| 19 | Patient and public involvement | N/A | — | None; state this |
| 20a | Participant flow, numbers with and without the outcome | Partly | `lodo_feasibility.csv` (train raw / clean, dropped, test counts per class) | Draw a flow diagram: 6,898 cycles → per-fold train/test after removing shared patients |
| 20b | Characteristics overall and by data source, differences across groups | Partly | `demographics.png`, `device_vs_label.png`, `cycles_per_patient.png` | Add a table of age, sex and diagnosis by device (needs the diagnosis file) |
| 20c | Compare predictor/outcome distributions with development data (E) | Done | `device_spectrum_distance.csv`, `mean_spectrum_per_device.png`, `device_vs_label.png` | |
| 21 | Participant and event numbers for each analysis | Partly | `lodo_feasibility.csv` | Add the same for the official split and for ablations |
| 22 | Full model specification for predictions and third-party evaluation (D) | Not yet | Code in repo | Release hyperparameters and trained weights or the exact training command; ĐIỀN |
| 23a | Performance with confidence intervals, key subgroups | Partly | `results.csv` (ICBHI Score with 95% patient-level bootstrap CI, 200 resamples), per held-out device | 200 resamples is low; use ≥ 1000. No CI for AUC/Brier. Only one seed so far |
| 23b | Heterogeneity in performance across clusters | Done | `results.csv`, per held-out device | |
| 24 | Results of model updating (E) | N/A | — | No updating |
| 25 | Overall interpretation, including fairness issues | Not yet | Final report | Use the near-50 finding; avoid claiming clinical generalization |
| 26 | Limitations and effect on bias, uncertainty, generalisability | Partly | `kiem_tra_lan_2.md` B5, C3 | Add: device–cohort confounding, small test folds, one seed, no calibration, annotated cycle boundaries |
| 27a | How poor or unavailable input data are handled (D) | Not yet | — | Say what happens with noisy or too-short cycles (currently tiled/zero-padded) |
| 27b | User interaction requirements and expertise (D) | N/A | — | Research tool, no user interface |
| 27c | Next steps focusing on applicability and generalisability | Partly | `kiem_tra_lan_2.md` B5 | Pooled-Littmann fold, calibration, more seeds, per-age-group analysis |

**Summary counts (52 subitems):** 16 Done, 17 Partly, 11 Not yet, 8 N/A. Recount once the final report is written.

**Honest weak points for the report and oral check:** no calibration plot or CI for AUC/Brier (12e, 23a), no fairness analysis (14), no formal sample-size argument (10), single seed.

---

## Part 2 — PROBAST+AI self-appraisal of our project

Answer codes: Y, PY, PN, N, NI (no information), NA. Judgements: low / high / unclear concern. Development = quality of how the model is built; evaluation = risk of bias of the performance estimate.

### Domain 1 — Participants and data sources (development and evaluation)

| Q | Question | Answer | Reason and evidence |
|---|---|---|---|
| 1.1 | Appropriate data sources? | PY | Public benchmark with expert annotation (R1). It was not designed to test device generalization |
| 1.2 | Appropriate study design? | PY | Retrospective dataset; repeated cycles and recordings per patient are handled by patient-level splits (`make_folds` L222–243) |
| 1.3 | Inclusion/exclusion gives a representative dataset? | PN | Single database, 126 patients; device is confounded with cohort (AKGC417L and Litt3200 patients are all COPD, KIỂM TRA in the diagnosis file); we additionally drop 11–226 training cycles per fold (`lodo_feasibility.csv`) |

**Judgement:** quality/risk of bias **high concern**. **Applicability** (participants): low for our stated aim (benchmarking device shift on ICBHI); **high** for any clinical use, because about one third of patients are children and the cohorts differ by device.

### Domain 2 — Predictors

| Q | Question | Answer | Reason and evidence |
|---|---|---|---|
| 2.1 | Predictors defined and assessed similarly for all participants? | PY | Same feature pipeline for all; the recording device differs, which is the object of the study |
| 2.2 | Preprocessing similar for all participants? | Y | `bandpass`, `fix_length`, `cycle_features` identical for all cycles |
| 2.3 | Predictor assessment without knowledge of outcome? | PN | Cycle boundaries come from the same expert annotation that supplies the label. Class-dependent cycle length could leak the label; tiling pad and fixed 5 s crop reduce this (`fix_length` L161). KIỂM TRA with `duration_vs_label.png` |
| 2.4 | Predictors available when the model is intended to be used? | PN | Annotated cycle start/end times would not exist in deployment (automatic segmentation needed) |

**Judgement:** **unclear to high concern**. **Applicability** (predictors): high for deployment (annotated cycle boundaries), low for the benchmark question.

### Domain 3 — Outcome

| Q | Question | Answer | Reason and evidence |
|---|---|---|---|
| 3.1 | Outcome defined and assessed appropriately? | PY | Expert-labelled crackle/wheeze flags per cycle (R1). Label noise not quantified |
| 3.2 | Defined and assessed similarly for all participants? | NI | Inter-rater agreement and per-device annotation process not reported — KIỂM TRA in Rocha et al. |
| 3.3 | Outcome assessed without knowledge of predictor data? | PN | Experts labelled the same audio from which predictors are computed; inherent to this task |
| 3.4 | Appropriate time between predictor and outcome? | NA | Label and audio are simultaneous |

**Judgement:** **unclear concern**. **Applicability** (outcome): low.

### Domain 4 — Analysis

| Q | Development question | Answer | Reason and evidence |
|---|---|---|---|
| 4.1 | Reasonable sample size? | PN | 126 patients; AKGC417L-held-out fold leaves 315 Crackle training cycles; no formal calculation |
| 4.2 | Predictors handled appropriately? | PY | Standardisation fit on training data only (L247, L326). Cycles longer than 5.0 s are truncated |
| 4.3 | Missing/censored data handled appropriately? | PY | No missing audio; empty segments zero-filled |
| 4.4 | If class-imbalance methods used, recalibrated? | N | Class weights used (L338–344, L334–338); no recalibration and no probability output |
| 4.5 | Methods to address overfitting? | PY | Patient-wise validation split with early stopping (L325, L348–366), weight decay, SpecAugment; classical models use fixed hyperparameters |

| Q | Evaluation question | Answer | Reason and evidence |
|---|---|---|---|
| 4.1 | Evaluation not based only on apparent performance? | Y | Held-out device and patient-disjoint test (`make_folds`) |
| 4.2 | Reasonable sample size for evaluation? | PN | Litt3200 test: 11 patients, 29 Crackle and 25 Both cycles; LittC2SE: 23 patients, 77 Crackle, 44 Both (`lodo_feasibility.csv`); wide CIs |
| 4.3 | Missing/censored data handled appropriately? | PY | As above |
| 4.4 | If class-imbalance methods used, evaluated on data without correction? | Y | Test folds are not resampled or reweighted |
| 4.5 | If data splitting used, was leakage avoided? | PY | Patient-disjoint folds (overlapping patients removed from training), scaler fit on training data only. KIỂM TRA the final script for any statistic computed before splitting |
| 4.6 | If resampling used, all development steps replicated? | NA | Bootstrap resamples predictions of fixed models only. Seeds re-run the full training |
| 4.7 | Predictive performance evaluated appropriately (calibration, discrimination, net benefit)? | PN | ICBHI Score, Se, Sp, macro-F1 and per-class recall with a constant-predictor reference are reported; **no calibration, AUC or Brier yet** |

**Judgement:** development quality **high concern**; evaluation risk of bias **high concern**, mainly 4.2 and 4.7. Planned mitigation: more seeds, ≥ 1000 bootstrap resamples, probability outputs for AUC (one-vs-rest) and Brier, and calibration curves.

### Overall

| | Rating | Main reason |
|---|---|---|
| Development quality | High concern | Domain 1 (representativeness, confounding), domain 4 (sample size, no recalibration) |
| Evaluation risk of bias | High concern | Small test folds for Littmann devices, no calibration; leakage handling is a strength |
| Applicability | High for deployment, low for benchmarking | Annotated cycle boundaries; paediatric and adult mix; device–cohort confounding |

---

## Part 3 — PROBAST+AI appraisal of Koo et al. (2026) for A4

**Paper:** Koo et al., "Mitigating Stethoscope-Induced Shortcuts in Respiratory Sound Classification under Federated Domain Generalization…", arXiv:2605.29862v2 (5-page preprint).
**Why this paper:** the closest work to our gap and the only study in the matrix that tests held-out devices on ICBHI.
**Mode of appraisal:** the paper develops BTS-CAFE and evaluates it on held-out devices. The evaluation part is the main concern for our use; domains 1–3 are shared. Facts below come from Sec. 4.1, Table 1 and Sec. 4.2.1 of the paper; section numbers should be re-checked in the PDF.

| Q | Question | Answer | Reason and evidence in the paper |
|---|---|---|---|
| 1.1 | Appropriate data sources? | PY | ICBHI plus SPRSound; Yunting devices exist only in SPRSound (284 subjects), so device and dataset are confounded |
| 1.2 | Appropriate design? | PY | Simulated federated leave-device-out validation on retrospective data |
| 1.3 | Representative dataset after inclusion/exclusion? | PN | Patients recorded with more than one stethoscope are removed; all Littmann devices are pooled in Setting #2 because they appear almost exclusively in the official test portion; Table 1 shows large label-ratio differences between devices (Normal 45.4% on AKGC417L vs 77.2% on Yunting) |
| 2.1 | Predictors defined/assessed similarly? | PY | Same BTS pipeline for all clients |
| 2.2 | Preprocessing similar? | PY | Style-intervention augmentation is applied to training samples only; other preprocessing details: NI |
| 2.3 | Predictors assessed without outcome knowledge? | PY | Audio and metadata prompt; cycle boundaries come from the same annotation as the labels (as in all ICBHI work) |
| 2.4 | Predictors available at intended use? | PN | At test time the prompt includes the **true name of the held-out device** and other metadata, and cycle boundaries are annotated. This means the held-out device is "unseen" in training only, not at inference |
| 3.1 | Outcome appropriate? | PY | Standard ICBHI four-class labels; SPRSound labels merged (crackle-related to Crackle, Stridor/Rhonchi to Wheeze) |
| 3.2 | Outcome defined similarly for all? | PN | Different label-merging for SPRSound than ICBHI |
| 3.3 | Outcome without predictor knowledge? | PN | Inherent to audio labelling |
| 3.4 | Appropriate interval? | NA | |
| 4.1 (E) | Not based only on apparent performance? | Y | Evaluation on the held-out device; the target device is never used in training or model selection |
| 4.2 (E) | Reasonable sample size? | PN | The paper itself calls Litt3200 "small, highly skewed" (9 subjects) |
| 4.3 (E) | Missing data handled? | NI | Not described |
| 4.4 (E) | Imbalance methods evaluated without correction? | NI | Not described |
| 4.5 (E) | Leakage avoided? | PY | Disjoint subjects across device partitions; model selection uses the validation splits of training clients only. Whether validation splits are subject-disjoint: NI |
| 4.6 (E) | Resampling replicated? | NA | |
| 4.7 (E) | Performance evaluated appropriately? | PN | Se, Sp and ICBHI Score averaged over **three seeds; standard deviation omitted due to page limits**; no confidence intervals; no calibration or AUC. Positive: the paper states the constant-normal reference of 50 |

**Domain judgements**
- Domain 1: unclear to **high concern** (removed multi-device patients, pooled Littmann devices, device–dataset confounding).
- Domain 2: **unclear concern** (device name is available at inference).
- Domain 3: **unclear concern**.
- Domain 4: **high concern** (no CIs, three seeds only, small targets). Absolute results are near or below 50 on AKGC417L, Meditron and Litt3200, which the authors acknowledge: "we read our results as relative robustness gains under a shared protocol rather than as evidence of clinically deployable generalization".
- **Overall risk of bias: high for absolute performance claims; the relative comparison under a shared protocol is less affected.**

**Applicability to our problem:** partly applicable. Same dataset and device-shift question. Differences: federated setting, pretrained CLAP-based backbone with metadata prompts (we use audio only), SPRSound added, Littmann devices pooled in one setting.

---

## Corrections this appraisal makes to `kiem_tra_lan_2.md`

1. **A4, domain 2 (Koo):** the earlier text said "the device label is not required at test time". The paper uses the true device name in the prompt at test time. Fix as in Part 3, row 2.4.
2. **A4, domain 4 (Koo):** replace "number of seeds / confidence intervals ĐIỀN/KIỂM TRA" with "three seeds averaged, standard deviation omitted due to page limits, no confidence intervals".
3. **C3 applicability:** the earlier text said "adult patients". ICBHI contains many children (≈ one third aged ≤ 12). Fix to "children and adults".
