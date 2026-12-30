Progress Test 2 (Week 10) — Machine Learning-Based Classification of Respiratory Abnormalities from Lung Sound Signals

## Header

| Field | Value |
|---|---|
| Team code | team06 (class 176060, group N06) |
| Topic slug | respiratory_sound |
| Fork URL | https://github.com/MountTung/hmyt-project |
| Branch | `gd5-proposed-model` |
| Commit SHA (40 ký tự) | 17b69592f752b3fe01476f419781b53fc2a3248c |
| Members (ID — role) | 20233986 — literature & gap & report; 20233952 — training |

---

## A. Literature review and research gaps

### A1. Search strategy

| Item | Value |
|---|---|
| Sources | Google Scholar, arXiv, the ICBHI challenge page / Papers with Code leaderboard for ICBHI |
| Queries | `respiratory sound classification ICBHI`; `lung sound device generalization`; `stethoscope domain shift respiratory sound`; `leave-one-device-out respiratory sound` (ĐIỀN thêm query thật) |
| Year range | 2019–2026 (ICBHI database paper 2019 → latest preprint 05/2026) |
| Hits screened | ~45 kết quả qua 4 câu truy vấn (Scholar + arXiv), lướt tiêu đề/abstract; 11 bài được giữ lại sau sàng lọc |
| Papers kept in matrix | 11 (R1–R11 below) |

**Inclusion:** (i) uses ICBHI 2017 or another public respiratory-sound dataset; (ii) reports a quantitative result (ICBHI Score, F-score or accuracy); (iii) classification of abnormal sounds (crackle/wheeze/both/normal) or deals with device/domain shift; (iv) peer-reviewed venue or arXiv preprint with full text readable.
**Exclusion:** (i) no quantitative result; (ii) non-respiratory audio only (e.g., speech/cough-only COVID detection); (iii) full text not accessible; (iv) duplicate versions of the same work.

### A2. Literature matrix

| # | Citation | DOI / link | Dataset (n, source) | Method | Main result | External validation? | Main limitation |
|---|---|---|---|---|---|---|---|
| R1 | Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms", Physiol. Meas. 2019 | 10.1088/1361-6579/ab03ea | ICBHI 2017: 920 recordings, 126 patients, 6,898 cycles, 4 stethoscope devices | Dataset paper; defines official 60/40 split and ICBHI Score = (Sp+Se)/2 | Benchmark definition (no model result) | Not applicable — dataset paper | Device is confounded with patient cohort (see our EDA, C3); split file not in the Kaggle copy |
| R2 | Gairola et al., "RespireNet", EMBC 2021 | arXiv:2011.00196 · 10.48550/arXiv.2011.00196 | ICBHI | ResNet-34 on Mel-spectrograms; device-specific fine-tuning | ICBHI Score 56.2 (60/40 split) | No (same devices in train and test) | Needs device label at inference; no unseen-device test |
| R3 | Bae et al., "Patch-Mix Contrastive Learning with AST…", Interspeech 2023 | arXiv:2305.14032 · 10.48550/arXiv.2305.14032 | ICBHI | AST + Patch-Mix augmentation + contrastive loss | ICBHI Score 62.37 | No | ICBHI only; device shift not addressed |
| R4 | "Multi-View Spectrogram Transformer for Respiratory Sound Classification", 2023 | arXiv:2311.09655 · 10.48550/arXiv.2311.09655 | ICBHI | Multi-view patch ViT with gated fusion | ICBHI Score 66.55 | No | Split protocol unclear (KIỂM TRA) → number may not be comparable |
| R5 | Kim et al., "Stethoscope-guided Supervised Contrastive Learning (SG-SCL)", ICASSP 2024 | arXiv:2312.09603 · 10.48550/arXiv.2312.09603 | ICBHI | AST; stethoscope type as domain, supervised contrastive loss | 61.71 ± 1.61 (domain-adversarial variant 59.81) | No (devices seen in training) | No per-device scores; no unseen-device test |
| R6 | Kim et al., "BTS: Bridging Text and Sound Modalities for Metadata-Aided Respiratory Sound Classification", Interspeech 2024 | arXiv:2406.06786 · 10.48550/arXiv.2406.06786 | ICBHI | Audio + text metadata (incl. device) | 63.54 (−0.88 without metadata) | No | Metadata needed at inference; no held-out device |
| R7 | Ge et al., "Lungmix: A Mixup-Based Strategy for Generalization in Respiratory Sound Classification", 2024 | arXiv:2501.00064 · 10.48550/arXiv.2501.00064 | ICBHI + other respiratory datasets (KIỂM TRA danh sách) | Waveform-level mixup on AST | Up to +3.55 in cross-dataset tests | Yes — cross-dataset | Dataset-level shift, not device-level; gains are mixed |
| R8 | Nguyen & Pernkopf, "Crackle Detection in Lung Sounds Using Transfer Learning and Multi-Input CNN", 2021 | arXiv:2104.14921 · 10.48550/arXiv.2104.14921 | ICBHI + private recordings | Multi-input CNN, pre-train on ICBHI, fine-tune on private data | +9.84% F-score after transfer | Partial (private data) | Binary crackle task only |
| R9 | Hsu et al., "Benchmarking of eight RNN variants … HF_Lung_V1", PLOS ONE 2021 | 10.1371/journal.pone.0254134 | HF_Lung_V1 (self-collected, open access) | Eight RNN variants for breath-phase and adventitious-sound detection | ĐIỀN (lấy số chính từ bài) | No (KIỂM TRA) | Event-detection task, different from cycle classification; no device analysis |
| R10 | Koo et al., "Mitigating Stethoscope-Induced Shortcuts in Respiratory Sound Classification under Federated Domain Generalization…", arXiv 2026 | arXiv:2605.29862 · 10.48550/arXiv.2605.29862 | ICBHI + SPRSound; 5 target devices | BTS-CAFE (CLAP-based, device-style intervention) in federated leave-one-device-out | Avg OOD ICBHI Score 52.81 → 56.50 (+3.69 over BTS); per target: AKG 52.82, Meditron 54.60, Yunting 65.69, LittC2SE 66.24, Litt3200 43.15 | Yes — held-out device | 5-page preprint; most targets near or below the 50 constant-predictor reference; Littmann devices pooled in one setting; patients with >1 stethoscope removed; no classical-ML/CNN/CRNN baselines |
| R11 | SPRSound: SJTU paediatric respiratory sound database (IEEE DataPort) | 10.21227/nfkk-1x47 | Paediatric recordings (2,683 recordings from 292 subjects; 9,089 events) | Dataset | Not applicable — dataset | Not applicable | Paediatric population, different device (Yunting) |

### A3. Research gaps

| Gap | Evidence from A2 | How our project addresses it |
|---|---|---|
| **G1 — Protocol gap.** Unseen-device evaluation on ICBHI is rare and not reported with a patient-disjoint, per-device protocol and a constant-predictor reference. | R2, R3, R4, R5, R6 evaluate only on devices seen in training; R10 is the only held-out-device study and it removes multi-device patients and pools Littmann devices; R7 shifts datasets, not devices. | Leave-one-device-out (LODO) with patient-disjoint folds, plus a pooled-Littmann variant comparable to R10 and an AKG ↔ Litt3200 pair (both COPD-only cohorts); always report the constant-"Normal" reference (ICBHI Score = 50). Evidence: `lodo_feasibility.csv` (4 LODO folds, all four classes present in each test fold), `patient_device_overlap.png`; first results in `results.csv`. |
| **G2 — Benchmark gap.** No head-to-head of classical ML, CNN and CRNN under the same device-shift protocol. | R10 compares only AST-based models (AST-CE, Patch-Mix CL, SG-SCL, BTS); R2–R6 report in-distribution scores only. | Same LODO + official folds for logreg / SVM / RF (hand-crafted features), CNN and CRNN (log-Mel), plus the constant baseline — all five model families now run. Evidence: `icbhi_train.py`, `runs_team06/results.csv`. Finding: LODO means are logreg 36.6, SVM 46.4, CNN 47.1, CRNN 47.7, RF 50.4 (RF only by predicting Normal); none of the five beats the constant-50 reference; the deep models have the highest AUC (0.67–0.69) but poor calibration; LittC2SE is the easiest held-out device for the deep models (B1). |
| **G3 — Preprocessing gap.** The effect of simple preprocessing choices (resampling, band-pass, normalization, cycle length) on device generalization is untested. | R10 tests mean subtraction / whitening on embeddings only; R2–R6 fix their front-end without ablation by device. | Ablation of band-pass on/off, peak vs default normalization, sample rate/duration, and a COPD-only control to separate device from diagnosis. Evidence: `--no_bandpass`, `--norm peak`, `--copd_only`. |

*Scope note:* the gaps are narrow because R10 already evaluates unseen devices; we claim the three differences above, not a general first.

### A4. PROBAST+AI appraisal of the most important paper

**Paper appraised:** R10, Koo et al. (2026).
**Why this paper:** it is the closest work to our gap and the only one in A2 that tests held-out devices on ICBHI.
**Draft appraisal 

| Domain | Risk of bias | Reasoning |
|---|---|---|
| 1. Participants and data sources | Unclear → High | Patients with >1 stethoscope are removed (reduces leakage but changes the population); Littmann devices pooled in one setting; AKG and Litt3200 cohorts are COPD-only in ICBHI, so device and diagnosis are confounded and the paper's device-shift results may partly reflect cohort shift (our EDA: AKG vs Litt3200 mean-spectrum distance 15.57, `device_spectrum_distance.csv`). |
| 2. Predictors | Unclear | Predictors are audio-derived (CLAP embeddings) with metadata prompts; at test time the prompt includes the true name of the held-out device (Sec. 4.1), so the device is unseen in training but known at inference. Cycle boundaries come from manual annotation, which is not available in deployment (applicability issue). |
| 3. Outcome | Low–Unclear | Four-class cycle labels from ICBHI annotators; label noise not quantified. |
| 4. Analysis | High | Several target devices score near or below the 50 constant-predictor reference (Litt3200 43.15); FedAvg on AKG reaches Sp 99.23 / Se 1.29, i.e., almost always "Normal"; no calibration reported; three seeds averaged, standard deviation omitted due to page limits, no confidence intervals (Sec. 4.1); small test sets for LittC2SE and Litt3200. |

**Applicability to our problem:** Partly applicable — same dataset and device-shift question; differs by federated setting, CLAP backbone and inclusion of SPRSound (Yunting).

---

## B. Results and timeline

### B1. Current results

*Rule: every number must come from a real output file. Fill from `results.csv` produced by `icbhi_train.py` (`--summary`). If a cell has no run yet, write `Not yet — <reason>`.*

**Evaluation sets:** (a) official ICBHI split (60/40 by patient, with 2 patients — 156 and 218 — in both sets; split file obtained from the official challenge page, `bhichallenge.med.auth.gr`; official counts 4,142 train / 2,756 test cycles, of which 4,131 train + 2,756 test cycles were matched to the split file by recording name and used, 11 train cycles unmatched and excluded from this protocol); (b) leave-one-device-out (LODO), patient-disjoint folds: each of AKGC417L, Litt3200, LittC2SE and Meditron held out in turn (pooled-Littmann variant: Not yet run).
**Main metric:** ICBHI Score = (Sp + Se)/2 with 95% bootstrap CI resampled by patient. **Secondary:** Se, Sp, macro-F1, per-class recall.

**Milestone 2 baselines**

| Model | Protocol | ICBHI Score (95% CI) | Se | Sp | macro-F1 | Seeds | Source file |
|---|---|---|---|---|---|---|---|
| Constant "Normal" (reference) | any | 50.0 (Sp = 100, Se = 0 by definition) | 0 | 100 | — | — | analytic; EDA section 10 |
| logreg | official | 41.35 (35.85–46.98) | 47.75 | 34.96 | 34.76 | 1 (seed 0) | `runs_team06/results.csv`, tag `norm=none,bp=1,copd=0` |
| SVM | official | 47.28 (42.86–52.16) | 38.83 | 55.73 | 36.26 | 1 (seed 0) | `runs_team06/results.csv`, tag `norm=none,bp=1,copd=0` |
| random forest | official | 49.82 (46.69–53.27) | 18.95 | 80.68 | 31.47 | 1 (seed 0) | `runs_team06/results.csv`, tag `norm=none,bp=1,copd=0` |
| logreg | LODO, held out AKGC417L | 40.68 (36.42–45.15) | 14.81 | 66.55 | 26.86 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| SVM | LODO, held out AKGC417L | 47.01 (43.13–52.05) | 19.68 | 74.35 | 29.76 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| random forest | LODO, held out AKGC417L | 50.03 (49.85–50.16) | 0.17 | 99.90 | 15.73 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| logreg | LODO, held out Litt3200 | 33.55 (26.28–40.24) | 60.84 | 6.25 | 23.61 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| SVM | LODO, held out Litt3200 | 51.83 (43.88–59.17) | 31.93 | 71.73 | 27.47 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| random forest | LODO, held out Litt3200 | 49.28 (39.49–60.98) | 28.92 | 69.64 | 27.83 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| logreg | LODO, held out LittC2SE | 37.73 (30.49–49.11) | 21.86 | 53.60 | 29.01 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| SVM | LODO, held out LittC2SE | 45.14 (36.06–56.62) | 20.24 | 70.03 | 30.86 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| random forest | LODO, held out LittC2SE | 51.21 (50.00–52.38) | 2.43 | 100.0 | 21.38 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| logreg | LODO, held out Meditron | 34.36 (30.24–39.60) | 42.00 | 26.71 | 25.43 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| SVM | LODO, held out Meditron | 41.58 (37.77–46.63) | 30.79 | 52.36 | 30.62 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| random forest | LODO, held out Meditron | 51.11 (48.17–53.58) | 5.49 | 96.72 | 27.01 | 1 (seed 0) | `results.csv`, tag `norm=none,bp=1,copd=0` |
| mean over the 4 held-out devices | LODO | logreg 36.6; SVM 46.4; RF 50.4 | | | | 1 (seed 0) | computed from the rows above |

*Reading of the results.* No classical model reliably beats the constant-"Normal" reference of 50, on either protocol. On the official split, random forest reaches 49.82 (CI 46.69–53.27, contains 50) by predicting Normal almost always (Sp 80.68, Se 18.95); logreg and SVM score 41–47 by trading Sp for Se. On LODO, the only value above 50 for SVM (Litt3200, 51.83) has a CI of 43.88–59.17 that also contains 50. Each fold uses one seed; the CI reflects patient resampling in the test set only (Litt3200: 11 test patients), not training variance. Cycles of patients that appear on both train and test device were removed from training (11, 115, 226 and 60 cycles; `lodo_feasibility.csv`).

*Note on reproducibility:* `runs_team06` was rebuilt from scratch after a Colab runtime/GPU switch wiped `/content`. The classical numbers come from that rebuild; they differ slightly from the very first run (official ICBHI Score shifted by 1–3 points, LODO folds by <0.2 points) and were then reproduced exactly in a second full run (`runs_team06_v2`: logreg/SVM/RF values identical to the digit). The deep models are less stable: two runs of the same configuration and seed (0) gave CNN LODO mean 50.0 (first run) vs 47.1 (final run) and CRNN 46.4 vs 47.7, with single folds differing by up to ~6 points (CNN Meditron 52.0 vs 46.1; CRNN Meditron 47.2 vs 52.4) because GPU kernels are not bit-deterministic. **All numbers below are from the final run `runs_team06_v2` (tag `norm=none,bp=1,copd=0,spec=1`)**, the only run that also has AUC, Brier score and calibration; with one seed, deep-model differences smaller than ~5 points should not be interpreted.

**Milestone 3 proposed models (CNN and CRNN, log-Mel spectrogram input)**

| Model | Protocol | ICBHI Score (95% CI) | Se | Sp | macro-F1 | Seeds | Source file |
|---|---|---|---|---|---|---|---|
| CNN | official | 41.14 (34.80–46.83) | 50.04 | 32.24 | 31.70 | 1 (seed 0) | `runs_team06_v2/results.csv`, tag `norm=none,bp=1,copd=0,spec=1` |
| CRNN | official | 46.63 (40.85–52.34) | 51.15 | 42.12 | 38.68 | 1 (seed 0) | same |
| CNN | LODO, held out AKGC417L | 46.17 (42.78–49.29) | 19.18 | 73.15 | 27.50 | 1 (seed 0) | same |
| CRNN | LODO, held out AKGC417L | 34.72 (28.98–40.75) | 63.00 | 6.45 | 21.79 | 1 (seed 0) | same |
| CNN | LODO, held out Litt3200 | 38.59 (28.90–50.06) | 58.43 | 18.75 | 16.65 | 1 (seed 0) | same |
| CRNN | LODO, held out Litt3200 | 37.13 (26.76–46.53) | 62.05 | 12.20 | 14.48 | 1 (seed 0) | same |
| CNN | LODO, held out LittC2SE | 57.51 (46.01–63.79) | 42.11 | 72.91 | 41.37 | 1 (seed 0) | same |
| CRNN | LODO, held out LittC2SE | 66.54 (57.85–71.97) | 34.82 | 98.27 | 39.34 | 1 (seed 0) | same |
| CNN | LODO, held out Meditron | 46.10 (38.88–54.76) | 46.30 | 45.90 | 34.41 | 1 (seed 0) | same |
| CRNN | LODO, held out Meditron | 52.40 (46.69–58.06) | 44.15 | 60.66 | 43.57 | 1 (seed 0) | same |
| mean over the 4 held-out devices | LODO | CNN 47.1; CRNN 47.7 | CNN 41.5; CRNN 51.0 | CNN 52.7; CRNN 44.4 | CNN 30.0; CRNN 29.8 | 1 (seed 0) | computed from the rows above |

**Probability-based metrics (final run; AUC = macro one-vs-rest over the 4 classes; Brier = multiclass Brier score, 0 = perfect; slope = calibration slope for abnormal-vs-Normal, 1 = perfect)**

| Model | Official: AUC / Brier / slope | LODO mean: AUC / Brier / slope |
|---|---|---|
| logreg | 0.653 / 0.779 / 0.04 | 0.622 / 0.871 / 0.33 |
| SVM | 0.677 / 0.584 / 0.52 | 0.648 / 0.601 / 0.57 |
| random forest | 0.641 / 0.590 / 0.51 | 0.634 / 0.610 / 0.93 |
| CNN | 0.630 / 0.722 / 0.07 | 0.665 / 0.745 / 0.89 |
| CRNN | 0.693 / 0.698 / 0.16 | 0.671 / 0.778 / 0.83 |

*Reading.* With the final run, CNN (LODO mean 47.1) and CRNN (47.7) sit between SVM (46.4) and RF (50.4); none of the five model families beats the constant-"Normal" reference of 50 on average, and RF reaches 50.4 only by predicting Normal almost always (LODO Se 9.2, Sp 91.6). The deep models trade the other way (CRNN LODO Se 51.0 / Sp 44.4) and have the highest AUC (0.67 LODO, 0.69 official for CRNN), i.e. they rank abnormal cycles somewhat better than the classical models even though their ICBHI Score is not higher. LittC2SE is the easiest held-out device for the deep models (CNN 57.5, CRNN 66.5; its CI lower bound for CRNN, 57.9, is the only one clearly above 50) but only 594 cycles / 23 patients, so this is a single small test fold; AKGC417L (CRNN 34.7) and Litt3200 stay below 50 for most models. Calibration is poor on the official split (slopes 0.04–0.52: predicted probabilities are far too extreme, they must not be read as risks), and Brier scores (0.58–0.78) are high for all models. Caveats: one seed, fixed hyper-parameters (no tuning), non-deterministic GPU training (see note above).

### B2. Ablation (Milestone 3)

*The first ablation attempt (via a third-party AI tool) produced numbers in a schema `icbhi_train.py` does not generate and was discarded (see repo note / team Slack). The numbers below are from a verified re-run of `icbhi_train.py` itself (log: `run_ablation.sh` output, Colab, LODO protocol, 1 seed), with the default-config row cross-checked against the original LODO run (36.5/46.4/50.4 — matches, confirming reproducibility.)*

| Variant | Setting changed | Protocol | ICBHI Score, mean of 4 held-out devices (logreg / SVM / RF) | Δ vs default (logreg / SVM / RF) | Source |
|---|---|---|---|---|---|
| Default | band-pass on, `norm=none`, sr 4000 Hz, 5.0 s | LODO, 1 seed | 36.6 / 46.4 / 50.4 | — | `runs_team06/results.csv`, tag `norm=none,bp=1,copd=0` |
| No band-pass | `--no_bandpass` | LODO, 1 seed | 36.1 / 44.7 / 49.8 | −0.5 / −1.7 / −0.7 | `runs_team06/results.csv`, tag `norm=none,bp=0,copd=0` |
| Peak normalization | `--norm peak` | LODO, 1 seed | 34.1 / 43.1 / 46.9 | −2.5 / −3.2 / −3.5 | `runs_team06/results.csv`, tag `norm=peak,bp=1,copd=0` |
| COPD-only | `--copd_only` (train **and** test restricted to COPD patients) | LODO, 1 seed | 27.9 / 44.6 / 46.6 | −8.7 / −1.8 / −3.8 | `runs_team06/results.csv`, tag `norm=none,bp=1,copd=1` |
| Segment length | `--dur 3.5` (EDA: median cycle 2.4–2.9 s, Q3 ≈ 3.3–3.6 s) | LODO, 1 seed | 35.6 / 46.7 / 49.5 | −1.0 / +0.3 / −0.9 | `runs_team06_dur35/results.csv`, tag `norm=none,bp=1,copd=0` (re-run in a separate `--out` after a resume-skip bug in `icbhi_train.py` — the done-tag does not include `--dur` — silently reused the `dur=5.0` results on the first attempt) |

*Reading.* No ablation beats the constant-50 reference on average, on either protocol. Band-pass removal, peak normalization and the shorter 3.5 s segment each change LODO scores only slightly (≤3.5 points in either direction), so none of these preprocessing choices is the lever that would close the device gap. COPD-only restriction is the most disruptive change: logistic regression drops sharply (36.6→27.9), most likely because the training set shrinks to 64 patients and 1,389–5,129 cycles depending on the held-out device, not because device and diagnosis were truly separated — SVM and RF are far less affected. **A side finding from this run also resolves a question left open in A3/C3:** under `--copd_only`, the AKGC417L and Litt3200 test-fold sizes are unchanged (4,346 and 502 cycles respectively, identical to the unfiltered run), while Meditron drops from 1,456 to 575 and LittC2SE from 594 to 323. This is direct evidence from the code, not an assumption, that **all AKGC417L and Litt3200 patients in ICBHI are COPD**, while Meditron and LittC2SE have mixed diagnoses.

**Augmentation ablation (deep models only; SpecAugment on vs off, final run `runs_team06_v2`)**

| Model | Setting | LODO mean ICBHI Score (4 devices) | Per-device LODO: AKGC417L / Litt3200 / LittC2SE / Meditron | Official ICBHI Score | Source |
|---|---|---|---|---|---|
| CNN | SpecAugment on (default) | 47.1 | 46.2 / 38.6 / 57.5 / 46.1 | 41.1 | `runs_team06_v2/results.csv`, tag `...,spec=1` |
| CNN | `--no_specaugment` | 38.5 (−8.6) | 49.3 / 39.5 / 26.5 / 38.7 | 38.7 (−2.5) | same, tag `...,spec=0` |
| CRNN | SpecAugment on (default) | 47.7 | 34.7 / 37.1 / 66.5 / 52.4 | 46.6 | same, tag `...,spec=1` |
| CRNN | `--no_specaugment` | 49.1 (+1.4) | 47.8 / 35.2 / 62.4 / 51.1 | 44.6 (−2.0) | same, tag `...,spec=0` |

*Reading.* SpecAugment does not give a consistent gain: it raises the CNN's LODO mean by 8.6 points, but almost all of that comes from one small fold (LittC2SE, 594 cycles / 23 patients: 57.5 vs 26.5) and the CNN loses 3.1 points on AKGC417L; for the CRNN the LODO mean is 1.4 points *lower* with augmentation, while the official score is 2.0 higher. Given the run-to-run spread of up to ~6 points for the same configuration (B1 note) and a single seed, these differences are within noise and no claim that augmentation helps (or hurts) is supported; a 3-seed repeat would be needed.

### B3. Comparison with the literature (and why it is not like-for-like)

| Paper | Their result | Our comparable result | Why the comparison is not fair |
|---|---|---|---|
| R6 BTS (Kim et al. 2024) | 63.54 on the official split | 49.82 (RF), 47.28 (SVM), 46.63 (CRNN), 41.35 (logreg), 41.14 (CNN) on the same official split (`runs_team06/results.csv`) | Pretrained AST backbone (audio-pretrained) vs our models trained on ICBHI only (CNN/CRNN from scratch); they use device metadata; different seeds/runs; our sample rate is 4 kHz. Gap is large (−14 to −22 points) and expected given the different model classes. |
| R5 SG-SCL (Kim et al. 2024) | 61.71 ± 1.61 | 49.82 (RF), 47.28 (SVM), 46.63 (CRNN), 41.35 (logreg), 41.14 (CNN), official split | Same issues; uses device labels in the loss. |
| R10 Koo et al. (2026) | Avg OOD 56.50; per device given in A2 | LODO mean over 4 devices: logreg 36.6, SVM 46.4, RF 50.4, CNN 47.1, CRNN 47.7; per device in B1; Litt3200 and LittC2SE held out separately, not pooled | Federated training, CLAP backbone, includes Yunting (SPRSound), removes multi-device patients; our folds, preprocessing and model families differ, so only the trend (scores near or below 50 on unseen devices) is comparable; our CNN/CRNN are trained from scratch on ICBHI only (no CLAP/pretraining), theirs are pretrained transformer-based models. |

### B4. Timeline

| Task | Owner | Milestone | Due | Status | Evidence |
|---|---|---|---|---|---|
| Part I–II (problem, literature, gap) | 20233986 | M2 | done | Done | slides 1–9 (ĐIỀN link/path) |
| EDA (device, label, split, LODO, spectra) | ĐIỀN | M2 | done | Done | `icbhi_deep_eda.py`; outputs `eda_outputs_all.zip` (e.g., `lodo_feasibility.csv`, `device_spectrum_distance.csv`) — ĐIỀN repo path |
| Classical baselines + official split | 20233952 | M2 | done | Done (LODO + official, 1 seed each) | `runs_team06/results.csv` |
| CNN/CRNN + LODO + official | 20233952 | M3 (week 10) | done | Done (pooled-Littmann variant: Not yet) | `runs_team06/results.csv`, tag `norm=none,bp=1,copd=0` |
| Ablation (band-pass, norm, COPD-only, segment length) | 20233952 | M3 (week 10) | done | Done | `runs_team06/results.csv`, `runs_team06_dur35/results.csv` (B2) |
| AUC, Brier score, calibration slope; SpecAugment ablation | 20233952 | M4 (week 12) | done | Done (calibration plot and multi-seed repeat: Not yet) | `runs_team06_v2/results.csv`, `make_figures.py` |
| Final report + datasheet + checklists | ĐIỀN | Final (week 15) | ĐIỀN | Not yet | |

### B5. Risks, blockers, questions

**Risks**
1. Device and diagnosis are confounded: AKG and Litt3200 patients are all COPD (EDA), so a LODO score cannot be attributed to the device alone. *Mitigation:* AKG ↔ Litt3200 pair and COPD-only control.
2. Small data: 126 patients; Litt3200 and LittC2SE have few recordings and few patients, so CIs are wide and some LODO folds leave few minority-class cycles (e.g., only 315 Crackle cycles remain in training when AKG is held out, and its test fold is 63% of all cycles; Litt3200 has 11 test patients with 29 Crackle and 25 Both cycles, LittC2SE 23 patients with 77 Crackle and 44 Both; `lodo_feasibility.csv`).
3. Official split obtained from the official challenge page (`bhichallenge.med.auth.gr`) and run (B1); per-device train/test counts in the literature still disagree (Kim et al. vs Koo et al. on Littmann devices) and have not been cross-checked against our copy of the split file.
4. Scores near 50: the constant-Normal reference scores exactly 50, so any LODO score close to 50 means little. Our runs confirm this for all five model families: logreg 36.6, SVM 46.4, RF 50.4, CNN 47.1, CRNN 47.7 on average (B1), with RF essentially predicting Normal most of the time (LODO Se 9.3). No model family beats the constant reference.
5. Probability outputs and calibration are not yet produced by the training pipeline.

**Questions for the instructor**
1. How are the sections weighted?
2. Our task is four-class sound classification on pre-segmented cycles. Which parts of C4 item 8 (AUC, calibration, Brier) are expected — one-vs-rest per class?
3. Is TRIPOD+AI the expected guideline for a signal-classification model, or STARD-AI?
4. Is the Kaggle copy of ICBHI acceptable if we document version and checksum? (Resolved for the split itself: the official train/test split file was obtained from `bhichallenge.med.auth.gr` and used for the official-protocol results in B1.)

---

## C. Self-assessment (FAIR and reporting guidelines)

### C1. FAIR — data

| Item | Value |
|---|---|
| Source | https://www.kaggle.com/datasets/vbookshelf/respiratory-sound-database |
| Version | Version 2 |
| Download date | 11/10/2026 |
| Checksum of the training archive | 631ff3c4a6afb3fbe2e00f7f94bfe7ec549f519a32006c83509424b99d150005 |
| Licence / data use | Not specified by the dataset host — the Kaggle API reports `License(s): unknown` for `vbookshelf/respiratory-sound-database` (confirmed from the `kaggle datasets download` command output). |
| Patient identifiers | Recording filenames contain a numeric patient ID, location, acquisition mode and device; no names or direct identifiers. We do not publish any raw audio in the repo. |

**Datasheet (short)**
- *Composition:* 920 recordings, 126 patients, 6,898 respiratory cycles; labels Normal 3,642 / Crackle 1,864 / Wheeze 886 / Both 506; devices AKGC417L (4,346 cycles, 646 rec), Meditron (1,456 / 127), LittC2SE (594 / 87), Litt3200 (502 / 60).
- *Collection:* two research teams, annotated by clinicians (see R1). Device is parsed from the 5th filename field (`patient_rec_location_mode_device`).
- *Known issues found in EDA:* device ↔ diagnosis confounding (Cramér's V ≈ 0.17); only 4/126 patients recorded with more than one device (112, 158, 218, 226; 412 cycles); class imbalance; crackle cycles come mostly from AKG (≈83%). Class mix differs by device: Normal is 44.2% of AKGC417L cycles (Crackle 35.5%) but 66.9% of Litt3200 cycles (Crackle 5.8%) (`device_vs_label.png`, `lodo_feasibility.csv`). Mean-spectrum distance between devices is largest for AKGC417L–Litt3200 (15.57) and Litt3200–Meditron (14.20), smallest for AKGC417L–Meditron (4.85) (`device_spectrum_distance.csv`).
- *Recommended use:* method development and benchmarking; not for clinical decision-making.

### C2. Reporting guideline

- **Research question:** Do respiratory-abnormality classifiers trained on some stethoscope devices keep their ICBHI Score on an unseen device, and which preprocessing/model choices help?
- **Matching guideline:** TRIPOD+AI (development and evaluation of a prediction/classification model). *Reason:* we develop and internally/externally (by device) evaluate an ML model. STARD-AI would fit if we only measured diagnostic accuracy of a fixed model; DECIDE-AI applies to early clinical deployment, which we do not do.
- **Checklist progress:** 16 of 52 TRIPOD+AI subitems fully addressed (Done), 17 Partly, 11 Not yet, 8 Not applicable — full checklist in `tripod_ai_probast_ai.md` (Part 1), committed under `submissions/respiratory_sound_team06/report/`.
- **Definitions**
  - *Outcome / label:* four-class label per respiratory cycle (Normal, Crackle, Wheeze, Both) from ICBHI annotations.
  - *Prediction time T0:* Not applicable — offline classification of recorded, pre-segmented cycles; there is no forecasting horizon.
  - *Variables available at prediction:* the cycle audio segment (and its annotated start/end). Caveat: cycle boundaries are manual annotations, which would not exist in a real deployment.

### C3. PROBAST+AI self-appraisal

*Full signalling-question-level appraisal (all four domains, development and evaluation parts, with Y/PY/PN/N/NI/NA codes) is in `tripod_ai_probast_ai.md`, Part 2. Summary:*

| Domain | Quality (development) | Risk of bias (evaluation) | Evidence in repo | Mitigation / weakness |
|---|---|---|---|---|
| 1. Participants and data sources | High | High | `lodo_feasibility.csv`, `patient_device_overlap.png`, `device_vs_label.png`, `device_spectrum_distance.csv`; confirmed by code: `icbhi_train.py` line 461 (`--copd_only` filter on `diagnosis == "COPD"`), evidence in B2 | Device–cohort confound: AKGC417L and Litt3200 test-fold sizes are unchanged under `--copd_only` (B2), confirming these two device cohorts are 100% COPD; only 126 patients; Kaggle copy without official split file (resolved — obtained from `bhichallenge.med.auth.gr`, B1). Mitigations: AKG ↔ Litt3200 pair and COPD-only control (B2). |
| 2. Predictors | Unclear | Unclear | `icbhi_train.py` lines 169–204 (`cycle_features`, `get_features`: MFCC+delta+spectral features for classical models, log-Mel for CNN/CRNN; band-pass line 190–191, normalization line 195–196) | Preprocessing identical across devices (strength); annotated cycle boundaries are used and would not exist in deployment (weakness). |
| 3. Outcome | Unclear | Unclear | ICBHI annotations | Label noise and inter-rater agreement not measured; class imbalance handled by class weights (`class_weight="balanced"`, `icbhi_train.py` lines 338, 342, 344). |
| 4. Analysis | High | High | `icbhi_train.py` line 335 (`StandardScaler` fit on train only); line 417 (`GroupShuffleSplit`, patient-wise validation split from train only); line 222 (`make_folds` — LODO folds with overlapping patients removed); line 254 (`bootstrap_ci`, resampled by patient, 200 resamples); lines 268–309 (`expand_proba`, `multiclass_brier`, `calibration_slope_abnormal`, `evaluate` — AUC macro one-vs-rest, Brier score, calibration slope now computed for every run, `results.csv` columns `auc_macro_ovr`, `brier`, `calib_slope_abnormal`); line 528 (`--no_specaugment`, augmentation ablation for CNN/CRNN) | Only one seed so far; small test sets for Littmann devices (Litt3200: 11 patients); hyper-parameters for classical models are fixed, not tuned; calibration slopes are well below 1 for most model/device combinations (e.g. logreg official 0.044, rf official 0.508 — see `results.csv`), meaning predicted probabilities are overconfident and must not be read as true risks. |

**Overall:** development quality — high concern; evaluation risk of bias — high concern. Main drivers: device–cohort confounding (domain 1) and no calibration / small test folds / single seed (domain 4).

**Applicability:** the results apply to ICBHI-like recordings of children and adults (about one third of patients are aged 12 or younger, `demographics.png`) and the four devices; they do not apply to populations outside this database or to automatic cycle segmentation (annotated cycle boundaries are used, which is high risk for real deployment, low risk for our stated benchmarking aim).

### C4. Quick checklist

### C4. Quick checklist

| # | Item | Status | Evidence / what is missing |
|---|---|---|---|
| 1 | Datasheet | Met (short version) | Short datasheet in C1 (composition, collection, known issues, recommended use); full version not yet written (planned for Final week 14 under `submissions/respiratory_sound_team06/report/`) |
| 2 | Data version and checksum | Met (Partly for per-file manifest) | Kaggle v2 (11/10/2026); SHA-256 verified in C1: archive `respiratory-sound-database.zip` (`631ff3c4...150005`), official split `ICBHI_challenge_train_test.txt` (`40754094...b3ff910f`), feature cache `.npz` (`b3fe47cc...bd1760`), active results `runs_team06_v2/results.csv` (`742600de...143396`; superseded `runs_team06/results.csv`: `fce1c201...6606ebe`). Still missing: per-file audio manifest (`1,840` files) |
| 3 | No identifiers; basis for data use | Partly | Identifiers met: filenames contain numeric patient IDs only and no raw audio is published in the repo; basis for data use still open: Kaggle API reports `License(s): unknown` (unconfirmed) |
| 4 | Reporting guideline chosen + checklist completed | Partly | TRIPOD+AI chosen (C2); checklist progress: **16/52 Done, 17 Partly, 11 Not yet, 8 N/A** in `submissions/respiratory_sound_team06/report/tripod_ai_probast_ai.md` (Part 1) |
| 5 | Outcome, label, T0 defined | Met (T0 = Not applicable) | C2 |
| 6 | Patient-level split; preprocessing fitted on training data only | Met | Verified in `icbhi_train.py`: patient-disjoint LODO folds with multi-device patients removed (`make_folds`, line 222); patient-wise 15% validation split from train only (`GroupShuffleSplit`, line 417); `StandardScaler` fitted strictly on training data (`StandardScaler().fit(Xtr)`, line 335); band-pass and per-cycle amplitude scaling (`norm=none` default) are stateless across splits (lines 190–196) |
| 7 | Logistic-regression baseline (or justified alternative) | Met | `runs_team06_v2/results.csv` (logreg rows, 4 LODO folds + official, seed 0) |
| 8 | AUC, calibration (curve, in-the-large, slope), Brier, with 95% CI | Partly | AUC (macro one-vs-rest), Brier score, and calibration slope/intercept (binary abnormal-vs-Normal) now computed for every model/fold (`icbhi_train.py` lines 268–309, `results.csv`); still missing: a plotted calibration curve and 95% CI around AUC/Brier themselves (only the ICBHI-Score CI is bootstrapped so far) |
| 9 | Sample size sufficiency and applicability limits | Partly | B5 risk 2 and C3 applicability; no formal sample-size calculation |

---

## D. AI use declaration

| Tool | Part of the work supported | How the team verified the output |
|---|---|---|
| Claude (Anthropic) | 20233986, 20233952 | The team directly reviewed the PDFs of the 11 papers in section A2 to verify the data summarized by Claude. We also executed the full `icbhi_train.py` script on Colab and cross-referenced the figures in `results.csv` against tables B1/B2 before including them in the report. We did not use any data generated by Claude that could not be independently verified (on one occasion, another AI—Gemini—fabricated data; the team detected this and removed it entirely). |

*Statement:* AI tools were used as listed above; the team is responsible for all numbers and citations, each traceable to a DOI/link or a file in this repository.
