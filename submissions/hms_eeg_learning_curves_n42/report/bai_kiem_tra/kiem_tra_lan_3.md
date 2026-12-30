# Bài kiểm tra lần 3 — N42 — hms_eeg_learning_curves

- Fork: https://github.com/charleshusson75-cell/hmyt-project · Nhánh: `gd7-ieee-paper` (the same commit is on `submit/hms_eeg_learning_curves-n42`, the branch of Pull Request #27)
- Thành viên (MSSV) và vai trò: 20260147S, one-member team, every role (C3)
- SHA nộp KT2: `6960d23cce0b6cd69ff5ecaabbaec54222c69db0` (comment on issue #20, 10 November 2026) · Link KT1 trên Drive: https://drive.google.com/file/d/1OgtDqRNhT1aeUxh_L-bc0Dz8n6Dz7qe_/view

KT1 = Take-Home Lab 1 report (`kiem_tra_lan_1.pdf`, Sections I to IV). KT2 = `kiem_tra_lan_2.md`. All paths are
relative to `submissions/hms_eeg_learning_curves_n42/`. "Paper" = `report/N42_final_paper.pdf`; its numbers come from
`results/final_cv/` (Kaggle runs of 17–19 November 2026). Written on 30 December 2026, after the deadline of
29 December 10:00 (issue #50). The project state described is commit `c159d08` (12 December 2026).

---

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Problem (population, X, Y) | KT1 I-A | Hospitalised patients on clinical EEG (HMS, MGH); X = 10 s window, 16 bipolar chains at 100 Hz (1,000 × 16) or 160 band-power features; Y = expert vote shares over 6 classes; supervised multi-class with soft labels | Same population, classes and soft labels. X = the central 10 s at the native 200 Hz (16 × 2,000); the 160 band-power features kept | Paper III-A, III-B; `src/hms_data.py:41–42`, `:104–110` |
| Primary metric and FP/FN reason | KT1 I-B | A false negative is worse for the harmful classes. Primary: KL with patient bootstrap 95% CI. Also per-class ROC-AUC, sensitivity for seizure and LPD at a fixed specificity, KL on ≥ 10-vote windows | KL kept; since KT2 the primary set is the ≥ 10-vote windows. Per-class AUC reported (fine-tuned CNN, seizure 0.835). **Sensitivity at a fixed specificity not reported**: sensitivity and specificity only at the most likely class (seizure 0.29 / 0.98) | Paper Tables II–III, V-D; 0.2 no. 5 |
| Gap 1: splits differ; in-context models never tested on a patient split | KT1 II-B; KT2 A3 G2 | One patient-level split, checked by `assert` | Done and extended: 10 patient folds, every patient tested once; TabPFN on the same split | Paper III-C, IV-C; `src/hms_data.py:145–158`, `:173–177` |
| Gap 2: no learning curves across model families | KT1 II-B; KT2 A3 G1 | Several families at N = 100 to all, same training recordings | Done: 8 models × 6 sizes × 10 folds, 560 of 564 runs | Paper Table II; `results/final_cv/README.md:23` |
| Gap 3: label quality tied to the class | KT1 II-B; KT2 A3 G3 | KL on ≥ 10-vote windows; KL by number of votes | Done. Windows with 3–5 votes are the hardest (KL 1.34) | Paper IV-E; `results/final_cv/figures/m4_errors_by_votes.csv` |
| Gap G4: pretrained models vs strong classical baselines | KT2 A3 G4 | TabPFN vs LightGBM; ImageNet vs random weights and CBraMod for M3 | TabPFN better than LightGBM from 1,000 recordings (−0.041 [−0.063, −0.017]). **ImageNet vs random weights and CBraMod not run** | Paper IV-A, V-E |
| Baselines | KT1 II-C | Mean-vote baseline; LightGBM on band power; xresnet1d-18 on the signal; TabPFN up to its limit; TSPFN discussed, not run | All four run, TabPFN up to 10,000 recordings. Added: LR on band power, MiniRocket, LR on MiniRocket + band power, CNN + fine-tuning | Paper Table II; `src/models/` |
| Split and leakage | KT1 IV-B | 10 patient folds balanced on window count; fold 0 test, fold 1 validation; `assert` on patients and recordings; normalisation from training windows only | StratifiedGroupKFold on the majority class; every fold k is the test fold once (validation k+1); same `assert`; median and IQR from training windows | `src/hms_data.py:145–158`, `:173–177`, `:278–292`, `:306–312` |
| Preprocessing | KT1 IV-A | One window per recording; double banana, chain median removed, missing samples set to zero; clip ±1,024 µV; 60 Hz notch; 0.5–45 Hz Butterworth (order 3); 100 Hz | Same except band-pass 0.3–75 Hz and 200 Hz | `src/hms_data.py:42–47`, `:59–60`, `:80–93`; 0.2 no. 6 |
| Data and EDA | KT1 III | 106,800 windows, 17,089 recordings, 1,950 patients; no age or sex, stated as a limit | Same; datasheet added | `docs/datasheet.md` sections 3 and 10 |
| PROBAST+AI domain 1: state the limit, no claim about continuous monitoring, external data if time | KT2 C3 | Limit stated | Done for the limit; **no external data** | Paper V-E |
| PROBAST+AI domain 3: keep the ≥ 10-vote metric primary, report by vote count | KT2 C3 | Both | Done | Paper III-C, IV-E |
| PROBAST+AI domain 4: calibration and LR baseline | KT2 C3 | M4 | Done (calibration-in-the-large, slope, Brier with CI; LR on band power and on MiniRocket) | Paper Table III, Fig. 6; `results/final_cv/analysis/m4_common.csv` |
| PROBAST+AI domain 4: fixed CNN recipe before new runs | KT2 C3, B5 risk 4 | Patience in gradient steps, learning rate over 3 seeds | Done (recipe 2, before the 10-fold runs) | `src/models/deep.py:5–19`; commit `82957fe` |
| PROBAST+AI domain 4: CIs and paired tests | KT2 C3 | Intervals and paired differences | Done | Paper Table II, IV-A |
| PROBAST+AI domain 4: declare the second metric before the next runs | KT2 C3, B4 | Recording-weighted KL | **Dropped**: not declared, not reported | 0.2 no. 8 |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | **Correction.** KT2 said the CNN's results below 1,000 recordings "measure a flaw in its stopping rule, not the CNN". After the fix, the CNN from scratch is still worse than the baseline at 100 recordings (1.265 vs 1.054) and needs about 1,000 to beat it. The explanation was wrong | KT2 B1 | Tested after the fix (recipe 2) | Paper Table II; `docs/ai_disclosure_log.md`, row 2026-11-10 to 11-19 |
| 2 | Every KT2 number is from fold 0 only (1,484 windows, 109 patients). The final numbers pool 10 folds (16,255 windows, 1,053 patients) and replace them | KT2 B1, B2 | Fold-to-fold differences were several times larger than seed-to-seed differences | Paper IV-C; A3 table |
| 3 | TabPFN vs LightGBM: in KT2 every interval included zero; over 10 folds TabPFN is better from 1,000. The fold-0 result "LightGBM better at 100" did not replicate (0.014 [−0.006, 0.034]) | KT2 B2 | More test patients | Paper IV-A, IV-C |
| 4 | Size of the full training set: 13,671 windows in KT1 (old folds), 14,215 in KT2 (fold 0 of the new folds), 13,198 to 14,215 across the 10 folds. Result files keep the name `n14215` for "all" | KT1 II-C, KT2 B1 | New fold assignment, then 10 folds | D4 |
| 5 | Sensitivity for seizure and LPD at a fixed specificity (KT1 I-B) was never computed | KT1 I-B | Not done; the paper reports sensitivity at the most likely class only. Listed in E3 | Paper V-D |
| 6 | Protocol v2 (23 October): band-pass 0.5–45 Hz → 0.3–75 Hz; 100 Hz → 200 Hz; folds stratified on the majority class instead of balanced on window count | KT1 IV-A, IV-B | One signal for every model, matching CBraMod's pretraining filter; no down-sampling; class mix closer across folds. CBraMod was not run in the end, so the filter reason no longer holds; kept so that all results stay comparable | `src/hms_data.py:42–47`, `:145–158` |
| 7 | PROBAST+AI domain 4 (analysis): High → Low; overall still High (domain 1) | KT2 C3 | 10-fold CV, LR baseline, calibration added | E2; `docs/probast_ai_self_appraisal.md` |
| 8 | The second metric weighted by recording (KT2 B4) was dropped | KT2 B4, C3 | Not done: the 10-fold design (D5) was used instead to deal with the uneven test fold | The paper has no such metric |
| 9 | **Correction found while writing this test.** `results/final_cv/README.md` (line 16) says the prediction files `preds/` are in the folder. They are not committed (`.gitignore`, line 4) and not on Drive | – | See A3. Not fixed yet | `.gitignore:4` |
| 10 | KT2 moved from `report/kiem_tra_lan_2.md` to `report/bai_kiem_tra/kiem_tra_lan_2.md` with `git mv`; same SHA-256 as at `6960d23` | – | Required folder | `README.md` of this folder |
| 11 | KT1 committed as the Teams copy with the full name replaced by 20260147S and the school email removed; nothing else changed | – | Public repository | `README.md` of this folder |

---

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  A[HMS train.csv + train_eegs parquet<br/>106,800 samples, 17,089 recordings, 1,950 patients] --> B[Per recording: double banana, clip, notch, 0.3-75 Hz<br/>one primary 10 s window]
  B --> C[10 patient folds<br/>StratifiedGroupKFold + assert]
  C --> D[Nested training subsets N = 100 ... all<br/>drawn from the training pool]
  D --> E[Fit on training windows only<br/>median/IQR; settings on validation]
  E --> F[Baselines: mean-vote, LR band, LightGBM, TabPFN]
  E --> G[Compared models: MiniRocket, LR MiniRocket+band, 1D CNN, CNN + fine-tuning]
  F --> H[KL on >= 10-vote test windows, patient bootstrap 95% CI, paired differences]
  G --> H
  H --> I[Clinical metrics, calibration, XAI, error analysis]
  I --> J[report_numbers.py / report_figures.py: paper tables and figures]
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| 1. Prepare | `src/prepare.py`, `src/hms_data.py` | HMS `train.csv` (SHA-256 `e13cc8c7…7886`), `train_eegs/*.parquet` | `X.npy`, `F.npy`, `meta.csv` (on Kaggle, not committed) | `gd3-preprocessing` | 20260147S |
| 2. Folds and subsets | `src/hms_data.py:145–177`, `:278–292` | `meta.csv` | Fold and subset indices; `test_ids_hash` in every result file (fold 0: `b96aae4165ee`) | `gd3-preprocessing` | 20260147S |
| 3. Baselines | `src/run.py`; `src/models/floor.py`, `lgbm.py`, `tabpfn.py` (`gd4`); `logreg_band.py` (`gd5`) | Steps 1–2 | One JSON per run in `results/final_cv/` | `gd4-baseline-model`, `gd5-proposed-model` | 20260147S |
| 4. Compared models | `src/models/minirocket.py`, `cnn1d.py` (`gd4`); `cnn1d_ft.py`, `logreg_both.py` (`gd5`); `deep.py` | Steps 1–2 | One JSON per run; `preds/*.npz` (not committed) | `gd4-baseline-model`, `gd5-proposed-model` | 20260147S |
| 5. Kaggle runner | `src/notebooks/hms_curve.ipynb` | Steps 1–4 | 3 sessions, 17–19 November | `gd4-baseline-model` | 20260147S |
| 6. Evaluation, XAI | `src/hms_eval.py`, `src/hms_metrics.py` (`gd4`); `src/hms_xai.py`, `src/xai_run.py` (`gd6`) | JSON + `preds/` | `results/final_cv/analysis/*.csv`, `results/final_cv/figures/` | `gd4-baseline-model`, `gd6-evaluation-xai` | 20260147S |
| 7. Paper tables | `results/final_cv/analysis/report_numbers.py`, `report_figures.py` | Steps 3–6 | 9 CSV tables, paper figures | `gd6-evaluation-xai`, used in `gd7-ieee-paper` | 20260147S |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| Montage, notch, band-pass, clipping | Nothing fitted: fixed settings, one recording at a time | `src/hms_data.py:85–93` |
| Missing samples | Chain median removed, missing samples set to 0 (that median level), within the same recording; no imputer fitted across recordings | `src/hms_data.py:80–84` |
| Band-power features | Fixed formula per window, nothing fitted | `src/hms_data.py:104–110` |
| Standardisation (signal models) | Median and IQR per chain from at most 2,000 training windows of the current subset | `src/hms_data.py:306–312` |
| Mean-vote baseline | Mean vote shares of the training windows | `src/models/floor.py` |
| Hyperparameters | Validation fold only: LR C (5 values), LightGBM number of trees, MiniRocket C, CNN stopping step; fine-tuning kept only if validation KL improves | `src/models/lgbm.py:29–40`, `src/models/minirocket.py:200–213`, `src/models/deep.py:88–141` |
| CNN learning rate | Validation of fold 0 at N = 1,000, 3 seeds, then reused on every fold (a limitation) | `src/models/deep.py:15–16` |
| SMOTE, oversampling, class weights, feature selection, augmentation | Không áp dụng — not used | Paper III-D; no augmentation in `src/models/deep.py` |

- assert không trùng ID (file:dòng): `check_disjoint` checks that no `patient_id` and no `eeg_id` is in two of train, validation and test, `src/hms_data.py:173–177`; the training subset is checked again, `src/hms_data.py:292`.
- T0 và các biến có tại T0: T0 = end of the 50 s sample. The signal is filtered over the 50 s and the models read its central 10 s, so 20 s after the labelled window are used: the models are not causal (KT2 C2). Available at T0: the 19-electrode EEG only. The votes are the outcome. No clinical variables, no demographics.
- Ngưỡng quyết định chọn trên tập nào (file:dòng): Không áp dụng — no threshold is tuned. The predicted class is the most likely class (`src/hms_metrics.py:89`). A threshold chosen on validation patients for a target sensitivity is the missing analysis of 0.2 no. 5.

### A3. Tái lập từ clone sạch

- Lệnh tái lập (README, "How to run"); no single command yet (B2, F.README_RUN):

```bash
pip install -r requirements.txt
python src/prepare.py --comp <folder of the HMS competition> --out prepared
python src/run.py --model lgbm --n 1000 --seed 0 --fold 3 --data prepared --out new_results/cv/fold_3
python results/final_cv/analysis/report_numbers.py <results folder> src
```

- Môi trường: Kaggle GPU notebook (`src/notebooks/hms_curve.ipynb`). Pinned: torch 2.11.0, lightgbm 4.6.0, tabpfn 2.1.3, scikit-learn 1.6.1; numpy, pandas, scipy, pyarrow, joblib, matplotlib not pinned (`requirements.txt`). The Python version and GPU model of the Kaggle image were not recorded. Seeds fixed, deterministic CNN kernels. Run time: three Kaggle sessions, 17–19 November 2026.

| Chỉ số (test KL, ≥ 10 votes, all recordings) | KT2 B1 (fold 0, mean of 3 seeds) | Báo cáo hiện tại (10 folds) | Chạy lại (30 Dec 2026, `c159d08`) | Chênh lệch và lý do |
|---|---|---|---|---|
| Mean-vote baseline | 0.975 | 1.045 | 1.045 | Fold 0 vs 10 folds. Fold 0 of the final run gives 0.97494 again (`results/final_cv/floor_n14215_s0.json`) |
| LightGBM, band power | 0.813 | 0.781 | 0.781 | Fold 0 vs 10 folds |
| MiniRocket | 0.641 | 0.691 | 0.691 | Fold 0 vs 10 folds |
| 1D CNN | 0.638 | 0.663 (Table II, *) | 0.663 | Fold 0 vs 10 folds, and recipe 2 (0.2 no. 1) |
| Fine-tuned CNN | – | 0.576 (Table II, *) | 0.576 | Not in KT2 |

"Chạy lại" = `report_numbers.py` rerun on the full Kaggle output (88 MB, on my computer): 9 of 9 tables byte-identical
to the committed ones. 69 runs repeated three weeks apart gave identical predictions (paper III-G). `validate_submission.py`:
`[PASSED]`. A full rerun from a clean clone was not done: it needs the Kaggle data and about three GPU sessions.

**Gap.** The tables are rebuilt from 1,191 prediction files (`preds/*.npz`, 74 MB) that are git-ignored and not on
Drive, so only I can regenerate them today.

---

## B. Review

### B1. Review tự động

- SHA được review: `c159d08150844668878669c9faa1e453da6c7fd7` · Ngày chạy: 30 December 2026 · Lệnh:
  `python scripts/validate_submission.py submissions/hms_eeg_learning_curves_n42` → `[PASSED]`;
  `python scripts/review_project.py submissions/hms_eeg_learning_curves_n42 --milestone final --online` →
  29 ✅ · 10 ⚠️ · 0 ❌ · 5 👤 · 5 ➖. The full report is not committed (CONTRIBUTING §5).

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M0 Structure of the submission | 🟡 | S.MANIFEST, S.MEMBERS (B2) |
| M1 Clinical urgency and problem statement | 🟢 | |
| M1 Literature review | 🟢 | |
| M1 EDA | 🟢 | |
| M1 Git discipline and weekly reports | 🟢 | The tool checks branches and commit format; there are no weekly report Issues (C2) |
| M2 Zero-leakage | 🟢 | |
| M2 Biomedical preprocessing | 🟢 | |
| M2 Baselines | 🟢 | |
| M2 Pull Request and review | 👤 | B3 |
| M3 Model novelty | 👤 | |
| M3 Ablation | 🟡 | M3.ABLATION |
| M3 Training and overfitting | 🟢 | |
| M3 MLOps tracking | 🟡 | M3.TRACKING |
| M4 Medical metrics and CI | 🟢 | |
| M4 XAI | 🟢 | One 👤 item |
| M4 Error analysis | 🟢 | |
| FINAL IEEE paper | 🟡 | F.PAPER_STRUCTURE |
| FINAL Reproducibility | 🟡 | F.REQUIREMENTS, F.README_RUN, F.ABS_PATH, F.NOTEBOOK_EXEC |
| FINAL Slides | 🟢 | |
| FINAL Oral defence | 👤 | |

No ❌ item. The ⚠️ items are in B2.

### B2. Xử lý phát hiện

| Mã check | Mức | file:dòng | Lỗi thật / dương tính giả | Hành động | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| S.MANIFEST | ⚠️ | `submission.json:2` | False positive: self-proposed topic, approved by email on 21 September 2026 (README, first line); the tool only knows the topic bank | Explained | 20260147S | ⚠️ (unchanged) |
| S.MEMBERS | ⚠️ | `submission.json:6` | False positive: `20260147S` is my HUST student ID, which ends with a letter; the tool expects 6–10 digits | Explained | 20260147S | ⚠️ (unchanged) |
| M3.ABLATION | ⚠️ | `src/models/logreg_band.py`, `logreg_both.py`, `cnn1d_ft.py`; paper IV-B, Fig. 4 | False positive: the ablations are same-learner comparisons (LR on band power vs MiniRocket vs both; CNN with vs without fine-tuning). The tool did not detect them as ablations | Explained | 20260147S | ⚠️ (unchanged) |
| M3.TRACKING | ⚠️ | `results/final_cv/*.json` | Real: every run writes a JSON with settings, seed, test-window hash and metrics, but there is no W&B or TensorBoard dashboard | Not fixed; kept as files | 20260147S | ⚠️ |
| F.PAPER_STRUCTURE | ⚠️ | `report/N42_final_paper.docx` | False positive: the paper has its reference section (26 entries); the tool did not find its heading | Explained | 20260147S | ⚠️ (unchanged) |
| F.REQUIREMENTS | ⚠️ | `requirements.txt:2–5` | Real: 4 of 10 packages pinned, only the versions the Kaggle runs recorded | Not fixed: the other versions were not recorded | 20260147S | ⚠️ |
| F.README_RUN | ⚠️ | `README.md` ("How to run") | Real: separate commands for prepare, run and tables | Not fixed | 20260147S | ⚠️ |
| F.ABS_PATH | ⚠️ | `src/notebooks/hms_curve.ipynb` | Partly false: the `/kaggle/input/...` paths are in the Kaggle runner, which only runs on Kaggle; the scripts take paths as arguments | Explained | 20260147S | ⚠️ (unchanged) |
| F.NOTEBOOK_EXEC | ⚠️ | `src/eda/hms_eda.ipynb`, `src/notebooks/hms_curve.ipynb` | Real: committed without outputs to keep the repository small; the executed EDA notebook is public on Kaggle (`src/eda/README.md`) and the run outputs are in `results/` | Not fixed | 20260147S | ⚠️ |
| I.CITATION_INTEGRITY | ⚠️ | `report/references.bib:12–13` and the 7 entries without DOI | Mixed: 5 conference papers (LightGBM, CBraMod, BIOT, EfficientNetV2, AdamW) and the Kaggle page have a URL instead of a DOI; the TSPFN preprint has only `arXiv:2608.31013` (real, minor). The 2 "title mismatches" (MiniRocket, KDD 2021; Efron and Tibshirani 1993) are the same works with a shorter title on Crossref: false positives | Explained | 20260147S | ⚠️ (unchanged) |

The review was run again on the folder with this test added: same result, 0 ❌.

### B3. Review nội bộ qua PR

Không áp dụng — one-member team: no second person to review, so no internal Pull Request between `gd` branches. The only
Pull Request is #27 (opened 19 November 2026); it has no GitHub review comments (GitHub API, 30 December). Reviews came
from the instructor by email:

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| https://github.com/fossbk-spec/hmyt-project/pull/27 | 20260147S | Instructor (email, 23 Nov) | TabPFN with all recordings; which table each number comes from; Lab 1 vs final preprocessing | `4bf335e` | Each number needs its source file |
| https://github.com/fossbk-spec/hmyt-project/pull/27 | 20260147S | Instructor (email, 11 Dec) | Pipeline diagram, code links, licence | `c159d08` | The pipeline must be visible without reading the code |

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Đạt | `README.md` (Data); `docs/datasheet.md` 1, 8 (Kaggle rules, SHA-256 of `train.csv`, pseudonymous `patient_id`) | |
| Chia theo bệnh nhân + assert | Đạt | `src/hms_data.py:145–158`, `:173–177`, `:292` | |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt | `src/hms_data.py:306–312`; no imputer, SMOTE or feature selection (A2) | |
| Cố định random seed | Đạt | Paper III-G; `src/models/deep.py` | |
| requirements.txt cố định phiên bản; README có lệnh tái lập | Chưa | `requirements.txt` 4 of 10 pinned; commands in README, not one command | Pin the remaining packages from a new Kaggle run's `pip freeze`; one script for the tables |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Đạt | Paper Table III; `results/final_cv/analysis/m4_common.csv` | |
| XAI + phân tích lỗi | Đạt | Paper IV-E, IV-F, Fig. 8; `results/final_cv/figures/xai_*`, `m4_errors_*` | |
| Số liệu truy vết được tới output | Đạt, with a gap | `report_numbers.py` (A3); `preds/` not shared | Zip `preds/` (74 MB) to Drive `03_Code` |
| Trích dẫn có trong .bib, DOI đã xác minh | Đạt | `report/references.bib`; `--online` DOI check (B2, B5) | |
| AI Disclosure + docs/ai_disclosure_log.md | Đạt | Paper (AI use statement); `docs/ai_disclosure_log.md`; F | |

### B5. Review lại y văn

- Bài thêm / bỏ giữa KT1 và KT2, lý do: none. KT1 Table I and KT2 A2 list the same 12 papers (11 journal papers and the TSPFN preprint, not counted). The fields changed: KT2 replaced "Split protocol" and "XAI" by "External validation". The paper cites 26 references: the 12, plus methods and tools (MiniRocket, LightGBM, ResNet, AdamW, bootstrap, calibration, SHAP, Grad-CAM, CBraMod, BIOT, EfficientNetV2, ACNS terminology, the Kaggle page, bag of tricks).

| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| 11, Rommel 2022 | Up to 45% accuracy gain with few training data | Abstract, p. 1 | Yes |
| 2, Gemein 2020 | Accuracy 81–86% for all models; best 86.16% (BD-TCN) | p. 2 (81–86%); Fig. 6, p. 14 (86.16 ± 1.24) | Yes |
| 12, Strodthoff 2021 | Macro AUC 0.925 (xresnet1d101) vs 0.849 (wavelet + NN) | Table II, p. 4, column "all" | Yes |

- Cách chọn ngẫu nhiên 3 số liệu: `random.Random(42).sample([2, 3, 5, 7, 9, 11, 12], 3)` → rows 11, 2, 12; the 7 rows are those whose PDF is in Drive `05_Reference_papers`.
- Kết quả kiểm DOI (--online): 19 of 26 entries have a DOI found on Crossref; 2 titles differ only in form (B2); 7 without DOI (B2).
- So sánh với y văn bằng kết quả cuối, các điểm không công bằng:

| Paper | Their result | Ours (final) | Not comparable because |
|---|---|---|---|
| Sun 2025 (VIPEEGNet) [7] | KL 0.225, 5-fold CV on HMS | Best KL 0.566 (fine-tuned CNN, 10,000 recordings, ≥ 10-vote windows, 10 folds) | 50 s input vs our 10 s; ImageNet pretraining; their evaluation windows differ. The gap cannot be attributed to any one of these |
| Jing 2023 (SPaRCNet) [1] | Above 45% of 20 experts on the seizure ROC | Seizure AUC 0.835 (fine-tuned CNN) | They compare with experts' operating points on 761 other patients; the HMS patients are their training patients |
| Gemein 2020 [2] | Feature and deep models within 81–86% accuracy | Feature models ahead at 100–300 recordings; the CNN ahead from 10,000 only with fine-tuning | Binary task, accuracy, other data; only the pattern can be compared |

---

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

Plan = KT2 B4. Done date = date of the commit that holds the work.

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Proposal, literature matrix, EDA | 20260147S | M1 | Week 3 | Lab 1 report, 13 Oct | `gd1-proposal`, `gd2-dataset-eda` | Branches set up on 31 Oct (C2) |
| Preprocessing, leakage audit, baselines | 20260147S | M2 | Week 6 | 23 Oct (protocol v2 runs) | `gd3-preprocessing`, `gd4-baseline-model` | Committed 31 Oct (C2) |
| Progress Test 2 | 20260147S | – | 10 Nov | 10 Nov | `6960d23` | 0 |
| Fix the CNN recipe | 20260147S | M3 | 15 Nov | 19 Nov | `82957fe` | +4: done together with the 10-fold runs |
| Recording-weighted KL as second metric | 20260147S | M3 | 15 Nov | Dropped | – | 0.2 no. 8 |
| Proposed models: CBraMod, EfficientNet 2 × 2 | 20260147S | M3 | 22 Nov | Not done | – | GPU time went to the 10-fold runs; replaced by fine-tuning and the same-learner comparisons |
| Datasheet, TRIPOD+AI checklist | 20260147S | M3 | 17 Nov | 29 Nov | `63a9066` | +12: written after the paper draft |
| LR baseline; calibration, Brier with CI | 20260147S | M4 | 29 Nov | 19 Nov | `82957fe`, `dee6615` | −10 |
| Training methods as curves; XAI; error analysis | 20260147S | M4 | 1 Dec | 19 Nov (fine-tuning; no augmentation) | `dee6615`, `4eb2350` | −12; augmentation dropped |
| IEEE paper, slides | 20260147S | Final | 15 Dec | 19 Nov, revised 23 Nov, 29 Nov, 12 Dec | `2c4d984`, `ee41525`, `c159d08` | −26 for the first version |
| New: poster, Tests folder, combined tests file, appendix file, slides PDF | 20260147S | Final | 29 Dec 10:00 (issue #50) | 30 Dec | Commit in the confirmation comment | +1 day: late |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối (30 December, before this test) |
|---|---|---|
| `gd1-proposal` | Yes | ff4d6312df1e7069197f141bc0418f683d0bd3bf |
| `gd2-dataset-eda` | Yes | e5390305fec8d54e559d1c3b6c42e3b6d190cbcd |
| `gd3-preprocessing` | Yes | 48aeba9dab8d1c25135eedad32e75baaecf4ee60 |
| `gd4-baseline-model` | Yes | d6f68623ebaf01ab5b93110acc65f42d66411e1a |
| `gd5-proposed-model` | Yes | ce4194a95cef65c80c5f2888933c468ccdb06c93 |
| `gd6-evaluation-xai` | Yes | 4eb2350e57b6c8fcb66caf02564dcb12e984b843 |
| `gd7-ieee-paper` | Yes | c159d08150844668878669c9faa1e453da6c7fd7 |

- Issue báo cáo tuần: 0 / 15 tuần. There is no weekly report Issue on the fork or on the course repository (GitHub API, 30 December).
- Commit đúng quy ước: 100% (21 of 21 commits that touch the team folder on `gd7-ieee-paper`). Lệnh đếm:
  `git log --format=%s origin/gd7-ieee-paper -- submissions/hms_eeg_learning_curves_n42 | awk '{n++} /^[a-z]+(\([^)]+\))?!?: .+/{k++} END{print k, n}'`
- Commit theo thành viên (`git shortlog -sn origin/gd7-ieee-paper -- submissions/hms_eeg_learning_curves_n42`): 20260147S (`charleshusson75-cell`): 21.
- Weaknesses: the commits of `gd1`–`gd4` are all dated 31 October 2026, when the repository was set up for the midterm after the work (README, "Branches"), so the history does not show the order of that work. The M3 and M4 code was committed on 19 November together with its results.

### C3. Vai trò và đóng góp

| Vai trò | MSSV | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Project lead and ML architect | 20260147S | Question, protocol, 10-fold design, choice of models and comparisons | Topic approval of 21 September; `docs/ai_disclosure_log.md` | No |
| Data and preprocessing | 20260147S | EDA, `src/hms_data.py`, split and `assert`; code drafted by Claude on my instructions | `src/`; KT1 III–IV | No |
| Evaluation | 20260147S | Kaggle runs (I ran every session), metrics, XAI, error analysis; analysis scripts drafted by Claude | `results/final_cv/` | No |
| Documentation | 20260147S | Paper, slides, poster, tests; drafted by Claude, read and corrected by me | `report/`, `slides/`; F | No |

KT1 Table IV gave every part to 20260147S (single-member group). Unchanged. There is no second member to confirm these roles.

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| 1. Behind on M3, one person | Pretrained models never run for the course | M3 = recipe 2, fine-tuning, same-learner LR; stated as a limitation | Paper V-E |
| 2. Few test patients (109) | Fold 0 could not separate several models | 10-fold CV, about 10 times the compute | Paper IV-C; D5 |
| 3. Training and scored windows differ (seizure 15% vs 5%) | LightGBM predicts a seizure share of 0.17 where experts gave 0.05 | Fine-tuning stage on ≥ 10-vote windows, for the CNN only (E3) | Paper IV-D |
| 4. CNN stopping rule | Confirmed | Recipe 2 | `src/models/deep.py:5–19` |
| 5. Kaggle GPU quota | 3 sessions, 17–19 November; 4 CNN runs failed in every session | Pooled over the folds that ran; paired tests on shared folds | `results/final_cv/README.md:23` |

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 21 Sep 2026 | Learning curves across model families | One model on all data | Labels are expensive; the question is which family at which size | Topic approval email; KT1 I |
| 23 Oct 2026 | Protocol v2: one primary window per recording, stratified patient folds, 0.3–75 Hz, 200 Hz | v1 settings | Same signal for every model; N counts recordings | `src/hms_data.py:1–20`, `:42–47`; `docs/ai_disclosure_log.md` |
| 10 Nov 2026 | Patience and length in gradient steps | Epochs | Same optimisation at every N | `src/models/deep.py:5–7` |
| Mid-Nov 2026 | 10 rotating test folds | One fold | 109 test patients too few | Paper IV-C |
| 19 Nov 2026 | Same LR on band power, MiniRocket and both | Compare different learners only | Separates the input from the learner | Paper IV-B |

- Rủi ro còn lại đến Final: the oral check (I must explain code that an AI assistant drafted); the late penalty on this test; the prediction files not shared (A3).

---

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Question, outcome and metric fixed in KT1 before the final runs | KT1 I; KT2 C2 | No written DMP before this test (D2) |
| 2. Thu thập | Nothing collected: public Kaggle data, built from the MGH data of [1] | `docs/datasheet.md` 1, 4 | Period, devices and demographics unknown |
| 3. Xử lý và làm sạch | One primary window per recording; missing samples at the chain median; clip ±1,024 µV; windows that cannot be read dropped | `src/hms_data.py:59–60`, `:80–85`, `:226–229` | Number of dropped windows not saved (D4) |
| 4. Chuẩn hóa | Fixed montage and filters; median/IQR from training windows | A2 | No standard code for the classes (D2.3) |
| 5. Phân tích và tái lập | 560 runs, analysis scripts, tables rebuilt identically | A3 | `preds/` not shared |
| 6. FAIR và chia sẻ | Code, results and datasheet on GitHub; FAIR self-assessment | `docs/datasheet.md`; appendix file | No DOI or version for the derived data |
| 7. Lưu trữ và hủy an toàn | No data in the repository; data read on Kaggle | `README.md` (Data) | Local copies made during the project (`train.csv` downloaded 22 Sep) not inventoried (D2.4) |
| Lớp ngang: quản trị | One person decides; changes recorded in `docs/ai_disclosure_log.md` and in Part 0 | 0.2 | No formal change control |
| Lớp ngang: bảo mật, riêng tư | No signal and no rows of the data in the repository or in this file | `.gitignore` | Local copy on a personal laptop |
| Lớp ngang: pháp lý, đạo đức | Kaggle competition rules accepted; no redistribution; public de-identified data, no ethics review sought | `docs/datasheet.md` 8 | Rules not quoted in the repository |
| Lớp ngang: Data Steward | 20260147S | D2.6 | Same person as the analyst: no independent check |

### D2. DMP rút gọn

1. **Loại dữ liệu.** Raw: `train.csv` (106,801 lines with the header; 106,800 labelled samples, 17,089 recordings, 1,950 patients) and one Parquet file per recording (19 EEG electrodes + EKG, 200 Hz), read on Kaggle. Derived (on Kaggle, not committed): `X.npy` (float16, windows × 2,000 × 16), `F.npy` (160 band-power features), `meta.csv`. Results (committed): one JSON per run (560 runs), CSV tables and PNG figures in `results/final_cv/`. Not committed: `preds/*.npz` (1,191 files, 74 MB); model weights were not saved.
2. **Công cụ, phần mềm, mã nguồn.** Python on Kaggle; torch 2.11.0, lightgbm 4.6.0, tabpfn 2.1.3, scikit-learn 1.6.1 (`requirements.txt`); code in `src/` (MIT licence); Kaggle runner `src/notebooks/hms_curve.ipynb`.
3. **Chuẩn dữ liệu.** Không áp dụng — no clinical standard (EDF, WFDB, SNOMED CT): the competition gives CSV and Parquet with 10–20 electrode names and its own six class labels. Consequence: linking to other EEG datasets (for example TUH, in EDF) needs a manual mapping of channels and classes; the ACNS terminology (Hirsch 2021) is the reference for the class names.
4. **Bảo tồn, kho lưu trữ, thời hạn.** Raw data stay on Kaggle (no version number; `train.csv` SHA-256 `e13cc8c7a040c6db5adfb850ee0c2e605365f7e1b7e34ee231c52717886a7886`). Code and results: GitHub fork, identified by commit SHA; copy on Drive `03_Code`. Public: code, results, datasheet. Not public: raw and derived data (competition rules). After the course: delete the local copy of `train.csv` and any extracted windows; keep only code and results.
5. **Truy cập, tái sử dụng, quyền riêng tư.** Basis: Kaggle competition rules, accepted on the Kaggle account; no DUA. De-identified: `patient_id` and `eeg_id` are pseudonymous integers; no names, dates or demographics ([1], p. e1752). Re-identification risks specific to EEG: a recording could be linked back to the hospital archive through its length and the timing of its labelled windows; the EKG channel and the EEG are personal signals. Measures: no signal and no rows of `train.csv` in the repository or in this file; only aggregate numbers are reported.
6. **Giám sát thực hiện.** Data Steward: 20260147S. Checks: `validate_submission.py` before each push; patient `assert` at every split; `test_ids_hash` in every result file; the datasheet (`docs/datasheet.md`). No periodic Issue checklist (C2).

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol | KT1 (Sections I, IV); paper Section III; `src/README.md` |
| DMP | D2 above; `docs/datasheet.md` |
| CRF / bảng biến | `meta.csv`, written by `src/hms_data.py:221–225` (one row per window); dictionary below |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|---|---|---|
| `eeg_id` | Recording | int | – | Pseudonymous ID | Yes | `train.csv` `eeg_id` | 0 |
| `eeg_sub_id` | Labelled sample within the recording | int | – | 0 to 742 | Yes | `train.csv` `eeg_sub_id` | 0 |
| `eeg_label_offset_seconds` | Start of the 50 s sample in the recording | float | s | ≥ 0 | Yes | `train.csv` | 0 |
| `patient_id` | Patient; folds only, never an input | int | – | Pseudonymous ID, 1,950 values | Yes | `train.csv` `patient_id` | 0 |
| `seizure_vote` … `other_vote` | Expert votes per class | int | votes | ≥ 0 | No (outcome) | `train.csv` | 0 |
| `total_votes` | Sum of the six vote columns; ≥ 10 = primary test set | int | votes | 1 to 28, median 3 | No (outcome) | Derived, `src/hms_data.py:223` | 0 |
| `expert_consensus` | Majority class | str | – | Seizure, LPD, GPD, LRDA, GRDA, Other | No (outcome) | `train.csv` | 0 |
| `is_primary` | The one window per recording used for training | bool | – | True / False | Yes | Derived, `src/hms_data.py:59–60` | 0 |
| `missing_frac` | Share of missing samples in the window | float | – | 0 to 1 | Yes | Derived, `src/hms_data.py:224` | 0 (0.141% of samples missing; 3.3% of windows with a missing electrode, KT1 III-D) |
| Signal | 16 bipolar chains × 2,000 samples (10 s at 200 Hz) | float16 | µV | −1,024 to 1,024 after clipping | Yes | Parquet, 19 electrodes | Missing samples at the chain median |
| Band-power features | log10 absolute and relative power, 5 bands (0.5–4, 4–8, 8–13, 13–30, 30–45 Hz) × 16 chains | float | log10 µV², share | 160 values | Yes | Derived, `src/hms_data.py:36–39`, `:104–110` | 0 |

### D4. Truy vết nguồn gốc

- Sơ đồ luồng số lượng (n bệnh nhân / n mẫu):

```mermaid
flowchart TD
  A[train.csv: 106,800 samples, 17,089 recordings, 1,950 patients] --> B[One primary window per recording: 17,089 windows]
  B --> C1[KT1 folds: train pool 13,671 windows / 1,562 patients; val 1,709 / 194; test 1,709 / 194]
  B --> C2[KT2 = final fold 0: train pool 14,215 recordings / 1,564 patients; test >= 10 votes 1,484 windows / 109 patients]
  B --> D[Final: 10 folds, train pools 13,198 to 14,215 recordings]
  D --> E[Test windows pooled: 27,807, primary + extra non-overlapping]
  E --> F[Primary metric: 16,255 windows with >= 10 votes, 1,053 patients]
  E --> G[Clinical metrics: 14,793 windows, 947 patients, 9 folds]
```

  Match with KT1 EDA: the 17,089 recordings and 1,950 patients match (KT1 III-B; Table III: 13,671 + 1,709 + 1,709).
  The training pool differs from KT1 because protocol v2 assigned the folds again, stratified on the class
  (0.2 no. 4, 6). The number of recordings dropped by the v2 preparation (unreadable primary window,
  `src/hms_data.py:226–229`) was printed on Kaggle but not saved: a gap.
- Phiên bản + checksum (so với KT2 C1): unchanged. `train.csv` SHA-256 `e13cc8c7a040c6db5adfb850ee0c2e605365f7e1b7e34ee231c52717886a7886`; Parquet files not checksummed. Fold 0 test windows: `test_ids_hash` `b96aae4165ee` in the fold-0 result files.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| One primary window per recording for training | 106,800 → 17,089 (89,711 pairs of overlapping windows, KT1 III-D) | `src/hms_data.py:59–60` | Near-duplicates; N counts recordings |
| Extra non-overlapping windows added to the test folds | 27,807 pooled test windows instead of one per recording | `src/hms_data.py:1–20` | More windows to score, not extra labels |
| Missing samples at the chain median | 3.3% of windows (KT1 III-D) | `src/hms_data.py:80–84` | Keep the window |
| Clip at ±1,024 µV | Not counted; 1,092 windows (6.4%) have a channel SD > 200 µV (KT1 III-D) | `src/hms_data.py:45`, `:85` | Limit artefacts |
| Unreadable window dropped; recording dropped if its primary window fails | Not saved (gap) | `src/hms_data.py:226–229` | Cannot be processed |
| Primary test set = ≥ 10 votes | 16,255 of 27,807 pooled test windows | `src/hms_data.py:48` | Reliable labels |
| Labels merged or recoded | Không áp dụng — the six classes are kept | – | – |

### D5. Lỗi thượng nguồn

- Lỗi: the single frozen test fold was too small and too uneven to compare models. In KT1 the folds balanced window counts but not classes (LPD 13.5% in training vs 21.9% in test, KT1 Table III); in KT2, 5 patients held 35% of the ≥ 10-vote test windows and one patient (155 windows) decided the CNN vs LightGBM comparison (KT2 B1, B5).
- Phát hiện ở đâu, khi nào: while writing KT2 (10 November 2026), from the paired intervals in `results/figures/paired_pooled.csv`.
- Gốc ở giai đoạn: 1, planning: the split was designed in KT1 without checking the number of test patients for the primary metric.
- Chi phí sửa: 10 rotating test folds, about 10 times the compute: 3 Kaggle GPU sessions (17–19 November), 560 runs, commits of 19 November (`82957fe`, `dee6615`, `4eb2350`, `2c4d984`); every KT2 number was replaced (0.2 no. 2, 3).
- Mục DMP lẽ ra đã chặn: D2.1 (data types and sample counts), had it required the number of test patients and the share of the largest patients before the first runs.

---

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

Primary metric chosen in KT1 I-B: KL divergence (lower is better), here on the ≥ 10-vote windows.

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (KL, 95% CI) | Hạn chế |
|---|---|---|---|---|
| Which family is best with few labels? | Gap 2 | 8 models at N = 100, 10 folds | LR on band power 0.906; vs LightGBM −0.040 [−0.082, −0.004]; baseline 1.054 | One dataset |
| From how many recordings does a deep model win? | Gaps 1, 2 | Same at N = 300 to all | Fine-tuned CNN from 10,000: 0.566 vs 0.685, −0.119 [−0.161, −0.080], 10 of 10 folds | Its lead depends on fine-tuning the feature models did not get |
| Does one test fold suffice? | Gap 1 | Fold 0 vs 10 folds | Fold spread 0.45–0.66 vs seed SD 0.03; one fold-0 result did not replicate | Seeds measured on fold 0 only |
| Input or learner? | G4 | Same LR on band power vs MiniRocket | Band power better at 100 (−0.054), worse from 1,000 (+0.05 to +0.13) | One learner |
| Is label quality tied to the class? | Gap 3 | KL by number of votes | Windows with 3–5 votes hardest (KL 1.34) | Votes are not a quality score |
| Usable for seizure screening? | KT1 I-B | Clinical metrics, all recordings | Seizure AUC 0.835, but sensitivity 0.29 at the most likely class | No threshold analysis |

- Kết quả có trả lời câu hỏi lâm sàng ở KT1 không: yes for the study question (which family at which training size) on this dataset; no for screening: no model is shown to be usable for seizure detection.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | High | High | Unchanged: one hospital, selected segments, no external validation | Paper V-E |
| Biến dự báo | Low | Low | Same preprocessing for every window; statistics from training windows | `src/hms_data.py:306–312` |
| Kết cục | Low to unclear | Low | Expert votes, same definition for all; ≥ 10-vote primary set; results by vote count | Paper IV-E |
| Phân tích | High | Low | 10-fold CV (1,053 test patients), LR baseline, calibration with CI, choices on validation only. Still no correction for multiple comparisons | Paper III-C, Table III, Fig. 6 |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Unequal training method: only the CNN got the fine-tuning stage on ≥ 10-vote windows; without it the CNN only ties the best feature model | Paper Table II (CNN 0.690 vs CNN + ft 0.566 at 10,000; LR MiniRocket + band 0.685) | "Deep wins from 10,000" partly measures the training method | No: needs the same stage for the feature models and new runs |
| 2 | Seizure decision: sensitivity 0.29 at the most likely class; the KT1 metric at a fixed specificity not computed | Paper Table III | Not usable for screening as is | Possible from the prediction files (threshold on validation patients); not done for the course |
| 3 | Planned pretrained models missing; no external data | Paper V-E | G4 (does pretraining help with few labels?) not answered | No |

---

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Claude (Anthropic), through Claude Code | Most of the code, the analysis scripts and the texts of the project (KT1 text, paper, slides, poster, KT2, KT3, README), drafted on my instructions; full log in `docs/ai_disclosure_log.md` | I chose the question and the design, ran every Kaggle session and read the outputs. Numbers come from files in `results/`. Several wrong claims were caught and corrected (0.2 no. 1) |
| Claude, through Claude Code | This file: structure, tables, the checks of A3, B1 and B5, the Git and GitHub counts of C2 | Each number was taken from a file or a command output named in the table. I read the file before it was pushed |
