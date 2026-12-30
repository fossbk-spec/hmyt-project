# Respiratory sound classification on ICBHI 2017: device generalization (team06, class 176060, group N06)

Four-class classification of annotated respiratory cycles (Normal / Crackle / Wheeze / Both) with five model families
(Logistic Regression, SVM-RBF, Random Forest on a 90-d hand-crafted vector; CNN and CRNN on log-Mel), evaluated on the
**official 60/40 split** and with **leave-one-device-out (LODO)** folds (4 devices, patient-disjoint training).

Members (student ID): 20233986, 20233952. Instructors: Hoang Quang Huy, Tran Anh Vu (HUST, ET4248).

## Layout

| Path | Content |
|---|---|
| `src/icbhi_train.py` | Pipeline: loading, preprocessing, features (cached), folds, patient-disjoint asserts, 5 models, metrics, `--summary` |
| `src/run_official_disjoint.py` | Official split with patients 156/218 removed from training |
| `src/run_all.sh` | One command for every experiment |
| `src/make_figures.py` | Figures from `results.csv` |
| `src/icbhi_deep_eda.py` | EDA |
| `src/make_synthetic_data.py` | Fake data for a smoke test (no scientific meaning) |
| `results/runs_team06_v2/results.csv` | Final results (seed 0) |
| `results/runs_team06/results.csv` | Earlier run, source of the preprocessing ablations (band-pass, peak norm, COPD-only) |
| `report/` | Paper, report, appendix; `report/bai_kiem_tra/` progress tests |
| `docs/ai_disclosure_log.md` | AI use log |

## Environment

Python 3.13 (tested), `pip install -r requirements.txt`; full freeze in `requirements-lock.txt`.
The reported CNN/CRNN numbers were produced on Google Colab with its preinstalled PyTorch, whose version was not recorded.

## Data

ICBHI 2017 Respiratory Sound Database, Kaggle copy v2 (https://www.kaggle.com/datasets/vbookshelf/respiratory-sound-database), plus the official split file
`ICBHI_challenge_train_test.txt` from `bhichallenge.med.auth.gr`. Licence: not specified by the host (Kaggle API: `unknown`).
Do not commit audio files.

## Reproduce

```bash
bash src/run_all.sh <DATA_DIR> runs_repro
# classical models only (no GPU, no torch):
MODELS=logreg,svm,rf bash src/run_all.sh <DATA_DIR> runs_repro
```

Smoke test without the real data (proves the code runs, nothing else):

```bash
python src/make_synthetic_data.py synth
bash src/run_all.sh synth runs_smoke
```

## Result files (SHA-256)

| File | SHA-256 |
|---|---|
| `results/runs_team06_v2/results.csv` | `742600dea7de8b117572ce52c3659a038a5b9dfe7aa726985751534ac1143396` |
| `results/runs_team06/results.csv` | `fce1c20117b94ba630e05a64b885764661fcbcbc0834fe1214e8cec8c6606ebe` |

The results of the 3.5 s segment ablation (`runs_team06_dur35`) are not in the repository yet.

## Contributions (CRediT)

| MSSV | CRediT roles |
|---|---|
| 20233986 | Investigation (literature review, research gaps), Writing – original draft |
| 20233952 | Software, Investigation (model training) |

## Limitations

- One seed, no hyper-parameter tuning; bootstrap CIs resample test patients only.
- Device is confounded with patient cohort (all AKGC417L and Litt3200 patients are COPD).
- Official split shares patients 156 and 218 between train and test.
- Cycle boundaries are manual annotations. GPU training is not bit-reproducible.
- No XAI yet; probabilities are poorly calibrated and must not be read as risks.
- Not for clinical use.

## Security

Never put a Kaggle token or any credential in code, notebooks or commits.
