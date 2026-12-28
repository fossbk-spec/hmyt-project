# N03: Automated Fundus Image Quality Assessment on EyeQ

**Course:** ET4248 Machine Learning in Healthcare, HUST
**Topic:** 2.7 Fundus image quality assessment (Good / Usable / Reject), slug `iqa_fundus`
**Team:** nhom03 (20233761, 20233768, 20233774)

The model is a **quality gate** that runs before an automated diagnostic model and must stop ungradable (Reject) fundus photographs. We reproduce FGR-Net on EyeQ with a **patient-level, zero-leakage split**, calibrate it, and reduce *Reject leakage* (ungradable images accepted as gradable) with a validation-chosen asymmetric threshold.

## Main results (EyeQ official test set: 16,249 images, 3,220 Reject)

| Model | Macro-F1 | Reject sens. | Reject leak | Usable blocked |
|---|---:|---:|---:|---:|
| FGR-Net, E1 baseline (argmax) | 0.812 | 0.673 | 1,052 | 268 |
| **FGR-Net + T + τ (E5a, main result; τ = 0.37 chosen on validation)** | **0.818** | **0.783** | **699 (−34 %)** | 570 |
| E7 logistic regression, 26 hand-crafted features + T + τ (τ = 0.52) | 0.822 | 0.793 | 667 | 567 |
| E6-A1 ResNet18 + HSV/Lab + high-pass, argmax (*supplementary, 1 seed*) | 0.877 | 0.869 | 423 | 324 |

- **Calibration (E2):** T = 0.831; ECE 0.0297 → 0.0114.
- **External test (E4, DRIMDB):** AUC 0.663; ECE 0.266. Calibration does not transfer to a new camera.
- **E7 is a sobering control.** Through the same gate, the logistic regression is not significantly different from FGR-Net (paired bootstrap). The value of this work is the protocol (leakage-free split, calibration, threshold chosen on validation), not the FGR-Net architecture.
- **E6 is supplementary.** It is one training run per model. The RGB-only control R0 shows that most of the gain comes from the pretrained backbone. The high-pass branch adds a significant further 105 fewer leaked images versus R0. Cross-attention is inconclusive. E6 does not replace the main model.

## Repository map (submission folder `iqa_eyeq_nhom03/`)

| Folder | Contents |
|---|---|
| `report/` | IEEE report (LaTeX source + PDF) and the TRIPOD+AI checklist |
| `slides/` | Final slide deck (with speaker notes) |
| `src/03_Code/` | Colab notebooks E1–E7 (run in order E1 → E2 → …) and the JSON/CSV results behind every number in the report (see `README_results.md`) |
| `src/04_Dataset/` | Data link file and the datasheet for EyeQ/DRIMDB |
| `docs/` | AI disclosure log |
| `report/N03_Literature_Matrix.md` | Literature matrix (10 papers) and research gaps |
| `requirements.txt` | Pinned package versions |

### Experiments

| Code | Experiment | Notebook |
|---|---|---|
| E1 | Leakage-free FGR-Net baseline | `Milestone3_E1_FGRNet_Reproduce.ipynb` |
| E2 | Temperature scaling | `Milestone3_E2_Calibration.ipynb` |
| E3 | Selective prediction (abstain when uncertain) | `Milestone3_E3_RejectOption.ipynb` |
| E4 | External validation on DRIMDB | `Milestone3_E4_DRIMDB_External.ipynb` |
| E5a | Asymmetric Reject threshold. τ is chosen on validation; the test sweep notebook is illustrative only. | `Milestone3_E5a_*` |
| E5b | Focal-loss retraining (negative result) | `Milestone3_E5b_FocalReject.ipynb` |
| E6 | Multi-colour-space + high-pass + cross-attention, with R0 control (supplementary) | `Milestone3_E6_MultiColorSpace_XAttn.ipynb`, `E6_cell12c_vs_R0.py` |
| E7 | Logistic-regression baseline on 26 quality features | `Milestone3_E7_LogReg_Baseline.ipynb` |

## Data (not stored here)

- **EyeQ** (28,792 images): labels and split from https://github.com/HzFu/EyeQ; images from EyePACS (Kaggle *Diabetic Retinopathy Detection*). Non-commercial use only. See `src/04_Dataset/`.
- **DRIMDB** (external test): see `EyeQ_dataset_link.txt`.
- The notebooks expect `eyeq_512.zip` and `eyeq_labels.csv` in `MyDrive/eyeq_dataset/` on Google Drive.

## How to reproduce

**Hardware:** Google Colab with a GPU.
- E1, E5b and E6 need a GPU. E6 takes about 30–45 min per configuration on an A100.
- E2–E5a and E7 need only a few minutes each. E7 can run on CPU.

**1. Get the data** (not stored in this repo; see `src/04_Dataset/EyeQ_dataset_link.txt`):
- EyeQ labels: https://github.com/HzFu/EyeQ
- Images: Kaggle *Diabetic Retinopathy Detection* (EyePACS)

Put `eyeq_512.zip` (images resized to 512×512) and `eyeq_labels.csv` in `MyDrive/eyeq_dataset/` on Google Drive.

**2. Install the environment** (Colab already has most packages):

```bash
pip install -r requirements.txt
```

**3. Run the notebooks in order** in Colab. Open each file in `src/03_Code/` and choose *Runtime → Run all*:

```text
Milestone3_E1_FGRNet_Reproduce.ipynb   # baseline, patient-level split (seed 42), saves checkpoint
Milestone3_E2_Calibration.ipynb        # temperature scaling, saves val/test logits used by E5a/E6/E7
Milestone3_E3_RejectOption.ipynb       # selective prediction
Milestone3_E4_DRIMDB_External.ipynb    # external test (needs kaggle.json in the working directory)
Milestone3_E5a_Threshold_test_sweep_illustrative.ipynb  # tau sweep (illustrative); main result: tau = 0.37 chosen on validation, see e5a_tau037_val_selected.json
Milestone3_E5b_FocalReject.ipynb       # focal-loss ablation
Milestone3_E6_MultiColorSpace_XAttn.ipynb  # supplementary ablation (A0–A3, R0)
Milestone3_E7_LogReg_Baseline.ipynb    # logistic-regression baseline
```

Each notebook mounts Google Drive in its first cell and writes its results to `MyDrive/eyeq_dataset/milestone3_eX/`. The result files in `src/03_Code/` are copies of those outputs. The split is deterministic, and every notebook asserts that train, validation and test share no patient.

**Known limits:**
- The notebooks depend on Colab and Google Drive, so there is no single command for the whole pipeline.
- E1–E4 are stored without cell outputs. Their outputs are in `e1–e4_results.json`.

## Reporting

- TRIPOD+AI checklist: `report/N03_TRIPOD-AI_Checklist.md`
- Datasheet: `src/04_Dataset/N03_Datasheet_EyeQ.md`
- AI-use disclosure: an AI assistant helped scaffold code and draft text. All numbers come from the team's runs and are stored in `src/03_Code/`.

**Never commit** `kaggle.json`, API keys or `.env` files. `.gitignore` blocks them, together with data, checkpoints and arrays larger than 10 MB.
