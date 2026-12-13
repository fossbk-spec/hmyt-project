# N03 — Automated Fundus Image Quality Assessment (EyeQ)

**Topic:** 2.7 — Fundus IQA on EyeQ  
**Team:** nhom03 — 20233761, 20233768, 20233774

## Folder map (Drive §1  ↔  GitHub)
| Drive folder | GitHub folder | Contents |
|---|---|---|
| 01_Slide | slides/ | Final defense deck (.pptx) |
| 02_Report | report/ | IEEE report (.tex, .pdf; export .docx on Overleaf) |
| 03_Code | src/ | Notebooks E1–E5 + result JSONs |
| 04_Dataset | (link in README) | EyeQ download link |
| 05_Reference_papers | (Drive only) | 10 cited papers [01]–[10] |

## Large data (not stored here, >10MB)
- EyeQ dataset (28,792 images): https://github.com/HzFu/EyeQ  (derived from EyePACS)
- DRIMDB (external test): https://www.kaggle.com/datasets/subhajournal/drimdb-diabetic-retinopathy-images-database
- Colab notebooks (runnable): [dán link Colab tại đây]

## How to reproduce
Pipeline: E1 leakage-free FGR-Net baseline → E2 temperature calibration →
E3 selective prediction → E4 external validation (DRIMDB) →
E5a asymmetric Reject threshold (proposed) / E5b focal-loss ablation.
Patient-level (zero-leakage) split; all numbers trace to src/*.json.
