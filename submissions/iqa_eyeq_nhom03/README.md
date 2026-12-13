# N03 — Automated Fundus Image Quality Assessment (EyeQ)

**Topic:** 2.7 — Fundus IQA on EyeQ
**Team:** nhom03 — 20233761, 20233768, 20233774

## Folder contents
- `report/` — IEEE report (.docx, .pdf, .tex)
- `slides/` — final defense slides (.pptx)
- `src/` — notebooks E1–E5 + result JSONs

## Large data (not in repo, >10MB)
- EyeQ dataset: [dán link Drive/Kaggle tại đây]
- Colab notebooks (runnable): [dán link Colab tại đây]

## How to reproduce
Pipeline: E1 leakage-free FGR-Net baseline → E2 temperature calibration →
E3 selective prediction → E4 external validation (DRIMDB) →
E5a asymmetric Reject threshold (proposed) / E5b focal-loss ablation.
Data split is patient-level (zero-leakage); numbers trace to src/*.json.
