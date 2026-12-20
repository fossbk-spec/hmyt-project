# Literature matrix: fundus image quality assessment (10 papers)

Source: the team's literature-review sheet (M1), updated December 2026. "Best result" is as reported by each paper under its own protocol. These numbers are **not** directly comparable with ours: none of these papers asserts a patient-level split on EyeQ.

| # | Paper | Dataset (images) | Method | Best result | XAI | Limitation | Role | DOI |
|---|---|---|---|---|---|---|---|---|
| 1 | Coyner et al., 2019 | RetCam infant, 6,139 | Deep CNN (Inception-V3) | AUC 0.965; ρ = 0.90 | No | RetCam/ROP only; large domain gap; no other device tested | Context | 10.1016/j.oret.2019.01.015 |
| 2 | Fu et al., 2019 (MCF-Net) | EyeQ, 28,792 (3-class) | Multi-colour-space fusion (RGB+HSV+Lab); ResNet18/50, DenseNet121 backbones | DenseNet121-MCF: Acc 0.918, F 0.855; ResNet18: F 0.809 (RGB) → 0.829 (MCF) | No | "Usable" class ambiguous; no XAI | Dataset; E6 idea | 10.1007/978-3-030-32239-7_6 |
| 3 | Pérez et al., 2020 | Kaggle DR, 35,126 / 53,576 | MFQ-Net (lightweight CNN, ~607K params) | Acc 0.912 / AUC 0.911 (2-class) | No | 3-class accuracy lower than large models; no end-to-end mobile test | Include | 10.1117/12.2547126 |
| 4 | Shi et al., 2022 (ARIA) | 2,434 + external 356 (Topcon) | ResNet50 + Glmnet + RF/SVM | External Se 100%, Spec 99.4%, AUC 0.997 | No | Small, single hospital (2 Topcon cameras); no heatmap | Include | 10.1038/s41598-022-13919-2 |
| 5 | Abramovich et al., 2023 (FundusQ-Net) | ~90k (6 sets); DRIMDB 194 | Inception-V3 regression (score 1–10) | MAE 0.61, R² 0.87; DRIMDB Acc 99.0% | Yes (Grad-CAM/CAM) | DRIMDB small and binary vs a 1–10 scale; no code; fails on very dark images | Include | 10.1016/j.cmpb.2023.107522 |
| 6 | Guo et al., 2024 | ~55,931 (internal + EyeQ/DRIMDB/IDRiD/MESSIDOR) | Swin-UNet, multi-task (3 criteria) | Internal Acc 88.15%; EyeQ Acc 86.63% | Yes (criteria + pseudo-mask) | Subjective "clarity" label; unstable on very poor images | Include | 10.1177/20552076231207582 |
| 7 | Khalid et al., 2024 (FGR-Net) | EyePACS 2-class + EyeQ 3-class + HUSJR | Autoencoder (VGG16) + classifier | EyeQ 3-class: Acc 0.895, F1 0.878 | Yes (Grad-CAM, saliency, occlusion) | ~5% drop under noise; occlusion slow (>3 s/img); no patient-level split stated | **Our baseline** | 10.1016/j.eswa.2023.121644 |
| 8 | Khalid et al., 2024 (VISTA) | EyeQ 26,000 at 1280×1280 | VGG16 autoencoder, full resolution | Acc 0.907, F1 0.887 (3-class) | Yes (Grad-CAM, RISE, concept whitening) | Post-hoc XAI very costly (RISE ~100× Grad-CAM); heavy | Include | 10.1007/s00521-024-10174-6 |
| 9 | Oh et al., 2025 | SNUH UWF, 4,749 images / 2,124 patients | EfficientNet-B3 (4 criteria) | Overall κ = 0.783 (clinicians 0.60–0.67) | Partial (criteria, no heatmap) | Single centre, single Optos device | Context | 10.1136/bmjopen-2025-100058 |
| 10 | Wang et al., 2025 | RetCam 13,372 (11,900 internal + 1,472 external) | DLIF-QFS, cascaded Inception-V3 | Internal AUC ~0.87–0.90; external drop | Yes (operation feedback) | Not multi-label; external only in China; domain shift | Context | 10.1038/s41598-025-10859-5 |

## Research gaps and how this project addresses them

| Gap | What the literature misses | How N03 addresses it |
|---|---|---|
| G1. Leakage-prone validation | Most papers state no patient-level split, so images of one patient can fall in both train and test | Patient-level split with a run-time zero-leakage assert. The honest baseline macro-F1 is 0.812, versus 0.878 reported for FGR-Net |
| G2. No calibration | Scores are rarely calibrated, yet a gate acts on probability thresholds | Temperature scaling: ECE 0.0297 → 0.0114, labels unchanged |
| G3. No safety-oriented decision rule | No mechanism tuned to stop ungradable images | Asymmetric Reject threshold τ = 0.37, chosen on validation: Reject leakage 1,052 → 699 (−34%), Reject sensitivity 0.673 → 0.783 |
| G4. No public external test; no safety metric | Tuned for accuracy/F1 only | DRIMDB external test, Reject sensitivity as the primary metric, Grad-CAM error analysis, interpretable logistic-regression baseline (E7) |
