# Diabetic Retinopathy Risk Classification Using SLO and OCT Imaging: Controlled Reproduction, Fairness Evaluation on Harvard-FairVision, and OLIVES Auditing
)
- **Topic Slug:** `classification_the_risk_of_diabetic_retinopathy_using_oct_images`
- **Team Code:** `nhom14`
- **Team Members (Student IDs):** `202414858`, `202414861`, `202414864`

---

## 1. Overview & Key Contributions

Automated deep learning screening for vision-threatening diabetic retinopathy (VTDR) requires rigorous evaluation of both diagnostic accuracy and demographic fairness. However, published ophthalmic benchmarks frequently suffer from undisclosed preprocessing pipelines, single-seed evaluation without hypothesis testing, and clinical trial label confounding.

This project conducts a **controlled reproduction and statistical audit** across two public ophthalmic datasets (**Harvard-FairVision** and **OLIVES**), isolating individual architectural, preprocessing, and fairness factors across 3 to 5 random seeds:

1. **Input Normalization Alignment on 2D SLO (`ViT-B/16`):** Identified and quantified an input normalization mismatch when applying standard ImageNet mean/std to `augreg2` weights (which expect $\mu = \sigma = 0.5$). Fixing normalization improves test AUC by **+1.94 percentage points** across 6/6 paired runs ($F = 19.8, p = 0.002$) and brings supervised ImageNet initialization ($82.61 \pm 1.30\%$) on par with self-supervised MAE ($83.10 \pm 0.57\%, p = 0.40$).
2. **3D OCT Volumetric Modeling & Subgroup Fairness (`r3d_18` + FIS):** Kinetics-400 pretraining achieves **$94.98 \pm 0.23\%$** test AUC on FairVision-DR (+2.76 points over the reference benchmark, accounting for ~62% of the gain over training from scratch). Implementing **Fair Identity Scaling (FIS, $c = 0.5$)** lifts racial ES-AUC by **+2.01 points** ($89.62\%$) and significantly improves AUC on the underserved Black subgroup (+1.81 points, 95% CI `[+0.62, +3.33]`), while late multimodal fusion (`FIS + SLO stacking`) reaches **$95.64 \pm 0.16\%$** AUC.
3. **Clinical Confounding & Biomarker Audit on OLIVES:** Under 5-fold **patient-grouped cross-validation**, `ResNet-18` achieves **$0.897 \pm 0.003$** mean AUROC across 5 retinal biomarkers (`DRT/ME`, `IRF`, `FAVF`, `IR HRF`, `PAVF`), outperforming metadata-only baselines by **+13.1 to +33.5 AUROC points**. Conversely, binary DR vs. DME classification is heavily confounded by clinical trial inclusion criteria (`CST > 320 µm` exclusion in PRIME), where clinical metadata (`BCVA + CST`) alone reaches $98.6\%$ AUC at baseline visits.

---

## 2. Datasets & Leakage Prevention

All experiments use strictly de-identified, publicly available datasets. Raw imaging files and model checkpoints (>10 MB) are excluded from this repository and can be obtained from their official sources:

- **Harvard-FairVision (DR Subset):** 10,000 subjects (one paired 2D SLO fundus scan $200\times200$ and 3D OCT volume $128\times200\times200$ per patient; license `CC BY-NC-ND 4.0`). Uses the official subject-level split: **6,000 train / 1,000 validation / 3,000 test** (261 VTDR positive cases, $8.7\%$).
  - Official Repository: [Harvard-Ophthalmology-AI-Lab/FairVision](https://github.com/Harvard-Ophthalmology-AI-Lab/FairVision)
- **OLIVES Dataset:** 87 patients, 96 eyes from the PRIME (DR) and TREX-DME (DME) clinical trials, comprising **9,408 biomarker-annotated OCT B-scans** ($504\times496$, 49 slices $\times$ 2 visits) alongside clinical covariates (`BCVA`, `CST`).
  - Official Repository: [olivesgatech/OLIVES_Dataset](https://github.com/olivesgatech/OLIVES_Dataset)

### Leakage Control Gates
- **Strict Validation Selection:** Best checkpoints and operating thresholds (maximizing Youden's $J = Se + Sp - 1$) are selected exclusively on the validation set; the test set is touched only once for final reporting.
- **Patient-Level Grouping:** On OLIVES, 5-fold cross-validation is grouped by **Patient ID** so bilateral eyes from the same patient never leak across folds (an eye-level split artificially inflates volume AUC by $+0.9$ to $+1.5$ points).
- **Per-Instance Normalization:** Min-max intensity scaling is computed per image/volume independently without extracting statistics from the test set.

---

## 3. Methodology & Experimental Pipeline

- **Preprocessing & Augmentation:**
  - **2D SLO:** Per-image min-max scaling to $[0, 1]$, bilinear resize to $224\times224$, replicated to 3 channels, normalized via $\mu=\sigma=0.5$ (for `augreg2`) or ImageNet stats. Anatomy-preserving random brightness scaling $u \sim \mathcal{U}(0.9, 1.1)$ during training (horizontal/vertical flips are excluded to preserve optic disc laterality and retinal layer order).
  - **3D OCT:** Per-volume min-max scaling to $[0, 1]$, trilinear resampling to $64\times128\times128$ (1 channel), and random brightness scaling $\mathcal{U}(0.9, 1.1)$.
  - **OLIVES B-scans:** Resized to $224\times224$, normalized via $(x/255 - 0.449)/0.226$, with horizontal shifts $\le 8\text{ px}$ and brightness scaling.
- **Model Branches & Training Setup:**
  - **SLO 2D (`ViT-B/16`, ~86M params):** Self-supervised `MAE` vs. supervised `ImageNet-21k/1k (augreg2)`, AdamW (`wd=0.01`), OneCycleLR ($\eta_{\max}=1.25\times10^{-4}$, 2-epoch warmup, layer decay $\gamma=0.55$, drop-path $0.1$), 20 epochs, batch size 64, AMP `fp16`.
  - **OCT 3D (`r3d_18`, 33.15M params, ~30 ms/patient in `fp16`):** 1-channel adapted stem initialized from Kinetics-400 (or random scratch), trained with BCE or **Fair Identity Scaling (FIS)** ($c=0.5$, Wasserstein-1 distance over $K=64$ quantiles using 256-sample racial loss buffers), 5 epochs, batch size 8, $\eta_{\max}=10^{-4}$.
  - **Multimodal Late Fusion:** Validation-standardized logits combined via grid-searched weighted averaging and logistic regression stacking.
  - **OLIVES (`ResNet-18`):** Fine-tuned for binary DR/DME classification and multi-label detection of 5 biomarkers using masked BCE loss, benchmarked against Logistic Regression, MLP, and Histogram Gradient Boosting (HGB) trained solely on metadata (`trial`, `visit`, `slice index`, `CST`, `BCVA`).
- **Statistical & Calibration Evaluation:** 2,000-iteration stratified/clustered bootstrap CIs, paired DeLong tests, paired $t$-tests across seeds, Holm multiple-testing correction, Equity-Scaled AUC (`ES-AUC`), Percentage Standard Deviation (`PSD`), Expected Calibration Error (`ECE`), Brier score, and post-hoc Platt scaling.

---

## 4. Key Experimental Results

### Table 1: FairVision-DR Test Set Performance ($n = 3,000$, Mean $\pm$ SD across Seeds)

| Modality / Model Configuration | Seeds | Test AUC (%) | Racial ES-AUC (%) | Black AUC (%) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **2D SLO** — ViT-B ImageNet (wrong norm, w/ Aug) | 3 | $80.93 \pm 0.82$ | $68.55 \pm 0.46$ | $76.2$ | Mismatched ImageNet mean/std |
| **2D SLO** — ViT-B ImageNet ($\mu=\sigma=0.5$, w/ Aug) | 5 | $82.61 \pm 1.30$ | $68.21 \pm 1.16$ | $76.8$ | **+1.94 AUC** gain after norm fix |
| **2D SLO** — ViT-B MAE (w/ Aug) | 5 | $83.10 \pm 0.57$ | $74.65 \pm 1.70$ | $76.0$ | Higher Asian subgroup AUC ($80.4\%$) |
| **3D OCT** — `r3d_18` From Scratch | 3 | $93.28 \pm 0.21$ | $86.29$ | $88.4$ | Without Kinetics-400 weights |
| **3D OCT** — `r3d_18` Baseline (Kinetics-400) | 3 | $94.98 \pm 0.23$ | $87.61 \pm 0.77$ | $89.2$ | +2.76 AUC over reference paper |
| **3D OCT** — `r3d_18` + FIS ($c = 0.5$) | 3 | $95.35 \pm 0.21$ | $89.62 \pm 0.56$ | **$91.0$** | Black AUC **+1.81** ($p < 0.05$) |
| **Multimodal Fusion** — `3D Baseline + SLO Stacking` | 3 | $95.33 \pm 0.25$ | — | — | Consistent gain ($p_{\text{DeLong}} \le 0.002$) |
| **Multimodal Fusion** — `3D FIS + SLO Stacking` | 3 | **$95.64 \pm 0.16$** | **$90.09$** | — | Best overall diagnostic AUC |

*Calibration Note:* Post-hoc Platt scaling fitted on validation reduces test ECE by 56%–65% (from $0.050 \to 0.018$ for ImageNet SLO and $0.032 \to 0.014$ for MAE SLO).

### Table 2: OLIVES 5-Biomarker Detection & Metadata Audit (5-Fold Patient-Grouped CV, AUROC %)

| Retinal Biomarker | `ResNet-18` Image Ensemble | Metadata-Only (HGB) | Image Gain ($\Delta$ AUROC) | Image + Metadata Stacking |
| :--- | :---: | :---: | :---: | :---: |
| **DRT / ME** | **97.2** `[96.2, 98.0]` | 84.1 | **+13.1** `[+9.8, +16.9]` | 96.7 |
| **Fluid (IRF)** | **95.6** `[94.5, 96.5]` | 78.8 | **+16.9** `[+13.3, +20.5]` | 95.3 |
| **FAVF** | **88.4** `[84.6, 91.5]` | 54.8 | **+33.4** `[+25.5, +40.9]` | 88.0 |
| **IR HRF** | **87.6** `[85.1, 89.8]` | 64.8 | **+22.8** `[+18.8, +26.5]` | 86.5 |
| **PAVF** | **83.6** `[79.2, 87.5]` | 49.7 | **+33.5** `[+24.8, +41.9]` | 80.6 |

---

## 5. Repository Structure & How to Run

### Directory Layout
```text
submissions/classification_the_risk_of_diabetic_retinopathy_using_oct_images_nhom14/
├── submission.json          # topic_id 2.2, group_code nhom14, milestone m4, MSSV
├── README.md
├── requirements.txt         # môi trường phân tích (xem ghi chú về phiên bản trong file)
├── report/
│   ├── do_an_dr_slo_oct_nhom14.docx   # báo cáo đồ án đầy đủ
│   ├── et4248e_n14.pdf                # bài báo định dạng IEEE
│   ├── kiem_tra_lan_2.md              # biên bản kiểm tra lần 2 (kết quả validator + review_project)
│   └── references.bib                 # 36 tài liệu theo danh mục của báo cáo
├── slides/                  # slide bảo vệ (PPTX)
├── results/                 # số liệu đối chiếu với báo cáo (xem results/README.md)
└── src/Code/                # mã phân tích, vá và chạy lại SLO, ghi chú tái lập (src/Code/README.md)
```

### How to Run
Phân tích thống kê (CPU) tính lại số liệu SLO từ các `results_*.zip` (đầu ra gốc, lưu trên Drive của nhóm):
```bash
pip install -r requirements.txt
cd src/Code
sh run_all.sh <thu_muc_chua_results_zip> out      # 01_metrics_per_seed.py + 02_stats_tests.py
python 03_figures.py --results <thu_muc_chua_results_zip> --out out
python 04_verify_results.py                        # đối chiếu TB ± SD trong results/ với từng seed
```
Huấn luyện SLO (Kaggle, GPU T4): xem `src/Code/README.md` (cell1–cell4, `apply_patches.py`, `run_slo.py`).

### Known limitations of this repository
- Mã nền huấn luyện `oct_dr_pipeline_v7/proj/*.py` (train.py, models.py, ...) và các cell chạy OCT 3D / FIS / OLIVES nằm trong dataset Kaggle và notebook của nhóm, **chưa được đưa vào repo này**; `src/Code/README.md` mục 2 mô tả cách lấy.
- Phiên bản thư viện lúc chạy chưa được ghi lại (báo cáo, Chương 5); `requirements.txt` chưa cố định phiên bản.
- Chưa có Grad-CAM; phân tích lỗi ở mức nhóm/ngưỡng, chưa ở mức từng ảnh (báo cáo, Mục 4.6.3 và Chương 5).
