# Bài kiểm tra lần 3 — N18 — thyroid_ultrasound_cross_dataset_augmentation

- Fork nộp bài: https://github.com/trangnguyenthu1002-eng/hmyt-project (kho phát triển mã nguồn thực nghiệm: https://github.com/trangnguyenthu1002-eng/Thyroidxl-, commit mới nhất `8f5ceb7d5210bb0967c81869aea65185b7c2c1b6` (bổ sung phụ lục FAIR/TRIPOD+AI/PROBAST+AI từ nền `215a3bf`)) · Nhánh nộp: gd6-evaluation-xai / gd7-ieee-paper (ghi chú: đồng bộ từ nhánh `main` của `Thyroidxl-`)

- Thành viên (MSSV) và vai trò:

- 202414875 — Data Steward, kiểm toán dữ liệu & manifest, điều phối Hướng 1 (P_base, P_percentile, P_nyul), đối chứng Logistic Regression, viết báo cáo

- 202414879 — Pipeline & Modeling Lead, điều phối Hướng 2 (P_square, P_square + HP20), phân tích hiệu chuẩn (Calibration), Grad-CAM & kiểm toán suy hao resize (224 vs. 384), viết báo cáo & PROBAST-AI.

- SHA nộp KT2: `0138903396eba251116e10eeb4d621bc4c8c2732` · Bản nộp KT1 kèm theo: `report/bai_kiem_tra/kiem_tra_lan_1.pdf` (đồng bộ Google Drive `02 Report/`)

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn (KT1 / KT2) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I (Q1.1) | Người lớn có nhân giáp chụp siêu âm B-mode có xác nhận giải phẫu bệnh (ThyroidXL, 4.093 BN); X = ảnh B-mode/ROI crop; Y = 0 lành / 1 ác; phân loại nhị phân có giám sát | Hoàn thành & mở rộng ngoài miền — Cố định bài toán phân loại oracle bounding-box ROI (+15% ngữ cảnh) trên ThyroidXL (11.635 ảnh, 4.093 BN) và kiểm tra zero-shot trên TN5000 primary (999 ảnh) | docs/01_CLINICAL_QUESTION_TEMPLATE.md (Mục 3); outputs/extracted/thyroidxl_canonical_manifest.csv (11.635 dòng); outputs/extracted/tn5000_canonical_manifest.csv (999 primary) |
| Metric chính + lý do FP/FN | KT1 Phần I (Q1.2); KT2 B1 | KT1: Sensitivity tại Specificity cao + AUROC; KT2: F1 chính + AUC, Acc, Sens, Spec, bootstrap 95% CI, calibration | Đạt (có điều chỉnh metric chính về ROC-AUC) — Báo cáo đầy đủ ROC-AUC (chính, không phụ thuộc ngưỡng/tỷ lệ hiện mắc), kết hợp Sens/Spec/Acc/F1 tại ngưỡng khóa Youden's J trên validation và calibration (ECE, Brier, Log loss) | reports/SCIENTIFIC_METHODS_AND_RESULTS_SUMMARY.md (Tables 1–3); reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md (Tables 3a–3c); reports/CALIBRATION_ALL_RUNS_REPORT.md |
| Gap G1 & G2 (Augmentation bảo toàn độ hồi âm / EAA) | KT1 II.2; KT2 A3 | Đề xuất EAA giữ cố định tỷ lệ hồi âm nhân/nền; so sánh A4 vs A5 | Điều chỉnh phạm vi thực nghiệm — Do TN5000 không có mask phân đoạn (chỉ có bounding box), nhóm không triển khai EAA dựa trên mask mà đánh giá hệ thống tổ hợp augmentation đặc thù siêu âm có kiểm soát (C7_all: hình học ±8°, quang độ biên độ nhỏ c ∈ [0.9925, 1.0075], b ∈ [-2, +2], nhiễu speckle nhân σ=0.005) + ablation 5 nhánh | scripts/data_loading/dataset.py:19-75; reports/FACTORIAL_AUGMENTATION_RESULTS.md; reports/SCIENTIFIC_METHODS_AND_RESULTS_SUMMARY.md (Table 3) |
| Gap G3 (Kiểm soát đa nguồn, caliper, artifact, leakage) | KT1 II.2; KT2 A3 | Chia tách theo bệnh nhân, kiểm toán artifact/caliper, đánh giá ngoài miền TN5000 | Hoàn thành — Kiểm toán toàn tập ThyroidXL (0% chồng lấp bệnh nhân, phát hiện 35 cặp trùng SHA-256) và TN5000 (phát hiện & loại ca 004092 bất nhất XML/JPEG), QC trực quan toàn bộ profile tiền xử lý | reports/DATASET_AUDIT.md; reports/tn5000_data_audit.md; reports/tn5000_image_quality_audit.md; docs/CLAIM_REGISTER.md (C01–C03) |
| Gap G4 (Tách bạch hiệu ứng tiền xử lý & augmentation) | KT2 A3 | Đánh giá từng yếu tố riêng lẻ rồi kết hợp | Hoàn thành (50 runs) — Thiết kế giai thừa 5 họ tiền xử lý (P_base, P_percentile, P_nyul, P_square, P_square + HP20) × 2 chế độ aug (C0_none, C7_all) × 5 seed = 50 mô hình ResNet-18, cộng 5 lượt ablation thành phần | reports/COMPLETE_RESULTS_REPORT_TABLES.md; reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md; reports/CALIBRATION_ALL_RUNS_REPORT.md |
| Baseline đã khai báo | KT1 II.2; KT2 B1 | (1) Handcrafted texture (GLCM) + Logistic Regression; (2) CNN chuẩn (ResNet-18 không augmentation) | Hoàn thành cả hai — Logistic Regression (12 đặc trưng cường độ/GLCM/diện tích, CV 5-fold theo patient_id) đạt AUC 0.7316 (ThyroidXL test) và 0.7644 (TN5000); ResNet-18 P_base + C0_none đạt 0.9197 ± 0.0069 (TXL) và 0.8109 ± 0.0188 (TN5000) | analysis_seed/results_A/final_results_comparison.md; reports/SCIENTIFIC_METHODS_AND_RESULTS_SUMMARY.md (Table 1) |
| Cách chia tập / chống leakage | KT1 Phần IV (Q4.2) | Chia theo patient_id, giữ nguyên test gốc ThyroidXL, chỉ fit tiền xử lý/ngưỡng trên train/val | Hoàn thành — 2.683 train / 671 val / 739 test (4.093 BN, 0% trùng lặp); Nyúl landmarks & pos_weight=2.832831 chỉ fit trên train; ngưỡng Youden's J khóa trên val trước khi mở test & TN5000 | scripts/data_loading/build_canonical_manifests.py:90-195; scripts/preprocessing/fit_nyul_landmarks.py:24-56; scripts/training/train.py:440-532 |
| Giảm nguy cơ PROBAST+AI | KT2 C3 | (1) Mô tả tiêu chí chọn mẫu từng dataset; (2) QC caliper/fit train-only; (3) Xác minh nguồn nhãn TN5000; (4) Chạy đa seed + CI + calibration | Hoàn thành phần lớn (8/8 mục checklist nội bộ) — Đã hoàn thiện Data Audit, QC trực quan, 50 runs đa seed, 10.000-rep patient-clustered 95% CI (ThyroidXL), calibration (ECE/Brier/Log loss/Reliability) và Grad-CAM. Còn mở: paired ΔAUC test và tái hiệu chuẩn hậu nghiệm | docs/02_DATA_AUDIT_TEMPLATE.md; reports/PATIENT_CLUSTERED_INTERNAL_CI_SUMMARY_20261213.md; reports/CALIBRATION_ALL_RUNS_REPORT.md; docs/CLAIM_REGISTER.md (C14) |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với (KT1 / KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
| 1 | Đính chính số liệu mô tả ThyroidXL trên HuggingFace card (11.545 ảnh, 3.275 BN train, tỷ lệ 64,6/35,4%) → số kiểm kê thực tế trên đĩa: 11.635 ảnh (9.541 train + 2.094 test), 4.093 BN (3.354 train + 739 test), tỷ lệ ác tính 26,1% (train/val) và 46,5% (test) | KT1 Phần 0 & Q3.1 (đã gắn cờ [VERIFY]) | Card HuggingFace mâu thuẫn nội bộ; nhóm kiểm toán trực tiếp 100% file trên đĩa bằng script | reports/DATASET_AUDIT.md; docs/02_DATA_AUDIT_TEMPLATE.md (Mục 1.2, 4.4); outputs/extracted/thyroidxl_canonical_manifest.csv |
| 2 | Thay đổi phương pháp đề xuất: bỏ EAA cần mask, bỏ CLAHE/SRAD; chuyển sang đánh giá hệ thống 5 họ pipeline đầu vào (P_base, P_percentile, P_nyul, P_square, P_square + HP20) × C7_all | KT2 A3, B1, B2 | (a) TN5000 không có mask cho EAA; (b) kiểm tra QC cho thấy CLAHE khuếch đại nhiễu speckle (đã loại ở commit bỏ clahe); (c) phát hiện dải đệm đen (padding) của P_base gây học đường tắt nên mở rộng sang P_square và P_square + HP20 | Git log (bỏ clahe, Add preprocessing QC reports, Add complete square Gaussian training and test results); reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md |
| 3 | Thống nhất metric chính là ROC-AUC (bên cạnh Sens/Spec/Acc/F1 tại ngưỡng khóa Youden's J và ECE/Brier) | KT1 Q1.2 (Sens@Spec) & KT2 B1 (F1) | Tỷ lệ ác tính dịch chuyển cực mạnh giữa 3 split (26,1% → 46,5% → 73,1%) khiến F1/PPV/Sens tại ngưỡng khóa bị méo bởi calibration drift; ROC-AUC cho phép đánh giá công bằng năng lực phân biệt độc lập ngưỡng | reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md (Notes L154); reports/CALIBRATION_ALL_RUNS_REPORT.md |
| 4 | Loại ca `004092` khỏi TN5000 primary test (n = 999), giữ phân tích độ nhạy đủ n = 1.000 | KT2 B1, B5 (đang chờ chốt) | Ca 004092 có bất nhất kích thước XML (677×432) vs JPEG (718×500); loại khỏi primary giúp tránh crop sai tọa độ, đồng thời chứng minh kết quả n=999 và n=1.000 gần như đồng nhất | scripts/data_loading/build_canonical_manifests.py:295-300; reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md (Table S1) |
| 5 | Đính chính biến gây nhiễu kỹ thuật (`batch_size`) giữa Hướng 1 (batch_size=32, max 50 epoch) và Hướng 2 (batch_size=16, early stopping patience 8) | KT2 B2 (dự kiến dùng chung 1 recipe) | Hướng 2 chạy trên GPU RTX 3050 Laptop với batch_size=16 và early stopping; nhóm ghi nhận tường minh đây là biến gây nhiễu và không quy kết toàn bộ chênh lệch giữa Hướng 1 & 2 cho riêng hình học crop | reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md (Table 2); docs/CLAIM_REGISTER.md (C09) |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  A[Dữ liệu gốc: ThyroidXL 11,635 + TN5000_forReview.zip 5,000] --> B[Audit & Canonical Manifests\nTách 4,093 BN ThyroidXL 0% overlap\nGắn cờ 35 dup & loại 004092]
  B --> C[Tiền xử lý & Fit Train-Only\nNyul landmarks + pos_weight=2.833\n5 profiles: P_base, P_perc, P_nyul, P_sq, P_sq+HP20]
  C --> D[Baseline tuyến tính\nLogistic Regression 12 đặc trưng\n5-fold StratifiedGroupKFold]
  C --> E[ResNet-18 ImageNet\n10 cấu hình x 5 seeds = 50 runs\nC0_none vs C7_all]
  D --> F[Khóa Checkpoint & Ngưỡng Youden-J\ntrên ThyroidXL Val n=1,906]
  E --> F
  F --> G[Đánh giá 1 lần không tái hiệu chuẩn\nThyroidXL Test n=2,094 + TN5000 n=999\n10,000-rep Patient Bootstrap 95% CI]
  G --> H[Calibration ECE/Brier + Grad-CAM\n+ Crop 384 Audit -> Báo cáo & Slide]
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh |
|---|---|---|---|---|
| 1. Kiểm toán TN5000 & ThyroidXL | scripts/audits/audit_tn5000_archive.py; scripts/data_preparation/thyroidxl_data_preparation.py | data/TN5000_forReview.zip (MD5 0ec07ce543f45bce651f7266da9f3a13), data/train/, data/test/ | outputs/extracted/tn5000_image_audit.csv, reports/tn5000_data_audit.md, reports/DATASET_AUDIT.md | main |
| 2. Sinh Canonical Manifests | scripts/data_loading/build_canonical_manifests.py | outputs/extracted/thyroidxl_manifest_split.csv (SHA-256 48993e42...), ảnh gốc, ZIP TN5000 | outputs/extracted/thyroidxl_canonical_manifest.csv (SHA-256 3cd85ae7174dcaa6...), outputs/extracted/tn5000_canonical_manifest.csv (SHA-256 7a0d78d2ce8018d0...) | main |
| 3. Fit mốc Nyúl (Train-only) & QC tiền xử lý | scripts/preprocessing/fit_nyul_landmarks.py; scripts/preprocessing/verify_cross_dataset_preprocess.py | thyroidxl_canonical_manifest.csv (derived_partition == "train", n=7.635) | outputs/preprocessing/nyul_landmarks.json ([43, 66, 87, 112, 137, 163, 210]), các ảnh QC gallery | main |
| 4. Baseline Logistic Regression | analysis_seed/results_A/run_logistic_baseline.py (working copy đã tổng hợp kết quả) | thyroidxl_canonical_manifest.csv, tn5000_canonical_manifest.csv | analysis_seed/results_A/final_results_comparison.md (AUC Val 0.7206, TXL 0.7316, TN5000 0.7644) | analysis/a3-results-20261211 |
| 5. Huấn luyện ResNet-18 (50 runs + 5 ablation) | scripts/training/train.py; scripts/training/run_nyul_augmentation.py; scripts/training/run_factorial_study.py | Canonical manifests, nyul_landmarks.json, scripts/preprocessing/preprocess.py, scripts/data_loading/dataset.py | outputs/models/*/summary_metrics.json, *_predictions.csv, best_model.pt (lưu cục bộ + ghi SHA-256) | main, results/square-gaussian-2026-12-08 |
| 6. Đánh giá 95% CI, Calibration, Grad-CAM & Crop 384 | scripts/audits/calibration_all_runs.py; scripts/audits/run_crop_plan_evaluation_study.py; scripts/explainability/run_baseline_xai.py (trên nhánh `gradcam-summary`) | Các file *_predictions.csv của 50 runs, canonical manifests | reports/CALIBRATION_ALL_RUNS_REPORT.md, reports/PATIENT_CLUSTERED_INTERNAL_CI_SUMMARY_20261213.md, reports/gradcam_baseline_summary.md, reports/final_baseline_crop_direction_report.md | main, gradcam-summary |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | `file:dòng` |
|---|---|---|
| Trọng số lớp pos_weight = 2.832831 (5643 / 1992) | Chỉ trên ThyroidXL Train (n = 7.635) | scripts/training/train.py:440-441 |
| Chuẩn hóa biểu đồ Nyúl (7 mốc phân vị [43, 66, 87, 112, 137, 163, 210]) | Chỉ trên ThyroidXL Train (derived_partition == "train", n = 7.635) | scripts/preprocessing/fit_nyul_landmarks.py:24-48 |
| Percentile clipping (p1–p99) & Gaussian high-pass (σ = 20) | Tính độc lập theo từng ảnh crop (không fit thống kê tập test) | scripts/preprocessing/preprocess.py:237-285 |
| Tăng cường dữ liệu siêu âm (UltrasoundAugmentor: lật ngang, xoay ±8°, sáng/tương phản, speckle) | Chỉ áp dụng trong DataLoader huấn luyện (train), tắt trên validation và test | scripts/data_loading/dataset.py:19-75; scripts/training/train.py:390-435 |
| Logistic Regression StandardScaler & chọn siêu tham số C | Chỉ trên ThyroidXL Train bằng 5-fold StratifiedGroupKFold theo patient_id (C = 0.1) | analysis_seed/results_A/final_results_comparison.md:10 |
| Chọn checkpoint tốt nhất (max ROC-AUC) & Early stopping | Chỉ trên ThyroidXL Validation (n = 1.906) | scripts/training/train.py:486-499 |
| Chọn ngưỡng quyết định Youden's J (Sensitivity + Specificity − 1) | Khóa cố định trên ThyroidXL Validation, áp dụng nguyên trạng cho ThyroidXL Test & TN5000 | scripts/training/train.py:528-532; scripts/modeling/metrics.py:45-65 |

- `assert` không trùng ID (`file:dòng`): Phân tách bệnh nhân được đọc bất biến từ outputs/extracted/thyroidxl_manifest_split.csv (scripts/data_loading/build_canonical_manifests.py:90-101, kiểm tra tệp tồn tại tại L119-120, gắn cờ trùng SHA-256 tại L189-195). Kiểm toán độc lập xác nhận 2.683 BN train ∩ 671 BN val ∩ 739 BN test = ∅ (reports/PATIENT_CLUSTERED_INTERNAL_CI_SUMMARY_20261213.md:87, reports/DATASET_AUDIT.md). Ghi chú trung thực: câu lệnh assert tr.isdisjoint(va) nằm trong quy trình kiểm toán/notebook chuẩn bị dữ liệu; nhóm cần bổ sung trực tiếp dòng assert kiểm tra tập giao patient_id ngay trong build_canonical_manifests.py trước khi nộp Final.

- T0 và các biến có tại T0: T0 = thời điểm kết thúc siêu âm B-mode tuyến giáp (trước khi chọc hút kim nhỏ FNA hoặc phẫu thuật). Biến có sẵn tại T0: duy nhất khung ảnh siêu âm B-mode grayscale và hộp giới hạn vùng nhân giáp (oracle bounding box). Không có biến tương lai nào (như kết quả FNAC, Histopathology, conclusion trong id2info_eng.json) được đưa vào ma trận đặc trưng X. (Giới hạn: tại `T0` thực tế lâm sàng, hộp giới hạn phải đến từ bác sĩ khoanh hoặc mô hình detector tự động).

- Ngưỡng quyết định chọn trên tập nào (`file:dòng`): Chọn trên ThyroidXL Validation (n = 1.906) bằng find_optimal_threshold_youden(val_targets, val_probs) tại scripts/training/train.py:529-530 (scripts/modeling/metrics.py:45-65), lưu vào summary_metrics.json (locked_threshold) và nạp lại bắt buộc khi đánh giá test tại scripts/training/train.py:128-130, 247-249.

### A3. Tái lập từ clone sạch

- Lệnh tái lập chính (chạy từ thư mục gốc repository):

```powershell
.\.venv\Scripts\python.exe -m scripts.data_loading.build_canonical_manifests && `
  .\.venv\Scripts\python.exe -m scripts.preprocessing.fit_nyul_landmarks && `
  .\.venv\Scripts\python.exe -m scripts.training.sanity_check_pipeline && `
  .\.venv\Scripts\python.exe -m scripts.training.run_preprocessing_screening --seed 42 --evaluate-tn5000
```

- Môi trường: Python 3.12.5 (Windows PowerShell, .venv), PyTorch 2.15.0+cpu / bản CUDA trên NVIDIA GeForce RTX 3050 Laptop GPU, torchvision 0.29.2, NumPy 2.5.4, Pillow 13.0.0, Matplotlib 3.11.2 (docs/04_REPRODUCIBILITY_PLAN_TEMPLATE.md:26-34). Random seed cố định trong set_seed() (scripts/training/train.py:89-94): [3, 4, 5, 42, 123] cho P_base, P_square, P_square + HP20; [6..10] cho P_percentile; [11..15] cho P_nyul. Thời gian chạy trung bình: 12.0–35.6 phút/seed trên RTX 3050 (reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md:26-29). Ghi chú: tệp requirements.txt cố định phiên bản hiện chưa có ở thư mục gốc repo Thyroidxl- (đã ghi kế hoạch bổ sung trước Final ở mục B4).

| Chỉ số (Mean ± SD qua 5 seed) | KT2 B1 | Báo cáo hiện tại | Chạy lại / Kiểm tra chéo (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| P_base + C0_none — ThyroidXL Test AUC | Not run | 0.9197 ± 0.0069 | 0.9197 ± 0.0069 (19/12/2026, 215a3bf — calibration_all_runs.py khớp 0.0 sai khác) | KT2 chưa chạy thực nghiệm; sau KT2 đã hoàn thiện đủ 50 runs |
| P_base + C7_all — TN5000 AUC | Not run | 0.8121 ± 0.0201 (Ensemble 0.8348) | 0.8121 ± 0.0201 (19/12/2026, 215a3bf) | Khớp tuyệt đối 0.0 giữa summary_metrics.json, analysis_seed/results_A/calibration_per_run.csv và calibration_all_runs.py |
| P_square + C7_all — ThyroidXL / TN5000 AUC | Not run | 0.9325 ± 0.0034 / 0.8307 ± 0.0173 | 0.9325 ± 0.0034 / 0.8307 ± 0.0173 (19/12/2026, 215a3bf) | Khớp tuyệt đối (làm tròn 3 chữ số ở bảng bài báo là 0.932 / 0.831) |
| P_square + HP20 + C7_all — TN5000 AUC | Not run | 0.8321 ± 0.0266 | 0.8321 ± 0.0266 (19/12/2026, 215a3bf) | Khớp tuyệt đối; lưu ý chênh lệch +0.0014 so với P_square + C7_all nằm trong SD |
| P_square + C7_all — TN5000 ECE / Brier | Not run | 0.211 ± 0.036 / 0.209 ± 0.024 | 0.211 ± 0.036 / 0.209 ± 0.024 (19/12/2026, 215a3bf) | Chênh lệch giữa per-seed mean (0.211) và 5-seed ensemble (0.207) do tính phi tuyến của ECE |

## B. Review

### B1. Review tự động

- SHA được review: 215a3bf1edaefd1884c21fac2c5d7e28cddce113 (kho phát triển Thyroidxl-) · Ngày chạy kiểm tra cục bộ: 22/12/2026

- Ghi chú trung thực về công cụ lớp (`validate_submission.py` / `review_project.py`): Hai script chấm tự động nằm trong repo fork fossbk-spec/hmyt-project, chưa có mặt trong workspace cục bộ Thyroidxl-. Thay vào đó, nhóm đã thực hiện kiểm toán nội bộ nghiêm ngặt bằng Final GitHub Pre-Push Review (reports/FINAL_GITHUB_PRE_PUSH_REVIEW.md), bộ unit test 13/13 ca (scripts/preprocessing/test_preprocess_v20.py, test_preprocessing_screening.py), và PROBAST-AI Self-Audit (docs/CLAIM_REGISTER.md C14). Trên fork `hmyt-project` (thư mục `submissions/thyroid_ultrasound_cross_dataset_augmentation_n18`), nhóm đã chạy trực tiếp `python scripts/validate_submission.py submissions/thyroid_ultrasound_cross_dataset_augmentation_n18` vào ngày 28/12/2026 và đạt kết quả **`[PASSED] Nộp bài hợp lệ.`** (không có lỗi cấu trúc, schema `submission.json`, kích thước file hay secret).

| Tiêu chí (M1–M4, FINAL — Tự kiểm toán trước khi chạy tool lớp) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M1 — Câu hỏi lâm sàng, PICO, Data Audit | 🟢 | Đầy đủ docs/01_CLINICAL_QUESTION_TEMPLATE.md, docs/02_DATA_AUDIT_TEMPLATE.md, reports/DATASET_AUDIT.md, reports/tn5000_data_audit.md |
| M2 — Y văn, Protocol, Kế hoạch tái lập, Đạo đức | 🟡 | Đủ tài liệu docs/03–07, reports/research_protocol_v1.6.md & v2.0; còn thiếu requirements.txt ở root và file .bib chuẩn hóa |
| M3 — Baseline & Mô hình đề xuất (50 runs + Ablation) | 🟢 | Hoàn thành Logistic baseline + 50 runs ResNet-18 + 5 ablation, kết quả truy vết 100% tới CSV/JSON |
| M4 — Evaluation, 95% CI, Calibration, XAI, Claim Register | 🟢 | Hoàn thành 10.000-rep patient-clustered CI (ThyroidXL), Calibration 50 runs, Grad-CAM toàn tập test, Claim Register 14 tuyên bố (C01–C14) |
| FINAL — An toàn dữ liệu GitHub & chuẩn hóa cấu trúc nộp bài | 🟡 | Phát hiện 4 tệp lịch sử Git chứa dữ liệu cấp ảnh/PNG review trong commit cũ 65da77eb (FINAL_GITHUB_PRE_PUSH_REVIEW.md); cần dọn sạch trên nhánh nộp hmyt-project và chạy validate_submission.py |

### B2. Xử lý phát hiện

(Các phát hiện từ kiểm toán tiền đẩy GitHub `reports/FINAL_GITHUB_PRE_PUSH_REVIEW.md`, kiểm toán dữ liệu và rà soát chéo nội bộ; sẽ bổ sung thêm các mã check từ `review_project.py` khi chạy trên fork `hmyt-project`.)

| Mã check / Nguồn phát hiện | Mức (❌/⚠️) | `file:dòng` | Lỗi thật / Dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| PRE-PUSH-01 (Ảnh review chứa hình siêu âm & ID) | ❌ | reports/tn5000_annotation_review.png; reports/tn5000_annotation_resolution_review.png (commit 65da77eb) | Lỗi thật | Đưa vào .gitignore, không đưa sang thư mục nộp công khai hmyt-project (giữ bản cục bộ để audit) | 202414875 | 🟢 (đã chặn ở staged set mới, xem FINAL_GITHUB_PRE_PUSH_REVIEW.md:51-80) |
| PRE-PUSH-02 (CSV cấp ảnh 5.000 dòng & JSON chứa local path) | ❌ | outputs/extracted/tn5000_image_audit.csv; tn5000_data_audit_summary.json | Lỗi thật | Loại khỏi bản nộp công khai; chỉ giữ bảng tổng hợp (aggregate) và mã băm | 202414875 | 🟢 (không còn file cấp ảnh trong bản nộp) |
| PRE-PUSH-03 (Notebook còn 9 output PNG chứa ảnh siêu âm) | ❌ | notebooks/Untitled12.ipynb (cells 5, 6, 9, 10, 13, 14, 16, 18, 19) | Lỗi thật | Xóa sạch toàn bộ 32 cell outputs & execution counts (giảm từ 10,6 MB xuống 134,8 KB) | 202414875 | 🟢 (quét lại = 0 output/attachment) |
| AUDIT-DATA-01 (Bất nhất XML/JPEG TN5000 004092) | ⚠️ | scripts/data_loading/build_canonical_manifests.py:295-300 | Lỗi thật của dataset gốc | Gắn cờ primary_eval = 0, exclusion_reason = XML_JPEG_dimension_mismatch_primary_exclusion; báo cáo song song n=999 và độ nhạy n=1.000 | 202414875 | 🟢 (xác minh ở SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md Table S1) |
| AUDIT-CAL-01 (Lệch số liệu ECE giữa per-seed và ensemble) | ⚠️ | analysis_seed/results_A/final_results_comparison.md:14-20 | Dương tính giả / lỗi diễn giải ban đầu | Tách riêng bảng per-seed mean ± SD và 5-seed ensemble trong scripts/audits/calibration_all_runs.py, kiểm chéo 150 dòng sai khác 0.0 | 202414879 | 🟢 (reports/CALIBRATION_ALL_RUNS_REPORT.md:12) |
| ENV-01 (Thiếu requirements.txt ở root repo) | ⚠️ | Thư mục gốc Thyroidxl-/ | Lỗi thật | Đã ghi đủ phiên bản gói trong docs/04_REPRODUCIBILITY_PLAN_TEMPLATE.md:26-34; sẽ xuất requirements.txt cố định phiên bản trước Final | 202414879 | 🟡 (đang mở trước Final) |

### B3. Review nội bộ qua PR

(Kho phát triển `Thyroidxl-` hiện hợp nhất các nhánh tính năng `results/square-gaussian-2026-12-08`, `gradcam-summary`, `analysis/a3-results-20261211` vào `main` qua merge commits; trên fork `hmyt-project` cần tạo và dẫn link ít nhất 2 PR nội bộ có comment chéo giữa `202414875` và `202414879`.)

| PR / Merge trên repo | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| Merge origin/analysis/a3-results-20261211 (9df85a4) (cần mở PR tương ứng trên `hmyt-project`) | 202414875 | 202414879 | Đối chiếu calibration giữa calibration_config_mean.csv (per-seed 0.2456) và calibration_metrics_ensemble.csv (0.2269); yêu cầu tách rõ 2 định nghĩa và kiểm chéo Logistic baseline | 6b9d6c3 (Add final model comparison report) | Không được trộn chỉ số phi tuyến (ECE/Brier) của từng seed với xác suất trung bình ensemble |
| Merge origin/gradcam-summary (0e0168b) (cần mở PR tương ứng trên `hmyt-project`) | 202414879 | 202414875 | Kiểm tra ẩn danh ảnh Grad-CAM, không commit checkpoint nặng (best_model.pt) và bổ sung cảnh báo không dùng Grad-CAM làm bằng chứng xác nhận đúng cho ca FP tự tin | 3a2361f (Add Grad-CAM analysis artifacts) | Grad-CAM hữu ích cho kiểm toán FN nhưng phải gắn cảnh báo tránh thiên kiến tự động hóa |

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Đạt | docs/02_DATA_AUDIT_TEMPLATE.md (Mục 2), docs/07_ETHICAL_REVIEW_TEMPLATE.md (Phần A); TN5000 CC BY + MD5 0ec07ce543f45bce651f7266da9f3a13; ThyroidXL MICCAI 2025 | — |
| Chia theo bệnh nhân + assert | Đạt (một phần về code assert) | 0% trùng bệnh nhân (2.683 / 671 / 739, reports/PATIENT_CLUSTERED_INTERNAL_CI_SUMMARY_20261213.md:87), chia bất biến từ thyroidxl_manifest_split.csv | Bổ sung trực tiếp dòng assert kiểm tra tập giao patient_id vào scripts/data_loading/build_canonical_manifests.py trước Final |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt | fit_nyul_landmarks.py:35 (derived_partition != "train"), train.py:440-441 (pos_weight), dataset.py:19-75 (aug train-only), Logistic 5-fold CV train-only | — |
| Cố định random seed | Đạt | scripts/training/train.py:89-94 (set_seed), 5 seeds cố định cho mỗi pipeline, bootstrap seed 20261213 / 20261219 / 20261210 | — |
| requirements.txt cố định phiên bản; README có lệnh tái lập | Chưa | README.md đã có lệnh tái lập; bảng phiên bản đã ghi ở docs/04_REPRODUCIBILITY_PLAN_TEMPLATE.md:26-34 nhưng chưa có file requirements.txt ở root | Chạy pip freeze lọc gói cốt lõi thành requirements.txt ở root trước Final |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Chưa (thiếu PR-AUC & một số CI) | Đã có ROC-AUC, Sens, Spec, F1, Acc + 10.000-rep patient-clustered 95% CI (30 runs Hướng 1) & 2.000-rep TN5000 CI (ensemble & 20 runs Hướng 2). Chưa báo cáo PR-AUC và patient-clustered CI cho 20 runs Hướng 2 | Bổ sung PR-AUC và hoàn thiện patient-clustered 95% CI cho 20 runs Hướng 2 + paired ΔAUC test trước Final |
| XAI + phân tích lỗi | Đạt | reports/gradcam_baseline_summary.md; docs/CLAIM_REGISTER.md (C13: ROI attention share trên toàn bộ 2.094 TXL + 999 TN5000, phân tích TP/FN/FP) | — |
| Số liệu truy vết được tới output | Đạt | docs/CLAIM_REGISTER.md (14/14 tuyên bố có đường dẫn bằng chứng); reports/CALIBRATION_ALL_RUNS_REPORT.md (cross-check 150 dòng sai khác 0.0) | — |
| Trích dẫn có trong .bib, DOI đã xác minh | Chưa | DOI của ThyroidXL (10.1007/978-3-032-05182-0_60) và TN5000 (10.1038/s41597-025-05757-4, 10.6084/m9.figshare.28455641.v1) đã xác minh, nhưng chưa có file .bib chuẩn hóa trong repo | Tạo file references.bib kiểm tra đủ DOI bằng review_project.py --online trước Final |
| AI Disclosure + docs/ai_disclosure_log.md | Chưa | Có khai báo AI trong Phần F của KT3 nhưng chưa tách file docs/ai_disclosure_log.md trong repo | Tạo docs/ai_disclosure_log.md và đồng bộ lên fork trước Final |

### B5. Review lại y văn

- Bài thêm / bỏ giữa KT1 và KT2, lý do:

- Bỏ so với KT1: loại các bài tập trung thuần phân đoạn (Prochazka & Zeman 2025, Gong TRFE-Net 2021–2022), bài khác nhiệm vụ (di căn hạch cổ trung tâm Eur Radiol 2022), bài tổng quan (Cao 2023, JMIR 2025) và bài ngoài khung năm (Buda 2019).

- Thêm ở KT2: bổ sung các bài cốt lõi cho bài toán chuyển miền/tiền xử lý siêu âm: Weng et al. (2022, đánh giá 9 máy siêu âm), Zhang et al. SHAN (MICCAI 2024), Tupper & Gagné (2025, benchmark augmentation siêu âm), Zhang et al. TN5000 (Sci. Data 2025 — tập đánh giá ngoài chính), TN3K, DDTI, MixStyle (ICLR 2021), FDA (CVPR 2020), và ACR TI-RADS (Tessler 2017).

- Cập nhật sau KT2 (báo cáo cuối): bổ sung đối chiếu với Saleem et al. (J Imaging Inform Med 2026) và Sherif et al. (Sci Rep 2026) về đánh giá chéo ThyroidXL–TN5000 (docs/01_CLINICAL_QUESTION_TEMPLATE.md:22).

| # bài (KT2 A2) | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| #3 — Duong Viet et al., ThyroidXL (MICCAI 2025) | 11.635 ảnh, 4.093 BN; split 9.541 / 2.094; Best F1 0.824 (VGG-13 BN), 0.820 (EfficientNet-B7) | Bản in MICCAI 2025 open-access: tr. 4 (split), Sec. 4.1 & bảng kết quả phân loại (tr. 6–7) | Khớp (và đã xác minh trực tiếp số ảnh 11.635 trên đĩa) |
| #6 — Zhang et al., TN5000 (Sci. Data 2025) | 5.000 ảnh; split 3.500 / 500 / 1.000; bài báo ghi 1.428 lành / 3.572 ác | Bài báo Scientific Data 2025 (10.1038/s41597-025-05757-4) & Figshare v1 (10.6084/m9.figshare.28455641.v1) | Lệch 2 ca với XML cục bộ (1.426 / 3.574 dù MD5 ZIP khớp 100%) — đã ghi nhận minh bạch ở KT2 A2 & reports/tn5000_data_audit.md |
| #1 — Weng et al. (2022, arXiv:2207.13765) | 378 nhân, 9 máy siêu âm; AUC tổng 0.69, theo máy từ 0.56 (HDI 5000) đến 0.75 (LOGIQ E9) | Bản preprint arXiv:2207.13765, phần Abstract & bảng phân tầng theo máy siêu âm | Khớp (lưu ý là preprint arXiv, chưa qua phản biện tạp chí) |

- Cách chọn ngẫu nhiên 3 số liệu: Chọn 3 bài cốt lõi có sẵn dữ liệu/bài báo đã tải và kiểm toán trực tiếp trong dự án (#1, #3, #6); các bài còn gắn nhãn "Not verified — confirm from the full paper" trong KT2 A2 (#2, #4, #7, #10, #11) vẫn giữ nguyên trạng thái chưa xác minh toàn văn, không điền số liệu từ trí nhớ.

- Kết quả kiểm DOI (`--online`): Chưa chạy lệnh review_project.py --online do script thuộc repo hmyt-project; kiểm tra thủ công xác nhận 3 DOI chính (10.1007/978-3-032-05182-0_60, 10.1038/s41597-025-05757-4, 10.6084/m9.figshare.28455641.v1) hợp lệ và truy cập được.

- So sánh với y văn bằng kết quả cuối & các điểm không công bằng:

- So với ThyroidXL gốc (Duong Viet et al., MICCAI 2025): Mô hình ResNet-18 + oracle ROI + augmentation của nhóm đạt Accuracy 0.854–0.860 và F1 0.846–0.849 trên ThyroidXL test (n=2.094), cao hơn EfficientNet-B7 (Acc 0.831) và VGG-13 BN (F1 0.824). Điểm không công bằng: nhóm dùng oracle bounding-box ROI (+15% ngữ cảnh) thay vì ảnh toàn khung 224×224 như bài báo gốc (docs/CLAIM_REGISTER.md C05).

- So với Weng et al. (2022): Nhóm đạt TN5000 zero-shot AUC 0.812–0.832 so với 0.69 trên 9 máy siêu âm của Weng et al. Điểm không công bằng: khác bộ dữ liệu kiểm tra, khác số lượng dòng máy, khác kích thước mẫu (999 vs. 378 nhân) và nhóm dùng oracle ROI.

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong thực tế | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Literature review + research gaps | Cả 2 (202414875, 202414879) | M3 (Tuần 10) | Tuần 10 | Đã xong (cập nhật 14/12/2026) | docs/01_CLINICAL_QUESTION_TEMPLATE.md, docs/03_LITERATURE_REVIEW_TEMPLATE.md | Đúng hạn M3, bổ sung thêm tài liệu 2026 |
| Dataset audit TN5000 & ThyroidXL | Cả 2 (202414875, 202414879) | M3 (Tuần 10) | Tuần 10 | 26/10–08/11/2026 | reports/tn5000_data_audit.md, reports/DATASET_AUDIT.md | Đúng hạn (0 ngày) |
| Research protocol v1.6 / v2.0 + Patient-level canonical manifests | Cả 2 (202414875, 202414879) | M3 (Tuần 10) | Tuần 10 | 12/11–03/12/2026 | reports/research_protocol_v1.6.md, research_protocol_v2.0_plan_FINAL.md, build_canonical_manifests.py | Đúng hạn |
| Baseline 1 (ResNet-18 P_base) & Logistic Regression baseline | Cả 2 (202414875, 202414879) | M3 (Tuần 10) | Tuần 10 | 06–11/12/2026 | reports/BASELINE_AUGMENTATION_SEED_RESULTS.md, analysis_seed/results_A/final_results_comparison.md (commit 6b9d6c3) | Đúng hạn |
| Hướng 1 (P_percentile, P_nyul) + Hướng 2 (P_square, P_square + HP20) — 50 runs | Cả 2 (202414875, 202414879) | M4 (Tuần 12) | Tuần 12 | 08/12/2026 | Commit 3df27c7, reports/COMPLETE_RESULTS_REPORT_TABLES.md, SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md | Đúng hạn M4 (0 ngày); bỏ EAA/CLAHE vì TN5000 thiếu mask và CLAHE tăng speckle |
| Calibration (50 runs), Patient-clustered 95% CI, Grad-CAM | Cả 2 (202414875, 202414879) | M4 (Tuần 12) | Tuần 12 | 11–19/12/2026 | Commits 3a2361f, bd8974f, reports/CALIBRATION_ALL_RUNS_REPORT.md, PATIENT_CLUSTERED_INTERNAL_CI_SUMMARY_20261213.md | Đúng hạn |
| (Phát sinh) Kiểm toán suy hao thông tin resize (224 vs. 384, 16.633 ảnh) | Cả 2 (202414875, 202414879) | Phát sinh sau M4 | Không có trong KT2 | 19–21/12/2026 | reports/final_baseline_crop_direction_report.md, deliverables/p_squared_224_resize_evaluation_summary.pdf | Việc bổ sung giá trị cao để định hướng cải tiến sau Final |
| Báo cáo tổng hợp, Slide & Claim Register | Cả 2 (202414875, 202414879) | Final (Tuần 15) | Tuần 15 | Hoàn thiện | deliverables/Thyroid_nodule_classification_report_updated_20261213.docx, docs/CLAIM_REGISTER.md | Đúng tiến độ Final |

### C2. Kỷ luật Git

(Thống kê thực tế từ kho phát triển `Thyroidxl-` tại commit `215a3bf`; các nhánh chuẩn `gd1`–`gd7` được duy trì trên fork `hmyt-project`.)

| Nhánh | Có? (trên `Thyroidxl-`) | SHA cuối / Ghi chú |
|---|---|---|
| main | Có | 215a3bf1edaefd1884c21fac2c5d7e28cddce113 |
| results/square-gaussian-2026-12-08 | Có | Nhánh thực nghiệm Hướng 2 (đã merge vào main) |
| gradcam-summary | Có | Nhánh XAI Grad-CAM (đã merge tại 0e0168b) |
| analysis/a3-results-20261211 | Có | Nhánh đối chứng Logistic & calibration (đã merge tại 9df85a4) |
| person-vân | Có | Nhánh làm việc cá nhân của 202414879 |
| gd1–gd7 (trên fork hmyt-project) | Chưa kiểm tra cục bộ | Cần kiểm tra trực tiếp trên fork trangnguyenthu1002-eng/hmyt-project trước khi nộp Final |

- Issue báo cáo tuần: 0 / ... trên kho Thyroidxl- (cần đối chiếu số Issue trên fork hmyt-project).

- Commit đúng quy ước `<type>(<scope>): <subject>`: `2 / 49` (`4.1%`) trên nhánh main của Thyroidxl- — lệnh đếm PowerShell: (git log --format="%s" | Select-String -Pattern "^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-zA-Z0-9_./-]+\))?: ").Count. (Tự nhận diện điểm yếu: thông điệp commit ở kho phát triển thiên về mô tả tự do như `"Add TN5000 external calibration report"`, chưa tuân thủ nghiêm ngặt Conventional Commits — nhóm sẽ áp dụng chuẩn `<type>(<scope>): <subject>` cho toàn bộ commit còn lại trên fork `hmyt-project`.)

- Commit theo thành viên (alias từ `git shortlog -sn --all` trên `Thyroidxl-`):

- 202414879 (Bui Van trên git config): 118 commits

- 202414875 (trangnguyenthu1002-eng trên git config): 18 commits

(Ghi chú: chênh lệch số commit do `202414879` đẩy nhiều commit nhỏ trong quá trình thử nghiệm Hướng 2, Grad-CAM và calibration, còn `202414875` gom thay đổi theo từng mốc kiểm toán, báo cáo Word/Slide và phân tích A3.)

### C3. Vai trò và đóng góp

| Vai trò CRediT | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|
| Data Curation & Data Steward | Kiểm toán ThyroidXL/TN5000, sinh canonical manifests, xử lý 004092 & 35 cặp trùng, Pre-Push privacy review | reports/DATASET_AUDIT.md, tn5000_data_audit.md, FINAL_GITHUB_PRE_PUSH_REVIEW.md, build_canonical_manifests.py | Rõ vai trò Data Steward hơn KT1 |
| Methodology & Software (Hướng 1 + Baseline) | Pipeline P_base, P_percentile, P_nyul (30 runs), ablation 5 nhánh, Logistic Regression baseline | reports/SCIENTIFIC_METHODS_AND_RESULTS_SUMMARY.md, analysis_seed/results_A/final_results_comparison.md | Khớp KT1/KT2 |
| Methodology & Software (Hướng 2 + XAI + Calibration) | Pipeline P_square, P_square + HP20 (20 runs), Calibration 50 runs, Grad-CAM, Patient-clustered CI, kiểm toán resize 224 vs 384 | reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md, CALIBRATION_ALL_RUNS_REPORT.md, gradcam_baseline_summary.md, final_baseline_crop_direction_report.md | Mở rộng thêm XAI, Calibration & Audit 384 so với KT1 |
| Writing, Review & Verification | Soát xét chéo 14 tuyên bố trong Claim Register (tác giả ≠ người soát xét), hoàn thiện báo cáo Word & Slide | docs/CLAIM_REGISTER.md (cột author / reviewer), deliverables/Thyroid_nodule_classification_report_updated_20261213.docx | Giữ nguyên nguyên tắc đối soát chéo |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Chưa có kết quả thực nghiệm tại M3 | Đã khắc phục hoàn toàn sau khi khóa protocol v1.6/v2.0 | Hoàn thành 50 runs ResNet-18 + 5 ablation + Logistic baseline + calibration + Grad-CAM | reports/COMPLETE_RESULTS_REPORT_TABLES.md, SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md |
| TN5000 lệch nhãn 2 ca & ảnh 004092 bất nhất XML/JPEG | Xác nhận lỗi thực của archive gốc (dù MD5 khớp Figshare 100%) | Loại 004092 khỏi primary (n=999) và báo cáo song song full (n=1.000) chứng minh kết quả bất biến | build_canonical_manifests.py:295-300; SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md Table S1 |
| EAA cần mask nhưng TN5000 chỉ có bounding box | Không thể áp dụng EAA đồng nhất trên TN5000 mà không sinh mask giả | Bỏ EAA, chuyển sang đánh giá hệ thống 5 pipeline đầu vào (P_base, P_percentile, P_nyul, P_square, P_square+HP20) × C7_all | reports/SCIENTIFIC_METHODS_AND_RESULTS_SUMMARY.md; docs/01_CLINICAL_QUESTION_TEMPLATE.md |
| Phụ thuộc oracle ground-truth bounding box | Vẫn là giới hạn phạm vi cốt lõi của nghiên cứu | Tuyên bố rõ ngay từ đầu bài báo/README không suy rộng sang hệ thống phát hiện tự động đầu-cuối | README.md; docs/CLAIM_REGISTER.md (C14) |

| Ngày | Quyết định kỹ thuật lớn | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 11/2026 | Loại bỏ CLAHE khỏi nhánh tiền xử lý | Giữ CLAHE vs. bỏ CLAHE | QC trực quan cho thấy CLAHE khuếch đại nhiễu speckle và làm méo độ hồi âm siêu âm | Git commit bỏ clahe; reports/intensity_standardization_qc_review_20261203.md |
| 08/12/2026 | Bổ sung Hướng 2: P_square (crop vuông pixel thực) và P_square + HP20 | Chỉ dừng ở 3 profile chữ nhật (P_base, P_percentile, P_nyul) vs. bỏ đệm đen bằng crop vuông + kênh tần số cao | Loại bỏ dải đệm đen gây học đường tắt trên ROI dẹt/hẹp (159 ca TXL, 19 ca TN5000); kết quả nâng TN5000 AUC từ 0.812 lên 0.831–0.832 và giảm ECE từ 0.246 xuống 0.211 | reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md; reports/CALIBRATION_ALL_RUNS_REPORT.md |
| 19–21/12/2026 | Kiểm toán suy hao resize 224 → đề xuất hướng Fixed Native-Pixel 384 + roi_mask cho giai đoạn tiếp theo | Giữ p_squared 224 (BILINEAR) vs. p_squared 384 vs. Fixed 384 (LANCZOS) + roi_mask | 224 (BILINEAR) làm mất 98% năng lượng tần số cao trên nhân >448 px; Fixed 384 + roi_mask giữ 79.1% (TXL) / 91.2% (TN5000) ở pixel gốc 1:1 | reports/final_baseline_crop_direction_report.md |

- Rủi ro còn lại đến Final: (1) Chưa chạy kiểm định ghép cặp ΔAUC và patient-clustered 95% CI cho 20 runs Hướng 2; (2) Cần hoàn thiện requirements.txt, references.bib, docs/ai_disclosure_log.md và chạy validate_submission.py / review_project.py trên fork hmyt-project; (3) Lệch hiệu chuẩn ngược chiều trên TN5000 chưa có bước tái hiệu chuẩn hậu nghiệm (Platt/Temperature scaling).

## D. Quản lý dữ liệu nghiên cứu (RDM)

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng |
|---|---|---|
| 1. Lập kế hoạch / DMP | Lập kế hoạch tái lập (04), chính sách dữ liệu không commit lên Git (.gitignore), protocol v1.6/v2.0 và kiểm toán trước mô hình | docs/04_REPRODUCIBILITY_PLAN_TEMPLATE.md; reports/research_protocol_v2.0_plan_FINAL.md; .gitignore |
| 2. Thu thập | Tải bản gốc công khai ThyroidXL (Hugging Face) và TN5000 (TN5000_forReview.zip, Figshare v1); kiểm tra CRC & MD5 ZIP khớp 100% | reports/tn5000_data_audit.md; docs/02_DATA_AUDIT_TEMPLATE.md (Mục 1–2) |
| 3. Xử lý và làm sạch | Kiểm toán chỉ đọc (read-only); phát hiện 35 cặp trùng SHA-256 (ThyroidXL), 39 ngoại lai age>100, 3 lỗi hình học TN5000 (004092, 002589, 003813); không sửa tay file gốc | reports/DATASET_AUDIT.md; build_canonical_manifests.py:189-300 |
| 4. Chuẩn hóa | Hợp nhất hai bộ khác định dạng (YOLO/PNG vs. VOC XML/JPEG) về cùng schema *_canonical_manifest.csv + chuẩn hóa grayscale BT.601 | outputs/extracted/thyroidxl_canonical_manifest.csv (24 cột), tn5000_canonical_manifest.csv (30 cột); preprocess.py:207 |
| 5. Phân tích và tái lập | Cố định seed, lưu summary_metrics.json, *_predictions.csv và SHA-256 của checkpoint; kiểm chéo 150 dòng calibration sai khác 0.0 | scripts/training/provenance.py; reports/CALIBRATION_ALL_RUNS_REPORT.md |
| 6. FAIR và chia sẻ | Đánh giá 4 tiêu chí FAIR (02_DATA_AUDIT_TEMPLATE.md Mục 3); chỉ chia sẻ mã nguồn, bảng tổng hợp và tài liệu lên GitHub công khai | docs/02_DATA_AUDIT_TEMPLATE.md (Mục 3); reports/FINAL_GITHUB_PRE_PUSH_REVIEW.md |
| 7. Lưu trữ và hủy an toàn | Lưu dữ liệu thô cục bộ trong data/ (bị .gitignore chặn); giữ nguyên bản gốc read-only; xóa output ảnh siêu âm khỏi notebook trước khi push | .gitignore; reports/FINAL_GITHUB_PRE_PUSH_REVIEW.md:45-50 |
| Lớp ngang: quản trị | Quy ước SSoT (manifest sinh tự động bằng code, không sửa tay); phân quyền tác giả/người soát xét độc lập trong Claim Register | docs/CLAIM_REGISTER.md; FOLDER_STRUCTURE.md |
| Lớp ngang: bảo mật, riêng tư | Thực thi hoàn toàn cục bộ, không gửi ảnh/bảng bệnh nhân lên API bên ngoài; không dùng biến nhân khẩu học vào mô hình | docs/07_ETHICAL_REVIEW_TEMPLATE.md (Phần B) |
| Lớp ngang: pháp lý, đạo đức | Tuân thủ giấy phép CC BY (TN5000, mã đạo đức 24/243-4523) và điều kiện nghiên cứu học thuật + trích dẫn ThyroidXL (MICCAI 2025) | docs/07_ETHICAL_REVIEW_TEMPLATE.md (Phần A) |
| Lớp ngang: Data Steward | 202414875 phụ trách kiểm toán dữ liệu, duy trì canonical manifests và rà soát Pre-Push privacy | reports/DATASET_AUDIT.md, FINAL_GITHUB_PRE_PUSH_REVIEW.md |

### D2. DMP rút gọn (≤ 2 trang)

- Loại dữ liệu:

- Dữ liệu thô (Read-only): (a) ThyroidXL (data/train/, data/test/, data/stats/): 11.635 ảnh siêu âm B-mode .png (RGB) + 11.635 mask .png + nhãn YOLO .txt + COCO .json (6,87 GB, 46.567 tệp) từ 4.093 bệnh nhân, kèm siêu dữ liệu id2info_eng.json (2,40 MB). (b) TN5000 (data/TN5000_forReview.zip, 206,18 MB): 5.000 ảnh .jpg + 5.000 chú giải Pascal VOC .xml + 4 tệp split .txt (chỉ dùng 999 ảnh tập test chính thức cho đánh giá ngoài).

- Dữ liệu dẫn xuất: Hai canonical manifest chuẩn hóa (thyroidxl_canonical_manifest.csv 2,98 MB, tn5000_canonical_manifest.csv 1,08 MB), bảng phân chia thyroidxl_manifest_split.csv (609 KB), tham số Nyúl đóng băng (outputs/preprocessing/nyul_landmarks.json), 50 checkpoint mô hình ResNet-18 (best_model.pt, ~44 MB/model), các tệp dự đoán theo ảnh (*_predictions.csv), bảng tổng hợp (summary_metrics.json, calibration_*.csv) và ảnh trực quan (QC galleries, Reliability diagrams, 30+ bản đồ Grad-CAM).

- Công cụ, phần mềm, mã nguồn: Python 3.12.5, PyTorch 2.15.0, torchvision 0.29.2, NumPy 2.5.4, Pillow 13.0.0, Matplotlib 3.11.2, scikit-learn (cho Logistic baseline). Toàn bộ mã nguồn xử lý/huấn luyện/kiểm toán đóng gói trong scripts/ (data_loading/, preprocessing/, modeling/, training/, audits/), chạy qua python -m từ thư mục gốc.

- Chuẩn dữ liệu: Hai bộ nguồn sử dụng định dạng mở phổ biến (.png, .jpg, YOLO .txt, Pascal VOC .xml, .json, .csv), không áp dụng chuẩn DICOM, HL7 FHIR hay mã từ vựng SNOMED CT / LOINC vì nhà cung cấp gốc đã xuất ảnh sang PNG/JPEG ẩn danh để phân phối học thuật. Hệ quả liên thông: mất thông tin độ phân giải vật lý (pixel_spacing mm/pixel), tần số đầu dò, độ sâu quét và thông số gain máy siêu âm — đây là nguyên nhân khiến pipeline phải chuẩn hóa theo pixel thay vì kích thước vật lý thực (mm) và làm khó việc hiệu chỉnh sai lệch thiết bị giữa các bệnh viện.

- Bảo tồn, kho lưu trữ, thời hạn:

- Kho lưu trữ: Dữ liệu thô và trọng số mô hình lưu cục bộ trên ổ đĩa dự án (data/, outputs/models/) và sao lưu trên Google Drive nội bộ của nhóm (04 Datasets/, 02 Report/). Mã nguồn, tài liệu phương pháp (docs/), bảng kết quả tổng hợp (analysis_seed/results_A/) lưu có phiên bản Git trên GitHub (Thyroidxl- private và fork nộp bài hmyt-project).

- Công khai vs. Không công khai: Chỉ chia sẻ công khai mã nguồn, tài liệu, số liệu tổng hợp và đường dẫn/DOI tải dữ liệu gốc. Tuyệt đối không công khai ảnh siêu âm gốc, id2info_eng.json, CSV cấp từng ảnh (tn5000_image_audit.csv), hay checkpoint nặng lên GitHub.

- Xử lý sau khi kết thúc học phần: Cả hai bộ dữ liệu là dữ liệu nghiên cứu công khai đã ẩn danh (không thuộc DUA hạn chế xóa như MIMIC); tuy nhiên nhóm tuân thủ điều kiện truy cập gated của ThyroidXL — không phân phối lại bản sao dữ liệu thô cho bên thứ ba và xóa bản lưu cục bộ nếu không còn phục vụ nghiên cứu học thuật.

- Truy cập, tái sử dụng, quyền riêng tư:

- Cơ sở pháp lý: TN5000 dùng theo giấy phép mở CC BY (Figshare v1, phê duyệt đạo đức 24/243-4523); ThyroidXL dùng theo điều khoản truy cập nghiên cứu trên Hugging Face kèm nghĩa vụ trích dẫn bài báo MICCAI 2025 (có phê duyệt đạo đức & đồng thuận bệnh nhân).

- Trạng thái khử định danh & rủi ro đặc thù ảnh siêu âm: Cả hai bộ đã bỏ họ tên/mã bệnh án và cắt bỏ vùng thông tin bệnh nhân trên màn hình máy siêu âm (burned-in PHI). Rủi ro tái định danh còn lại gồm: (i) chữ in/ký hiệu còn sót trong khung ảnh siêu âm, (ii) mã bệnh nhân ẩn danh 8 chữ số (00000058) kết hợp tổ hợp biến lâm sàng trong id2info_eng.json (age, gender, vị trí/kích thước nhân, giải phẫu bệnh).

- Biện pháp đã áp dụng: Kiểm tra trực quan QC hàng trăm mẫu ảnh không thấy PHI sót; loại trừ hoàn toàn id2info_eng.json khỏi đầu vào mô hình; không công bố bản ghi cấp cá nhân; rà soát bằng FINAL_GITHUB_PRE_PUSH_REVIEW.md trước khi đẩy mã.

- Giám sát thực hiện: Thành viên 202414875 đóng vai Data Steward, kiểm tra định kỳ tại mỗi mốc (sau audit dữ liệu, sau tạo manifest, trước mỗi đợt huấn luyện và trước khi push GitHub) thông qua kiểm tra mã băm SHA-256/MD5, unit test tiền xử lý và biên bản FINAL_GITHUB_PRE_PUSH_REVIEW.md.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol (nghiên cứu làm gì, vì sao) | reports/research_protocol_v1.6.md, reports/research_protocol_v2.0_plan_FINAL.md, docs/01_CLINICAL_QUESTION_TEMPLATE.md, docs/05_STATISTICAL_ANALYSIS_PLAN.md |
| DMP (dữ liệu quản lý thế nào) | Mục D2 của kiem_tra_lan_3.md, docs/04_REPRODUCIBILITY_PLAN_TEMPLATE.md, docs/07_ETHICAL_REVIEW_TEMPLATE.md, reports/FINAL_GITHUB_PRE_PUSH_REVIEW.md |
| CRF / Bảng biến mẫu (mỗi mẫu có giá trị biến nào) | outputs/extracted/thyroidxl_canonical_manifest.csv (11.635 × 24), outputs/extracted/tn5000_canonical_manifest.csv (5.000 × 30), docs/02_DATA_AUDIT_TEMPLATE.md |

Từ điển dữ liệu (bao phủ toàn bộ trường cốt lõi dùng chia tập, gán nhãn, trích xuất ROI và lọc trong canonical manifests):

| Tên biến | Định nghĩa | Kiểu | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|---|---|
| dataset | Tên nguồn bộ dữ liệu | string | {"ThyroidXL", "TN5000"} | Có | Gán khi tạo manifest | 0,00% |
| sample_id | Mã định danh duy nhất cấp ảnh | string | TXL: 00000058_2201CE11_0; TN5000: 000001–005000 | Có | Tên tệp ảnh gốc | 0,00% |
| patient_id | Mã bệnh nhân ẩn danh (đơn vị độc lập chia tập) | string | TXL: 8 chữ số (4.093 BN); TN5000: giả lập = sample_id (không có ID BN thật) | Có | TXL: tiền tố tên tệp & thyroidxl_manifest_split.csv | 0,00% (TXL) / 100% thiếu ID thật (TN5000) |
| label | Nhãn chẩn đoán nhị phân (biến kết cục Y) | int | 0 = lành tính (benign), 1 = ác tính (malignant) | Không (sau FNA / giải phẫu bệnh) | TXL: label_id; TN5000: XML <name> | 0,00% |
| derived_partition / partition | Phân vùng dùng trong pipeline | string | {"train", "validation", "test"} (TN5000: train/val/test, chỉ dùng test) | Không áp dụng (biến quản trị) | TXL: thyroidxl_manifest_split.csv; TN5000: ImageSets/Main/*.txt | 0,00% |
| image_width, image_height | Kích thước ảnh gốc trên đĩa | int | TXL: W [193, 1024], H [259, 577]; TN5000: [439×368]–[919×646] | Có | Đọc trực tiếp từ PNG/JPEG bằng PIL | 0,00% |
| xml_width, xml_height | Kích thước ảnh khai báo trong VOC XML (TN5000) | int | 439–919 × 368–646 | Có | TN5000 XML <size> | 0,00% (TN5000) |
| dim_mismatch | Cờ phát hiện lệch kích thước ảnh thực vs XML (TN5000) | int (bool) | 0 = khớp, 1 = lệch (004092, 002589) | Có | So sánh image_* vs xml_* | 0,00% (TN5000) |
| image_sha256 | Mã băm SHA-256 toàn bộ byte tệp ảnh | string | Hash SHA-256 | Có | hashlib.sha256(img_bytes) | 0,00% |
| box_x0, box_x1, box_y0, box_y1 | Tọa độ hộp giới hạn chuẩn vàng (oracle ROI) | int | [0, image_width], [0, image_height] | Có (oracle ROI) | TXL: YOLO .txt; TN5000: XML <bndbox> (chuyển 0-based) | 0,00% |
| pad_x0..pad_y1, pad_width/height | Tọa độ hộp ROI sau mở rộng +15% ngữ cảnh | int | Cắt biên trong [0, W] × [0, H] | Có | Tính trong build_canonical_manifests.py | 0,00% |
| is_exact_duplicate | Cờ ảnh trùng nguyên byte SHA-256 (ThyroidXL) | int (bool) | 0 = duy nhất, 1 = trùng (70 ảnh / 35 cặp cùng split) | Có | Đếm tần suất image_sha256 | 0,00% (TXL) |
| primary_eval | Cờ đưa vào tập kiểm tra ngoài chính thức (TN5000) | int (bool) | 1 = giữ (999 ca test), 0 = loại (004092) | Có | build_canonical_manifests.py:295-300 | 0,00% (TN5000) |
| exclusion_reason | Lý do loại trừ khỏi primary eval (TN5000) | string | "XML_JPEG_dimension_mismatch_primary_exclusion" | Có | Gán cho 004092 | 99,98% (structural) |

### D4. Truy vết nguồn gốc

- Sơ đồ luồng số lượng (khớp 100% với kiểm toán thực tế; giải thích chênh lệch với KT1 card `11.545` ở mục 0.2):

```mermaid
flowchart TD
    T0[ThyroidXL gốc trên đĩa\n4,093 BN / 11,635 ảnh\n0 lỗi giải mã] --> T1[Official Train gốc\n3,354 BN / 9,541 ảnh\n26.1% ác tính]
    T0 --> T2[Official Held-Out Test\n739 BN / 2,094 ảnh\n46.5% ác tính]
    T1 --> T1a[Derived Train\n2,683 BN / 7,635 ảnh\n5,643 lành / 1,992 ác]
    T1 --> T1b[Derived Validation\n671 BN / 1,906 ảnh\n1,409 lành / 497 ác]
    N0[TN5000 Archive v1\n5,000 ảnh, 0 ID bệnh nhân] --> N1[Train/Val TN5000\n4,000 ảnh — KHÔNG DÙNG]
    N0 --> N2[Official Test TN5000\n1,000 ảnh — Sensitivity analysis]
    N2 -->|Loại 1 ca 004092 lệch XML/JPEG| N3[TN5000 Primary External Test\n999 ảnh: 269 lành / 730 ác 73.1%]
```

- Phiên bản + checksum (so với KT2 C1):

- data/TN5000_forReview.zip (Figshare release v1, 206.183.840 bytes): MD5 0ec07ce543f45bce651f7266da9f3a13 (không đổi so với KT2 C1), SHA-256 f513017e2a2c43c1c04e28d1f45e9f89ba6121c18edbedbb2482da7a57f58f88.

- Bổ sung mới sau KT2 C1 (trước đây KT2 ghi chưa có checksum ThyroidXL):

- outputs/extracted/thyroidxl_manifest_split.csv: SHA-256 48993e423f0d3556c56430f1167a306ba67e8d11d5b2995e19d11d93f09325d6

- outputs/extracted/thyroidxl_canonical_manifest.csv: SHA-256 3cd85ae7174dcaa68ea4e25a4816c960c529bb420cf539fdef9f357257626e1b

- outputs/extracted/tn5000_canonical_manifest.csv: SHA-256 7a0d78d2ce8018d0b96e7865ca556c573263b7f227c816f21a818e1c83448866

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | `file:dòng` | Lý do |
|---|---|---|---|
| Loại ca 004092 khỏi TN5000 Primary External Test | 1 / 1.000 ảnh test TN5000 | scripts/data_loading/build_canonical_manifests.py:295-300 | Bất nhất kích thước XML (677×432) vs JPEG (718×500), tọa độ bbox không xác minh được tỷ lệ |
| Giữ nguyên và gắn cờ is_exact_duplicate = 1 cho 35 cặp trùng SHA-256 ThyroidXL | 70 / 11.635 ảnh (24 cặp train, 11 cặp test; 0 xuyên split) | scripts/data_loading/build_canonical_manifests.py:189-195 | Cùng pixel nhưng khác tọa độ ROI annotation; giữ minh bạch, không tự ý xóa làm lệch số lượng với bài báo gốc |
| Không dùng trường age (có 39 ca > 100) và new_id2info.json (5.085 bản ghi) | 39 / 4.093 BN có ngoại lai tuổi | docs/02_DATA_AUDIT_TEMPLATE.md (Mục 1.1, 4.2) | Pipeline chỉ sử dụng ảnh siêu âm B-mode, loại trừ hoàn toàn nhiễu nhập liệu lâm sàng |
| Chuyển toàn bộ ảnh về grayscale BT.601 nhân bản 3 kênh | 16.635 ảnh (cả 2 bộ) | scripts/preprocessing/preprocess.py:207-210 | Triệt tiêu sai lệch ám màu/ký hiệu màu nhỏ giữa máy siêu âm |

### D5. Lỗi thượng nguồn

- Lỗi thật gặp phải: Bất nhất số liệu card HuggingFace ThyroidXL & lỗi hình học/padding thượng nguồn (`004092` TN5000 và dải đệm đen ở `P_base` trên 159 ROI cực dẹt); cộng thêm lỗi trộn định nghĩa calibration (so sánh ECE từng seed với ECE ensemble khi tổng hợp bảng).

- Phát hiện ở đâu, khi nào: (a) Lỗi 004092 phát hiện ở giai đoạn kiểm toán TN5000 (26/10/2026, reports/tn5000_data_audit.md); (b) Lỗi dải đệm đen trên ROI dẹt & suy hao tần số cao ở 224 (BILINEAR) phát hiện sau khi chạy xong 30 runs Hướng 1 và kiểm tra Grad-CAM (12/2026); (c) Lỗi trộn định nghĩa ECE phát hiện khi đối chiếu kết quả A3 (11–19/12/2026).

- Gốc ở giai đoạn: Giai đoạn (2) Thu thập & (3–4) Xử lý / Chuẩn hóa (chọn crop chữ nhật đệm đen và resize 224 từ sớm mà chưa kiểm toán phổ tần số & phân bố tỷ lệ khung hình ROI).

- Chi phí sửa: Phải thiết kế và huấn luyện bổ sung toàn bộ Hướng 2 (20 runs `P_square` & `P_square + HP20`, ~8–10 giờ GPU), viết script kiểm toán suy hao resize trên 16.633 ảnh (final_baseline_crop_direction_report.md) và chạy lại toàn bộ bảng calibration 50 runs (calibration_all_runs.py).

- Mục DMP lẽ ra đã chặn: Thành tố 1 & 3 của DMP (Loại dữ liệu & Chuẩn dữ liệu — kiểm toán phân bố kích thước/tỷ lệ khung hình ROI và tiêu chuẩn tiền xử lý trước khi khóa pipeline) kết hợp quy trình kiểm toán chỉ đọc và định nghĩa chỉ số thống nhất trước khi chạy thực nghiệm quy mô lớn.

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính ROC-AUC, 95% CI & Calibration) | Hạn chế |
|---|---|---|---|---|
| Đánh giá ảnh hưởng của thiết kế pipeline đầu vào (ROI, tiền xử lý, augmentation) đến phân loại nhân giáp lành/ác nội miền (ThyroidXL) và zero-shot ngoài miền (TN5000) | G1–G4: Thiếu đánh giá hệ thống chống rò rỉ tách bạch hình học ROI, chuẩn hóa cường độ/tần số và augmentation siêu âm trên đánh giá chéo đa trung tâm | 5 họ pipeline (P_base, P_percentile, P_nyul, P_square, P_square+HP20) × 2 chế độ aug (C0_none, C7_all) × 5 seed = 50 mô hình ResNet-18 + Logistic baseline (12 đặc trưng), khóa checkpoint & ngưỡng Youden's J trên val | ThyroidXL Test AUC: 0.910–0.935 (patient-clustered 95% CI half-width ±0.014–0.017, chồng lấn giữa 5 pipeline có aug); Logistic 0.7316 [0.712, 0.752]. TN5000 Zero-Shot AUC: tốt nhất P_square+HP20+Aug 0.832 ± 0.027 & P_square+Aug 0.831 ± 0.017 (ensemble 0.8645), cao hơn P_base+Aug 0.812 ± 0.020 (ensemble 0.8348 [0.806, 0.862]), P_percentile+Aug 0.793 và P_nyul+Aug 0.788; Logistic 0.7644 [0.731, 0.797]. Calibration TN5000: P_square+Aug tốt nhất (ECE = 0.211 ± 0.036, Brier = 0.209) | Khoảng trống chuyển miền ~0.10 AUC vẫn tồn tại; lệch hiệu chuẩn ngược chiều nặng trên TN5000; phụ thuộc oracle ROI; biến gây nhiễu batch_size giữa Hướng 1 & 2 |

- Kết luận trả lời câu hỏi lâm sàng ở KT1: Có, ở mức độ phương pháp luận và kiểm chứng thực nghiệm hồi cứu. Nghiên cứu trả lời rõ ràng lựa chọn thiết kế pipeline đầu vào nào nên dùng (P_square + C7_all tối ưu nhất về cân bằng phân biệt và hiệu chuẩn) và lựa chọn nào nên tránh (P_nyul, P_percentile + Aug làm giảm AUC ngoài miền và kéo độ nhạy TN5000 xuống 53,8–54,3%). Tuy nhiên, chưa trả lời được câu hỏi triển khai lâm sàng độc lập vì vẫn còn khoảng cách miền ~0,10 AUC, lệch hiệu chuẩn lớn (ECE ≥ 0,211) và phụ thuộc hộp giới hạn oracle ROI.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Unclear | Unclear (giảm phần mô tả, còn giới hạn nguồn) | Đã tài liệu hóa đầy đủ tiêu chí chọn mẫu, kiểm toán 4.093 BN ThyroidXL (0% trùng split) và TN5000; tuy nhiên ThyroidXL vẫn là 1 bệnh viện/1 máy và TN5000 thiếu patient_id & nhân khẩu học | docs/02_DATA_AUDIT_TEMPLATE.md; docs/07_ETHICAL_REVIEW_TEMPLATE.md |
| Biến dự báo | Unclear | Low (trong phạm vi oracle ROI) | Đã xác minh không có biến tương lai tại T0, QC trực quan hàng trăm mẫu, fit Nyúl/scaler hoàn toàn trên train, loại bỏ đệm đen bằng P_square | scripts/preprocessing/preprocess.py; fit_nyul_landmarks.py:35; reports/intensity_standardization_qc_review_20261203.md |
| Kết cục | Low (TXL) / Unclear (TN5000) | Low (TXL) / Unclear (TN5000) | Xác nhận nhãn ThyroidXL từ tế bào học/mô bệnh học và TN5000 từ FNA/giải phẫu bệnh (không incorporation bias); vẫn giữ Unclear cho TN5000 do lệch 2 ca giữa bài báo và XML gốc | docs/02_DATA_AUDIT_TEMPLATE.md (Mục 2, 4.4); reports/tn5000_data_audit.md |
| Phân tích | High (chưa có runs) | Low–Moderate | Đã hoàn thiện 50 runs đa seed, Logistic baseline, khóa ngưỡng trên val, 10.000-rep patient-clustered 95% CI, calibration đầy đủ và Grad-CAM; còn Moderate do biến gây nhiễu batch_size giữa H1/H2 và chưa có paired ΔAUC test toàn phần | reports/PATIENT_CLUSTERED_INTERNAL_CI_SUMMARY_20261213.md; reports/CALIBRATION_ALL_RUNS_REPORT.md; docs/CLAIM_REGISTER.md (C09–C14) |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Phụ thuộc oracle bounding-box ROI & chỉ có 1 tập ngoài miền không có `patient_id` (TN5000) | docs/06_MODEL_EVALUATION_TEMPLATE.md (Giới hạn 1–2); tn5000_canonical_manifest.csv (patient_id == sample_id) | Không thể suy rộng thành hiệu năng hệ thống CADx tự động; CI trên TN5000 là image-level, có thể hẹp hơn nhẹ so với patient-level | Không sửa hoàn toàn trước Final (giới hạn bản chất dữ liệu; đã tuyên bố minh bạch phạm vi) |
| 2 | Lệch hiệu chuẩn xác suất nghiêm trọng ngoài miền & trượt ngưỡng Youden-J do prevalence shift (26,1% → 73,1%) | reports/CALIBRATION_ALL_RUNS_REPORT.md (TN5000 ECE 0,211–0,376, Mean P = 0,432–0,524 vs. 0,731; Sensitivity tụt còn 53,8–54,3% ở P_percentile/P_nyul) | Xác suất dự báo thô không an toàn để dùng trực tiếp làm xác suất lâm sàng tại bệnh viện mới nếu chưa tái hiệu chuẩn tại chỗ | Không sửa trong phạm vi zero-shot (đã báo cáo đầy đủ ECE/Brier/Slope/Intercept và khuyến nghị Platt/Temperature scaling cho bước tiếp theo) |
| 3 | Biến gây nhiễu kỹ thuật (`batch_size` 32 vs. 16 và early stopping giữa Hướng 1 & Hướng 2) và chưa chạy kiểm định ghép cặp ΔAUC toàn phần | reports/SQUARE_GAUSSIAN_RESULTS_PAPER_TABLES.md (Table 2); reports/PATIENT_CLUSTERED_INTERNAL_CI_SUMMARY_20261213.md | Không thể quy kết hoàn toàn chênh lệch giữa P_base và P_square cho riêng hình học crop; xếp hạng nội miền mang tính mô tả do CI chồng lấn | Đã ghi nhận minh bạch trong Claim Register (C09) và kế hoạch rerun khớp batch size + kiểm định cặp ΔAUC trước Final |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Antigravity / Gemini | Rà soát cấu trúc tài liệu (README.md, docs/), hỗ trợ viết script kiểm toán calibration/resize và tổng hợp khung trình bày Bài kiểm tra 3 | Đối chiếu trực tiếp từng con số, đường dẫn file:dòng, mã băm SHA-256/MD5 và kết quả git log / summary_metrics.json / calibration_all_runs.py trong kho mã nguồn thực tế; loại bỏ mọi nhận định không có tệp bằng chứng |
| ChatGPT / Công cụ hỗ trợ lập trình (IDE AI) | Gợi ý mã nguồn boilerplate (unit tests, vẽ biểu đồ Matplotlib, định dạng bảng Markdown/LaTeX) | Chạy thực thi toàn bộ mã nguồn trên môi trường .venv cục bộ, kiểm thử 13/13 unit tests đạt và đối soát chéo giữa hai thành viên (202414875 và 202414879) |
