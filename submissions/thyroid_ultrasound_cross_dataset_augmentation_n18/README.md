# Đánh giá hệ thống các thiết kế pipeline đầu vào cho bài toán phân loại nhân giáp đa bộ dữ liệu

*A Systematic Evaluation of Input Pipelines for Cross-Dataset Thyroid Nodule Classification: ROI Extraction, Preprocessing, and Augmentation*

- **Đề tài:** `thyroid_ultrasound_cross_dataset_augmentation` (`N18`)
- **Nhóm:** `n18` — Thành viên (MSSV): `202414875`, `202414879`
- **Mô hình chính:** ResNet-18 (50 lượt chạy đa seed: 10 cấu hình pipeline đầu vào × 5 seed) + Logistic Regression baseline (12 đặc trưng thủ công) + Grad-CAM + Calibration (ECE/Brier)
- **Kết quả nổi bật:** ThyroidXL Internal Test AUC `0.9325 ± 0.0034` (`P_square + Aug`) / `0.9353 ± 0.0018` (`P_percentile + Aug`); TN5000 Zero-Shot External Test AUC `0.8307 ± 0.0173` (`P_square + Aug`, ECE `0.211 ± 0.036`) và `0.8321 ± 0.0266` (`P_square + HP20 + Aug`)
- **Kho phát triển chính:** https://github.com/trangnguyenthu1002-eng/Thyroidxl-

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/Datasets-ThyroidXL%20%7C%20TN5000-2E8B57" alt="Datasets">
  <img src="https://img.shields.io/badge/Task-Benign%20%2F%20Malignant%20(Oracle%20ROI)-blue" alt="Task">
  <img src="https://img.shields.io/badge/Models-ResNet--18%20%7C%20Logistic%20Baseline-orange" alt="Models">
</p>

Nghiên cứu thực nghiệm có hệ thống về tác động của **thiết kế pipeline đầu vào** — bao gồm **hình học trích xuất ROI**, **tiền xử lý cường độ / miền tần số**, và **tăng cường dữ liệu đặc thù siêu âm** — đến khả năng phân loại nhị phân **nhân giáp lành tính / ác tính** trên tập nội miền (**ThyroidXL**), khả năng **khái quát hóa zero-shot ngoài miền** (**TN5000**), **độ hiệu chuẩn xác suất (calibration)** và **khả năng giải thích (Grad-CAM)**.

> **Phạm vi bài toán:** Đây là nghiên cứu phân loại trên vùng quan tâm đã được chú giải sẵn (*oracle bounding-box ROI*); dự án không thực hiện phát hiện (detection) hay phân đoạn (segmentation) nhân giáp tự động và không phải hệ thống xác nhận lâm sàng.

## 1. Câu hỏi nghiên cứu và mục tiêu

Dưới một **giao thức cố định chống rò rỉ dữ liệu** (mọi bước huấn luyện, fit tham số tiền xử lý, chọn checkpoint và khóa ngưỡng Youden's *J* chỉ thực hiện trên ThyroidXL train/validation; đánh giá một lần trên ThyroidXL internal test và TN5000 external test), nghiên cứu trả lời 5 mục tiêu chính:

| # | Mục tiêu | Cách thực hiện |
|---|---|---|
| 1 | So sánh hình học trích xuất ROI | Đối chiếu **crop chữ nhật + đệm đen (`P_base`)** với **crop vuông pixel thực không padding (`P_square`)** cùng 15% ngữ cảnh quanh nhân |
| 2 | Đánh giá tiền xử lý cường độ & tần số | So sánh `P_base`, **Percentile clipping 1–99% (`P_percentile`)**, **chuẩn hóa biểu đồ Nyúl (`P_nyul`)**, và **kênh lọc thông cao Gaussian $\sigma = 20$ (`P_square + HP20`)** |
| 3 | Định lượng tăng cường dữ liệu siêu âm | So sánh không augmentation (`C0_none`) với tổ hợp đặc thù siêu âm (`C7_all`: lật ngang, xoay ±8°, sáng/tương phản, nhiễu speckle nhân) + ablation từng thành phần |
| 4 | Đối chứng mô hình & định lượng bất định | So sánh 50 mô hình **ResNet-18** (10 cấu hình × 5 seed) với **Logistic Regression** (12 đặc trưng thủ công), kèm bootstrap 95% CI theo cụm bệnh nhân |
| 5 | Kiểm toán hiệu chuẩn, giải thích & chất lượng ảnh | Đánh giá **ECE / Brier / Log loss / Reliability diagrams**, phân tích chú ý **Grad-CAM**, tự kiểm toán **PROBAST-AI (8/8)** và kiểm toán suy hao thông tin khi resize (`224` vs. `384`) |

## 2. Dữ liệu và thiết kế thực nghiệm

### Các tập dữ liệu

| Tập dữ liệu | Vai trò | Số ảnh | Số bệnh nhân | Tỷ lệ ác tính |
|---|---|---:|---:|---:|
| ThyroidXL train | Huấn luyện & fit tham số tiền xử lý | 7.635 | 2.683 | 26,1% |
| ThyroidXL validation | Chọn checkpoint & khóa ngưỡng Youden's *J* | 1.906 | 671 | 26,1% |
| ThyroidXL internal test | Đánh giá nội miền sau khi khóa lựa chọn | 2.094 | 739 | 46,5% |
| TN5000 primary external test | Đánh giá ngoài miền zero-shot | 999 | *(cấp ảnh)* | 73,1% |

- **Chống rò rỉ theo bệnh nhân:** ThyroidXL có 4.093 bệnh nhân duy nhất, **0% chồng lấp bệnh nhân** giữa train / validation / test. Audit dữ liệu ghi nhận 35 cặp ảnh trùng nguyên byte (SHA-256) nhưng khác ROI annotation trong cùng phân vùng (24 train, 11 test; 0 xuyên split) và 39 bản ghi `age > 100` trong metadata; các mẫu này được gắn cờ minh bạch thay vì tự ý xóa.
- **Tập ngoài miền TN5000:** Không được dùng để huấn luyện, fit Nyúl, chọn mô hình hay điều chỉnh ngưỡng. Ca `004092` bị loại khỏi cohort primary (`n = 999`) do bất nhất kích thước XML (`677×432`) và JPEG (`718×500`); phân tích độ nhạy đủ `n = 1.000` cho kết quả gần như không đổi.

### Kiến trúc và pipeline

```text
ThyroidXL canonical manifest (4.093 bệnh nhân, tách theo patient_id)
        │
        ├── Train (7.635) ──► Trích xuất ROI (+15% ngữ cảnh)
        │                     ├── Hướng 1 (Rect + Pad): P_base / P_percentile / P_nyul
        │                     └── Hướng 2 (Square thực): P_square / P_square + HP20
        │                     ──► Aug siêu âm (chỉ train) ──► ResNet-18 (ImageNet)
        │
        └── Validation (1.906) ──► Chọn checkpoint (max Val AUC) + khóa ngưỡng Youden's J
                                              │
                                              ▼
                               Đánh giá một lần (không tái hiệu chuẩn)
                         ThyroidXL internal test (2.094) & TN5000 (999)
```

- **Mô hình chính:** **ResNet-18** khởi tạo ImageNet, thay lớp cuối thành 1 logit nhị phân; hàm mất mát `BCEWithLogitsLoss` có trọng số lớp (`pos_weight = 2.832831` theo ThyroidXL train), tối ưu `AdamW` (`lr = 1e-4`, `weight_decay = 1e-2`), cosine LR schedule, tối đa 50 epoch.
- **Hai hướng cấu hình đầu vào (50 lượt chạy = 10 cấu hình × 5 seed):**
  - *Hướng 1 (Crop chữ nhật + padding 224×224, batch size 32):* `P_base`, `P_percentile` (clip `p1–p99` theo từng crop), `P_nyul` (chuẩn hóa biểu đồ Nyúl fit một lần trên ThyroidXL train).
  - *Hướng 2 (Crop vuông pixel thực không padding 224×224, batch size 16, early stopping patience 8):* `P_square` (`[gray, gray, gray]`) và `P_square + HP20` (`[gray, gray, HP]` với residual lọc thông cao Gaussian $\sigma = 20$).
- **Tăng cường dữ liệu siêu âm (`C7_all`, áp dụng độc lập với $p = 0,5$ chỉ khi huấn luyện):** lật ngang (không lật dọc do tính định hướng suy giảm sóng âm), xoay nhẹ $\mathcal{U}(-8^\circ, +8^\circ)$, tương phản $c \sim \mathcal{U}(0,9925; 1,0075)$, dịch sáng $b \sim \mathcal{U}(-2; +2)$ và nhiễu speckle nhân $I \cdot (1 + \eta)$ với $\eta \sim \mathcal{N}(0, 0,005^2)$.
- **Mô hình đối chứng tuyến tính:** **Logistic Regression** trên 12 đặc trưng thủ công (thống kê cường độ, GLCM texture, tỷ lệ diện tích ROI) với `StandardScaler` và chọn `C` bằng 5-fold `StratifiedGroupKFold` theo bệnh nhân chỉ trên ThyroidXL train.

## 3. Kết quả chính

### Hiệu năng phân loại và hiệu chuẩn qua 50 mô hình (10 cấu hình × 5 seed)

Bảng dưới đây báo cáo `mean ± SD` qua 5 seed cho từng cấu hình ResNet-18 (cùng mô hình đối chứng Logistic Regression). Ngưỡng phân loại khóa bằng Youden's *J* trên ThyroidXL validation; ECE tính theo 10 khoảng đều trên `[0, 1]`.

| Pipeline đầu vào | Aug | Val AUC | ThyroidXL Test AUC | TN5000 Ext. AUC | TN5000 Sens / Spec (%) | TN5000 ECE ↓ |
|---|:-:|---:|---:|---:|---:|---:|
| **Logistic Regression (12 đặc trưng)** | — | 0.7206 | 0.7316 | 0.7644 | — | *(Brier: 0.420)* |
| `P_base` (Rect + Pad) | Không | 0.9168 ± 0.0031 | 0.9197 ± 0.0069 | 0.8109 ± 0.0188 | 71.5 / 74.2 | 0.302 ± 0.053 |
| `P_base` (Rect + Pad) | Có | **0.9272 ± 0.0015** | 0.9307 ± 0.0034 | 0.8121 ± 0.0201 | **76.9** / 69.5 | 0.246 ± 0.056 |
| `P_percentile` (Clip `p1–p99`) | Không | 0.9166 ± 0.0028 | 0.9245 ± 0.0023 | 0.8087 ± 0.0085 | 69.7 / 75.5 | 0.351 ± 0.020 |
| `P_percentile` (Clip `p1–p99`) | Có | 0.9251 ± 0.0039 | **0.9353 ± 0.0018** | 0.7933 ± 0.0259 | 53.8 / 85.4 | 0.374 ± 0.037 |
| `P_nyul` (Chuẩn hóa Nyúl) | Không | 0.9121 ± 0.0019 | 0.9129 ± 0.0061 | 0.7691 ± 0.0163 | 58.1 / 82.3 | 0.369 ± 0.033 |
| `P_nyul` (Chuẩn hóa Nyúl) | Có | 0.9259 ± 0.0021 | 0.9258 ± 0.0020 | 0.7876 ± 0.0121 | 54.3 / **86.0** | 0.376 ± 0.128 |
| `P_square` (Crop vuông pixel thực) | Không | 0.9086 ± 0.0038 | 0.9166 ± 0.0069 | 0.8040 ± 0.0491 | 67.9 / 77.5 | 0.302 ± 0.145 |
| `P_square` (Crop vuông pixel thực) | Có | 0.9229 ± 0.0028 | 0.9325 ± 0.0034 | 0.8307 ± 0.0173 | 73.5 / 76.7 | **0.211 ± 0.036** |
| `P_square + HP20` (Vuông + High-pass) | Không | 0.9099 ± 0.0022 | 0.9097 ± 0.0072 | 0.8205 ± 0.0290 | 62.7 / 84.2 | 0.293 ± 0.085 |
| `P_square + HP20` (Vuông + High-pass) | Có | 0.9180 ± 0.0046 | 0.9296 ± 0.0015 | **0.8321 ± 0.0266** | 73.9 / 75.3 | 0.283 ± 0.057 |

### Phát hiện cốt lõi

1. **Khoảng trống chuyển miền ~0,10 AUC vẫn tồn tại:** Trên mọi cấu hình, hiệu năng giảm từ `0,910–0,935` AUC (ThyroidXL test) xuống `0,769–0,832` AUC (TN5000 zero-shot). Đồng thời, lợi thế của ResNet-18 so với Logistic Regression thu hẹp từ ~`0,20` AUC nội miền xuống ~`0,05–0,07` AUC ngoài miền.
2. **Tăng cường dữ liệu siêu âm cải thiện nhất quán nội miền và giảm phương sai seed:** Tăng `+0,011` đến `+0,020` ThyroidXL test AUC trên cả 5 họ pipeline, nhưng không tự mình xóa bỏ domain shift.
3. **Chuẩn hóa cường độ không cải thiện đồng thời hai miền:** `P_nyul` làm giảm mạnh TN5000 AUC (`0,769–0,788`); `P_percentile + Aug` cao nhất nội miền (`0,935`) nhưng tụt ngoài miền (`0,793`), đẩy lệch ngưỡng khiến độ nhạy TN5000 rơi xuống mức nguy hiểm (`53,8%` và `54,3%`).
4. **Crop vuông pixel thực (`P_square + Aug`) cân bằng tốt nhất giữa phân biệt và hiệu chuẩn:** Đạt TN5000 AUC `0,831 ± 0,017` (tương đương `P_square + HP20 + Aug` ở mức `0,832 ± 0,027`, nằm trong biên nhiễu) và **ECE thấp nhất trên cả hai miền** (`0,061 ± 0,022` trên ThyroidXL test; `0,211 ± 0,036` trên TN5000; 5-seed ensemble đạt `0,8645` TN5000 AUC và `0,207` ECE).
5. **Bất định thống kê & lệch hiệu chuẩn ngược chiều:** Bootstrap theo cụm bệnh nhân (`10.000` lần lặp, 739 bệnh nhân ThyroidXL test) cho nửa độ rộng 95% CI là `±0,014–0,017`, chồng lấn mạnh giữa 5 pipeline có augmentation (xếp hạng nội miền mang tính mô tả). Về hiệu chuẩn, mọi mô hình đều **dự báo quá cao** trên ThyroidXL validation (`26,1%` ác tính) nhưng **đánh giá thấp có hệ thống** trên TN5000 (`73,1%` ác tính, `Mean P = 0,366–0,524`).
6. **Phân tích Grad-CAM & kiểm toán độ phân giải crop:** Tỷ trọng chú ý trong ROI tương quan mạnh với xác suất dự báo (`r = 0,80` ThyroidXL; `r = 0,70` TN5000); ca âm tính giả (FN) có chú ý trong nhân thấp rõ rệt (`0,44` / `0,40` so với `0,76` / `0,68` ở TP), nhưng chú ý đúng vào nhân vẫn có thể gây dương tính giả tự tin. Ngoài ra, kiểm toán không huấn luyện trên `16.633` ảnh cho thấy `p_squared 224 (BILINEAR)` làm suy hao mạnh tần số cao trên nhân lớn (`>448 px`), định hướng bước tiếp theo sang `Fixed Native-Pixel 384 × 384 (LANCZOS) + roi_mask`.

## 4. Cấu trúc thư mục nộp bài

```text
submissions/thyroid_ultrasound_cross_dataset_augmentation_n18/
├── submission.json                  # Thông tin nhóm, đề tài, MSSV thành viên
├── README.md                        # Tóm tắt dự án, kết quả chính & hướng dẫn tái lập
├── requirements.txt                 # Phiên bản thư viện Python cố định (Python 3.12)
├── report/
│   ├── FINAL_20261211_176060_N18_Thyroid nodule classification using ultrasound images.docx
│   ├── Phu_luc_FAIR_TRIPOD_AI_PROBAST_AI_N18.docx
│   ├── final_results_comparison.md
│   ├── comparison_report_crop_context.md
│   ├── reliability_diagram_validation.png
│   ├── references.bib               # Danh mục tài liệu tham khảo (DOI đã xác minh)
│   └── bai_kiem_tra/                # Hồ sơ Bài kiểm tra 1, 2, 3 (Exam Sheets 1–3)
├── slides/
│   ├── FINAL_20261211_176060_N18_Thyroid nodule classification using ultrasound images.pptx
│   ├── slides_ban_moi_gradcam.pptx
│   └── Thyroid_nodule_classification_TN5000_preprocess_metrics.pptx
├── docs/
│   ├── 01_CLINICAL_QUESTION_TEMPLATE.md ... 08_PROJECT_REFLECTION_TEMPLATE.md
│   ├── CLAIM_REGISTER.md            # Sổ đăng ký 14 tuyên bố (C01–C14) gắn bằng chứng
│   └── ai_disclosure_log.md         # Nhật ký & tuyên bố sử dụng công cụ AI
├── src/
│   ├── README.md                    # Hướng dẫn chi tiết từng lệnh chạy
│   ├── FOLDER_STRUCTURE.md          # Mô tả luồng dữ liệu & kiến trúc mã nguồn
│   ├── run_gradcam.py               # Sinh Grad-CAM định lượng cho 10 checkpoint
│   └── scripts/
│       ├── audits/                  # Audit dữ liệu, augmentation, suy hao thông tin resize
│       ├── data_loading/            # Tạo manifest canonical và dataset loader
│       ├── data_preparation/        # Chuẩn bị và khám phá dữ liệu ThyroidXL
│       ├── modeling/                # Kiến trúc ResNet-18 và bộ độ đo (metrics.py)
│       ├── preprocessing/           # Profile tiền xử lý (P_base, P_percentile, P_nyul, P_square, HP) & QC
│       └── training/                # Huấn luyện, ablation, provenance và điều phối thí nghiệm
└── outputs/
    ├── analysis_seed/results_A/     # Kết quả tổng hợp calibration, ensemble & reliability diagram
    ├── gradcam_20261212/            # Bảng tổng hợp Grad-CAM trên ThyroidXL & TN5000
    ├── explainability_baseline/     # Ảnh minh họa Grad-CAM overlay (mẫu kiểm chứng)
    ├── crop_context_comparison/     # Preflight & báo cáo so sánh ngữ cảnh crop
    ├── tn5000_image_quality_audit/  # Kiểm toán chất lượng ảnh TN5000 & biểu đồ phân bố
    ├── extracted/                   # Tóm tắt kiểm toán TN5000 (`tn5000_data_audit_summary.json`)
    └── models_summary/              # `summary_metrics.json` của toàn bộ 50 runs & ablation seed 42
```

Xem [src/FOLDER_STRUCTURE.md](src/FOLDER_STRUCTURE.md) để biết chi tiết cấu trúc mã nguồn và [src/README.md](src/README.md) để xem đầy đủ lệnh chạy.

## 5. Cách chạy lại (Reproducibility)

### 5.1. Cài đặt môi trường (`requirements.txt`)

Yêu cầu **Python 3.12** (đã kiểm chứng trên `3.12.5` CPU và `3.12.10` CUDA 12.4):

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate

# Cài đặt thư viện lõi cố định phiên bản (thêm --extra-index-url https://download.pytorch.org/whl/cu124 nếu dùng GPU CUDA 12.4)
pip install -r requirements.txt
```

### 5.2. Chuẩn bị dữ liệu (Dataset)

Dữ liệu ảnh thô và checkpoint nặng không được commit vào Git (theo quy tắc quyền riêng tư và giới hạn 10 MB/tệp):
- **ThyroidXL:** Đặt dữ liệu tải từ nguồn công bố Duong Viet et al. (MICCAI 2025, DOI https://doi.org/10.1007/978-3-032-05182-0_60) vào `src/data/raw/ThyroidXL/`.
- **TN5000:** Tải bản phát hành Figshare v1 (`TN5000_forReview.zip`, DOI https://doi.org/10.6084/m9.figshare.28455641.v1, bài báo https://www.nature.com/articles/s41597-025-05757-4) vào `src/data/TN5000_forReview.zip`.

### 5.3. Lệnh tái lập pipeline

Chạy từ thư mục `src/` (tất cả lệnh sử dụng đường dẫn tương đối và cố định hạt giống ngẫu nhiên):

```bash
cd src

# 1. Tạo canonical manifest bất biến từ dữ liệu thô và fit mốc Nyúl CHỈ trên ThyroidXL train
python -m scripts.data_loading.build_canonical_manifests
python -m scripts.preprocessing.fit_nyul_landmarks

# 2. Kiểm tra đơn vị & smoke test pipeline
python -m unittest scripts.preprocessing.test_preprocess_v20 scripts.preprocessing.test_preprocessing_screening scripts.training.test_preprocessing_screening -v
python -m scripts.training.sanity_check_pipeline

# 3. Huấn luyện sàng lọc / chạy mô hình với seed cố định (dùng --dry-run để xem trước lệnh)
python -m scripts.training.run_preprocessing_screening --seed 42 --dry-run
python -m scripts.training.train --help

# 4. Đánh giá sau khóa trên ThyroidXL internal test và TN5000 primary
python -m scripts.training.run_preprocessing_screening --seed 42 --evaluate-tn5000

# 5. Chạy Grad-CAM định lượng trên các checkpoint đã khóa
python run_gradcam.py
```

Không sử dụng ThyroidXL internal test hoặc TN5000 để chọn profile tiền xử lý, $\sigma$, checkpoint hay ngưỡng phân loại.

## 6. Giới hạn và lưu ý

- **Oracle ROI:** Kết quả phản ánh phân loại trên vùng bounding box chuẩn vàng, không đại diện cho hệ thống phát hiện + phân loại tự động đầu-cuối.
- **Biến gây nhiễu kỹ thuật và tập seed:** Hướng 1 (`P_base`, `P_percentile`, `P_nyul`) dùng `batch size = 32` và các tập seed độc lập giữa từng pipeline, trong khi Hướng 2 (`P_square`, `P_square + HP20`) dùng `batch size = 16` kèm early stopping; so sánh giữa hai hướng cần diễn giải thận trọng.
- **Phạm vi dữ liệu ngoài miền:** Mới đánh giá trên một trung tâm ngoài duy nhất (TN5000) có tỷ lệ ác tính chênh lệch lớn (`73,1%` vs. `26,1%`) và không có mã bệnh nhân (`patient_id`) nên đánh giá ngoài thực hiện ở cấp ảnh.
- **Chưa tái hiệu chuẩn hậu nghiệm & chưa có kiểm định ghép cặp toàn phần:** Xác suất thô bị lệch hiệu chuẩn nặng khi chuyển miền và cần recalibration tại cơ sở triển khai; kiểm định ghép cặp $\Delta\text{AUC}$ giữa toàn bộ các pipeline vẫn đang mở cho bước tiếp theo.
- **Không phải khuyến nghị lâm sàng:** Kết quả phục vụ nghiên cứu khoa học và kỹ thuật y sinh, không xác nhận an toàn hay hiệu quả triển khai lâm sàng độc lập.

## 7. Tài liệu tham khảo và bằng chứng

- **Bằng chứng nội bộ:** Sổ đăng ký tuyên bố gắn đường dẫn bằng chứng tại [docs/CLAIM_REGISTER.md](docs/CLAIM_REGISTER.md) (14 tuyên bố `C01–C14`); báo cáo cuối kỳ, phụ lục FAIR/TRIPOD+AI/PROBAST+AI và danh mục BibTeX nằm trong [report/](report/) (`report/references.bib`); kết quả chạy 50 runs, calibration và Grad-CAM nằm trong [outputs/](outputs/).
- **ThyroidXL:** Duong Viet et al. (MICCAI 2025), DOI [`10.1007/978-3-032-05182-0_60`](https://doi.org/10.1007/978-3-032-05182-0_60)
- **TN5000:** [Bài báo bộ dữ liệu (Scientific Data, 2025)](https://www.nature.com/articles/s41597-025-05757-4) · [Figshare release v1](https://doi.org/10.6084/m9.figshare.28455641.v1)

## 8. Đóng góp tác giả (CRediT) & Khai báo sử dụng AI

| Thành viên (MSSV) | Vai trò CRediT |
|---|---|
| `202414875` | Conceptualization, Data curation, Methodology, Software (pipeline tiền xử lý & huấn luyện Hướng 1, kiểm toán dữ liệu), Validation, Writing – original draft & review |
| `202414879` | Conceptualization, Formal analysis, Investigation, Software (pipeline Hướng 2 `P_square`/`HP20`, calibration, Grad-CAM, audit suy hao resize), Visualization, Validation, Writing – review & editing |

- **AI and AI-Assisted Technologies Disclosure:** Chi tiết công cụ AI đã sử dụng, mục đích và quy trình kiểm chứng độc lập được ghi nhận đầy đủ tại [docs/ai_disclosure_log.md](docs/ai_disclosure_log.md) và `report/bai_kiem_tra/kiem_tra_lan_3.md` (Mục F). Nhóm chịu trách nhiệm 100% về toàn bộ nội dung khoa học, mã nguồn và số liệu báo cáo.
