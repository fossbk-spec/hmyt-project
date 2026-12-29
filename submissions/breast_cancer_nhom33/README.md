# Tóm tắt bài làm

- **Đề tài:** Predicting Breast Cancer Outcomes (`breast_cancer`)
- **Nhóm:** 33
- **Thành viên (MSSV & vai trò CRediT):**
  - `202414830` — Data curation, Methodology, Software
  - `202414846` — Formal analysis, Investigation, Writing
- **Mô hình chính:** XGBoost, Gradient Boosting, Logistic Regression (Baseline EBM), kèm Random Forest và Extra Trees trong thực nghiệm so sánh.
- **Random seed cố định:** `42`
- **Lưu ý học thuật:** Mô hình chỉ phục vụ mục đích nghiên cứu học thuật, **không** dùng thay thế chẩn đoán hoặc ra quyết định lâm sàng trực tiếp.

### Bài toán & Pipeline chống rò rỉ (Zero-Leakage)

Dự án xây dựng pipeline dự đoán trạng thái sống còn (nhị phân: `Alive = 0`, `Dead = 1`) cho bệnh nhân ung thư vú xâm lấn trên dữ liệu **SEER Research Data (2000–2022)**:

1. **Khám phá & làm sạch dữ liệu (`src/eda.ipynb`, `src/preprocessing.ipynb`):**
   - Quy đổi các mã thiếu ẩn của SEER (`Blank`, `TX`, `NX`, `UNK`, `Unknown`, `Tumor Size ≥ 990`, `Nodes ≥ 90`) thành `NaN`.
   - Loại bỏ biến rò rỉ tương lai (`Survival months`) và biến định danh (`Patient ID` chỉ dùng để chia tập).
2. **Chia tập Zero-Leakage:**
   - Dùng `GroupShuffleSplit` 80/20 theo `Patient ID` (`79,995` Train / `20,005` Test; `79,404` / `19,851` bệnh nhân).
   - Có `assert train_patients.isdisjoint(test_patients)` đảm bảo **Train ∩ Test = ∅**.
3. **Tiền xử lý & cân bằng dữ liệu:**
   - Impute (median/mode), biến đổi Yeo-Johnson, mã hóa One-Hot / Ordinal **chỉ fit trên Train**.
   - So sánh 5 mô hình kèm **Ablation Study** với `SMOTETomek` (áp dụng in-fold trong 5-fold CV và chỉ trên Train khi đánh giá Test).
4. **Đánh giá & XAI (`src/Model_selection.ipynb`):**
   - Hệ thống đa độ đo: ROC-AUC, PR-AUC, Sensitivity (Recall), Specificity, F1-Score tại ngưỡng tối ưu Youden's $J^*$, Brier Score, Calibration Slope & CITL.
   - 95% CI (Bootstrap 1,000 lần theo bản ghi) và giải thích đặc trưng bằng **SHAP** (`TreeExplainer`), đối chiếu Odds Ratio (OR) & VIF.

### Kết quả nổi bật (Independent Test, $N = 20,005$)

| Mô hình | ROC-AUC | PR-AUC | F1-Score | Recall (Dead) | Specificity | Ngưỡng $J^*$ | Brier Score | Calibration Slope | CITL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.8226** | **0.7404** | 0.6689 | 68.6% | **79.7%** | 0.489 | 0.1580 | 1.191 | 0.0021 |
| **Gradient Boosting** | **0.8226** | 0.7383 | **0.6701** | 70.9% | 77.4% | 0.473 | **0.1579** | 1.190 | 0.0022 |
| **Logistic Regression (EBM)** | 0.8082 | 0.7263 | 0.6619 | **73.0%** | 73.6% | 0.485 | 0.1640 | **1.010** | 0.0022 |

> *Ghi chú:* ROC-AUC, PR-AUC, Recall, F1 được đánh giá từ mô hình huấn luyện trên dữ liệu cân bằng (`SMOTETomek`); Brier Score, Calibration Slope và CITL được tính từ mô hình huấn luyện trên dữ liệu gốc (không resample) để phản ánh đúng xác suất tiên lượng.

## Cấu trúc thư mục

```text
submissions/breast_cancer_nhom33/
├── README.md                     # Tóm tắt dự án & hướng dẫn tái lập
├── requirements.txt              # Danh sách 12 thư viện cố định phiên bản
├── report/                       # Báo cáo IEEE (.docx), APPENDIX.docx, references.bib
│   ├── bai_kiem_tra/             # Hồ sơ tự kiểm tra KT1, KT2, KT3 & README đối chiếu
│       └── README.md             # Cấu trúc thư mục bai_kiem_tra
        └── kiem_tra_lan_1.pdf
        └── kiem_tra_lan_2.md
        └── kiem_tra_lan_3.md
    ├── 176060_N33_Predicting Breast Cancer Outcomes.docx
    ├── 176060_N33_Predicting Breast Cancer Outcomes.pdf
    ├── APPENDIX.docx
    ├── references.bib
│   └── docs/
│       └── ai_disclosure_log.md  # Nhật ký khai báo sử dụng AI
├── slides/                       # Slide thuyết trình bảo vệ (.pptx)
    ├── 176060_N33_Predicting_Breast_Cancer_Outcomes.pptx
    └── 176060_N33_Predicting_Breast_Cancer_Outcomes.pdf
└── src/
    ├── eda.ipynb                 # Khám phá & thẩm định dữ liệu (EDA)
    ├── preprocessing.ipynb       # Làm sạch, chia tập Zero-Leakage, tiền xử lý, resample
    └── Model_selection.ipynb     # Huấn luyện 5 mô hình, Ablation, Calibration, Bootstrap, SHAP
```

## Cách chạy lại (Reproducibility)

### 1. Dữ liệu đầu vào
- **Dataset:** *Incidence - SEER Research Data, 17 Registries, Nov 2024 Sub (2000–2022)* (100,000 dòng × 17 cột).
- **SHA-256:** `936e60f02705ada00b7831de91f07a37ef429660b9ece71a8ec0fa173dae721e`
- **Lưu ý bản quyền (DUA):** Dữ liệu SEER yêu cầu ký **Data Use Agreement (DUA)** nên **không được phép** đính kèm trực tiếp trong repository. Vui lòng đăng ký và tải hợp lệ tại https://seer.cancer.gov/data/access.html.
- **Đặt file:** Đặt file `SEER_Breast_Cancer.csv` vào thư mục `data/` (nếu chạy local) hoặc `MyDrive/N33/04 Datasets/` trên Google Drive cá nhân (nếu chạy Colab).

### 2. Cài đặt môi trường (Local)
```bash
git clone https://github.com/imissh3r-tester/hmyt-project.git
cd hmyt-project/submissions/breast_cancer_nhom33
python -m venv .venv
source .venv/bin/activate   # Trên Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Thứ tự chạy & hướng dẫn thực thi
- **Thứ tự bắt buộc:** `src/eda.ipynb` → `src/preprocessing.ipynb` → `src/Model_selection.ipynb`
- **Môi trường & thời gian dự kiến:** Python `3.13.15` · Random seed `42` · ~5–10 phút trên CPU (hoặc Colab free tier), không bắt buộc GPU.

**Cách A — Google Colab (môi trường gốc):**
1. Mở lần lượt 3 notebook trong `src/` theo đúng thứ tự trên.
2. Kết nối Google Drive (`drive.mount('/content/drive')`) và chỉnh lại biến đường dẫn nếu cần.
3. Cài bổ sung thư viện (nếu thiếu):
   ```bash
   !pip install -q gdown imbalanced-learn statsmodels shap wandb
   ```
4. Tắt W&B nếu không có API key (`os.environ["WANDB_MODE"] = "offline"`) rồi chọn **Runtime → Run all**.

**Cách B — Local (CLI):**
```bash
# Đảm bảo đã bỏ drive.mount / sửa biến load_path về thư mục data/
export WANDB_MODE=offline  # Windows CMD: set WANDB_MODE=offline
jupyter nbconvert --to notebook --execute --inplace src/eda.ipynb src/preprocessing.ipynb src/Model_selection.ipynb
```
