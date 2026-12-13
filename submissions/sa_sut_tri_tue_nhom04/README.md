# Xử lý Dữ liệu Khuyết Thang điểm Nhận thức & Phân loại Giai đoạn Bệnh Alzheimer (ADNI)

---
**Tóm tắt bài làm**
* **Đề tài:** Xử lý dữ liệu khuyết trong phân loại tiến trình bệnh Alzheimer (3 lớp: CN / MCI / AD)
* **Nhóm:** 04
* **Mô hình chính:** Pipeline chống rò rỉ dữ liệu (Zero Data Leakage) kết hợp điền khuyết đa biến (missForest / MICE) với XGBoost, LightGBM, Random Forest, Logistic Regression, Soft Voting Ensemble (cân bằng trọng số lớp) và giải thích mô hình bằng TreeSHAP
* **Kết quả nổi bật:** Trên tập Test độc lập ($N = 523$, 1.000 lần Bootstrap):
  * **XGBoost:** Macro-F1 = 0,8182 (95% CI: [0,782–0,851]), ROC-AUC (OvR) = 0,9358, Brier Score = 0,0888
  * **LightGBM & Logistic Regression:** Độ nhạy (Recall) lớp AD = 87,34% (NPV = 97,7%)
  * **Soft Voting Ensemble:** Balanced Accuracy = 0,8213, Macro-F1 = 0,8127

---

## 1. Cài đặt môi trường

Yêu cầu Python >= 3.10 (đã kiểm thử đầy đủ trên Python 3.12). Di chuyển vào thư mục mã nguồn `src/` và cài đặt các thư viện cần thiết:

```bash
cd src
pip install -r requirements.txt
```

---

## 2. Chuẩn bị dữ liệu ADNI gốc (`.rda`) & Tạo file CSV tổng hợp

Dữ liệu nguồn không được đính kèm trong repository/PR theo thỏa thuận sử dụng dữ liệu ADNI (ADNI Data Use Agreement). Người dùng cần tải gói dữ liệu R **`ADNIMERGE2`** từ [ADNI LONI](https://adni.loni.usc.edu/) (xem thêm hướng dẫn tải gốc tại [ADNIMERGE2_README.md](ADNIMERGE2_README.md)), giải nén thư mục `data/` chứa các file `.rda` và đặt vào `src/data/` (tức `<repo>/src/data/`).

### 2.1. Chi tiết các bảng ADNI gốc được sử dụng

Pipeline phân tách rõ 2 tác vụ tạo dữ liệu từ các file `.rda` trong `src/data/`:

1. **Tập dữ liệu tổng hợp chính cho mô hình ML (`src/adni_eda/adni_baseline_cn_mci_ad.csv`, 3,485 dòng × 33 cột) — Gộp từ 8 bảng ADNI:**
   | STT | Bảng `.rda` | Cách lọc / rút trích baseline | Các cột đầu ra |
   |---:|---|---|---|
   | 1 | `ADSP_PHC_DEMODX.rda` | `PHC_Visit == 1` & `PHC_Diagnosis in {1,2,3}` (`1→CN`, `2→MCI`, `3→AD`) | `RID`, `PTID`, `Diagnosis`, `Age`, `Sex`, `Sex_Label`, `Education`, `Ethnicity`, `Race`, `Diagnosis_Date` |
   | 2 | `APOERES.rda` | Lọc `GENOTYPE` không rỗng, giữ duy nhất 1 dòng / `RID` | `GENOTYPE`, `APOE4_Count` (số alen `'4'`) |
   | 3 | `MMSE.rda` | Sắp xếp `(RID, VISDATE)`, bỏ NaN `MMSCORE`, lấy lần đo đầu tiên theo `RID` | `MMSCORE` |
   | 4 | `CDR.rda` | Sắp xếp `(RID, VISDATE)`, bỏ NaN `(CDGLOBAL, CDRSB)`, lấy lần đo đầu tiên | `CDGLOBAL`, `CDRSB` |
   | 5 | `ADAS.rda` | Sắp xếp `(RID, VISDATE)`, bỏ NaN `TOTAL13`, lấy lần đo đầu tiên | `ADAS11` (`TOTSCORE`), `ADAS13` (`TOTAL13`) |
   | 6 | `FAQ.rda` | Sắp xếp `(RID, VISDATE)`, bỏ NaN `FAQTOTAL`, lấy lần đo đầu tiên | `FAQTOTAL` |
   | 7 | `ADSP_PHC_COGN.rda` | Lọc `PHC_Visit == 1` (điểm tổng hợp IRT đã hài hòa hóa) | `Composite_Memory` (`PHC_MEM`), `Composite_Executive` (`PHC_EXF`), `Composite_Language` (`PHC_LAN`), `Composite_Visuospatial` (`PHC_VSP`) |
   | 8 | `ADSP_PHC_T1_FS.rda` | Lọc `PHC_Visit == 1` (FreeSurfer đã hiệu chỉnh ComBat) | 8 cột `_combat` + 3 biến tổng hợp `Hippocampus_Total`, `Ventricles_Total`, `Entorhinal_Thickness_Avg` |

   *(Gộp `LEFT JOIN` theo khóa bệnh nhân `RID` xuất phát từ bảng `ADSP_PHC_DEMODX`.)*

2. **Tập dữ liệu EDA thô đa thang đo (`src/adni_eda/adni_raw_cognitive_missing_cohort.csv`, 3,485 dòng × 32 cột) — Gộp từ 10 bảng ADNI:**
   - Gồm 7 bảng chung (`ADSP_PHC_DEMODX`, `APOERES`, `MMSE`, `CDR`, `ADAS`, `FAQ`, `ADSP_PHC_T1_FS`) **cộng thêm 3 bảng thô**:
     - `PTDEMOG.rda` → `Marital_Status` (`PTMARRY`)
     - `MOCA.rda` → `MOCA_Total` (`MOCA`)
     - `NEUROBAT.rda` → `Logical_Mem_Imm` (`LIMMTOTAL`), `Logical_Mem_Del` (`LDELTOTAL`), `Trails_A` (`TRAASCOR`), `Trails_B` (`TRABSCOR`), `Boston_Naming` (`BNTTOTAL`), `Digit_Span` (`DIGITSCOR`), `Clock_Draw` (`CLOCKSCOR`)
   - Tập 10 bảng này phục vụ phân tích trực tiếp tỷ lệ khuyết theo từng thang đo/giao thức ADNI trước khi chuyển sang 4 điểm tổng hợp hài hòa hóa của `ADSP_PHC_COGN.rda`.

### 2.2. Chạy script tạo file tổng hợp

Đứng tại thư mục `src/` (nơi chứa các file `run_milestone*.py`), sử dụng script [`src/src/build_cohort.py`](src/build_cohort.py) (tự động tạo thư mục `adni_eda/` nếu chưa có sẵn):

```bash
# Tạo adni_eda/adni_baseline_cn_mci_ad.csv (8 bảng ADNI)
python src/build_cohort.py

# Hoặc tạo đồng thời cả 2 file (8 bảng chính + 10 bảng raw EDA)
python src/build_cohort.py --raw-eda
```

Tham số tuỳ chọn:
- `--data-dir <path>`: chỉ định thư mục chứa các file `.rda` (mặc định `<repo>/src/data`).
- `--output <path>`: đường dẫn file CSV đầu ra chính (mặc định `<repo>/src/adni_eda/adni_baseline_cn_mci_ad.csv`).

---

## 3. Cơ chế `DATA_PATH` và Kiểm tra chạy trực tiếp `src/src/m2_feature_selection.py`

Trong [`src/src/m2_feature_selection.py`](src/m2_feature_selection.py), đường dẫn dữ liệu mặc định được neo theo gốc project mã nguồn `src/` (chạy được cả từ `<repo>/src` lẫn từ `<repo>/src/src`) và tự động phân giải qua hàm `resolve_data_path()` theo thứ tự ưu tiên:

1. Biến môi trường `ADNI_DATA_PATH` (nếu được thiết lập).
2. `<repo>/src/adni_eda/adni_baseline_cn_mci_ad.csv`
3. `<repo>/src/data/adni_baseline_cn_mci_ad.csv`
4. `<repo>/src/artifacts/adni_baseline_cn_mci_ad.csv`
5. `<repo>/src/adni_baseline_cn_mci_ad.csv`
6. **Tự động tạo từ `src/data/*.rda`**: Nếu file CSV chưa tồn tại nhưng thư mục `src/data/` đã có đủ 8 bảng `.rda` bắt buộc, `load_and_prep()` tự động gọi `src/build_cohort.py` để tạo `src/adni_eda/adni_baseline_cn_mci_ad.csv` rồi tiếp tục chạy ngay. Nếu thiếu cả CSV lẫn `.rda`, script báo lỗi `FileNotFoundError` liệt kê chính xác từng bảng `.rda` còn thiếu và lệnh khắc phục.

Kiểm tra chạy độc lập bước Feature Audit (đứng tại `<repo>/src`, xuất `src/config/feature_config.json`):

```bash
python src/m2_feature_selection.py
```

---

## 4. Thứ tự chạy toàn bộ Pipeline (Milestones 2 → 4)

Đứng tại thư mục `<repo>/src/` để thực thi lần lượt các bước:

```bash
cd src

# 1. (Tuỳ chọn) Tạo file dữ liệu tổng hợp từ data/*.rda
python src/build_cohort.py

# 2. Chạy Milestone 2: Audit feature, chia Train/Val/Test (70/15/15 theo RID),
#    so sánh imputation (Mean/KNN/MICE) và baseline models (LR, RF)
python run_milestone2.py

# 3. Chạy Milestone 3: LightGBM, XGBoost, Voting Ensemble, Protocol-Missing Ablation
python run_milestone3.py

# 4. Chạy Milestone 4: Đánh giá cuối cùng trên Test set & phân tích SHAP
python run_milestone4.py
```

Các kết quả chia tập dữ liệu và mô hình được lưu vào thư mục `src/artifacts/`.

---

## 5. Cấu trúc thư mục chính

```text
sa_sut_tri_tue_nhom04/
├── report/                           # Báo cáo tổng hợp & tài liệu tham khảo
│   ├── result/                       # Biểu đồ, bảng kết quả đưa vào báo cáo
│   ├── .gitkeep
│   ├── kiem_tra_lan_2.md
│   ├── references.bib
│   ├── report.docx
│   └── report.pdf
├── slides/                           # Slide thuyết trình của nhóm
│   ├── .gitkeep
│   └── sa_sut_tri_tue_nhom04.pptx
└── src/                              # Thư mục gốc của mã nguồn & pipeline thực nghiệm
    ├── README.md                     # Tài liệu hướng dẫn chạy mã nguồn (file này)
    ├── ADNIMERGE2_README.md          # Tài liệu gốc của gói dữ liệu R ADNIMERGE2
    ├── requirements.txt
    ├── __init__.py
    ├── .gitkeep
    ├── run_milestone2.py
    ├── run_milestone3.py
    ├── run_milestone4.py
    ├── src/                          # Package chứa các module xử lý chính
    │   ├── build_cohort.py           # Tạo CSV tổng hợp từ 8 / 10 bảng ADNI (.rda)
    │   ├── m2_feature_selection.py   # Audit feature, chống rò rỉ nhãn & phân giải DATA_PATH
    │   ├── m2_split.py               # Chia Train/Val/Test phân tầng theo RID (seed=42)
    │   ├── m2_pipeline.py            # ColumnTransformer anti-leakage (fit riêng trên Train)
    │   ├── m2_imputation_comparison.py
    │   ├── m2_baseline.py
    │   ├── m3_models.py
    │   ├── m3_tracking.py
    │   ├── m3_ablation.py
    │   └── m4_evaluation.py
    ├── data/                         # Đặt các file .rda từ ADNIMERGE2 (gitignored)
    ├── adni_eda/                     # CSV tổng hợp & biểu đồ EDA (CSV/PNG gitignored)
    └── artifacts/                    # Kết quả split, metrics, plots đầu ra (gitignored)
```
