# Xử lý Dữ liệu Khuyết Thang điểm Nhận thức & Phân loại Giai đoạn Bệnh Alzheimer (ADNI)

---
**Tóm tắt bài làm**
* **Đề tài:** `3.2` (`sa_sut_tri_tue`) — Xử lý dữ liệu khuyết trong phân loại tiến trình bệnh Alzheimer (3 lớp: `CN` → `MCI` → `AD`)
* **Nhóm:** `nhom04` (`20233800`, `20233740`)
* **Mô hình chính:** Pipeline chống rò rỉ dữ liệu (Zero Data Leakage) kết hợp điền khuyết đa biến (`missForest` / `MICE`) với `XGBoost`, `LightGBM`, `Random Forest`, `Logistic Regression`, `Soft Voting Ensemble` + Hiệu chuẩn xác suất (`CITL`, `Calibration Slope`, `Brier`) + giải thích `TreeSHAP`
* **Kết quả nổi bật:** Xem bảng kết quả tái lập đầy đủ trong `results/` (truy vết 100% tới output code) và báo cáo tổng hợp `report/bai_kiem_tra/kiem_tra_lan_3.md`.

---

## 1. Cài đặt môi trường

Yêu cầu Python 3.11+ (đã kiểm chứng trên Python 3.11.9, Windows 64-bit). Cài đặt các thư viện đã khóa phiên bản cứng:

```bash
pip install -r requirements.txt
```

*(Bản sao giống hệt nằm tại `src/requirements.txt`.)*

---

## 2. Chuẩn bị dữ liệu ADNI gốc (`.rda` hoặc `.csv`)

Dữ liệu nguồn **không được commit** lên repository theo thỏa thuận sử dụng dữ liệu ADNI (**ADNI Data Use Agreement — DUA**). Tải gói dữ liệu R **`ADNIMERGE2`** từ [ADNI LONI](https://adni.loni.usc.edu/) (xem thêm [src/ADNIMERGE2_README.md](src/ADNIMERGE2_README.md)). Script [src/src/build_cohort.py](src/src/build_cohort.py) hỗ trợ trực tiếp cả định dạng `.rda` và `.csv`.

Các bảng ADNI chính được tích hợp (`8` bảng cho cohort mô hình `3.485 × 33`, `SHA-256: a6572e75edd8d738c0ac08d204cb7457ec6a7cad9956ffcbd4e262e5638cd501`; cộng `3` bảng `PTDEMOG`, `MOCA`, `NEUROBAT` cho phân tích EDA thô 10 bảng):
- `ADSP_PHC_DEMODX`, `APOERES`, `MMSE`, `CDR`, `ADAS`, `FAQ`, `ADSP_PHC_COGN`, `ADSP_PHC_T1_FS`

---

## 3. Chạy lại toàn bộ Pipeline (một lệnh duy nhất)

Từ thư mục `submissions/sa_sut_tri_tue_nhom04/`:

```bash
python src/run_all.py --adni-dir <duong_dan_thu_muc_ADNIMERGE2_data> --out-dir results
```

Lệnh trên sẽ tạo file cohort/split trung gian trong **thư mục tạm ngoài repo** (tự động xóa sau khi chạy xong để đảm bảo không rò rỉ dữ liệu bệnh nhân), lần lượt chạy:
1. Tích hợp dữ liệu (`src/src/build_cohort.py`)
2. Kiểm toán đặc trưng & chia tập theo `RID` 70/15/15 + `assert_no_rid_overlap` (`src/src/m2_feature_selection.py`, `src/src/m2_split.py`)
3. So sánh điền khuyết 15% masking (`src/src/m2_imputation_comparison.py`) & Baseline LR/RF (`src/src/m2_baseline.py`)
4. 4 thí nghiệm Ablation & Proposed Benchmark trên Validation (`src/src/m3_ablation.py`, `src/src/m3_models.py`)
5. Mở khóa Test khóa kín (`n = 523`), Calibration (`CITL`, `Slope`, `Brier`, Reliability Diagrams), 1.000× Bootstrap 95% CI và `TreeSHAP` (`src/src/m4_evaluation.py`)

---

## 4. Cấu trúc thư mục bài nộp

```text
sa_sut_tri_tue_nhom04/
├── README.md                          # Hướng dẫn tổng quan & lệnh tái lập (file này)
├── submission.json                    # Manifest chuẩn (topic_slug, topic_id, group_code, members MSSV, milestone)
├── requirements.txt                   # Phiên bản thư viện Python khóa cứng (==)
├── docs/
│   └── ai_disclosure_log.md           # Nhật ký khai báo sử dụng AI & cách kiểm chứng
├── results/                           # Bảng CSV/JSON output tái lập + plots/ (không chứa dữ liệu bệnh nhân)
├── report/
│   ├── bai_kiem_tra/                  # Hồ sơ gộp 3 bài kiểm tra (KT1, KT2 nguyên bản, KT3 + maDMP)
│   │   ├── README.md                  # Mục lục 3 bài kiểm tra, ngày nộp & SHA gốc
│   │   ├── kiem_tra_lan_1.pdf         # KT1 đã che họ tên (chỉ giữ MSSV 20233740)
│   │   ├── kiem_tra_lan_2.md          # KT2 nguyên bản tại commit f81f1f7 (không sửa)
│   │   ├── kiem_tra_lan_3.md          # KT3 tổng hợp (Pipeline, Review, QLDA, RDM, Tự thẩm định)
│   │   └── dmp.json                   # maDMP (RDA DMP Common Standard v1.1 — điểm thưởng)
│   ├── references.bib                 # 19 tài liệu tham khảo đã xác minh DOI qua Crossref API
│   ├── report.docx                    # Báo cáo Word (tách GVHD, bỏ email, giải trình PHC & 3 lớp)
│   ├── report.pdf                     # Báo cáo PDF đồng bộ
│   └── result/                        # Các hình ảnh gốc đưa vào báo cáo
├── slides/
│   └── sa_sut_tri_tue_nhom04.pptx     # Slide thuyết trình
└── src/
    ├── run_all.py                     # Wrapper chạy toàn bộ pipeline M1 -> M4 bằng 1 lệnh
    ├── run_milestone2.py
    ├── run_milestone3.py
    ├── run_milestone4.py
    ├── requirements.txt
    ├── ADNIMERGE2_README.md
    ├── README_milestone.md
    └── src/                           # Package module chính (đã sửa lỗi tên từ src_milstone/)
        ├── __init__.py
        ├── build_cohort.py
        ├── m2_feature_selection.py
        ├── m2_split.py
        ├── m2_pipeline.py
        ├── m2_imputation_comparison.py
        ├── m2_baseline.py
        ├── m3_models.py
        ├── m3_tracking.py
        ├── m3_ablation.py
        └── m4_evaluation.py
```
