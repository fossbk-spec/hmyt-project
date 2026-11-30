# Tóm tắt bài làm

- **Đề tài:** Xử lý dữ liệu khuyết trong phân loại tiến trình bệnh Alzheimer (3 lớp: CN / MCI / AD)
- **Nhóm:** N04
- **Mô hình chính:** Pipeline chống rò rỉ dữ liệu (Zero Data Leakage) kết hợp điền khuyết đa biến (`missForest` / `MICE`) với `XGBoost`, `LightGBM`, `Random Forest`, `Logistic Regression`, `Soft Voting Ensemble` (cân bằng trọng số lớp) và giải thích mô hình bằng `TreeSHAP`
- **Kết quả nổi bật:** Trên tập Test độc lập ($N = 523$, 1.000 lần Bootstrap):
  - `XGBoost`: **Macro-F1 = 0,8182** (95% CI: `[0,782–0,851]`), **ROC-AUC (OvR) = 0,9358**, **Brier Score = 0,0888**
  - `LightGBM` & `Logistic Regression`: **Độ nhạy (Recall) lớp AD = 87,34%** (NPV = 97,7%)
  - `Soft Voting Ensemble`: **Balanced Accuracy = 0,8213**, **Macro-F1 = 0,8127**

## Cấu trúc thư mục

- `report/` — báo cáo khoa học ([REPORT.pdf](report/REPORT.pdf))
- `src/` — mã nguồn Python theo từng milestone:
  - `m2_feature_selection.py` — kiểm toán cột, loại 5 biến tiêu chí chẩn đoán trực tiếp (`MMSCORE`, `CDRSB`, `CDGLOBAL`, `LIMMTOTAL`, `LDELTOTAL`), chọn 17 đặc trưng độc lập
  - `m2_split.py` — chia phân tầng theo `RID` (70% Train / 15% Val / 15% Test, `seed=42`) kèm kiểm chứng không trùng lặp bệnh nhân
  - `m2_pipeline.py`, `m2_baseline.py`, `m2_imputation_comparison.py` — pipeline tiền xử lý chống rò rỉ (`fit` chỉ trên Train) và đối chứng sai số tái tạo (15% masking)
  - `m3_models.py`, `m3_tracking.py`, `m3_ablation.py` — định nghĩa 6 chiến lược xử lý khuyết, 5 bộ phân loại cân bằng trọng số và 4 thí nghiệm Ablation Studies
  - `m4_evaluation.py` — đánh giá trên tập Test khóa kín, Bootstrap 95% CI (1.000 lần lặp) và phân tích XAI với TreeSHAP
- `slides/` — slide thuyết trình ([Học ML trong Y tế.pptx](slides/Học%20ML%20trong%20Y%20tế.pptx))

## Cách chạy lại (reproducibility)

1. **Chuẩn bị môi trường Python (>= 3.10):**

   ```bash
   pip install numpy pandas scikit-learn lightgbm xgboost shap matplotlib seaborn
   ```

2. **Chuẩn bị dữ liệu:**
   - Bộ dữ liệu sử dụng là dữ liệu lần khám cơ sở (*baseline visit*) của dự án **ADNI** ($N = 3.485$ bệnh nhân qua 5 pha ADNI1/GO/2/3/4, tích hợp từ 10 bảng lâm sàng gốc: `DXSUM`, `PTDEMOG`, `MMSE`, `CDR`, `ADAS`, `FAQ`, `MOCA`, `NEUROBAT`, `APOERES`, `ADSP_PHC_T1_FS`).
   - Do quy định bản quyền dữ liệu ADNI, file CSV tổng hợp không được commit trực tiếp lên repo; đặt file dữ liệu đã tiền xử lý tại `adni_eda/adni_baseline_cn_mci_ad.csv` (hoặc cập nhật `DATA_PATH` trong `src/m2_feature_selection.py`).

3. **Chạy pipeline theo thứ tự Milestone:**
   - Bước 1–2 (Feature selection & Patient-level split): chạy `src/m2_feature_selection.py` và `src/m2_split.py` (tạo `artifacts/split_indices.json`).
   - Bước 3 (Baseline & Imputation comparison): chạy `src/m2_baseline.py` và `src/m2_imputation_comparison.py`.
   - Bước 4 (Ablation & Đánh giá Test + TreeSHAP): chạy các module `src/m3_ablation.py` và `src/m4_evaluation.py` từ thư mục gốc `submissions/sa_sut_tri_tue_n04/`.
