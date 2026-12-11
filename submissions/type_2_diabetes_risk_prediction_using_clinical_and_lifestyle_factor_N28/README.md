# Tóm tắt bài làm

- **Đề tài:** Type 2 Diabetes Risk Prediction Using Clinical and Lifestyle Factors (Dự đoán nguy cơ mắc bệnh tiểu đường tuýp 2 sử dụng các yếu tố lâm sàng và lối sống)
- **Nhóm:** N28
- **Mô hình chính:** Zero-Leakage Scikit-learn Pipeline (`ColumnTransformer` + `Logistic Regression` / `LightGBM` / `XGBoost` / `Random Forest`) kết hợp diễn giải mô hình bằng `SHAP`, `Permutation Importance` và `Odds Ratio (95% CI)`
- **Kết quả nổi bật:** Thực nghiệm trên tập dữ liệu CDC BRFSS 2022 ($N = 86.786$, chia phân tầng 70/15/15 không rò rỉ dữ liệu) đạt chỉ số đánh giá cao và ổn định trên tập Test (xem chi tiết bảng tổng hợp ROC-AUC, PR-AUC, F1 kèm 95% Bootstrap CI trong `model_results_summary.csv` và notebook đã chạy sẵn output)

## Cấu trúc thư mục

- `report/` — báo cáo tổng hợp và tài liệu kiểm tra
- `data/` — mô tả nguồn dữ liệu và cấu trúc biến (`datasheet.md`)
- `docs/` — nhật ký minh bạch việc sử dụng công cụ AI (`ai_disclosure_log.md`)
- `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` — mã nguồn notebook hoàn chỉnh kèm sẵn kết quả chạy và biểu đồ trực quan hóa
- `fig4_shap_summary.png` — biểu đồ giải thích mô hình SHAP Summary Plot
- `model_results_summary.csv` & `ablation_results.csv` — bảng lưu trữ kết quả đánh giá và kiểm định Ablation Study
- `requirements.txt` — danh sách thư viện và phiên bản cố định
- `submission.json` — thông tin khai báo bài nộp

## Cách chạy lại (reproducibility)

1. **Nguồn dữ liệu:** Dữ liệu gốc từ CDC Behavioral Risk Factor Surveillance System (BRFSS) 2022 (`LLCP2022XPT.zip`). Mã nguồn trong notebook đã tích hợp sẵn lệnh tự động tải về và giải nén trực tiếp từ máy chủ CDC khi chạy.
2. **Cài đặt thư viện cần thiết:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Lệnh chạy lại kết quả:** Chạy lệnh sau trong terminal (tại thư mục chứa notebook) để thực thi toàn bộ mã nguồn với `RANDOM_STATE = 42` và tái lập toàn bộ bảng số liệu, biểu đồ:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb
   ```
   *(Hoặc mở trực tiếp tệp `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` trên Google Colab / Jupyter Notebook và chọn **Runtime → Run all**.)*
