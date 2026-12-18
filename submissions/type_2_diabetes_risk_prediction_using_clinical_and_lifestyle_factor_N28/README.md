# Tóm tắt bài làm

- **Đề tài:** Type 2 Diabetes Risk Prediction Using Clinical and Lifestyle Factors (Dự đoán nguy cơ mắc bệnh tiểu đường tuýp 2 sử dụng các yếu tố lâm sàng và lối sống)
- **Nhóm:** N28 — Đinh Việt Khởi (202414848) & Đặng Vũ Khánh Linh (202414849) | GVHD: TS. Hoàng Quang Huy
- **Mô hình chính:** Zero-Leakage Scikit-learn Pipeline (`ColumnTransformer` + `Logistic Regression` / `Linear SVM` / `Random Forest` / `XGBoost` / `LightGBM`) kết hợp gán trọng số nhạy chi phí (`class_weight='balanced'`), kiểm định hiệu chuẩn xác suất (Brier Score, CITL, Calibration Slope), Ablation Study và diễn giải mô hình bằng `SHAP`.
- **Kết quả nổi bật:** Thực nghiệm trên tập dữ liệu CDC BRFSS 2022 ($N = 86.786$, chia phân tầng 80/20 không rò rỉ dữ liệu: $N_{\text{Train}} = 69.428$, $N_{\text{Test}} = 17.358$, `RANDOM_STATE = 42`) đạt khả năng phân tách tốt và ổn định trên tập Test độc lập: **XGBoost** đạt **ROC-AUC = 0.8074 (95% CI: 0.7987–0.8166)** và **LightGBM (mô hình đề xuất)** đạt **ROC-AUC = 0.8072 (95% CI: 0.7986–0.8166)** với **Balanced Accuracy = 73.22%** (xem chi tiết bảng tổng hợp kèm 95% Bootstrap CI trong `model_results_summary.csv` và notebook đã chạy sẵn output).

## Cấu trúc thư mục

- `report/` — báo cáo khoa học định dạng IEEE (`176060_N28_Diabetes_Risk_Prediction.docx`) và phụ lục kiểm định chuẩn quốc tế TRIPOD+AI & PROBAST+AI (`176060_N28_APPENDIX_TRIPOD_PROBAST_FAIR.docx`)
- `slides/` — slide thuyết trình bảo vệ đồ án cuối kỳ
- `data/` — mô tả nguồn dữ liệu, quy trình làm sạch, checksum và cấu trúc biến (`datasheet.md`)
- `docs/` — nhật ký minh bạch việc sử dụng công cụ AI (`ai_disclosure_log.md`)
- `Type2_Diabetes_BRFSS2022_Clean_Pipeline.ipynb` — mã nguồn notebook hoàn chỉnh kèm sẵn kết quả chạy và biểu đồ trực quan hóa
- `fig4_shap_summary.png` & `chart.png` — biểu đồ giải thích mô hình SHAP Summary Plot và trực quan hóa kết quả
- `model_results_summary.csv` & `ablation_results.csv` — bảng lưu trữ kết quả đánh giá 5 mô hình và kiểm định Ablation Study
- `requirements.txt` — danh sách thư viện và phiên bản cố định
- `submission.json` — thông tin khai báo bài nộp

## Cách chạy lại (reproducibility)

1. **Nguồn dữ liệu:** Dữ liệu gốc từ CDC Behavioral Risk Factor Surveillance System (BRFSS) 2022 (`LLCP2022XPT.zip`, tải trực tiếp tại [CDC BRFSS 2022 Archive](https://www.cdc.gov/brfss/annual_data/2022/files/LLCP2022XPT.zip)). Mã nguồn trong notebook đã tích hợp sẵn lệnh tự động tải về, kiểm tra tính toàn vẹn và giải nén trực tiếp từ máy chủ CDC khi chạy.
2. **Cài đặt thư viện cần thiết:**
   ```bash
   pip install -r requirements.txt
