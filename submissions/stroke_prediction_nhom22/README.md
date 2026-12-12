# Tóm tắt bài làm

- **Đề tài:** Dự đoán nguy cơ đột quỵ (stroke) từ dữ liệu y tế bằng các mô hình học máy cổ điển, có xử lý mất cân bằng lớp, tối ưu ngưỡng quyết định và giải thích mô hình.
- **Nhóm:** nhom22
- **Mô hình chính:** Stacking Ensemble (base: Logistic Regression, Random Forest, XGBoost; meta-model: Logistic Regression), với ngưỡng quyết định `0.0637` được chọn theo F2-score trên dự đoán out-of-fold của tập Train. Logistic Regression (`C=0.1`, `penalty='l2'`, `class_weight='balanced'`) là mô hình baseline mạnh để so sánh. Dùng SMOTE trong pipeline để cân bằng lớp, SHAP để giải thích XGBoost và LIME để giải thích một dự đoán của Stacking.
- **Kết quả nổi bật** (tập Test, n = 1.022, 50 ca đột quỵ; lấy từ output đã lưu trong notebook):
  - Stacking, ngưỡng `0.0637`: Recall = 0.800 (40/50 ca), Precision = 0.154, F2 = 0.436, ROC AUC = 0.842 (95% DeLong CI: [0.785, 0.900]), Brier = 0.041.
  - Stacking, ngưỡng mặc định `0.5`: Accuracy = 0.951 nhưng Recall = 0 — minh họa nghịch lý accuracy trên dữ liệu mất cân bằng.
  - Logistic Regression, ngưỡng `0.5`: F1 = 0.229, Recall = 0.800, ROC AUC = 0.841. Khi áp cùng quy trình chọn ngưỡng OOF-F2, LR đạt F2 = 0.432, gần bằng Stacking; AUC không khác biệt có ý nghĩa thống kê (DeLong p = 0.709).

## Cấu trúc thư mục

- `report/` — báo cáo cuối kỳ (`ET4248_N22_Stroke_Report_Revised.docx`)
- `src/` — mã nguồn: notebook `Stroke_detection.ipynb` và tệp dữ liệu `healthcare-dataset-stroke-data.csv`
- `slides/` — slide thuyết trình

## Cách chạy lại (reproducibility)

**Dữ liệu.** Bộ *Stroke Prediction Dataset* (Kaggle, tác giả fedesoriano), tệp `healthcare-dataset-stroke-data.csv`: 5.110 dòng, 12 cột, mục tiêu là `stroke` (249 ca dương tính, khoảng 4,9%). Tải tệp từ Kaggle và đặt vào `src/` cùng với notebook. Notebook cũng tìm tệp ở thư mục đang chạy và trong thư mục `Documents`; nếu không tìm thấy, nó sẽ báo lỗi và in ra đường dẫn cần kiểm tra. Biến `DATA_PATH_OVERRIDE` trong notebook là đường dẫn cá nhân trên máy của nhóm, cần sửa hoặc để trống khi chạy trên máy khác.

**Môi trường.** Đã chạy với Python 3.14.7, scikit-learn 1.9.1, imbalanced-learn 0.14.2, XGBoost 3.4.1, SHAP 0.54.1, NumPy 2.5.4, pandas 3.0.6. Cài thư viện từ `requirements.txt` ở thư mục gốc bài nộp:

```bash
pip install -r requirements.txt
```

**Chạy.** Mở `src/Stroke_detection.ipynb` và chạy tuần tự từ trên xuống dưới (Run All). Chạy đúng thứ tự vì bước điền `bmi` nằm sau bước chia tập, và bước chọn ngưỡng dùng kết quả của bước huấn luyện.

**Quy trình xử lý (tránh rò rỉ dữ liệu).**
1. Loại 1 dòng có `gender = Other` (chỉ có một bản ghi, không đủ để phân tầng), còn 5.109 dòng. Bỏ cột `id`.
2. Chia Train/Test 80/20 bằng `train_test_split(test_size=0.2, random_state=42, stratify=y)` trước mọi bước điền giá trị thiếu, mã hóa và chuẩn hóa. Kết quả: Train 4.087 dòng (199 ca đột quỵ), Test 1.022 dòng (50 ca).
3. Điền `bmi` thiếu (201 dòng) bằng `StandardScaler + DecisionTreeRegressor(random_state=42)` dựa trên `age` và `gender`. Bộ điền được fit chỉ trên các dòng Train có BMI, sau đó áp dụng cho các dòng BMI thiếu ở cả Train và Test (không fit lại trên Test). Hạn chế: bộ điền chưa nằm trong từng fold cross-validation; nó không dùng nhãn nên rủi ro rò rỉ thấp nhưng vẫn là sai lệch so với quy trình lồng hoàn chỉnh.
4. Mã hóa: `gender`, `ever_married`, `Residence_type` thành cờ 0/1; `work_type` và `smoking_status` one-hot với `drop_first=True`. Tổng cộng 15 đặc trưng đầu vào.
5. Mọi mô hình là một pipeline `StandardScaler → SMOTE(random_state=42) → classifier`. SMOTE chỉ chạy trên phần Train của mỗi lần fit hoặc mỗi fold cross-validation, không bao giờ chạy trên Test. LR và RF dùng `class_weight='balanced'`; XGBoost dùng `scale_pos_weight = 19.54` (tỷ lệ âm/dương của Train).
6. Đánh giá: 5-fold stratified CV trên Train (trung bình ± độ lệch chuẩn), sau đó huấn luyện lại trên toàn bộ Train và đánh giá một lần trên Test. Ngưỡng của Stacking được chọn để tối đa F2-score trên dự đoán out-of-fold của Train, rồi áp lên Test. Khoảng tin cậy AUC bằng DeLong và bootstrap (2.000 lần); so sánh cặp bằng DeLong.

