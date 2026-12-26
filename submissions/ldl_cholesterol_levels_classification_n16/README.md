# Can Non-Invasive Features Classify LDL Cholesterol Levels? Comparing Machine Learning models in NHANES 2021–2023

## Mục tiêu dự án
- **Bài toán y sinh:** LDL-C là yếu tố nguyên nhân của bệnh tim mạch do xơ vữa (ASCVD), và các mức LDL-C theo NCEP ATP III được dùng để định hướng điều trị. Dự án phân loại LDL-C thành 5 mức: `Optimal` (< 100 mg/dL), `Near optimal` (100–129), `Borderline high` (130–159), `High` (160–189) và `Very high` (≥ 190).
- **Câu hỏi nghiên cứu chính:** Ở người trưởng thành trong NHANES 2021–2023, biến không xâm lấn (*non-invasive*: nhân khẩu học, nhân trắc, huyết áp/mạch, lối sống, kinh tế xã hội) mang bao nhiêu thông tin để phân loại 5 mức LDL-C, so với biến xâm lấn (*invasive*: xét nghiệm lipid máu)?
- **Mục tiêu cụ thể:**
  - So sánh ba kịch bản đầu vào dưới cùng một pipeline: A (lipid và không xâm lấn), B (bỏ triglyceride), C (chỉ không xâm lấn).
  - So sánh sáu mô hình thuộc ba nhóm: tuyến tính (Logistic Regression), cây tổ hợp (Random Forest, XGBoost, CatBoost) và mạng nơ-ron (MLP, TabNet).
  - Kiểm soát rò rỉ dữ liệu và báo cáo kết quả kèm khoảng tin cậy 95%. 

## Mô tả dữ liệu
- **Nguồn gốc:** Bộ dữ liệu khảo sát dinh dưỡng và sức khỏe quốc gia Hoa Kỳ CDC/NCHS NHANES chu kỳ 2021–2023 (các tệp `.xpt` hậu tố `_L`: `DEMO`, `BMX`, `TRIGLY`, `TCHOL`, `HDL`, `SMQ`, `PAQ`, `SLQ`, `BPXO`, và tùy chọn `BIOPRO`). Bản tham khảo cấu trúc trên Kaggle: `rasikaekanayakadevlk/ldl-cholesterol-and-lifestyle-nhanesbased-dataset`.
- **Cỡ mẫu:** Từ 3,996 người tham gia có dữ liệu trong `TRIGLY_L` (mẫu nhịn ăn buổi sáng) sau làm sạch còn **3,115 người lớn** với **62 đặc trưng** (4 biến lipid, gồm cả `LBXTLG_log`, và 58 biến không lipid).
- **Biến chính & phân bố nhãn:** Biến mục tiêu `ldlc_level` được tạo từ `LBDLDL` bằng `np.digitize` theo các ngưỡng `[100, 130, 160, 190]` mg/dL:
  - Lớp 0 (`Optimal`): 1,344 mẫu (43.1%)
  - Lớp 1 (`Near optimal`): 941 mẫu (30.2%)
  - Lớp 2 (`Borderline high`): 566 mẫu (18.2%)
  - Lớp 3 (`High`): 209 mẫu (6.7%)
  - Lớp 4 (`Very high`): 55 mẫu (1.8%)
- **Giấy phép:** Dữ liệu mở công khai của NCHS/CDC (tuân thủ quy định không cố gắng tái nhận diện người tham gia). Giấy phép bản Kaggle tham khảo: [CC0 1.0 Universal (Public Domain Dedication)](https://creativecommons.org/publicdomain/zero/1.0/).

## Quy trình làm việc

**Tổng quan:** Tải dữ liệu NHANES (`data/raw/*.xpt`) → kiểm toán dữ liệu → huấn luyện và đánh giá mô hình → so sánh kịch bản A/B/C → kiểm tra rò rỉ → giải thích bằng SHAP. Kết quả được lưu vào `reports/`.

| File trong `src/` | Chức năng | Kết quả |
|---|---|---|
| `download_data.py` | Tải các tệp `.xpt` từ CDC | `data/raw.csv/` |
| `make_checksums.py` | Ghi mã SHA-256 của dữ liệu | `data/CHECKSUMS.txt` |
| `ldl_common.py` | Mã dùng chung: đọc, làm sạch, gán nhãn, pipeline, đánh giá | (không chạy trực tiếp) |
| `data_audit.py` | Kiểm toán dữ liệu, phân bố lớp, giá trị khuyết | `reports/audit/` |
| `run_analysis.py` | Huấn luyện và đánh giá mô hình (mặc định kịch bản A) | `reports/analysis/` |
| `run_ablation.py` | So sánh kịch bản A/B/C và phân tích độ nhạy | `reports/ablation/` |
| `leakage_checks.py` | Kiểm tra rò rỉ nhãn (mặc định kịch bản C) | `reports/leakage/` |
| `run_shap.py` | SHAP cho một mô hình | `reports/shap/` |
| `run_shap_all_models.py` | So sánh SHAP giữa các mô hình (kịch bản A, lớp Very high) | `reports/shap/` |
| `run_learning_curve.py` | Learning curve Train/Validation | `results/learning_curve/` |
| `run_shap_cases.py` | SHAP theo từng ca (TP, FP, FN) | `results/shap_cases/` |

**Lưu ý:** Script ghi kết quả vào `reports/`; `run_all.sh` chép toàn bộ sang `results/`, là thư mục được lưu trên GitHub.

**Quy trình chi tiết của nhóm:**

1. **Tiền xử lý & gán nhãn** (`src/data_audit.py`, `src/ldl_common.py`): Thu thập tệp `.xpt` → ghép bảng theo mã định danh `SEQN` → làm sạch dữ liệu (người lớn ≥ 18 tuổi, BMI 10–90, đổi mã "từ chối/không biết" của các biến `PAQ`, `SMQ`, `SLQ`, `PAD`, `SMD` thành `NaN`) → gán nhãn `ldlc_level` 5 lớp theo ATP III từ `LBDLDL` (mốc 100/130/160/190 mg/dL) → loại biến nhiễu/rò rỉ theo kiến thức miền (mọi biến LDL, trọng số khảo sát, cờ trạng thái, bản đơn vị SI trùng lặp, nhóm sinh hóa BIOPRO).

2. **Kịch bản đầu vào** (`src/ldl_common.py`): Giữ nguyên nhãn và tập mẫu, chỉ thay đổi nhóm biến lipid đưa vào mô hình.

   | Kịch bản | Đầu vào | Mục đích |
   |---|---|---|
   | A | TC + HDL + TG + biến non-invasive | Cận trên, vì nhãn được tính từ các biến lipid |
   | B | TC + HDL + biến non-invasive (bỏ TG) | Đánh giá vai trò của TG |
   | C | Chỉ biến non-invasive (bỏ toàn bộ xét nghiệm lipid) | Xem xét thông tin của riêng biến non-invasive; kết luận chính dựa trên kịch bản này |

3. **Phân chia dữ liệu:** Chia tập huấn luyện/kiểm thử tỷ lệ 80/20 phân tầng (`stratified`, `seed = 42`). Chia **một lần duy nhất** trước mọi bước xử lý, nên mọi kịch bản dùng chung tập mẫu.

4. **Workflow học máy (`ImbPipeline` trong 5-fold Cross-Validation):** Lọc giá trị khuyết (`missing`, bỏ cột thiếu ≥ 40%) → chuẩn hóa (`StandardScaler`) → điền khuyết (`KNNImputer`) → lọc phương sai (`VarianceThreshold`) → lọc tương quan (`CorrelationFilter(0.85)`) → lọc đa cộng tuyến (`VIFFilter(10)`) → chọn đặc trưng (`SelectKBest(ANOVA, 15)` kết hợp `RF embedded`) → cân bằng lớp (`SMOTE`) → huấn luyện mô hình. Mọi bước lọc/chọn đặc trưng chỉ được fit trên dữ liệu huấn luyện của từng fold để tránh rò rỉ.

5. **Mô hình theo nhóm** (`src/run_analysis.py`, `src/run_ablation.py`):
   - Tuyến tính (mốc tham chiếu): Logistic Regression.
   - Cây tổ hợp: Random Forest, XGBoost, CatBoost.
   - Mạng nơ-ron: MLP, TabNet.
   - Siêu tham số được tìm ngẫu nhiên (20 tổ hợp; 5 với TabNet) bằng 3-fold CV trên tập huấn luyện. Mô hình cuối là mô hình có CV macro-F1 cao nhất (Logistic Regression).

6. **Đánh giá:** Huấn luyện trên toàn bộ tập huấn luyện và đánh giá trên tập kiểm thử bằng các chỉ số: `Accuracy`, `Macro-F1`, `Quadratic Weighted Kappa (QWK)`, độ chính xác sai lệch tối đa 1 bậc (`Within-1 accuracy`), `AUC` one-vs-rest và `Brier`. Báo cáo kèm khoảng tin cậy 95% (bootstrap phân tầng 2,000 lần), kiểm định McNemar chính xác có hiệu chỉnh Holm để so sánh mô hình, hiệu chuẩn (intercept, slope) và SHAP (`src/run_shap.py`).

7. **Kiểm tra rò rỉ nhãn & độ nhạy** (`src/leakage_checks.py`, `src/run_ablation.py --sensitivity`): Kiểm định hoán vị nhãn trên toàn bộ pipeline (100 lần, kịch bản C), pipeline cố ý rò rỉ để đối chứng, và các phân tích độ nhạy (gộp lớp, cách xử lý mất cân bằng, hồi quy rồi cắt ngưỡng, thêm/bớt khối BIOPRO và từng bước tiền xử lý).

## Cài đặt và thực thi

Cần Python 3.12 trở lên (VD:3.12.10). Dữ liệu được tải tự động từ CDC/NCHS (https://wwwn.cdc.gov/nchs/nhanes/). Tái lập toàn bộ kết quả bằng một lệnh, chạy trong thư mục bài nộp:

```bash
bash run_all.sh
```

**Môi trường của nhóm:** thư viện học máy cài thêm gồm `scikit-learn`, `imbalanced-learn`, `xgboost`, `catboost`, `pytorch-tabnet`, `shap`. Seed cố định `random_state = 42`. Phiên bản cụ thể ở requirements.txt, thứ tự chạy ở run_all.sh.

## Giới hạn của nghiên cứu

Nghiên cứu này có một số hạn chế cần lưu ý khi diễn giải kết quả và định hướng phát triển:

- **Nhãn là giá trị tính toán, không đo trực tiếp:** `LBDLDL` được tính từ TC, HDL và Triglyceride theo công thức Friedewald, nên kết quả kịch bản A được xem là cận trên.
- **Thiên kiến chọn mẫu:** `LBDLDL` chỉ có khi TG ≤ 400 mg/dL (TG lớn nhất trong mẫu là 399 mg/dL) và chỉ có ở mẫu nhịn ăn buổi sáng, nên các ca TG rất cao bị loại và mô hình có thể kém trên nhóm này.
- **Hạn chế dự báo của nhóm biến không xâm lấn (*non-invasive*):** Các mô hình chỉ dùng biến *non-invasive* (nhân khẩu học, nhân trắc, huyết áp, lối sống) đạt macro-F1 kiểm thử 0.20–0.28, AUC 0.56–0.61 và accuracy 0.26–0.41, gần mức ngẫu nhiên. Các biến này có thể không đủ để thay thế xét nghiệm lipid máu.
- **Mất cân bằng lớp nghiêm trọng:** Lớp `Very high` (≥ 190 mg/dL) chỉ có 55 mẫu trong toàn bộ dữ liệu (1.77%), tương ứng 11 mẫu trên tập kiểm thử. Ở kịch bản A, cả 6 mô hình nhận diện đúng 10/11 ca (recall 0.91), nhưng khoảng tin cậy 95% rất rộng (khoảng 0.59–1.00), nên kết luận về lớp này chỉ mang tính mô tả.
- **Phương pháp luận và thiết kế mẫu:**
  - Chỉ có một lần phân chia huấn luyện/kiểm thử ngẫu nhiên tỷ lệ 80/20 trên một chu kỳ NHANES (2021–2023), chưa có tập kiểm định độc lập bên ngoài.
  - Chưa áp dụng trọng số khảo sát phức hợp của NHANES khi huấn luyện, nên kết quả có thể chưa đại diện cho toàn bộ dân số Hoa Kỳ.
  - Chưa đánh giá hiệu năng theo giới tính, nhóm tuổi và chủng tộc.
  - Kế hoạch phân tích thống kê được viết sau khi chạy mô hình nên một phần các so sánh là hậu nghiệm.
- **Khả năng ngoại suy quần thể:** Dữ liệu từ người dân Hoa Kỳ chưa được hiệu chỉnh hay kiểm chứng trên người Việt Nam hoặc các chu kỳ khác.

## Giấy phép

- **Dữ liệu nghiên cứu:**
  - Bộ dữ liệu gốc NHANES 2021–2023 thuộc phạm vi công cộng do Trung tâm Thống kê Y tế Quốc gia Hoa Kỳ (NCHS/CDC) cung cấp miễn phí cho mục đích nghiên cứu khoa học, kèm điều khoản bắt buộc không được sử dụng dữ liệu để tái nhận diện danh tính người tham gia khảo sát.
  - Bộ dữ liệu tham khảo trên Kaggle (`rasikaekanayakadevlk/ldl-cholesterol-and-lifestyle-nhanesbased-dataset`): phát hành theo giấy phép [CC0 1.0 Universal (Public Domain Dedication)](https://creativecommons.org/publicdomain/zero/1.0/); dữ liệu có nguồn gốc từ NHANES.

