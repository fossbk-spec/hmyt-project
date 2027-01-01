# Bài kiểm tra lần 3 — N16 — ldl\_cholesterol\_levels\_classification

- Fork: [https\://github.com/ngocmai300706-a11y/hymt-project](https://github.com/ngocmai300706-a11y/hymt-project) · Nhánh: gd6-evaluation-xai  
- Thành viên (MSSV hoặc alias) và vai trò:  
  - 202414823: tiền xử lý và chia dữ liệu, kiểm tra rò rỉ, phân tích độ nhạy, y văn, báo cáo, slide.  
  - 202414851: huấn luyện và dò siêu tham số, kiểm thử, SHAP, y văn, báo cáo, slide.   
- SHA nộp KT2: f1b054504688ed5cb0146596d28a9d1305a81fa3 · Link KT1 trên Drive: [https\://drive.google.com/drive/folders/1MKbuZvSa\_uLzBbvD9zeDFFS84l4qYJWS](https://drive.google.com/drive/folders/1MKbuZvSa_uLzBbvD9zeDFFS84l4qYJWS)

Quy ước: đường dẫn trong bài tính từ thư mục `submissions/ldl_cholesterol_levels_classification_n16/`. Số dòng mã nguồn lấy theo commit f6dac88 (27/12/2026). "Báo cáo" là `report/ldl_cholesterol_levels_classification.md`.

## 0\. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn (KT1 mục… / KT2 mục…) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
| :---- | :---- | :---- | :---- | :---- |
| Bài toán (quần thể, X, Y) | KT1 Phần I | Người ≥ 18 tuổi; X gồm 18 đặc trưng; Y gồm 3 mức (\< 100; 100–160; \> 160 mg/dL) | Thay đổi. Quần thể giữ nguyên; X thành 62 đặc trưng ứng viên; Y thành 5 mức ATP III | `src/ldl_common.py:66` (`CUT_POINTS`), `:288` (tuổi), `:299` (gán nhãn) |
| Metric chính \+ lý do FP/FN | KT1 Phần I | Recall (macro và lớp cao), macro-F1, PR-AUC; FN nguy hiểm hơn FP | Giữ. Macro-F1 là metric chính, kèm sensitivity macro, recall lớp Very high, PR-AUC. Chưa chỉnh ngưỡng quyết định để giảm FN | `results/tables/A_chi_so.csv`, `results/tables/C_chi_so.csv` |
| Gap 1: phụ thuộc xét nghiệm máu xâm lấn | KT1 II.2 | Kết hợp biến không xâm lấn để phân tầng LDL-C | Giữ, thành G1 của KT2. Trả lời bằng kịch bản C (bỏ toàn bộ lipid) | Báo cáo mục 4; `src/ldl_common.py:337` (`scenario_columns`) |
| Gap 2: giảm chính xác khi TG cao; phân loại đúng khoảng 66% | KT1 II.2 | Biến đổi TG, tỉ số lipid, SMOTE | Làm một phần. Có `LBXTLG_log` và SMOTE; bỏ tỉ số TC/HDL. Không kiểm được vùng TG \> 400 vì TG lớn nhất trong mẫu là 399 mg/dL | `src/ldl_common.py:328`, `:381`; mục D3 |
| G1: mô hình chỉ dùng lipid bỏ qua biến lâm sàng, nhân khẩu | KT2 A3 | Thêm biến không xâm lấn và xem vai trò của chúng | Đã làm. Kịch bản C đạt macro-F1 0,2821 | `results/tables/C_chi_so.csv` |
| G2: lỗi ranh giới khi hồi quy rồi áp ngưỡng | KT2 A3 | Phân loại trực tiếp các mức LDL-C | Kết quả không ủng hộ gap ở kịch bản A: Ridge rồi áp ngưỡng đạt 0,9826, cao hơn RF 0,8389 và XGBoost 0,9262 cùng thiết lập. Báo cáo đã viết lại G2 thành vấn đề nhãn được tính từ công thức | `results/tables/do_nhay_hoi_quy_nguong.csv`; báo cáo dòng 45 |
| G3: tiền xử lý trước khi chia tập (nguy cơ rò rỉ) | KT2 A3 | Chia tập trước; mọi bước nằm trong `ImbPipeline` | Đã làm | `src/ldl_common.py:346`, `:383`; `tests/test_pipeline.py:159` |
| G4: chỉ thử mô hình học máy cơ bản | KT2 A3 | LightGBM, TabNet, MLP | Đã làm, nhưng LightGBM được thay bằng CatBoost | `src/ldl_common.py:386` (`make_models`) |
| Baseline | KT1 II.2 | Friedewald, Martin-Hopkins hoặc Sampson, Random Forest, SVM, XGBoost, hồi quy | Có Friedewald (R² 0,9999; MAE 0,246 mg/dL), Logistic Regression, Random Forest, XGBoost, Ridge. Không làm Martin-Hopkins, Sampson, SVM | KT2 B4, B5; báo cáo mục 4 và 5.2 |
| Cách chia tập / leakage | KT1 Phần IV | Chia 2.784 / 696; câu hỏi về rò rỉ chưa được trả lời trong bài | Đã thay: 2.492 train / 623 test, phân tầng, mỗi `SEQN` một dòng, có assert | `src/ldl_common.py:346`; `src/run_analysis.py:209` |
| PROBAST+AI, Người tham gia: mô tả mẫu nhịn ăn; nêu không dùng trọng số; xem ảnh hưởng của phép ghép `TRIGLY_L` | KT2 C3 | 3 việc | Làm 2/3. Đã mô tả mẫu và báo cáo thêm chỉ số có trọng số khảo sát. Chưa so sánh người bị loại với người được giữ khi ghép `TRIGLY_L` | `results/tables/A_chi_so.csv` (cột Weighted macro-F1); mục D4 |
| PROBAST+AI, Biến dự báo: lấy kịch bản không lipid làm kết quả chính; nêu TC/HDL/TG dùng để tính nhãn | KT2 C3 | 2 việc | Đã làm trong báo cáo | `README.md:52`; báo cáo dòng 45 |
| PROBAST+AI, Kết cục: nêu incorporation bias; so với công thức; tìm LDL đo trực tiếp | KT2 C3 | 3 việc | Làm 2/3. Chưa có nguồn LDL-C đo trực tiếp | Báo cáo Bảng A.5; mục E3 |
| PROBAST+AI, Phân tích: bootstrap CI, hiệu chuẩn, Brier, nested tuning, hoán vị nhãn, biện luận cỡ mẫu | KT2 C3 | 6 việc | Làm 4/6. Dò siêu tham số bằng 3-fold trong train, không phải nested CV đầy đủ. Chưa tính cỡ mẫu | `src/ldl_common.py:563`, `:441`; `results/tables/A_calibration.csv`; `src/leakage_checks.py:58` |

0.2. Sổ thay đổi và đính chính

| \# | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
| :---- | :---- | :---- | :---- | :---- |
| 1 | Nhãn từ 3 mức thành 5 mức ATP III | KT1 Phần I | Nhóm đổi hướng đề tài: phân loại theo đủ các ngưỡng 100/130/160/190 của NCEP ATP III | a8fb9c2 (10/11), `src/ldl_common.py:66` |
| 2 | Từ 18 đặc trưng chọn sẵn thành 62 đặc trưng ứng viên, chọn tự động trong từng fold | KT1 Phần I | Nhóm đổi hướng đề tài: xem biến không xâm lấn mang bao nhiêu thông tin, nên giữ nhiều biến và để pipeline chọn | `src/ldl_common.py:360` đến `:374` |
| 3 | Vì đổi nhãn và đầu vào, kết quả KT1 và các bài sau không so sánh trực tiếp được | KT1 so với KT2 và bản hiện tại | Hệ quả của dòng 1 và 2 | Mục A3 |
| 4 | Số người: KT1 ghi 3.693 và 3.115, nhưng chia 2.784 / 696 (tổng 3.480) | KT1 Phần IV | 3.480 đúng bằng số người có LDL-C trước khi lọc tuổi và BMI, nên phép chia ở KT1 có vẻ được làm trước khi lọc. Số 3.693 nhóm không truy lại được nguồn | Mục D4 |
| 5 | KT1 ghi LDL-C "đo trực tiếp hoặc tính toán"; thực tế `LBDLDL` được tính từ TC, HDL-C, TG | KT1 Phần I | Kiểm tra trên 3.115 người: công thức Friedewald khớp nhãn với R² 0,9999, sai khác trung vị 0,20 mg/dL | KT2 B5; mục D5 |
| 6 | Kết quả các mô hình khác KT2 (ví dụ RF 0,8389 thành 0,8864) | KT2 B1 | KT2 dùng siêu tham số mặc định; bản hiện tại dò bằng `RandomizedSearchCV`. Dữ liệu và cách chia không đổi | 38ae5d9 (07/12), `src/ldl_common.py:441` |
| 7 | LightGBM được thay bằng CatBoost | KT2 A3, B1 | Thay trong đợt viết lại mã nguồn 07/12; nhóm không lưu bảng so sánh riêng hai mô hình | 38ae5d9 (07/12), 151d244 (20/12) |
| 8 | Đổi định nghĩa kịch bản: KT2 dùng A \= chỉ lipid, B \= không lipid, C \= tất cả; hiện tại A \= lipid \+ không xâm lấn, B \= bỏ TG, C \= chỉ không xâm lấn | KT2 B2 | Cần một kịch bản bỏ riêng TG để xem vai trò của TG. Số 0,2343 (B của KT2) tương ứng kịch bản C hiện tại | `src/ldl_common.py:337` |
| 9 | KT2 B5 ghi mô hình không xâm lấn đạt macro-F1 ≈ 0,4; đúng là 0,2343 | KT2 B5, C3 | Ghi nhầm: 0,41 là accuracy (0,4141 ở B3) | KT2 B2, B3 |
| 10 | Fazakis (2021): n \= 7.526 sửa thành 17.730, còn 5.268 sau undersampling | KT2 A2 \#1 | Nhầm với cỡ mẫu của bài \#8 (MASHAD) | 8fefda1 (20/12); mục B5 |
| 11 | Orhan (2026): KT2 B3 ghi accuracy ≈ 88,4%; ma trận và bài gốc ghi khoảng 66% | KT2 B3 | Ghi sai số ở bảng so sánh | Báo cáo, ma trận y văn dòng \#10 |
| 12 | Kim (2024): concordance ghi 85,1% ở A2 nhưng 82,5% ở B3 | KT2 A2, B3 | Hai bảng không nhất quán; báo cáo hiện dùng 85,1% | Báo cáo, ma trận y văn dòng \#6 |
| 13 | Đảo số thứ tự: A4 gọi Ahmed là \#10 (đúng là \#11), B3 gọi Orhan là \#12 (đúng là \#10) | KT2 A4, B3 | Không cập nhật số sau khi sắp lại ma trận | KT2 A2 |
| 14 | Ma trận y văn bản đầu có 10/11 DOI không tồn tại, đã thay bằng 13 bài có DOI kiểm được trước khi chốt KT2 | KT2 A2 (vòng góp ý 10/11) | Nhóm dùng tài liệu do AI gợi ý mà chưa tra DOI; thầy phát hiện | Issue \#20 của repo lớp; f1b0545 |
| 15 | File KT2 bị sửa sau khi đã nộp: 6 commit từ 11/12 (c66384d) đến 12/12 (e7c2abc). Bảng B1 bị bỏ dòng Logistic Regression và đổi tên LightGBM thành CatBoost trong khi giữ nguyên số của LightGBM (test macro-F1 0,8963; CV 0,8594 ± 0,0184 là của LightGBM). B2, B3, B4 bị sửa, mục C bị thay bằng phụ lục. Bản đã sửa được chép tiếp sang nhánh gd6 | KT2 (toàn file) | Nhóm cập nhật nội dung mới vào nhầm file đã nộp. Nay khôi phục `kiem_tra_lan_2.md` đúng bản f1b0545; mọi đính chính ghi tại mục 0.2 này. `report/bai_kiem_tra/README.md` từng ghi sai SHA và ngày nộp KT2, đã sửa | c66384d, e7c2abc; `report/bai_kiem_tra/kiem_tra_lan_2.md`, `report/bai_kiem_tra/README.md` |
| 16 | Phân công khác kế hoạch: KT2 ghi 202414823 huấn luyện, 202414851 tiền xử lý; thực tế ngược lại | KT2 phần đầu, B4 | Đổi việc khi làm; bảng CRediT trong báo cáo là bản đúng | 101843a, `report/report_n16.docx` |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart TD
    A["10 file .xpt NHANES 2021-2023"] --> B["Ghép theo SEQN: 3.996 người"]
    B --> C["Lọc LDL-C, tuổi, BMI: 3.115 người"]
    C --> D["Gán nhãn 5 mức ATP III"]
    D --> E["Bỏ cột lộ nhãn, one-hot, log TG: 62 đặc trưng"]
    E --> F{"Chia phân tầng 80/20, seed 42"}
    F --> G["Train 2.492"]
    F --> H["Test 623"]
    G --> I["ImbPipeline trong từng fold: lọc khuyết, chuẩn hóa, KNN, lọc phương sai, tương quan, VIF, KBest, RF, SMOTE, mô hình"]
    I --> J["Dò siêu tham số 3-fold; CV 5-fold"]
    J --> K["Fit lại trên toàn train"]
    K --> L["Dự đoán test, bootstrap 95% CI"]
    H --> L
    L --> M["Kịch bản A/B/C, McNemar-Holm, hiệu chuẩn, SHAP, phân tích lỗi"]
    M --> N["results/tables, báo cáo, slide"]
```

&nbsp;

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
| :---- | :---- | :---- | :---- | :---- | :---- |
| 1\. Tải dữ liệu | `src/download_data.py`, `src/make_checksums.py` | URL của CDC | 10 file `data/raw/*.xpt` (không commit); SHA-256 trong `data/CHECKSUMS.txt` | gd6-evaluation-xai | 202414823 |
| 2\. Kiểm toán, từ điển | `src/data_audit.py`, `src/make_data_dictionary.py` | 10 file `.xpt` | `reports/audit/` (sinh khi chạy, chưa commit; chưa có checksum) | gd6-evaluation-xai | 202414823 |
| 3\. Làm sạch, nhãn, chia tập, pipeline | `src/ldl_common.py` | Dữ liệu ghép 3.996 × 136 | Train 2.492, test 623 trong bộ nhớ (không ghi file, không có checksum) | gd5-proposed-model, gd6-evaluation-xai | 202414823 |
| 4\. Test tự động | `tests/test_pipeline.py` | Dữ liệu thô | 8 test PASS | gd6-evaluation-xai | 202414851 |
| 5\. Huấn luyện, đánh giá | `src/run_analysis.py` | Train, test | `results/tables/A_chi_so.csv`, `B_chi_so.csv`, `C_chi_so.csv`, `*_calibration.csv` | gd5-proposed-model, gd6-evaluation-xai | 202414851 |
| 6\. So kịch bản, độ nhạy | `src/run_ablation.py` | Train, test | `results/tables/*_mcnemar_holm.csv`, `do_nhay_*.csv` | gd6-evaluation-xai | 202414823 |
| 7\. Kiểm tra rò rỉ | `src/leakage_checks.py` | Kịch bản C | Output trong `results/code_n16.ipynb` | gd6-evaluation-xai | 202414823 |
| 8\. Learning curve, SHAP | `src/run_learning_curve.py`, `src/run_shap_all_models.py`, `src/run_shap_cases.py` | Mô hình đã dò | `results/tables/learning_curve_A.csv`, `shap_cases_A.csv`, `report/figures/` | gd6-evaluation-xai | 202414851 |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
| :---- | :---- | :---- |
| Lọc cột thiếu ≥ 40% | Phần train của từng fold; lần cuối trên toàn train | `src/ldl_common.py:360` |
| `StandardScaler` | Như trên | `src/ldl_common.py:361` |
| `KNNImputer` | Như trên | `src/ldl_common.py:362` |
| Lọc phương sai, tương quan, VIF | Như trên | `src/ldl_common.py:363`, `:366`, `:368` |
| `SelectKBest`, chọn theo Random Forest | Như trên | `src/ldl_common.py:370`, `:372` |
| SMOTE | Chỉ phần train của từng fold; không áp dụng khi dự đoán | `src/ldl_common.py:381` |
| Dò siêu tham số (`RandomizedSearchCV`, 3-fold, macro-F1) | Chỉ train | `src/ldl_common.py:441` |

- assert không trùng ID (file:dòng): `src/run_analysis.py:209`, `tests/test_pipeline.py:181`  
- T0 và các biến có tại T0: T0 là buổi khám NHANES tại Trung tâm khám lưu động. Cả 62 biến có tại hoặc trước T0. TC, HDL-C, TG lấy cùng mẫu máu dùng để tính nhãn, nên kịch bản A và B có nguy cơ incorporation bias.  
- Ngưỡng quyết định chọn trên tập nào (file:dòng): Không áp dụng — bài toán 5 lớp lấy lớp có xác suất cao nhất (`predict`), không chọn ngưỡng trên tập nào. Bốn ngưỡng 100/130/160/190 (`src/ldl_common.py:66`) là ngưỡng lâm sàng để tạo nhãn, đặt trước khi có dữ liệu.

### A3. Tái lập từ clone sạch

- Lệnh tái lập: `cd submissions/ldl_cholesterol_levels_classification_n16 && bash run_all.sh`  
- Môi trường (Python, requirements, seed, phần cứng, thời gian chạy): Python 3.12.10; 11 gói ghim phiên bản trong `requirements.txt`; seed 42 (`src/ldl_common.py:48`); máy cá nhân Windows, Git Bash, CPU; `real 144m38s` cho toàn bộ `run_all.sh`.  
- Lần chạy trên clone sạch: learning curve của Logistic Regression (train 0,989; validation 0,962) khớp báo cáo.  
- Cột "Chạy lại" dưới đây là lần kiểm riêng ngày 28/12, có AI hỗ trợ: chạy `src/run_analysis.py` của nhóm trên máy Linux 2 CPU, Python 3.13, cùng phiên bản gói, dữ liệu vào là bảng đã ghép 3.996 × 136\. Lần này mới chạy 2 trong 6 mô hình và không tải lại file từ CDC, nên không thay cho một lần chạy clone sạch đầy đủ.

| Chỉ số | KT2 B1 | Báo cáo hiện tại | Chạy lại (ngày, SHA) | Chênh lệch và lý do |
| :---- | :---- | :---- | :---- | :---- |
| Logistic Regression, kịch bản A, test macro-F1 | 0,9360 | 0,9508 \[0,9122; 0,9846\] | 0,9508 (28/12, mã tại f6dac88) | KT2 → nay: thêm dò siêu tham số. Chạy lại: khớp. |
| Random Forest, kịch bản A, test macro-F1 | 0,8389 | 0,8864 \[0,8458; 0,9220\] | 0,8864 (28/12, mã tại f6dac88) | KT2 → nay: thêm dò siêu tham số (mặc định vẫn cho 0,8389, `results/tables/do_nhay_mat_can_bang.csv`). Chạy lại: khớp. |
| XGBoost, kịch bản A, test macro-F1 | 0,9262 | 0,9163 \[0,8806; 0,9437\] | Không áp dụng — chưa chạy lại trên máy khác | KT2 → nay: sau dò siêu tham số lại thấp hơn (mặc định 0,9262); nhóm giữ kết quả theo quy trình đã định, không quay về mặc định vì điểm test cao hơn. |
| CatBoost, kịch bản A, test macro-F1 | Không áp dụng — KT2 dùng LightGBM (0,8963) | 0,9022 \[0,8611; 0,9414\] | Không áp dụng — chưa chạy lại trên máy khác | Thay LightGBM từ 07/12. |
| MLP, kịch bản A, test macro-F1 | 0,9533 | 0,9602 \[0,9268; 0,9825\] | Không áp dụng — chưa chạy lại trên máy khác | KT2 → nay: thêm dò siêu tham số. |
| TabNet, kịch bản A, test macro-F1 | 0,9523 | 0,9157 \[0,8730; 0,9557\] | Không áp dụng — chưa chạy lại trên máy khác | KT2 → nay: thấp hơn 0,037; số KT2 lấy ở epoch 17 của một lần chạy. |
| CatBoost, kịch bản C, test macro-F1 | 0,2343 (KT2 B2, kịch bản không lipid) | 0,2821 \[0,2465; 0,3243\] | Không áp dụng — chưa chạy lại kịch bản C | Khác mô hình và có thêm dò siêu tham số |

## B. Review

### B1. Review tự động

- SHA được review: b83f418191bb8e363c6c224ea2405647c81dd519 (nhánh nộp bài cuối kỳ) · Ngày chạy: 28/12/2026 · Lệnh: `python3 scripts/review_project.py submissions/ldl_cholesterol_levels_classification_n16 --milestone final --online`  
- Tổng: 37 ✅, 4 ⚠️, 1 ❌, 5 mục chờ giảng viên, 2 mục không áp dụng.

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
| :---- | :---- | :---- |
| M1 Bài toán, y văn, EDA | 🟢 | Đủ câu hỏi, ma trận 13 bài, EDA |
| M1 Git | 🟡 | 13/101 commit của thư mục bài đúng quy ước; chỉ có 2/7 nhánh giai đoạn |
| M2 Không rò rỉ, tiền xử lý, baseline | 🟢 | Pipeline và assert được nhận diện |
| M2 Pull Request | Không áp dụng — chờ giảng viên chấm | Nhóm chưa có PR nội bộ, xem B3 |
| M3 Ablation, huấn luyện | 🟢 | Có bảng độ nhạy và so kịch bản |
| M3 Theo dõi thí nghiệm | 🟡 | Không có W\&B hoặc TensorBoard |
| M4 Metric, XAI, phân tích lỗi | 🟢 | Có CI, SHAP theo ca, ma trận nhầm lẫn |
| FINAL Báo cáo, slide | 🟢 | Đủ mục |
| FINAL Tái lập | 🟡 | Notebook chạy không theo thứ tự |
| Cấu trúc bài nộp | 🟡 | Đề tài tự đề xuất, `topic_id` là `custom` |

### B2. Xử lý phát hiện

| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| I.CITATION\_INTEGRITY | ❌ | `report/bai_kiem_tra/kiem_tra_lan_2.md:138` (bản 12/12) | Dương tính giả ở phần citekey: mã SHA-256 của `DEMO_L.xpt` và `SMQ_L.xpt` tình cờ có dạng chữ \+ 4 số \+ chữ. Nhưng nó lộ ra lỗi thật: file KT2 này không phải bản đã nộp | Trả KT2 về bản f1b0545, bản này không chứa mã SHA-256 | 202414823 | Không còn citekey sai (chạy thử trên bản sao ngày 28/12) |
| S.MANIFEST | ⚠️ | `submission.json:3` | Lỗi thật, ngoài phạm vi nhóm: đề tài tự đề xuất chưa có mã | Giữ nguyên theo hướng dẫn của thầy, chờ thầy cấp mã | 202414851 | Còn cảnh báo |
| M1.GIT | ⚠️ | Không áp dụng — lỗi ở lịch sử commit | Lỗi thật: phần lớn commit có tên mặc định của giao diện web | Không viết lại lịch sử vì sẽ mất SHA đã nộp; áp dụng quy ước cho commit mới | Cả hai | Còn cảnh báo |
| M3.TRACKING | ⚠️ | Không áp dụng — thiếu công cụ | Lỗi thật: không dùng W\&B; thay bằng bảng CSV trong `results/tables/` và notebook có output | Không bổ sung, vì chạy lại chỉ để có dashboard không thêm bằng chứng mới | 202414851 | Còn cảnh báo |
| F.NOTEBOOK\_EXEC | ⚠️ | `results/code_n16.ipynb` | Lỗi thật: số thứ tự ô nhảy từ 12 sang 20 rồi về 15 | Chưa sửa. Kết quả tái lập dựa vào `run_all.sh`, notebook chỉ là nơi lưu output | 202414851 | Còn cảnh báo |
| validate\_submission (nhánh nộp cuối kỳ) | ❌ | `slides/slide_n16.pptx` | Lỗi thật: slide 11,5 MB, vượt giới hạn 10 MB. Nhánh gd6 không bị (8,4 MB) | Nén ảnh, file mới 7,8 MB | 202414851 | Đạt khi chạy thử trên bản sao ngày 28/12 |
| Tự phát hiện: nhãn `PAD790Q` | ❌ | `src/ldl_common.py:96`, `src/data_audit.py:75`, `src/run_analysis.py:59` | Lỗi thật: ghi "vận động mạnh", đúng theo CDC là vận động vừa | Chưa sửa. Chỉ sai tên hiển thị, không đổi số; phải sửa cả nhãn hình SHAP và chữ trong báo cáo | 202414823 | Còn lỗi, xem E3 |
| Tự phát hiện: mã 77/99 | ❌ | `src/ldl_common.py:293` đến `:297` | Lỗi thật: chưa đổi thành khuyết ở `DMDMARTZ` (3 người), `DMDYRUSR` (15), `SMD641` (1) | Chưa sửa. `DMDYRUSR` và `SMD641` bị loại vì thiếu ≥ 40%; `DMDMARTZ` không nằm trong các biến cuối của A, B, C, nên ảnh hưởng có thể nhỏ | 202414823 | Còn lỗi, xem E3 |

### B3. Review nội bộ qua PR

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Không áp dụng — nhóm chưa mở PR nội bộ nào trong fork (0 PR, kiểm ngày 28/12) | Không áp dụng — như trên | Không áp dụng — như trên | Hai thành viên trao đổi trực tiếp và sửa file trên web, nên không có dấu vết review | Không áp dụng — không có PR | Hai lỗi ở B2 (nhãn `PAD790Q`, mã 77/99) và việc sửa nhầm file KT2 có thể đã được bắt sớm nếu có người thứ hai đọc diff |

PR \#45 vào repo của thầy là PR nộp bài cuối kỳ, không tính là review nội bộ. Thầy yêu cầu giữ `topic_id`, thêm AI disclosure trên slide và giải thích nguồn, giấy phép của dữ liệu trên Drive; slide đã sửa ở b83f418 (28/12).

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
| :---- | :---- | :---- | :---- |
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Đạt | NHANES 2021–2023 công khai; `src/download_data.py`; `data/CHECKSUMS.txt` | Không áp dụng — đã đạt |
| Chia theo bệnh nhân \+ assert | Đạt | `src/ldl_common.py:346`; `src/run_analysis.py:209` | Không áp dụng — đã đạt |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt | `src/ldl_common.py:383`; `tests/test_pipeline.py:159` | Không áp dụng — đã đạt |
| Cố định random seed | Đạt | `src/ldl_common.py:48` | Không áp dụng — đã đạt |
| `requirements.txt` cố định phiên bản; README có lệnh tái lập | Đạt | `requirements.txt` (11 gói); `run_all.sh` | Không áp dụng — đã đạt |
| Sens, Spec, F1, ROC-AUC, PR-AUC \+ 95% CI | Đạt | `results/tables/A_chi_so.csv`, `B_chi_so.csv`, `C_chi_so.csv` | Không áp dụng — đã đạt |
| XAI \+ phân tích lỗi | Đạt | Báo cáo mục 4.3 (dòng 282 đến 304); `results/tables/shap_cases_A.csv` | Không áp dụng — đã đạt |
| Số liệu truy vết được tới output | Chưa đạt hoàn toàn | Công cụ review khớp 613/672 số | Rà các số còn lại, gồm số đếm dùng dấu chấm hàng nghìn và số lấy từ bài khác |
| Trích dẫn có trong `.bib`, DOI đã xác minh | Đạt | `report/references.bib`; 14 DOI được Actions của nhóm xác minh với `--online` | Không áp dụng — đã đạt |
| AI Disclosure \+ `docs/ai_disclosure_log.md` | Đạt | Có file nhật ký | Không áp dụng — đã đạt |

B5. Review lại y văn

- Bài thêm / bỏ giữa KT1 và KT2, lý do: KT1 chỉ nêu tên 5 bài (Meng, Kim, Ahmed, García-D'Urso, Orhan), cả 5 còn trong KT2. KT2 thêm 8 bài: Fazakis, Kwon, Li, Fan, Han, Mansoori, Al Dhuhli, Sezer, để đủ số bài tối thiểu và có nghiên cứu dùng biến không xâm lấn. Bỏ các bài có DOI không tồn tại ở bản đầu của KT2 (0.2 dòng 14).

| \# bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
| :---- | :---- | :---- | :---- |
| 1 (Fazakis 2021\) | n \= 17.730, còn 5.268 sau undersampling; accuracy khoảng 56,6%–63,0% | Bảng 3 trang 447 (15.853 \+ 1.877); Bảng 4 trang 448 (3.391 \+ 1.877); Bảng 7 trang 449 (56,56% đến 62,99%) | Khớp với báo cáo; KT2 ghi sai n \= 7.526 |
| 11 (Ahmed 2026\) | n \= 96.492; R² ≈ 0,99–1,00 khi TG \< 400; 0,50–0,87 khi TG \> 400 | Bảng 4: TG \< 400 nữ 0,993–1,000, nam 0,996–0,999; TG \> 400 nữ 0,795–0,868, nam 0,500–0,671 | Khớp với báo cáo. KT2 ghi cận dưới của nữ là 0,996 theo phần chữ của bài, trong khi Bảng 4 của bài là 0,993 |
| 2 (García-D'Urso 2022\) | n \= 84 | Chưa xác định được: ngày 28/12 chỉ mở được tóm tắt, tóm tắt không nêu cỡ mẫu | Chưa kết luận; cần mở toàn văn (IEEE Access, tập 10, trang 58566–58577) |

- Cách chọn ngẫu nhiên 3 số liệu: `random.seed(42); random.sample(range(1, 14), 3)` trong Python, ra bài 11, 2, 1; mỗi bài lấy cỡ mẫu và kết quả chính.  
- Kết quả kiểm DOI (`--online`): lần chạy trên Actions của fork: 14/14 DOI tồn tại. Lần chạy ngày 28/12 có 1 DOI không kiểm được do lỗi mạng của máy chạy.  
- So sánh với y văn bằng kết quả cuối, các điểm không công bằng:  
  - Ahmed (\#11), R² gần 1 khi TG \< 400, và kịch bản A của nhóm (macro-F1 0,9508): cả hai có nhãn tính từ chính biến đầu vào, nên điểm cao chủ yếu phản ánh việc học lại công thức. Hai metric khác nhau.  
  - Orhan (\#10), accuracy khoảng 66%, và nhóm 0,9791: nhãn của Orhan là LDL-C đo, của nhóm là LDL-C tính. Không thể nói mô hình của nhóm tốt hơn.  
  - Fazakis (\#1), accuracy 56,6–63,0%, và kịch bản C (macro-F1 0,2821): Fazakis dự báo 2 lớp, theo dõi dọc, dữ liệu đã undersampling; nhóm phân 5 lớp, cắt ngang, giữ phân bố thật. Chỉ có thể nói cả hai cùng cho thấy biến không xâm lấn mang ít thông tin.

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

Kế hoạch KT2 ghi theo tuần: tuần 10 kết thúc 15/11, tuần 12 kết thúc 29/11, tuần 15 kết thúc 20/12. "Ngày xong" là ngày commit đầu tiên có sản phẩm. Lệch tính từ ngày cuối tuần dự kiến.

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) \+ lý do |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Chạy lại baseline 5 lớp, thêm Logistic Regression | 202414823 | M3 | Tuần 10 (15/11) | 11/11 | f1b0545, KT2 B1 | −4 |
| QWK, MAE theo bậc, recall từng lớp \+ CI, AUC, hiệu chuẩn, Brier | 202414823 | M3 | Tuần 10 (15/11) | 07/12 (QWK, CI); 11/12 (hiệu chuẩn) | e4aacc2, f00bc37 | \+22 đến \+26: dồn vào đợt viết lại mã nguồn đầu tháng 12 |
| Kiểm tra rò rỉ: hoán vị nhãn, pipeline cố ý rò rỉ, công thức | 202414823 | M4 | Tuần 12 (29/11) | 07/12 | 72b01ca, `src/leakage_checks.py` | \+8: như trên |
| SMOTE trong từng fold | 202414851 | M3 | Tuần 10 (15/11) | Trước 11/11 | f1b0545, KT2 B4 | 0 |
| Ablation mất cân bằng và tiền xử lý | 202414851 | M4 | Tuần 12 (29/11) | 19/12 | 4c35f63, `results/tables/do_nhay_mat_can_bang.csv` | \+20: làm sau khi chốt lại mô hình |
| Báo cáo chọn đặc trưng | 202414851 | M3 | Tuần 10 (15/11) | Trước 11/11 | f1b0545, KT2 B4 | 0 |
| SHAP mô hình cuối | 202414851 | M4 | Tuần 12 (29/11) | 07/12; SHAP theo ca 26/12 | e4aacc2, 729e938 | \+8; phần theo ca \+27, làm thêm ngoài kế hoạch |
| Kiểm ma trận y văn, hoàn thành B3 | Cả hai | M3 | Tuần 10 (15/11) | 20/12 | 8fefda1 | \+35: tới đợt rà cuối mới phát hiện cỡ mẫu Fazakis sai |
| Datasheet, checksum, FAIR, TRIPOD+AI | Cả hai | M4 | Tuần 12 (29/11) | 26/12 | e2f9899, `data/CHECKSUMS.txt` | \+27: làm cuối cùng, xem D1 |
| Báo cáo, slide, dọn repo, khai báo AI | Cả hai | Final | Tuần 15 (20/12) | 26/12; slide sửa 28/12 | 101843a, b83f418 | \+6 đến \+8: chờ kết quả cuối và sửa theo góp ý của thầy |
| Kiểm định theo thời gian bằng NHANES 2017–03/2020 | Không áp dụng — KT2 B5 ghi "nếu còn thời gian" | Không áp dụng — ngoài mốc | Không có ngày | Không làm | `src/download_data.py` chỉ tải chu kỳ `_L` | Không làm: bộ biến hai chu kỳ khác nhau và không còn thời gian |
| Learning curve (phát sinh) | 202414851 | Final | Không áp dụng — không có trong KT2 | 26/12 | a591486, 46ce290 | Không áp dụng — việc phát sinh |
| DMP (phát sinh) | Cả hai | Final | Không áp dụng — không có trong KT2 | 27/12 | baa7c35, `docs/DMP.md` | Không áp dụng — việc phát sinh; lẽ ra phải làm đầu dự án |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
| :---- | :---- | :---- |
| gd1 | Không | Không áp dụng — không tạo nhánh |
| gd2 | Không | Không áp dụng — không tạo nhánh |
| gd3 | Không | Không áp dụng — không tạo nhánh |
| gd4 | Không | Không áp dụng — không tạo nhánh |
| gd5-proposed-model | Có | 6bbbb2f85cc619a16a0aac8c5a7112f54cd1469f (20/12) |
| gd6-evaluation-xai | Có | f6dac88452e7526cf3ad5c79f19ef17706f340f7 (27/12, trước khi thêm bài này) |
| gd7-ieee-paper | Không | Không áp dụng — bản cuối kỳ nằm ở nhánh submit/LDL\_Cholesterol\_Levels\_Classification\_N16, b83f418 |

- Issue báo cáo tuần: 0 / 15 tuần. Fork tắt tab Issues; nhóm không báo cáo tuần bằng Issue.  
- Commit đúng quy ước: 4,2% (16/384, mọi nhánh, đến 28/12) (lệnh đếm: `git log --format=%s --all --no-merges --not up/main | grep -cE '^(feat|fix|docs|data|exp|test|refactor|chore|style|perf|build|ci|revert)(\([^)]+\))?!?: .+'`, với `up` là repo của thầy).  
- Commit theo thành viên (alias): tài khoản chủ fork 243; tài khoản cộng tác viên 138; máy cá nhân chưa gắn tài khoản 3\. Số commit không phản ánh đúng khối lượng việc vì nhiều commit chỉ là một lần sửa file trên web.  
- Commit dồn cuối kỳ: nhiều nhất là 26/12 (117 commit) và 11/12 (79 commit).

### C3. Vai trò và đóng góp

KT1 không có bảng đóng góp, nên cột cuối so với vai trò ghi ở KT2.

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
| :---- | :---- | :---- | :---- | :---- |
| Khảo sát y văn (Investigation) | Cả hai | Ma trận 13 bài, `report/references.bib` | a7af402 | KT1 không ghi; giống KT2 |
| Quản lý dữ liệu (Data curation) | 202414823 | Làm sạch, gán nhãn, chia tập | `src/ldl_common.py:285` đến `:347` | KT1 không ghi; KT2 giao cho 202414851 |
| Phần mềm, huấn luyện (Software) | 202414851 | 6 mô hình, dò siêu tham số | `src/ldl_common.py:386` đến `:447` | KT1 không ghi; KT2 giao cho 202414823 |
| Kiểm chứng (Validation) | 202414823 | Kiểm tra rò rỉ, độ nhạy | `src/leakage_checks.py`, `src/run_ablation.py` | KT1 không ghi; giống KT2 ở phần rò rỉ |
| Phân tích, XAI (Formal analysis, Visualization) | 202414851 | Đánh giá test, SHAP | `src/run_shap_all_models.py`, `results/tables/shap_cases_A.csv` | KT1 không ghi; giống KT2 |
| Viết bài (Writing) | Cả hai, 50% – 50% | Báo cáo, slide | `report/report_n16.docx`, `slides/slide_n16.pptx` | KT1 không ghi; giống KT2 |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
| :---- | :---- | :---- | :---- |
| Nhãn vòng tròn | Đã xảy ra: công thức khớp nhãn với R² 0,9999 | Coi A là cận trên, rút kết luận chính từ C | `README.md:50` đến `:52`; mục D5 |
| Lớp hiếm quá nhỏ (55 người, 11 ở test) | Đã xảy ra: cả 6 mô hình cùng đạt 10/11, không phân biệt được. CI Clopper-Pearson của 10/11 là 58,7%–99,8% | Báo cáo CI; thử gộp High và Very high (RF 0,8516, XGBoost 0,9354 ở A) | `results/tables/do_nhay_gop_lop.csv` |
| Một lần chia, không có tập ngoài | Đã xảy ra | Chưa xử lý; ghi thành hạn chế | Mục E3 |
| Bỏ qua thiết kế khảo sát | Đã xảy ra: huấn luyện không dùng trọng số | Báo cáo thêm chỉ số có trọng số ở A: LR 0,9363, MLP 0,9617 | `results/tables/A_chi_so.csv` |
| Chỉ có F1 và accuracy | Đã xử lý | Thêm QWK, MAE theo bậc, AUC, PR-AUC, Brier, hiệu chuẩn | `results/tables/A_calibration.csv` |

&nbsp;

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
| :---- | :---- | :---- | :---- | :---- |
| 10/11 | Phân 5 mức theo ATP III | Giữ 3 mức như KT1 | Đổi hướng đề tài; 5 mức khớp ngưỡng lâm sàng và tách được nhóm ≥ 190 mg/dL | a8fb9c2, `src/ldl_common.py:66` |
| 11/11 | Giữ nhãn `LBDLDL` dù là giá trị tính | Tìm nguồn LDL-C đo trực tiếp | Chưa có nguồn phù hợp; xử lý bằng kịch bản bỏ lipid | f1b0545, KT2 B5 và C3 |
| 07/12 | Dò siêu tham số trong train bằng 3-fold | Giữ mặc định như KT2 | So các mô hình công bằng hơn, dù điểm test của XGBoost và TabNet giảm | 38ae5d9, `src/ldl_common.py:441` |
| 19/12 | Giữ SMOTE trong fold | Không cân bằng; `class_weight` | Ở A, RF: không cân bằng 0,7612; `class_weight` 0,8292; SMOTE 0,8389 | 4c35f63, `results/tables/do_nhay_mat_can_bang.csv` |
| 19/12 | Giữ 5 lớp, không gộp lớp hiếm | Gộp High và Very high | Gộp chỉ tăng nhẹ ở A (RF \+0,0127) nhưng mất nhóm nguy cơ cao nhất | 4c35f63, `results/tables/do_nhay_gop_lop.csv` |

- Rủi ro còn lại đến Final: chưa có kiểm định ngoài; hai lỗi dữ liệu ở B2 chưa sửa; nhật ký AI chưa đủ; notebook chưa chạy tuần tự.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
| :---- | :---- | :---- | :---- |
| 1\. Lập kế hoạch / DMP | Có DMP | `docs/DMP.md`, baa7c35 (27/12) | Viết ở cuối dự án, nên không có tác dụng định hướng lúc đầu |
| 2\. Thu thập | Dữ liệu thứ cấp, tải 10 file từ CDC ngày 29/09–03/10/2026 | `src/download_data.py` | Checksum tạo 26/12, không phải lúc tải |
| 3\. Xử lý và làm sạch | 3.996 còn 3.115 người; mã từ chối/không biết thành khuyết | `src/ldl_common.py:287` đến `:297` | Sót mã 77/99 ở 3 biến (B2) |
| 4\. Chuẩn hóa | Giữ tên biến NHANES; mg/dL, mmHg; one-hot chủng tộc | `src/ldl_common.py:324` | Chưa ánh xạ LOINC |
| 5\. Phân tích và tái lập | `run_all.sh`, seed 42, 8 test | `run_all.sh`, `tests/test_pipeline.py` | Notebook không tuần tự |
| 6\. FAIR và chia sẻ | Repo công khai; dữ liệu và datasheet trên Drive | `results/tables/`; thư mục Drive N16, 04-dataset | Không có DOI cho mã nguồn; từ điển biến chưa nằm trong repo (có ở D3) |
| 7\. Lưu trữ và hủy an toàn | Không commit dữ liệu thô; dự kiến giữ 12 tháng sau khi có điểm | `docs/DMP.md` mục 4 | Chưa có quy trình hoặc người xác nhận việc xóa |
| Lớp ngang: quản trị | Phân người phụ trách checksum, phiên bản | `docs/DMP.md` mục 6 | Phân công cuối kỳ, chưa có biên bản kiểm tra |
| Lớp ngang: bảo mật, riêng tư | Dữ liệu đã khử định danh; `SEQN` chỉ dùng để ghép | `src/ldl_common.py:256` đến `:266` | Bảng ghép trên Drive còn cột `SEQN` |
| Lớp ngang: pháp lý, đạo đức | Theo điều khoản sử dụng dữ liệu của NCHS, không tái định danh | `docs/DMP.md` mục 5 | Không xin duyệt đạo đức riêng vì dùng dữ liệu công khai |
| Lớp ngang: Data Steward | 202414851 | `docs/DMP.md` mục 6 | Bắt đầu từ 27/12 |

### D2. DMP rút gọn (≤ 2 trang)

1. Loại dữ liệu (thô vs dẫn xuất, định dạng, dung lượng, số mẫu): Thô: 10 file `.xpt` của NHANES 2021–2023 (`DEMO_L`, `BMX_L`, `TRIGLY_L`, `TCHOL_L`, `HDL_L`, `BPXO_L`, `SMQ_L`, `PAQ_L`, `SLQ_L`, `BIOPRO_L`), ghép thành 3.996 người × 136 cột. Dẫn xuất: 3.115 người × 62 đặc trưng và nhãn 0–4, dạng `.csv`. Đầu ra: bảng `.csv`, hình `.png`. Dung lượng file thô: chưa ghi lại trong repo, là khoảng trống cần bổ sung.  
2. Công cụ, phần mềm, mã nguồn: Python 3.12.10, scikit-learn 1.6.1, imbalanced-learn 0.14.2, xgboost 3.4.1, catboost 1.2.10, pytorch-tabnet 4.1.0, shap 0.54.1; mã trong `src/`; một lệnh `run_all.sh`; quản lý phiên bản bằng Git.  
3. Chuẩn dữ liệu (LOINC… hoặc Không áp dụng \+ hệ quả liên thông): Không áp dụng — nhóm giữ mã biến NHANES vì chỉ dùng một nguồn. Hệ quả: muốn ghép với dữ liệu bệnh viện phải tự ánh xạ từng xét nghiệm và đơn vị (mg/dL sang mmol/L), và mô hình không dùng thẳng được cho hồ sơ bệnh án điện tử.  
4. Bảo tồn, kho lưu trữ, thời hạn: Bản gốc ở CDC; mã và bảng kết quả ở GitHub; bản sao dữ liệu ở Google Drive của nhóm. Giữ 12 tháng sau khi có điểm, sau đó xóa bản sao trên Drive và Colab. Kiểm toàn vẹn bằng `data/CHECKSUMS.txt`.  
5. Truy cập, tái sử dụng, quyền riêng tư (rủi ro tái định danh, biện pháp): NHANES là dữ liệu công khai, đã khử định danh. Rủi ro còn lại: kết hợp tuổi, chủng tộc, thu nhập, tình trạng quân ngũ có thể thu hẹp nhóm người. Biện pháp: không ghép với nguồn ngoài, `SEQN` không làm đặc trưng, không đưa kết quả ở mức cá nhân kèm `SEQN` vào báo cáo.  
6. Giám sát thực hiện (Data Steward): 202414851 phụ trách checksum, từ điển, truy vết làm sạch; 202414823 phụ trách phiên bản mã, môi trường và đối chiếu số.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
| :---- | :---- |
| Protocol | Không có file riêng; mục tiêu, tiêu chí chọn mẫu, kịch bản và kế hoạch phân tích nằm ở `README.md` và báo cáo mục 2–3. Không đăng ký trước |
| DMP | `docs/DMP.md` |
| CRF / bảng biến | Không áp dụng — dữ liệu thứ cấp, phiếu thu thập do NCHS thiết kế. Bảng biến là bảng dưới đây |

Bảng gồm 62 đặc trưng ứng viên, tính trên 3.115 người. Kịch bản A dùng cả 62; B bỏ `LBXTLG` và `LBXTLG_log`; C bỏ thêm `LBXTC` và `LBDHDD`. Miền giá trị là giá trị quan sát được trong mẫu. Nhãn `ldlc_level` (0–4) tạo từ `LBDLDL`, thiếu 0% sau khi lọc.

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| `RIAGENDR` | Sex | Phân loại | Không áp dụng — biến mã hóa | 1 \= male, 2 \= female; quan sát 1–2 | Có | `DEMO_L.xpt`, cột `RIAGENDR` | 0.0 |
| `RIDAGEYR` | Age at screening (top-coded at 80\) | Số | years | 18–80 | Có | `DEMO_L.xpt`, cột `RIDAGEYR` | 0.0 |
| `RIDAGEMN` | Age at screening, children 0–24 months | Không có giá trị | months | Không áp dụng — thiếu 100% ở người ≥ 18 tuổi | Có | `DEMO_L.xpt`, cột `RIDAGEMN` | 100.0 |
| `RIDEXAGM` | Age at examination, participants \< 20 years | Số | months | 216–239 | Có | `DEMO_L.xpt`, cột `RIDEXAGM` | 96.7 |
| `DMQMILIZ` | Served in U.S. armed forces | Phân loại | Không áp dụng — biến mã hóa | 1 \= yes, 2 \= no; quan sát 1–2 | Có | `DEMO_L.xpt`, cột `DMQMILIZ` | 0.0 |
| `DMDBORN4` | Country of birth | Phân loại | Không áp dụng — biến mã hóa | 1 \= U.S., 2 \= other; quan sát 1–2 | Có | `DEMO_L.xpt`, cột `DMDBORN4` | 0.0 |
| `DMDYRUSR` | Length of time in the U.S. | Phân loại | Không áp dụng — biến mã hóa | category (77/99 \= refused/unknown); quan sát 1–99 | Có | `DEMO_L.xpt`, cột `DMDYRUSR` | 79.2 |
| `DMDEDUC2` | Education level, adults ≥ 20 years | Phân loại | Không áp dụng — biến mã hóa | category 1–5; quan sát 1–5 | Có | `DEMO_L.xpt`, cột `DMDEDUC2` | 3.4 |
| `DMDMARTZ` | Marital status | Phân loại | Không áp dụng — biến mã hóa | category 1–3 (77/99 \= refused/unknown); quan sát 1–99 | Có | `DEMO_L.xpt`, cột `DMDMARTZ` | 3.5 |
| `RIDEXPRG` | Pregnancy status at examination | Phân loại | Không áp dụng — biến mã hóa | 1 \= yes, 2 \= no, 3 \= unknown; quan sát 1–3 | Có | `DEMO_L.xpt`, cột `RIDEXPRG` | 81.9 |
| `DMDHHSIZ` | Number of people in household | Số | persons (7 \= 7+) | 1–7 | Có | `DEMO_L.xpt`, cột `DMDHHSIZ` | 0.0 |
| `DMDHRGND` | Household reference person: sex | Phân loại | Không áp dụng — biến mã hóa | category; quan sát 1–2 | Có | `DEMO_L.xpt`, cột `DMDHRGND` | 96.6 |
| `DMDHRAGZ` | Household reference person: age group | Phân loại | Không áp dụng — biến mã hóa | category; quan sát 1–4 | Có | `DEMO_L.xpt`, cột `DMDHRAGZ` | 96.6 |
| `DMDHREDZ` | Household reference person: education | Phân loại | Không áp dụng — biến mã hóa | category; quan sát 1–3 | Có | `DEMO_L.xpt`, cột `DMDHREDZ` | 96.8 |
| `DMDHRMAZ` | Household reference person: marital status | Phân loại | Không áp dụng — biến mã hóa | category; quan sát 1–3 | Có | `DEMO_L.xpt`, cột `DMDHRMAZ` | 97.3 |
| `DMDHSEDZ` | Spouse of reference person: education | Phân loại | Không áp dụng — biến mã hóa | category; quan sát 1–3 | Có | `DEMO_L.xpt`, cột `DMDHSEDZ` | 98.6 |
| `INDFMPIR` | Family income-to-poverty ratio | Số | ratio 0–5 (5 \= ≥ 5\) | 0–5 | Có | `DEMO_L.xpt`, cột `INDFMPIR` | 12.7 |
| `BMXWT` | Body weight | Số | kg | 32.6–224.1 | Có | `BMX_L.xpt`, cột `BMXWT` | 0.0 |
| `BMXRECUM` | Recumbent length (infants) | Không có giá trị | cm | Không áp dụng — thiếu 100% ở người ≥ 18 tuổi | Có | `BMX_L.xpt`, cột `BMXRECUM` | 100.0 |
| `BMXHEAD` | Head circumference (infants) | Không có giá trị | cm | Không áp dụng — thiếu 100% ở người ≥ 18 tuổi | Có | `BMX_L.xpt`, cột `BMXHEAD` | 100.0 |
| `BMXHT` | Standing height | Số | cm | 133–198.1 | Có | `BMX_L.xpt`, cột `BMXHT` | 0.0 |
| `BMXBMI` | Body mass index | Số | kg/m² | 14.1–74.8 | Có | `BMX_L.xpt`, cột `BMXBMI` | 0.0 |
| `BMXLEG` | Upper leg length | Số | cm | 24.9–49.5 | Có | `BMX_L.xpt`, cột `BMXLEG` | 5.0 |
| `BMXARML` | Upper arm length | Số | cm | 29.1–49.2 | Có | `BMX_L.xpt`, cột `BMXARML` | 1.9 |
| `BMXARMC` | Arm circumference | Số | cm | 17.4–63.3 | Có | `BMX_L.xpt`, cột `BMXARMC` | 1.9 |
| `BMXWAIST` | Waist circumference | Số | cm | 60–177.2 | Có | `BMX_L.xpt`, cột `BMXWAIST` | 3.6 |
| `BMXHIP` | Hip circumference | Số | cm | 74.7–182.5 | Có | `BMX_L.xpt`, cột `BMXHIP` | 4.3 |
| `LBXTLG` | Triglycerides (fasting) | Số | mg/dL | 19–399 | Có (cùng mẫu máu với nhãn) | `TRIGLY_L.xpt`, cột `LBXTLG` | 0.0 |
| `LBXTC` | Total cholesterol | Số | mg/dL | 62–405 | Có (cùng mẫu máu với nhãn) | `TCHOL_L.xpt`, cột `LBXTC` | 0.0 |
| `LBDHDD` | Direct HDL cholesterol | Số | mg/dL | 23–131 | Có (cùng mẫu máu với nhãn) | `HDL_L.xpt`, cột `LBDHDD` | 0.0 |
| `BPAOCSZ` | Blood pressure cuff size | Phân loại | Không áp dụng — biến mã hóa | category; quan sát 2–5 | Có | `BPXO_L.xpt`, cột `BPAOCSZ` | 1.8 |
| `BPXOSY1` | Systolic BP, reading 1 | Số | mmHg | 75–224 | Có | `BPXO_L.xpt`, cột `BPXOSY1` | 2.9 |
| `BPXODI1` | Diastolic BP, reading 1 | Số | mmHg | 37–131 | Có | `BPXO_L.xpt`, cột `BPXODI1` | 2.9 |
| `BPXOSY2` | Systolic BP, reading 2 | Số | mmHg | 65–215 | Có | `BPXO_L.xpt`, cột `BPXOSY2` | 3.0 |
| `BPXODI2` | Diastolic BP, reading 2 | Số | mmHg | 36–129 | Có | `BPXO_L.xpt`, cột `BPXODI2` | 3.0 |
| `BPXOSY3` | Systolic BP, reading 3 | Số | mmHg | 67–205 | Có | `BPXO_L.xpt`, cột `BPXOSY3` | 3.3 |
| `BPXODI3` | Diastolic BP, reading 3 | Số | mmHg | 38–134 | Có | `BPXO_L.xpt`, cột `BPXODI3` | 3.3 |
| `BPXOPLS1` | Pulse, reading 1 | Số | beats/min | 35–129 | Có | `BPXO_L.xpt`, cột `BPXOPLS1` | 2.9 |
| `BPXOPLS2` | Pulse, reading 2 | Số | beats/min | 32–129 | Có | `BPXO_L.xpt`, cột `BPXOPLS2` | 3.0 |
| `BPXOPLS3` | Pulse, reading 3 | Số | beats/min | 31–128 | Có | `BPXO_L.xpt`, cột `BPXOPLS3` | 3.3 |
| `SMQ020` | Smoked at least 100 cigarettes in life | Phân loại | Không áp dụng — biến mã hóa | 1 \= yes, 2 \= no; quan sát 1–2 | Có | `SMQ_L.xpt`, cột `SMQ020` | 0.2 |
| `SMQ040` | Currently smokes cigarettes | Phân loại | Không áp dụng — biến mã hóa | 1 \= every day, 2 \= some days, 3 \= not at all; quan sát 1–3 | Có | `SMQ_L.xpt`, cột `SMQ040` | 61.8 |
| `SMD641` | Days smoked cigarettes in past 30 days | Số | days | 0–99 | Có | `SMQ_L.xpt`, cột `SMD641` | 97.5 |
| `SMD650` | Cigarettes per day on days smoked (past 30 days) | Số | cigarettes/day | 1–95 | Có | `SMQ_L.xpt`, cột `SMD650` | 88.1 |
| `SMD100MN` | Menthol or non-menthol cigarette | Phân loại | Không áp dụng — biến mã hóa | category; quan sát 0–9 | Có | `SMQ_L.xpt`, cột `SMD100MN` | 88.0 |
| `SMQ621` | Cigarettes smoked in entire life (youth item) | Không có giá trị | Không áp dụng — biến mã hóa | Không áp dụng — thiếu 100% ở người ≥ 18 tuổi | Có | `SMQ_L.xpt`, cột `SMQ621` | 100.0 |
| `SMD630` | Age when first smoked a whole cigarette (youth item) | Không có giá trị | years | Không áp dụng — thiếu 100% ở người ≥ 18 tuổi | Có | `SMQ_L.xpt`, cột `SMD630` | 100.0 |
| `SMAQUEX2` | Questionnaire mode flag | Hằng số | Không áp dụng — biến mã hóa | constant; quan sát 1–1 | Có | `SMQ_L.xpt`, cột `SMAQUEX2` | 0.0 |
| `PAD790Q` | Frequency of moderate leisure-time physical activity | Số | times per period | 0–30 | Có | `PAQ_L.xpt`, cột `PAD790Q` | 0.3 |
| `PAD800` | Minutes of moderate leisure-time physical activity | Số | minutes | 1–720 | Có | `PAQ_L.xpt`, cột `PAD800` | 19.0 |
| `PAD810Q` | Frequency of vigorous leisure-time physical activity | Số | times per period | 0–84 | Có | `PAQ_L.xpt`, cột `PAD810Q` | 0.3 |
| `PAD820` | Minutes of vigorous leisure-time physical activity | Số | minutes | 1–900 | Có | `PAQ_L.xpt`, cột `PAD820` | 54.2 |
| `PAD680` | Sedentary time per day | Số | minutes | 0–1380 | Có | `PAQ_L.xpt`, cột `PAD680` | 0.7 |
| `SLD012` | Sleep hours on weekdays/workdays | Số | hours | 2–14 | Có | `SLQ_L.xpt`, cột `SLD012` | 0.8 |
| `SLD013` | Sleep hours on weekends | Số | hours | 2–14 | Có | `SLQ_L.xpt`, cột `SLD013` | 0.6 |
| `RACE_1.0` | Race/ethnicity (RIDRETH3): Mexican American | Phân loại | Không áp dụng — biến mã hóa | 0/1 indicator; quan sát 0–1 | Có | `DEMO_L.xpt`, cột `RIDRETH3` | 0.0 |
| `RACE_2.0` | Race/ethnicity (RIDRETH3): Other Hispanic | Phân loại | Không áp dụng — biến mã hóa | 0/1 indicator; quan sát 0–1 | Có | `DEMO_L.xpt`, cột `RIDRETH3` | 0.0 |
| `RACE_3.0` | Race/ethnicity (RIDRETH3): Non-Hispanic White | Phân loại | Không áp dụng — biến mã hóa | 0/1 indicator; quan sát 0–1 | Có | `DEMO_L.xpt`, cột `RIDRETH3` | 0.0 |
| `RACE_4.0` | Race/ethnicity (RIDRETH3): Non-Hispanic Black | Phân loại | Không áp dụng — biến mã hóa | 0/1 indicator; quan sát 0–1 | Có | `DEMO_L.xpt`, cột `RIDRETH3` | 0.0 |
| `RACE_6.0` | Race/ethnicity (RIDRETH3): Non-Hispanic Asian | Phân loại | Không áp dụng — biến mã hóa | 0/1 indicator; quan sát 0–1 | Có | `DEMO_L.xpt`, cột `RIDRETH3` | 0.0 |
| `RACE_7.0` | Race/ethnicity (RIDRETH3): Other race, incl. multiracial | Phân loại | Không áp dụng — biến mã hóa | 0/1 indicator; quan sát 0–1 | Có | `DEMO_L.xpt`, cột `RIDRETH3` | 0.0 |
| `LBXTLG_log` | log(1 \+ triglycerides) | Số | Không áp dụng — thang log | 3–5.99 | Có (cùng mẫu máu với nhãn) | `TRIGLY_L.xpt`, cột `LBXTLG` | 0.0 |

### D4. Truy vết nguồn gốc

- Sơ đồ luồng số lượng: 3.996 người (đã ghép) → 3.480 (có `LBDLDL`) → 3.152 (≥ 18 tuổi) → 3.115 (có BMI 10–90) → 2.492 train / 623 test. Phân bố nhãn: 1.344 / 941 / 566 / 209 / 55; lớp Very high ở test có 11 người.  
- Phiên bản \+ checksum (so với KT2 C1): NHANES chu kỳ 2021–2023, hậu tố `_L`. KT2 C1 chưa có giá trị checksum; nay có 10 mã SHA-256 trong `data/CHECKSUMS.txt` (e2f9899, 26/12). Vì tạo sau khi tải gần 3 tháng, checksum chỉ chứng minh được trạng thái file từ 26/12.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
| :---- | :---- | :---- | :---- |
| Bỏ người không có `LBDLDL` | 516 người | `src/ldl_common.py:287` | Không có nhãn |
| Bỏ người \< 18 tuổi | 328 người | `src/ldl_common.py:288` | Ngoài quần thể mục tiêu |
| Bỏ người không có BMI hoặc BMI ngoài 10–90 | 37 người (cả 37 do thiếu BMI, 0 do ngoài khoảng) | `src/ldl_common.py:289` | Tránh giá trị không hợp lý |
| Đổi mã từ chối/không biết thành khuyết | `SMQ020` 4; `SMD650` 1; `PAD790Q` 7; `PAD800` 9; `PAD810Q` 6; `PAD820` 3; `PAD680` 17 giá trị | `src/ldl_common.py:293` đến `:297` | Các mã này không phải số đo |
| Bỏ định danh, trọng số, cờ, cột đơn vị SI, cột LDL-C | 136 còn 64 cột, sau đó còn 57 cột số | `src/ldl_common.py:304` | Tránh lộ nhãn và biến trùng |
| Thêm one-hot `RIDRETH3` và log TG | 57 thành 61, rồi 62 cột | `src/ldl_common.py:324`, `:328` | Biến danh định; TG lệch phải |

### D5. Lỗi thượng nguồn

- Lỗi: Định nghĩa nhãn không kiểm nguồn gốc. KT1 coi LDL-C là "đo trực tiếp hoặc tính toán" và đưa TC, HDL-C, TG vào làm đầu vào, trong khi `LBDLDL` được tính từ chính ba biến này.  
- Phát hiện ở đâu, khi nào: Khi thử công thức Friedewald làm baseline, trước khi nộp KT2 (KT2 B5; bản nộp f1b0545 ngày 11/11): R² 0,9999, sai khác trung vị 0,20 mg/dL.  
- Gốc ở giai đoạn: 1\. Lập kế hoạch, do chưa đọc tài liệu của biến `LBDLDL` trước khi chốt đề tài.  
- Chi phí sửa: Phải thêm các kịch bản bỏ lipid, chạy lại 6 mô hình cho 3 kịch bản, viết lại G2 và đổi kết luận chính: từ mô hình đạt điểm cao thành biến không xâm lấn mang ít thông tin. Nhóm không ghi lại số giờ.  
- Mục DMP lẽ ra đã chặn: Mục 1 (loại dữ liệu: ghi rõ biến đo hay biến tính) và từ điển dữ liệu có cột nguồn gốc của nhãn.

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI) | Hạn chế |
| :---- | :---- | :---- | :---- | :---- |
| Có thể phân tầng LDL-C cho người ≥ 18 tuổi mà bớt phụ thuộc xét nghiệm máu không? | G1 | Kịch bản C: chỉ biến không xâm lấn, 6 mô hình | CatBoost (CV cao nhất 0,2423): macro-F1 0,2821 \[0,2465; 0,3243\]; sensitivity macro 0,2950 \[0,2509; 0,3510\]; AUC 0,6087 | Gần mức hoán vị nhãn (0,197 ± 0,013 với RF); một lần chia |
| Kết quả cao có phải do nhãn được tính từ đầu vào không? | G2 | So kịch bản A, B, C; so với công thức; Ridge rồi áp ngưỡng | A, Logistic Regression (CV cao nhất 0,9695): 0,9508 \[0,9122; 0,9846\]. B, Logistic Regression (CV cao nhất 0,7792): 0,8060 \[0,7618; 0,8541\] | Không có LDL-C đo trực tiếp để đối chiếu |
| Quy trình có rò rỉ không? | G3 | `ImbPipeline`, hoán vị nhãn, cố ý rò rỉ | Kịch bản C, RF: đúng quy trình 0,237; SMOTE trước khi chia 0,775; hoán vị nhãn p \= 0,02 | Chỉ 100 lần hoán vị |
| Mô hình phức tạp có hơn mô hình đơn giản không? | G4 | 6 mô hình, McNemar–Holm | Ở A, MLP 0,9602 \[0,9268; 0,9825\] và Logistic Regression 0,9508: khoảng tin cậy chồng nhau | Nhãn gần tuyến tính theo TC, HDL-C, TG nên lợi cho mô hình tuyến tính |

- Kết quả có trả lời câu hỏi lâm sàng ở KT1 không: Có, và câu trả lời là chưa thay được xét nghiệm. Với bộ biến này, biến không xâm lấn chưa đủ để phân 5 mức LDL-C: mô hình tốt nhất theo CV chỉ nhận đúng 1/11 người ở lớp Very high (recall 9,1%), tức bỏ sót gần hết nhóm nguy cơ cao nhất, đúng loại lỗi FN mà KT1 coi là nguy hiểm hơn. Mô hình ở kịch bản A không có ích lâm sàng, vì khi đã có TC, HDL-C, TG thì công thức Friedewald cho kết quả tương đương.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
| :---- | :---- | :---- | :---- | :---- |
| Người tham gia và nguồn dữ liệu | Chưa rõ | Chưa rõ | Đã mô tả luồng chọn mẫu, nhưng chưa so sánh 881 người bị loại với 3.115 người được giữ. Báo cáo Bảng A.5 ghi "thấp" là lạc quan | Mục D4 |
| Biến dự báo | Cao khi có lipid, thấp khi không | Cao ở A và B, thấp ở C | Không đổi: TC, HDL-C, TG vẫn là thành phần của nhãn | `src/ldl_common.py:337` |
| Kết cục | Cao | Cao | Không đổi: chưa có LDL-C đo trực tiếp. Báo cáo Bảng A.5 ghi "thấp – trung bình" cần sửa lại | Mục D5 |
| Phân tích | Chưa rõ | Cao | Đã thêm CI, hiệu chuẩn, Brier, hoán vị nhãn. Nhưng lớp Very high chỉ có 11 người ở test, chưa tính cỡ mẫu, và cùng một tập test được xem nhiều lần từ KT2 đến nay trong khi mô hình còn thay đổi | KT2 B1; `results/tables/A_chi_so.csv` |

### E3. Ba điểm yếu lớn nhất

| \# | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
| :---- | :---- | :---- | :---- | :---- |
| 1 | Nhãn được tính từ TC, HDL-C, TG; không có LDL-C đo trực tiếp | Friedewald khớp nhãn với R² 0,9999; Ridge rồi áp ngưỡng đạt 0,9826 | Kết quả A và B không chứng minh khả năng dự báo; chỉ kịch bản C mang ý nghĩa cho câu hỏi chính | Không: cần nguồn dữ liệu khác. Đã nêu trong báo cáo |
| 2 | Một lần chia, không có tập ngoài; tập test dùng lại từ KT2; Very high chỉ 11 người | KT2 B1 và báo cáo cùng 623 người test; recall 10/11, CI 58,7%–99,8% | Điểm test có thể lạc quan; không xếp hạng được 6 mô hình ở lớp quan trọng nhất | Không kịp làm kiểm định ngoài. Sẽ sửa câu "tập test chỉ dùng một lần" trong Bảng A.5 của báo cáo |
| 3 | Sai sót tài liệu hóa dữ liệu: nhãn `PAD790Q` và mã 77/99 | `src/ldl_common.py:96`, `:293` đến `:297` | Không đổi điểm số ở phần nhãn `PAD790Q`, nhưng làm sai cách diễn giải SHAP về vận động; mã 77/99 ảnh hưởng tối đa 19 giá trị | Có: sửa tên biến trong báo cáo và ghi rõ hạn chế của mã 77/99 |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
| :---- | :---- | :---- |
| Gemini | 20/09–18/12: tìm từ khóa và tài liệu, phản biện khoảng trống, gợi ý lọc đa cộng tuyến | Đối chiếu PubMed, IEEE Xplore, tài liệu scikit-learn. Bước này đã sót các DOI không tồn tại ở bản đầu KT2 (0.2 dòng 14\) |
| Claude | 10/10–20/11 và 06/12: rà mã tiền xử lý, script xuất báo cáo, giải thích chỉ số, nháp biểu mẫu | Chạy mã trên dữ liệu NHANES thật; tính lại accuracy và macro-F1 từ ma trận nhầm lẫn |
| GitHub Copilot | 20–30/11: gợi ý cú pháp, docstring, định dạng biểu đồ | Chạy lại các ô mã và xem output |

&nbsp;
