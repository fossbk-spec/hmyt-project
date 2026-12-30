# Bài kiểm tra lần 3 — N33 — breast_cancer

- Fork: https://github.com/imissh3r-tester/hmyt-project · Nhánh: Breast_Cancer_N33
- Thành viên (MSSV hoặc alias) và vai trò: 202414830 - Data curation, Methodology, Software, 202414846 - Formal analysis, Investigation, Writing
- SHA nộp KT2: 0bce9c609a9800dcc02f97f9c1ac1cf69da272d4 · Link KT1 trên Drive: https://docs.google.com/document/d/1gZS-_A_Iu2qPqiprBej3qSrjaiFXfWNH4wRUsbRcL_A/edit?usp=drive_link

> **Quy ước bằng chứng.** `EDA` = eda.ipynb, `PP` = preprocessing.ipynb, `MS` = Model_selection.ipynb. “PP c9:L12” là ô 9, dòng 12 (đếm từ 1, kể cả ô markdown). “BC” = báo cáo IEEE nhóm 33; “PL” = APPENDIX-v2.
> **Giới hạn của bản này.** Chưa có file gốc KT1, KT2 và repo. Các cột “đã cam kết” tạm lấy từ BC và PL, cần đối chiếu lại với bản đã nộp.

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn (KT1 mục… / KT2 mục…) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | BC §I.A (đối chiếu KT1 Phần I) | BN nữ ung thư vú xâm lấn, SEER; X là biến tại chẩn đoán; Y = Status (Alive 0, Dead 1); phân loại nhị phân | Đạt một phần: dữ liệu không có cột giới tính để kiểm “nữ”; Y không có mốc thời gian cố định | EDA c5 (17 cột); PP c8:L30 |
| Metric chính + lý do FP/FN | BC §I.B | Cost_FN ≫ Cost_FP; ưu tiên Recall (Dead) tại ngưỡng Youden J*, kèm PR-AUC, ROC-AUC, calibration | Đã báo cáo; chưa chỉ định **một** metric chính duy nhất | MS c8, c11 |
| Gap G1: leakage làm thổi phồng kết quả | BC §II.B | Chia theo bệnh nhân, bỏ Survival months, fit trên Train | Giải quyết ở tập test; **chưa** ở cross-validation (fold không nhóm theo Patient ID) | PP c9:L5–14, c10:L3; MS c6:L9 |
| Gap G2: hộp đen và cộng tuyến | BC §II.B | OR + 95% CI, kiểm VIF, SHAP | Đã làm; còn 3 biến VIF > 5 (16,22; 10,31; 8,22) | MS c5, c12 |
| Gap G3: overfit và xác suất chưa hiệu chuẩn | BC §II.B | Giới hạn độ sâu cây, learning curve, calibration | Một phần: slope XGB 1,191, RF 1,459, ET 1,871; chưa hiệu chuẩn lại | MS c7, c8 |
| Baseline | BC §II.C | LR, Random Forest, XGBoost (thêm Extra Trees, Gradient Boosting) | Đã chạy đủ 5 | MS c6, c8 |
| Cách chia tập / leakage | BC §III.D | GroupShuffleSplit 80/20, seed 42, assert; SMOTETomek trong fold | Đạt với train/test; xem lỗi CV ở A2 | PP c9; MS c6:L15–18 |
| Giảm nguy cơ: chuẩn hóa mã SEER, fit trên Train | PL §5 (đối chiếu KT2 C3) | Mã đặc biệt → NaN | Đã làm | PP c8:L3–18; c11:L26–27 |
| Giảm nguy cơ: phân tích độ nhạy trên u nguyên phát đầu tiên | PL §1, §5 | Sensitivity analysis | **Chưa làm** | Không có ô nào trong MS |
| Giảm nguy cơ: kiểm tra mốc theo dõi (horizon) | PL §5 | Follow-up horizon sensitivity | **Chưa làm** | Không có trong MS |
| Giảm nguy cơ: đánh giá theo phân nhóm, DCA, external validation | PL §5, §7.2 | Ghi là việc tương lai | **Chưa làm** | PL §9 |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
| 1 | Đổi dữ liệu từ bản Kaggle 4.024 dòng (3.218/805) sang 100.000 dòng SEER | Mốc sau KT2 | Bản cũ không có Patient ID, ít mẫu | BC §III.A |
| 2 | **Đính chính bootstrap:** BC ghi 2.000 lần, theo cụm bệnh nhân. Thực tế chạy **1.000 lần, theo bản ghi** | BC §IV.D, PL §9 | `n_bootstraps=1000`; X_test không còn cột Patient ID nên `patient_ids=None` | MS c11:L1–5, L36. Đính chính trong Report/Appendix (mục R8, A3, A5, A8): đã sửa, SHA d0d5952c58f53da57e5cf6224f03bcbecf6b865e |
| 3 | **Đính chính CITL:** BC ghi −0,0013 đến −0,0004; output là **+0,0021 đến +0,0025** (XGB 0,0021; GB 0,0022; RF 0,0023; LR 0,0022; ET 0,0025) | BC Bảng V, Abstract | Số báo cáo không khớp output | MS c8 output. Đính chính trong Report/Appendix (mục R1, R9, R11): đã sửa, SHA d0d5952c58f53da57e5cf6224f03bcbecf6b865e |
| 4 | **Đính chính định nghĩa CITL:** BC công thức (9) là hệ số chặn hồi quy với slope = 1; code tính mean(y) − mean(p) | BC §IV.B | Hai đại lượng khác nhau | MS c8:L34. Đính chính trong Report/Appendix (mục R7): đã sửa, SHA d0d5952c58f53da57e5cf6224f03bcbecf6b865e |
| 5 | **Đính chính Bảng V:** AUC, Recall, F1 lấy từ mô hình train trên SMOTETomek; Brier, Slope, CITL lấy từ **mô hình khác** train trên dữ liệu không resample | BC Bảng V | Phải ghi rõ là hai mô hình | MS c8:L6 và L25–27. Đính chính trong Report/Appendix (mục R10): đã sửa, SHA d0d5952c58f53da57e5cf6224f03bcbecf6b865e |
| 6 | **Đính chính y văn [1]:** ma trận ghi CPH C-index 0,72; bài gốc ghi CPH khoảng **0,63** (XGB 0,73) | BC Bảng I | Chép sai số liệu | Moncada-Torres 2021, Abstract và Results. Đính chính trong Report/Appendix (mục R2, R3, A7): đã sửa, SHA d0d5952c58f53da57e5cf6224f03bcbecf6b865e |
| 7 | **Đính chính giấy phép:** BC ghi “Open Access”; SEER Research Data yêu cầu ký Data Use Agreement, cấm chuyển dữ liệu cho người khác | BC Bảng II, PL §3 | Xem D2.5 | [SEER DUA Nov 2024](https://seer.cancer.gov/data-software/documentation/seerstat/nov2024/seer-dua-nov2024.html), điều 7. Đính chính trong Report/Appendix (mục R4–R6, A1, A2, A4): đã sửa, SHA d0d5952c58f53da57e5cf6224f03bcbecf6b865e |
| 8 | Số đặc trưng: 34 sau mã hóa, 27 sau khi bỏ 7 cột. Danh sách bỏ được viết cứng, VIF chỉ tính **sau** khi bỏ | BC §IV.A | Chưa có bằng chứng VIF trước khi bỏ | MS c2:L1–9, c5 |
| 9 | Đính chính kết luận ablation: SMOTETomek và SMOTE cho kết quả tương đương, không phải tốt hơn nhất quán | BC §IV.F | Chênh lệch nhỏ hơn độ lệch chuẩn giữa các fold | MS c13. Mục R12: đã sửa, SHA d0d5952c58f53da57e5cf6224f03bcbecf6b865e |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
A["SEER_Breast_Cancer.csv<br/>100.000 x 17"] --> E["EDA"]
A --> B["Mã SEER thành NaN<br/>tạo Positive_Node_Ratio"]
B --> C["GroupShuffleSplit theo Patient ID<br/>79.995 / 20.005"]
C --> D["Impute, Yeo-Johnson, encode<br/>fit trên Train: 34 cột"]
D --> F["Bỏ 7 cột: 27 cột"]
F --> G["5-fold CV<br/>SMOTETomek trong fold"]
F --> H["Train 96.126 sau SMOTETomek<br/>đánh giá Test"]
F --> I["Train không resample<br/>Brier, slope, CITL"]
H --> J["Bootstrap 95% CI, SHAP"]
G --> K["Bảng IV, VI"]
I --> L["Bảng V, Fig. 14"]
J --> L
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| EDA | EDA c5–c21 | SEER_Breast_Cancer.csv, SHA-256 `936e60f0…e721e` (EDA c24) | SEER_Breast_Cancer_Processed.csv, hình | Breast_Cancer_N33 | 202414830 |
| Làm sạch | PP c7–c8 | CSV gốc | DataFrame trong bộ nhớ | Breast_Cancer_N33 | 202414830 |
| Chia tập, tiền xử lý | PP c9–c11 | DataFrame | X_train/test 34 cột | Breast_Cancer_N33 | 202414830 |
| Resample và lưu | PP c13–c14 | X_train | train_processed_unresampled.csv (SHA-256: 00E056349506AE9F1B5E8B75F1D5D2D2941F523E31A87B2D5CF9A03034910B9E); train_processed_SMOTE.csv (SHA-256: 5782A13C74285A501949B1CCA45B59C6EA37B45AA0663E1567E44BEFFEB0E28C); train_processed_SMOTETomek.csv (SHA-256: E33612BBFD4C2823237566ECCC19CD188A4C44DF421DA6FE32A21CC04C23868F); test_processed.csv (SHA-256: B17302D11ED33245B7CBB0BE560C61648D9201BE90424A868F0B113529274FA2) | Breast_Cancer_N33 | 202414846 |
| VIF, OR | MS c2, c5 | CSV đã xử lý | clinical_odds_ratio_table.csv | Breast_Cancer_N33 | 202414830 |
| CV, learning curve, ablation | MS c6, c7, c13 | Train không resample | cv_performance_comparison.csv | Breast_Cancer_N33 | 202414830, 202414846 |
| Test, CI, SHAP | MS c8, c11, c12 | Train, Test | test_evaluation_matrix.csv, test_bootstrap_95ci_N20005.csv, shap_* | Breast_Cancer_N33 | 202414830, 202414846 |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| Imputer median, Yeo-Johnson (5 biến số) | Toàn Train; không fit lại trong từng fold CV | PP c11:L2–5, L26 |
| Imputer mode, OneHot, Ordinal | Toàn Train; không fit lại trong fold | PP c11:L7–15, L26 |
| Chọn đặc trưng (bỏ 7 cột) | Danh sách viết cứng, áp cho Train và Test | MS c2:L1–22 |
| SMOTETomek (CV) | Chỉ phần train của mỗi fold | MS c6:L15–19 |
| SMOTETomek (đánh giá test) | Toàn Train | PP c13:L9–10; MS c8:L6 |
| Augmentation | Không áp dụng — dữ liệu bảng | — |
| Siêu tham số | Đặt cố định, không có bước tìm kiếm trong notebook | MS c6:L1–7 |
| Ngưỡng J* | Xác suất in-sample trên Train không resample, từ mô hình train trên SMOTETomek | MS c8:L10–12; khóa tại c10:L55–61 |

- **assert không trùng ID (file:dòng):** PP c9:L14 `assert train_patients.isdisjoint(test_patients)`. Output: 79.404 và 19.851 bệnh nhân. **Thiếu:** các fold CV dùng StratifiedKFold, không nhóm theo Patient ID (MS c6:L9, c13:L1), và không có assert giữa các fold.
- **T0 và biến có tại T0:** T0 = thời điểm chẩn đoán. Gồm Age, Race, Marital status, Sequence number, T/N/6th/A Stage, Grade, Tumor Size, ER, PR, số hạch khảo sát, số hạch dương. Survival months chỉ có sau T0 và đã bị loại (PP c10:L3–5). **Cần xác minh:** giai đoạn và số hạch thường chỉ có sau phẫu thuật; Sequence number (“1st of 2 or more”) phản ánh cả khối u xuất hiện **về sau**, nên có nguy cơ rò rỉ thông tin tương lai.
- **Ngưỡng quyết định chọn trên tập nào (file:dòng):** Train (MS c8:L10–12). Test không tham gia chọn ngưỡng.

### A3. Tái lập từ clone sạch

- **Lệnh tái lập:** Chạy tuần tự 3 notebook `EDA` → `PP` → `MS` trên Google Colab (hoặc local sau khi bỏ `drive.mount`). Cài môi trường bằng:  pip install -r requirements.txt
  - `drive.mount` và đường dẫn Drive viết cứng (PP c1, MS c1).
  - `wandb.init` hỏi API key (MS c1).
  - PP c9 đọc file trên Drive mà phần pipeline mới không tự tải.
  - ID tải dự phòng ở EDA c5:L11 thừa ký tự `h`, khác ID ở c2.
  - PP c1–c6 và c12 là code cũ (chia ngẫu nhiên theo dòng, RandomUnderSampler), cần xóa.
- **Môi trường:** Python 3.13.15 theo metadata của EDA và PP; seed 42; requirements.txt đã ghim phiên bản, chưa ghi nhận phần cứng, thời gian chạy. Các notebook không lưu execution_count nên không chứng minh được thứ tự chạy.

| Chỉ số | KT2 B1 | Báo cáo hiện tại | Chạy lại (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| XGB ROC-AUC | 0,8226 | 0,8226 | 0,8226 (27/12/2026, SHA 899a58fe12347991b8cb366d0cd1496058ba8bfc) | Khớp |
| XGB PR-AUC | 0,7404 | 0,7404 | 0,7404 (27/12/2026, SHA 899a58fe12347991b8cb366d0cd1496058ba8bfc) | Khớp |
| XGB Recall | 68,6% | 68,6% | 68,6% (27/12/2026, SHA 899a58fe12347991b8cb366d0cd1496058ba8bfc) | Khớp |
| XGB F1 | 0,6689 | 0,6689 | 0,6689 (27/12/2026, SHA 899a58fe12347991b8cb366d0cd1496058ba8bfc) | Khớp |
| LR Recall | 73,0% | 73,0% | 73,0% (27/12/2026, SHA 899a58fe12347991b8cb366d0cd1496058ba8bfc) | Khớp |
| CITL (XGB) | Chưa có | Bản cũ −0,0010; đính chính +0,0021 | +0,0021 (27/12/2026, SHA 899a58fe12347991b8cb366d0cd1496058ba8bfc) | Đã xác định sai ở báo cáo, đã sửa (0.2 #3) |
| Số lần bootstrap | [BỔ SUNG] | Bản cũ 2.000 (cụm); đính chính 1.000 (bản ghi) | 1.000 (bản ghi) (27/12/2026, SHA 899a58fe12347991b8cb366d0cd1496058ba8bfc) | Đã xác định sai ở báo cáo, đã sửa (0.2 #2) |

**Ghi chú về lần chạy lại:** nhóm xác nhận đã chạy lại ngày 27/12/2026; số ở cột “Chạy lại” lấy từ output của 3 notebook hiện tại. Ba file này trùng SHA-256 với bản nhóm cung cấp trước đó và không lưu execution_count, nên tự chúng chưa chứng minh được lần chạy. SHA commit hiện tại: `b7879b569117b98fb4f759474f060e9193a663c3`.

## B. Review

### B1. Review tự động

- SHA được review: `b7879b569117b98fb4f759474f060e9193a663c3` · Ngày chạy: `2026-12-28`
- Lệnh: `python scripts/validate_submission.py submissions/breast_cancer_nhom33` và `python scripts/review_project.py --milestone final --online`
- Tổng kết: **✅ 34 đạt · ⚠️ 7 cần cải thiện · ❌ 1 chưa đạt · 👤 5 cần GV đánh giá · ➖ 2 không áp dụng**

| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M0 — Cấu trúc & thông tin bài nộp | 🟡 | 3 đạt, 1 cảnh báo (`S.MANIFEST`: `topic_slug` tự đề xuất) |
| M1 — Bài toán, Y văn, EDA | 🟢 | Đạt toàn bộ 4/4 mục |
| M1 — Kỷ luật Git & báo cáo tuần | 🟡 | 1 cảnh báo (`M1.GIT`: không tách nhánh `gd1`–`gd7`) |
| M2 — Zero-Leakage, Tiền xử lý, Baseline | 🟢 | Đạt toàn bộ 8/8 mục (`M2.PR` chờ GV đánh giá) |
| M3 — Ablation, Regularization, MLOps | 🟢 | Đạt 3/3 mục (`M3.PROPOSED` chờ GV đánh giá) |
| M4 — Đa độ đo, CI, Calibration, XAI, Error Analysis | 🟢 | Đạt toàn bộ 5/5 mục (`M4.XAI_CASES` chờ GV đánh giá) |
| FINAL — Chất lượng bài báo IEEE | 🟡 | 4 đạt (`F.AI_DISCLOSURE`, `F.CREDIT` đã đạt), 1 cảnh báo (`F.PAPER_STRUCTURE`) |
| FINAL — Tính tái lập của mã nguồn | 🔴 | 3 đạt, 2 cảnh báo (`F.ABS_PATH`, `F.NOTEBOOK_EXEC`), 1 chưa đạt (`F.README_RUN`: dương tính giả do dùng notebook Colab thay vì script `.py`) |
| FINAL — Slide & kỹ năng thuyết trình | 🟢 | 1 đạt (`F.SLIDES`) |

### B2. Xử lý phát hiện

Công cụ chưa được chạy, nên bảng dưới là **phát hiện review thủ công** (mã `TC-xx` do nhóm đặt, không phải mã của công cụ). Cần bổ sung các mục ❌/⚠️ từ B1.

| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| TC-01 | ❌ | EDA c2:L5, PP c2:L9; BC Bảng II | Lỗi thật: link Drive công khai chứa dữ liệu SEER kèm Patient ID | Đề xuất: tắt chia sẻ công khai, gỡ link, báo GV | 202414830 | Chưa |
| TC-02 | ❌ | MS c11:L36 | Lỗi thật: bootstrap không đúng như mô tả | Sửa mô tả trong BC và PL thành 1.000 lần theo bản ghi (R8, A3, A5, A8), SHA d0d5952c58f53da57e5cf6224f03bcbecf6b865e. Bootstrap theo cụm: chưa làm | 202414846 | Đang sửa |
| TC-03 | ❌ | MS c8:L34; BC Bảng V | Lỗi thật: CITL sai số và sai định nghĩa | Sửa số và định nghĩa trong BC (R1, R7, R9, R11), SHA d0d5952c58f53da57e5cf6224f03bcbecf6b865e | 202414846 | Đã sửa |
| TC-04 | ❌ | PP c10:L18–19 | Lỗi thật: T1mic xếp sau T1c, N1mi xếp sau N1c | Sửa thứ bậc, chạy lại | 202414830 | Chưa |
| TC-05 | ⚠️ | MS c6:L9 | Lỗi thật: CV không nhóm theo bệnh nhân | StratifiedGroupKFold | 202414830, 202414846 | Chưa |
| TC-06 | ⚠️ | PP c8:L22–26 | Lỗi thật: thiếu số hạch khảo sát → tỷ lệ = 0 thay vì NaN (1.941 dòng) | Gán NaN rồi impute trong pipeline | 202414830 | Chưa |
| TC-07 | ⚠️ | PP c1–c6, c12 | Lỗi thật: code cũ ghi train.csv/test.csv chia theo dòng | Xóa | 202414830 | Chưa |

### B3. Review nội bộ qua PR

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| Chưa có | 202414830, 202414846 | Rà soát chéo thủ công | Đã rà lại TC-02 (bootstrap 1.000 lần theo bản ghi) và TC-03 (số/định nghĩa CITL) trong Report & Appendix | d0d5952c58f53da57e5cf6224f03bcbecf6b865e | Nên tách nhánh và mở PR trước khi gộp để dễ truy vết review |

### B4. Biomedical Reproducibility Checklist

*Đối chiếu tên 10 mục với .github/PULL_REQUEST_TEMPLATE.md trước khi nộp.*

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Chưa | Có phiên bản và checksum (BC Bảng II); link chia sẻ trái DUA; còn Patient ID | Xử lý TC-01; xác nhận DUA đã ký |
| Chia theo bệnh nhân + assert | Đạt (train/test) | PP c9:L5–14 | Bổ sung cho CV (TC-05) |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt một phần, ghi Chưa | PP c11:L26–27; MS c6:L15 | Đưa tiền xử lý vào pipeline của từng fold |
| Cố định random seed | Đạt | PP c9:L5; MS c6, c11, c12 | — |
| requirements.txt cố định phiên bản; README có lệnh tái lập | Đạt | Đã ghim phiên bản trong `requirements.txt` (12 thư viện từ `pip freeze`); README đã bổ sung lệnh `!pip install -r requirements.txt` và lệnh cài bổ sung trên Colab | — |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Chưa | MS c11 có CI cho AUC, PR-AUC, Recall, F1; **thiếu CI cho Specificity** | Thêm CI Specificity |
| XAI + phân tích lỗi | Chưa | Có SHAP (MS c12); **không có phân tích lỗi** FN/FP | Phân tích FN theo tuổi, stage, race |
| Số liệu truy vết được tới output | Chưa | Xem 0.2 #2, #3 | Sửa BC |
| Trích dẫn có trong .bib, DOI đã xác minh | Đạt một phần | Đã xác minh 25 DOI hợp lệ qua Crossref (`--online`); 1/25 mục trong `references.bib` còn thiếu trường `doi` | Bổ sung trường `doi` cho mục còn thiếu |
| AI Disclosure + docs/ai_disclosure_log.md | Đạt | Đã có mục `AI and AI-Assisted Technologies Disclosure` trong báo cáo Word và file `report/docs/ai_disclosure_log.md` (`F.AI_DISCLOSURE` ✅) | — |

### B5. Review lại y văn

- **Bài thêm / bỏ giữa KT1 và KT2, lý do:** Giữa KT1 và KT2 không bỏ bài nào trong 20 bài cốt lõi của ma trận y văn (vẫn giữ nguyên 20 bài chính xuất bản giai đoạn 2021–2026 từ PubMed/PMC/Springer/MDPI/Frontiers/IEEE trong tổng số 25 tài liệu trích dẫn). Đối với bản KT3, đã kiểm tra lại và đính chính số liệu của bài **[1] Moncada-Torres 2021** (mục 0.2 #6).
- **Cách chọn ngẫu nhiên 3 số liệu:** Python `random.seed(42); random.sample(ids, 3)`, với ids = [1,2,3,5,7,8,9,10,11,12,13,15,16,17,18,19,20,21,24,25] là số trích dẫn của 20 dòng Bảng I. Kết quả: [5], [1], [11].

| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| [5] Manikandan 2023 | N = 712.319; chia 70:30; DT Acc 98%, Precision/Recall/F1 0,98 | PDF tr.2 (N), tr.7 (498.623/213.696), tr.9 Bảng 5 | Khớp (train-test; bảng CV khác: 0,99/0,97/0,97) |
| [1] Moncada-Torres 2021 | XGB ≈ 0,73 so với CPH ≈ 0,63 | Abstract; Results (Fig. 1) | Khớp |
| [11] Alshamrani 2025 | Stacking + Box-Cox + SMOTE, Acc 94,53% | Abstract trên trang MDPI | Khớp số 94,53%; **chưa** kiểm bảng trong PDF và cấu hình SMOTE |

  *Ba dòng này do công cụ AI đối chiếu; thành viên nhóm phải tự mở PDF xác nhận trước khi nộp.*
- **Kết quả kiểm DOI (--online):** Đã chạy qua Crossref ngày 27/12/2026: 25 DOI đã được xác minh hợp lệ; 1/25 mục trong `references.bib` còn thiếu trường `doi` (cảnh báo `I.CITATION_INTEGRITY`).
- **So sánh với y văn bằng kết quả cuối:** XGB test ROC-AUC 0,8226 [0,8162; 0,8286]. Không so trực tiếp được vì:
  - [1] đo C-index trên dữ liệu Hà Lan, bài toán survival có censoring.
  - [5] và [11] đo Accuracy. [5] còn đưa biến thời gian sống vào danh sách đặc trưng (PDF Bảng 3, SRV_TIME_MON).
  - Cỡ mẫu, tỷ lệ tử vong, tập biến và định nghĩa kết cục đều khác.
  - Nhận định ở Gap G1 (khoảng 0,72–0,84) cần viết lại sau khi sửa số ở [1].

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

Cần timeline KT2 B4. Các việc dưới đây lấy từ PL §9 và chỉ thể hiện trạng thái.

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Thu nhận và kiểm tra dữ liệu | 202414830 | M2/M3 | Tuần 7 | Tuần 7 | EDA c5, c24 | 0 |
| EDA, kiểm leakage | 202414830 | M2/M3 | Tuần 7 | Tuần 7 | EDA c11–c14 | 0 |
| Chia tập theo bệnh nhân | 202414830 | M2/M3 | Tuần 7 | Tuần 7 | PP c9 | 0 |
| Tiền xử lý, resample | 202414830 | M2/M3 | Tuần 7 | Tuần 7 | PP c11–c14 | 0 |
| Benchmark 5 mô hình, learning curve | 202414830, 202414846 | M3 | Tuần 10 | Tuần 7 | MS c6–c8 | Xong sớm hơn dự kiến |
| Bootstrap CI | 202414830, 202414846 | Final | Tuần 15 | 27/12/2026 | MS c11 | Đã đính chính trong mô tả ở BC/PL |
| SHAP | 202414846 | M4 | Tuần 12 | 27/12/2026 | MS c12 | 0 |
| TRIPOD+AI, PROBAST+AI | 202414830, 202414846 | Final | Tuần 15 | Đang kiểm tra lại | PL §4–5 | Đang hoàn thiện theo kết quả từ review |
| Sensitivity, DCA, external validation | Final | Chưa có | Chưa xong | Chưa xong | PL §9 | Chưa thực hiện |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| gd1 … gd7 | Không | Nhóm làm và lưu mã nguồn trực tiếp lên nhánh Breast_Cancer_N33, không tách riêng theo từng mốc |

Lệnh lấy: `git for-each-ref --format='%(refname:short) %(objectname)' refs/remotes/origin`

- Issue báo cáo tuần: 0 / 15 tuần (chưa dùng Github Issues để báo cáo tuần)
- Commit đúng quy ước: 10.34% — lệnh PowerShell tương đương `awk` trên `git log --all --no-merges --pretty=%s`
- Commit theo thành viên (alias): 'imissh3r-tester': 31 · 'imissh3r_tester': 5 (tổng 36 commit); `Trần Hải Đăng`: 13; `fossbk-spec`: 9; `Claude`: 3 · `admin`: 3 · `thomphuong50-pixel`: 1 — `git shortlog -sn --all`

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Data curation, Methodology, Software | 202414830 | Trích xuất dữ liệu SEER Nov 2024, làm sạch mã quy ước, pipeline chống rò rỉ cấp bệnh nhân (GroupShuffleSplit), tối ưu hóa & tự đánh giá FAIR/PROBAST+AI | eda.ipynb (c5–c24), preprocessing.ipynb (c7–c14), PL §3–5 | Không |
| Formal analysis, Investigation, Writing | 202414846 | Tổng quan 20 bài y văn, phân tích VIF/OR, huấn luyện/đánh giá 5 mô hình (5-fold CV, calibration, bootstrap CI, SHAP), viết báo cáo IEEE | Model_selection.ipynb (c2–c13), BC §II–V, KT2 A1–A4 | Không |


### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Cấu trúc cấp bệnh nhân (Multi-primary records): 32,52% bản ghi là đa khối u nguyên phát; bản công khai ẩn Patient ID nên lo ngại chưa thể dùng GroupShuffleSplit | Ở bộ dữ liệu mới (100.000 dòng SEER Nov 2024), file thực tế đã có cột Patient ID (99.255 giá trị). Tuy nhiên vẫn bị lặp 745 dòng bệnh nhân | Đã dùng GroupShuffleSplit theo Patient ID cho train/test kèm assert không trùng ID. Riêng CV hiện vẫn dùng StratifiedKFold (đã ghi nhận lỗi TC-05 cần sửa sang StratifiedGroupKFold) | PP c9:L5–14; MS c6:L9; KT3 A2 & B2 |
| Kiểm duyệt phải (Right-censoring) và mốc thời gian cố định: Status phản ánh sống/chết tại ngày cắt dữ liệu thay vì mốc cố định (ví dụ 5 năm) | Vẫn giữ nguyên nhãn nhị phân Status (Alive/Dead) trong mô hình hiện tại; chưa chuyển sang bài toán survival hay cố định mốc 5 năm | Đã ghi nhận là hạn chế lớn nhất trong phân tích (điểm yếu #1 ở E3) và đặt làm việc tương lai (phân tích độ nhạy theo mốc 60 tháng / follow-up horizon) | EDA c13; KT3 0.1 & E3|

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 6/11/2026 | Dùng bộ 100.000 dòng | Bản Kaggle 4.024 dòng | Có Patient ID, đủ giai đoạn | BC §III.A |
| 6/11/2026 | Chia theo Patient ID | Chia theo dòng có stratify | 745 dòng là bản ghi lặp của bệnh nhân | PP c2 (cũ), c9; EDA c11 |
| 6/11/2026 | SMOTETomek | Không resample; SMOTE | Recall CV 0,6259 so với 0,5659 và 0,6245. Chênh với SMOTE (0,0014) nhỏ hơn độ lệch chuẩn, **không kết luận là tốt hơn** | MS c13 |
| 6/11/2026 | Loại Survival months | Giữ lại | Rò rỉ thông tin sau T0 | EDA c13–c14; PP c10 |

- **Rủi ro còn lại đến Final:** vi phạm DUA (TC-01); phải chạy lại toàn bộ sau khi sửa TC-04/05/06; số trong bản thảo lệch output; không có external validation.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Có datasheet và kế hoạch FAIR | PL §3 | DMP lập sau khi đã phân tích (mục D2) |
| 2. Thu thập | Trích xuất thứ cấp SEER Nov 2024, ghi checksum | BC Bảng II; EDA c24 | Thiếu truy vấn SEER*Stat và cách rút 100.000 dòng |
| 3. Xử lý và làm sạch | Mã đặc biệt → NaN, impute | PP c8, c11 | TC-06 |
| 4. Chuẩn hóa | Dùng biến mã hóa SEER, AJCC 6th; định nghĩa thứ bậc | PP c10:L17–22 | Thứ bậc sai (TC-04); chưa ánh xạ ICD-O-3 |
| 5. Phân tích và tái lập | Seed 42, lưu CSV kết quả | MS c9, c11 | Chưa chạy được từ clone sạch |
| 6. FAIR và chia sẻ | Chia sẻ code và kết quả | PL §3.1 | Không có DOI/release; dữ liệu bị chia sẻ sai điều khoản |
| 7. Lưu trữ và hủy an toàn | Lưu Drive `N33/04 Datasets/` | PP c15 | Chưa có thời hạn và quy trình hủy |
| Lớp ngang: quản trị | Quy ước thư mục Drive | PP c1:L20 | Chưa phân quyền, chưa có nhật ký truy cập |
| Lớp ngang: bảo mật, riêng tư | Không đưa dữ liệu vào công cụ AI (tự khai) | PL §10 | Link công khai |
| Lớp ngang: pháp lý, đạo đức | Ghi điều khoản học thuật | PL §3 | Chưa lưu bản DUA đã ký |
| Lớp ngang: Data Steward | Theo dõi drive | — | Chưa chỉ định bằng văn bản |

### D2. DMP rút gọn (≤ 2 trang)

**1. Loại dữ liệu**

| Loại | File | Số mẫu | Dung lượng |
|---|---|---|---|
| Thô | SEER_Breast_Cancer.csv | 100.000 × 17 | 13,17 MB |
| Dẫn xuất (EDA) | SEER_Breast_Cancer_Processed.csv | 100.000 | 14,54 MB |
| Train không resample | train_processed_unresampled.csv | 79.995 | 13,21 MB |
| Train SMOTE / SMOTETomek (có bản ghi tổng hợp) | train_processed_smote*.csv | 103.564 / 96.126 | 17,24 / 16,01 MB |
| Test | test_processed.csv | 20.005 | 3,30 MB |
| Kết quả | CSV metric, OR, SHAP; PNG | — | < 1 MB |
| Mô hình | Không lưu file trọng số | — | — |

Dung lượng lấy từ PP c15.

**2. Công cụ, phần mềm, mã nguồn:** Python 3.13.15 (metadata EDA, PP); pandas 2.2.3, NumPy 2.4.6, scipy 1.16.3, scikit-learn 1.6.1, imbalanced-learn 0.14.2, XGBoost 3.4.1, statsmodels 0.15.0, SHAP 0.54.1, matplotlib 3.10.0, seaborn 0.13.2, gdown 5.2.2, wandb 0.31.3. Ba notebook.

**3. Chuẩn dữ liệu:** CSV (UTF-8); từ điển biến SEER; AJCC 6th cho T, N, giai đoạn. Không dùng HL7 FHIR, LOINC, SNOMED CT — dữ liệu registry dạng bảng phục vụ nghiên cứu nội bộ. Hệ quả: muốn dùng với EHR bệnh viện phải tự ánh xạ từng biến.

**4. Bảo tồn, kho lưu trữ, thời hạn**
- Dữ liệu thô và dẫn xuất: Drive của nhóm, chế độ **riêng tư**, chỉ thành viên có DUA.
- Code và kết quả tổng hợp: GitHub fork; dự kiến gắn tag/release `v1.0-final` sau khi hoàn tất sửa các lỗi TC-04/05/06.
- Không công khai: CSV mức bản ghi, kể cả file đã mã hóa và file SMOTE.
- Đề xuất thời hạn: giữ đến khi công bố điểm học phần cộng 3 tháng, sau đó xóa bản thô và dẫn xuất ở Drive, Colab, máy cá nhân; ghi biên bản xóa. DUA yêu cầu hủy mọi bản sao khi thỏa thuận chấm dứt (điều 15).

**5. Truy cập, tái sử dụng, quyền riêng tư**
- Căn cứ sử dụng: SEER Research Data Use Agreement. 202414846 tải dữ liệu ngày 6/11/2026. Nếu file được lấy lại từ người khác, không có DUA, thì phải xin quyền trực tiếp từ SEER.
- DUA cấm chuyển dữ liệu cho người không ký (điều 7), cấm liên kết và tái định danh (điều 3–4), yêu cầu báo sự cố trong 24 giờ (điều 9), ẩn thống kê nhân khẩu có ô đếm 1–4 (điều 11).
- Trạng thái: đã bỏ định danh trực tiếp; vẫn còn mã Patient ID.
- Rủi ro tái định danh đặc thù: tổ hợp tuổi, chủng tộc, hôn nhân, số thứ tự u hiếm (6th of 6: 10 dòng), thời gian theo dõi theo tháng.
- Biện pháp: loại Patient ID khỏi X (PP c10); không gửi bản ghi cho AI. **Cần làm ngay:** tắt link công khai, gỡ ID file khỏi notebook và báo cáo, hỏi GV về việc thông báo sự cố.

**6. Giám sát thực hiện:** Data Steward: 202414830. Đề xuất: mỗi tuần một issue gồm checklist checksum, quyền chia sẻ Drive, không có CSV trong git (`git log --all --name-only -- '*.csv'`). Hiện **chưa có** bằng chứng kiểm tra định kỳ.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol | BC §I–IV và PL §1 (viết sau, không đăng ký trước) |
| DMP | Mục D2 của file này |
| CRF / bảng biến | Bảng dưới (dữ liệu thứ cấp, không có CRF thu thập) |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|---|---|---|
| Age | Tuổi lúc chẩn đoán | số | năm | 0 - 90+; Yeo-Johnson | Có | Age | 0 |
| Tumor Size | Kích thước u | số | mm | ≥ 990 → NaN | Có | Tumor Size | 6,87 |
| Regional Nodes Examined | Số hạch khảo sát | số | hạch | ≥ 90 → NaN | Sau sinh thiết/mổ | cùng tên | 1,94 |
| Regional Nodes Positive | Số hạch dương | số | hạch | ≥ 90 → NaN; bị bỏ khỏi X cuối | Sau sinh thiết/mổ | cùng tên | 11,92 |
| Positive_Node_Ratio | Hạch dương / khảo sát | số | tỷ số | 0–1; 0 nếu không khảo sát | Như trên | dẫn xuất | xem TC-06 |
| Race | Chủng tộc/dân tộc | danh định | — | NH White, NH Black, Hispanic, NH API, NH AIAN, NH Unknown; one-hot | Có | Race | 0 (Unknown là một nhóm) |
| Marital status at diagnosis | Hôn nhân | danh định | — | Married, Divorced, Single, Widowed, Separated, Unmarried partner | Có | cùng tên | 0,40 |
| Sequence number | Thứ tự u nguyên phát | danh định | — | One primary only … 6th of 6 | **Nghi ngờ** (xem A2) | cùng tên | 0 |
| A Stage | Giai đoạn tóm tắt | danh định | — | Localized, Regional, Distant, Unstaged | Sau xếp giai đoạn | A Stage | 2,92 |
| Estrogen Status | Thụ thể ER | danh định | — | Positive, Negative, Borderline/Unknown, Recode not available | Có | cùng tên | 0 (Unknown là một nhóm) |
| Progesterone Status | Thụ thể PR | danh định | — | như ER | Có | cùng tên | 0 (như trên) |
| T Stage | Mức T | thứ bậc | — | T0, Tis, T1–T4 và phân nhóm; 0–15 | Sau xếp giai đoạn | T Stage | 5,06 |
| N Stage | Mức N | thứ bậc | — | N0–N3 và phân nhóm; 0–19 | Sau xếp giai đoạn | N Stage | 4,92 |
| 6th Stage | Giai đoạn AJCC 6th | thứ bậc | — | 0, I, II … IV; 0–10 | Sau xếp giai đoạn | 6th Stage | 4,53 |
| Grade | Độ mô học | thứ bậc | — | I–IV; 0–3 | Sau sinh thiết | Grade | 2,80 |
| Patient ID | Mã bệnh nhân; chỉ để chia tập | định danh | — | 99.255 giá trị | — | Patient ID | 0 |
| Survival months | Thời gian theo dõi; bị loại | số | tháng | 0–275 | **Không** | Survival months | 0,04 |
| Status | Kết cục | nhị phân | — | Alive 0, Dead 1 | Không (là Y) | Status | 0 |

% thiếu tính từ EDA c5, c11 (gộp Blank, TX, NX, UNK, Unknown và NaN).

### D4. Truy vết nguồn gốc

- **Sơ đồ luồng số lượng (bản ghi / bệnh nhân):**

```mermaid
flowchart TD
A["SEER 100.000 / 99.255<br/>Alive 64.651, Dead 35.349"] -->|"loại trùng: 0; thiếu nhãn: 0"| B["100.000 / 99.255"]
B --> C["Train 79.995 / 79.404<br/>Alive 51.782, Dead 28.213"]
B --> D["Test 20.005 / 19.851<br/>Alive 12.869, Dead 7.136"]
C --> E["SMOTETomek 96.126<br/>48.063 + 48.063"]
B -. "Val: 5-fold trong Train" .-> C
```

  Lưu ý: output PP c6 (75.382 train) thuộc luồng code cũ có `dropna` (PP c4:L7), không dùng cho kết quả. Đối chiếu với EDA ở KT1 và cỡ mẫu KT2 B1: Khớp với KT2 B1; nếu các bản đó dùng 4.024 dòng thì chênh lệch do đổi dữ liệu (0.2 #1).
- **Phiên bản + checksum:** SEER Nov 2024 Submission; SHA-256 `936e60f02705ada00b7831de91f07a37ef429660b9ece71a8ec0fa173dae721e` (EDA c24). So với KT2 C1: [CẦN BỔ SUNG]

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Khử trùng lặp hoàn toàn (kiểm) | 0 | EDA c7 | Tránh lặp giữa các tập |
| Tumor Size ≥ 990 → NaN | nằm trong 6.869 NaN | PP c8:L9 | Mã đặc biệt |
| Hạch dương ≥ 90 → NaN | nằm trong 11.923 NaN | PP c8:L14 | Mã đặc biệt |
| Hạch khảo sát ≥ 90 → NaN | nằm trong 1.941 NaN | PP c8:L18 | Mã đặc biệt |
| Blank/TX/NX/UNK/Unknown → NaN | T 5.056; N 4.917; 6th 4.524; Grade 2.796; A 2.919; hôn nhân 398 | PP c8:L3–4 | Thiếu ẩn |
| Ratio = 0 khi không có số hạch khảo sát | 1.941 | PP c8:L22–26 | Tránh chia 0 (đang là lỗi) |
| Bỏ Survival months, Patient ID | cả cột | PP c10:L3 | Leakage, định danh |
| Loại ngoại lai | 0 | — | Không áp dụng — giữ đuôi lệch, dùng Yeo-Johnson |

### D5. Lỗi thượng nguồn

- **Lỗi:** thứ bậc mã hóa đặt T1mic sau T1c và N1mi sau N1c, trong khi vi xâm lấn/vi di căn là mức thấp nhất trong nhóm. EDA lại xếp T1mic trước T1a (EDA c21:L6), nên hai notebook mâu thuẫn.
- **Phát hiện ở đâu, khi nào:** review thủ công khi làm KT3, ngày 27/12/2026, tại PP c10:L18–19.
- **Gốc ở giai đoạn:** (4) Chuẩn hóa.
- **Chi phí sửa:** sửa 2 dòng, sau đó chạy lại PP và MS; Bảng III–VI và hình SHAP có thể thay đổi. Giờ công, số commit: chưa có. Mức thay đổi kết quả: chưa đo.
- **Mục DMP lẽ ra đã chặn:** D2.3 (chuẩn dữ liệu) kết hợp từ điển D3 ghi rõ thứ bậc và một assert kiểm thứ tự.

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI) | Hạn chế |
|---|---|---|---|---|
| Biến tại chẩn đoán có dự đoán được tử vong không? | G1 | Chia theo bệnh nhân, bỏ Survival months | LR 73,0% [72,0; 74,1]; Spec 73,6%; ROC-AUC 0,8082 [0,8016; 0,8141] | Kết cục không có mốc thời gian |
| Mô hình nào phân biệt tốt nhất? | G3 | 5 mô hình, CV, test | XGB ROC-AUC 0,8226 [0,8162; 0,8286]; Recall 68,6% [67,6; 69,8] | Slope 1,191 |
| Giải thích được không? | G2 | OR, VIF, SHAP | Age đứng đầu (OR 2,64; mean abs SHAP 0,78) | Cộng tuyến; OR lấy từ LR riêng (C=1e4, class_weight balanced; MS c5:L14) |

CI ở bảng này là bootstrap 1.000 lần theo bản ghi (MS c11).

Metric ở cột kết quả là Recall (Dead) tại J*, kèm ROC-AUC.

- **Kết quả có trả lời câu hỏi lâm sàng ở KT1 không:** **Một phần.** Mô hình phân biệt được trạng thái sống/chết ở mức khá trong nội bộ SEER. Với ưu tiên giảm FN, LR vẫn bỏ sót khoảng 27% ca tử vong, XGB khoảng 31%. Chưa trả lời được “nguy cơ tử vong trong bao lâu”, chưa đủ để dùng trên lâm sàng.

### E2. PROBAST+AI lần 2

Cột “Nguy cơ ở KT2” tạm lấy theo PL §5.1.

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Low | Unclear | Không rõ cách rút 100.000 dòng và tiêu chí chọn | BC §III.A |
| Biến dự báo | Low | High | Sequence number có thể chứa thông tin sau T0; thứ bậc sai | A2; PP c10 |
| Kết cục | Low | High | Status mọi nguyên nhân, thời gian theo dõi khác nhau, bỏ censoring | EDA c13 |
| Phân tích | Low | High | CV không nhóm; tiền xử lý ngoài fold; chưa đánh giá phân nhóm; báo cáo lệch output | MS c6, c8, c11 |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | Kết cục nhị phân không có mốc thời gian | EDA c13; PP c8:L30 | Xác suất không diễn giải được thành nguy cơ N năm; Age có thể gánh tử vong do nguyên nhân khác | Được: định nghĩa tử vong 5 năm, hoặc dùng survival model |
| 2 | Số liệu và mô tả lệch code | 0.2 #2–#6 | Giảm độ tin cậy của CI, calibration, so sánh y văn | Được |
| 3 | Quản trị dữ liệu sai điều khoản SEER | PP c2:L9; BC Bảng II | Không đảm bảo quyền công bố và chia sẻ | Gỡ link được ngay; bản đã tải về thì không thu hồi được |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Google Gemini, Claude | Trau chuốt tiếng Anh, refactor code, rà checklist cho BC và PL (theo BC, PL §10) | Nhóm đối chiếu BC và PL |
| Claude | Soạn nháp KT3 từ BC, PL và 3 notebook; review thủ công code; đối chiếu 3 số liệu y văn và điều khoản SEER trên web | Nhóm kiểm tra thủ công độ khớp giữa BC và PL |