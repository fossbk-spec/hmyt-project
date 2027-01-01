# Các đặc trưng không xâm lấn có thể phân loại mức LDL-Cholesterol không? So sánh các mô hình học máy trên NHANES 2021–2023

Nhóm n16 · MSSV 202414823, 202414851 · Lớp CTTT Y sinh 01 – K69

Mọi con số trong báo cáo lấy từ output của lần chạy cuối các script trong `src/` (seed 42); chạy lại theo hướng dẫn trong `README.md` sẽ ra cùng kết quả.

## 1. Bài toán

LDL-C là yếu tố nhân quả của bệnh tim mạch do xơ vữa (ASCVD). Mục tiêu: phân loại LDL-C của người trưởng thành vào 5 lớp theo NCEP ATP III (Optimal < 100, Near optimal 100–129, Borderline high 130–159, High 160–189, Very high ≥ 190 mg/dL), và đo xem mỗi nhóm biến đóng góp bao nhiêu:

- **Xâm lấn:** cholesterol toàn phần (TC), HDL-C, triglyceride (TG).
- **Không xâm lấn:** nhân khẩu học, nhân trắc, huyết áp/mạch, lối sống (hút thuốc, vận động, ngủ), kinh tế – xã hội.

Giả thuyết:
### Giả thuyết nghiên cứu và Phân tích kiểm định

Để đánh giá định lượng giá trị đóng góp của từng nhóm đặc trưng đầu vào đối với bài toán phân tầng 5 mức nguy cơ LDL-C, nghiên cứu thiết lập các giả thuyết kiểm định thống kê trên tập kiểm tra độc lập (đối chiếu khoảng tin cậy 95% từ *stratified bootstrap* với $B = 2000$):

* **Giả thuyết H1 (Vai trò hoàn thiện phân tầng nguy cơ của Triglycerides — Kịch bản A so với B):** Khi mô hình đã có thông tin lâm sàng không xâm lấn cùng TC và HDL, việc bổ sung chỉ số Triglycerides (TG) giúp hoàn thiện thông tin chuyển hóa lipid, từ đó cải thiện rõ rệt khả năng phân tách ranh giới giữa các mức nguy cơ LDL-C (thể hiện qua sự gia tăng có ý nghĩa thống kê của *macro-F1* và giảm tỷ lệ phân loại nhầm giữa các nhóm kề nhau).
* **Giả thuyết H2 (Tính tất yếu của xét nghiệm sinh hóa so với sàng lọc không xâm lấn — Kịch bản A so với C):** Các đặc trưng nhân trắc học và thông tin lâm sàng không xâm lấn đơn thuần không đủ sức phân tầng chính xác 5 mức nguy cơ LDL-C; việc bổ sung bộ ba chỉ số xét nghiệm lipid (TC, HDL, TG) tạo ra bước nhảy vọt có ý nghĩa thống kê về năng lực nhận diện đồng đều trên tất cả các nhóm nguy cơ (đặc biệt là giảm bỏ sót các nhóm nguy cơ cao và rất cao).
---

### Ma trận bằng chứng
| # | Bài báo (tác giả, năm) | DOI / liên kết | Tập dữ liệu (n, nguồn) | Phương pháp | Kết quả chính (chỉ số, giá trị) | Kiểm định ngoài (có / không) | Hạn chế chính |
|---|---|---|---|---|---|---|---|
| 1 | Fazakis et al. (2021) | DOI:10.5220/0010727200003063 | ELSA (n=17,730; còn 5,268 sau undersampling) | 8 mô hình học máy, kiểm định chéo 10 phần, undersampling, 22 đặc trưng (Gini & backward elimination) | Độ chính xác (Accuracy): khoảng 56.6%–63.0% | Không | Undersampling và giảm đặc trưng được thực hiện trước khi kiểm định chéo (có thể có nguy cơ rò rỉ dữ liệu); hiệu năng ở mức trung bình |
| 2 | García-D'Urso et al. (2022) | DOI:10.1109/ACCESS.2022.3178419 | Người trưởng thành thừa cân (n=84) | ETR, RFE, tối ưu hóa siêu tham số, RFR | Các chỉ số MAE / RMSE | Không | Cỡ mẫu rất nhỏ, tiềm ẩn nguy cơ rò rỉ dữ liệu theo đối tượng |
| 3 | Kwon et al. (2022) | DOI:10.3389/fcvm.2022.824574 | Khám sức khỏe (n=129,930 GSHC + n=46,470 KOICA) | Mạng nơ-ron sâu hình kim tự tháp (Pyramid DNN) với 6 tầng ẩn (30 node/tầng), kiểm định chéo 10 phần | Độ chính xác vượt trội so với công thức Friedewald và NIH | Có (KOICA) | Sử dụng tham chiếu xét nghiệm đồng nhất, không phải chuẩn vàng định lượng $\beta$ ($\beta$-quantification) |
| 4 | Li et al. (2022) | DOI:10.1186/s12944-022-01721-y | NHANES 2007–2018 (n=15,499) | Hồi quy logistic đa biến & phân tích tăng triglyceride máu qua các phân nhóm nhân khẩu học | Tỷ số chênh hiệu chỉnh (Adjusted Odds Ratios) | Không | Nghiên cứu dịch tễ học mô tả; không xây dựng mô hình dự báo học máy |
| 5 | Fan et al. (2022) | DOI:10.1016/j.cca.2022.08.007 | Hồ sơ người Trung Quốc (n=111,448) | Random Forest, Cây quyết định; huấn luyện trên kiểm định chéo 5 phần, kiểm định ngoài trên 3 tập dữ liệu riêng biệt; so sánh với Friedewald, Martin/Hopkins và Sampson | Tỷ số lỗi thấp hơn ở quần thể Trung Quốc; ít bị ảnh hưởng bởi tuổi; ước lượng LDL-C độ chính xác cao | Có (3 tập ngoài) | Thiếu chuẩn vàng định lượng $\beta$; sử dụng các tỷ số lipid đại số trực tiếp. Chỉ dùng tuổi, giới tính và các tham số lipid, với các đặc trưng dẫn xuất như TC–HDL và TC–TG vốn cộng tuyến theo thiết kế; không báo cáo lọc VIF hoặc tương quan, và không xem xét các biến lâm sàng/nhân trắc. |
| 6 | Kim et al. (2024) | DOI:10.1093/labmed/lmad114 | KNHANES (n=9,402) | Hồi quy, hồi quy phạt, Random Forest, XGBoost, và mô hình học máy 2 bước đề xuất (Linear + XGB/RF), so sánh với các công thức Friedewald, Martin và Sampson | Độ phù hợp (Concordance): 85.1%, RMSE thấp nhất | Có (Các năm độc lập) | Vẫn phụ thuộc vào các đo lường xét nghiệm sinh hóa máu xâm lấn; không thể nắm bắt trọn vẹn mối quan hệ lipid phi tuyến tính |
| 7 | Han et al. (2025) | DOI:10.1038/s41598-025-88693-y | Trung tâm Y tế Asan EMR, Seoul | XGBoost, RF, Hồi quy logistic; đánh giá các chỉ số hiệu năng | AUROC trung bình khoảng ~0.695 (ngay cả sau khi giảm số lượng đặc trưng hơn 43%) | Không | Mất 48% cỡ mẫu do thiếu dữ liệu LDL theo dõi (sai lệch chọn mẫu) |
| 8 | Mansoori et al. (2025) | DOI:10.1007/s44200-025-00089-5 | Đoàn hệ MASHAD (n=7,526) | Hồi quy logistic, Cây quyết định, và Bootstrap Forest | Xác định các yếu tố dự báo chính: PAL, giới tính, vòng hông, vòng cánh tay, và sải tay ngắn | Không | Thiếu dữ liệu xu hướng HDL-C dọc cho vùng Mashad; kết quả không thể ngoại suy sang các vùng có thói quen lối sống khác |
| 9 | Meng et al. (2025) | DOI:10.7717/peerj.19248 | Hồ sơ lâm sàng từ Bệnh viện Đại học Diên Biên (n=120,174); LDL-C đo trực tiếp | Hồi quy tuyến tính, KNN, Cây quyết định, Random Forest, XGBoost, MLP regressor, so sánh với Friedewald, Martin và Sampson | Random Forest và XGBoost đạt kết quả cao nhất ($R^2 = 0.94$, MSE = 89.25) | Không | Đầu vào chủ yếu là lipid; không báo cáo kiểm tra đa cộng tuyến; dữ liệu từ một bệnh viện |
| 10 | Orhan et al. (2026) | DOI:10.3390/diagnostics16132031 | Tập dữ liệu lâm sàng LIS (n=11,681) | Hồi quy tuyến tính, Random Forest, SVR, XGBoost (kiểm định chéo 10 phần) | XGBoost có sai số thấp nhất (MAE: 14.7 mg/dL, RMSE: 20.22 mg/dL, $R^2 = 0.780$, $r = 0.88$); độ chính xác phân loại lâm sàng tối đa khoảng 66% | Có | Khoảng 1/3 bị phân loại sai mức LDL-C; chỉ dùng thông số lipid |
| 11 | Ahmed et al. (2026) | DOI:10.1016/j.clinsp.2026.101068 | Hồ sơ lipid Dubai Health (n=96,492) | RF, XGBoost, Mạng nơ-ron, k-NN và Bayesian Ridge; đầu vào là TC, HDL-C và TG | $R^2$ ≈ 0.99–1.00 so với LDL-C tính theo công thức (TG < 400 mg/dL); 0.50–0.87 so với LDL-C đo trực tiếp (TG > 400 mg/dL) | Không | Với TG < 400 mg/dL, LDL-C tham chiếu được tính từ chính các biến đầu vào |
| 12 | Al Dhuhli et al. (2026) | DOI: 10.1016/j.plabm.2026.e00524 | Huyết thanh lâm sàng (n=303) | ANN, Hồi quy tuyến tính, Hồi quy Ridge, so sánh với 10 công thức truyền thống | ANN, Hồi quy tuyến tính và Ridge đạt hệ số tương quan cao nhất ($R = 0.97$); ANN cho độ lệch trung bình thấp nhất (0.04 mM); các công thức Puavilai và DeLong cũng cho tương quan mạnh ($r \approx 0.97$) | Không | Dựa trên tập dữ liệu phòng xét nghiệm mà thiếu các đoàn hệ kiểm định ngoài rộng lớn hơn |
| 13 | Sezer et al. (2024) | DOI: 10.1016/j.clinbiochem.2024.110791 | LIS của AECH ($n = 55.756, 60.217$) | Gradient Boosting, Random Forests, SVM, Cây quyết định + XAI (SHAP + LIME) | $r = 0.98$ | Không | Lỗi ranh giới (Boundary Error) khi dự đoán giá trị LDL-C liên tục thông qua hồi quy và ánh xạ thủ công chúng sang các phân mức ATP III |

### Khoảng trống 

| Mã | Khoảng trống nghiên cứu | Bằng chứng | Hướng giải quyết của nhóm |
|---|---|---|---|
| G1 | Các mô hình ước tính LDL-C chủ yếu dùng xét nghiệm lipid máu; vai trò của các biến không xâm lấn (nhân khẩu học, nhân trắc, huyết áp, lối sống) trong phân loại mức LDL-C còn ít được xem xét. | #9, #10, #11 | So sánh ba kịch bản đầu vào dưới cùng một quy trình: A (TC, HDL-C, TG và biến không xâm lấn), B (như A nhưng bỏ TG), C (chỉ biến không xâm lấn). |
| G2 | Khi nhãn LDL-C được tính từ TC, HDL-C và TG thay vì đo trực tiếp, hiệu năng mô hình có thể bị đánh giá cao hơn thực tế. | #11 ($R^2$ ≈ 0.99–1.00 với LDL-C tính theo công thức; 0.50–0.87 với LDL-C đo trực tiếp ở nhóm TG > 400 mg/dL) | Xem kịch bản A là cận trên, rút kết luận chính từ kịch bản C và dùng hoán vị nhãn để ước lượng mức ngẫu nhiên. |
| G3 | Thứ tự giữa các bước tiền xử lý và bước chia tập, cũng như việc kiểm tra đa cộng tuyến (VIF, tương quan), chưa được báo cáo đầy đủ ở một số nghiên cứu; điều này có thể liên quan đến nguy cơ rò rỉ dữ liệu. | #1, #2, #5, #8, #9, #12 | Chia tập phân tầng (stratified split) trước; đặt các bước lọc khuyết, chuẩn hóa, điền khuyết KNN, CorrelationFilter, VIFFilter, chọn đặc trưng và SMOTE trong một ImbPipeline, fit lại trên từng fold. |
| G4 | Chưa rõ mô hình tuyến tính, mô hình cây và mạng nơ-ron khác nhau thế nào khi phân loại 5 mức LDL-C dưới cùng một quy trình. | #1 -> #12 | So sánh Logistic Regression (mốc tham chiếu), mô hình cây (Random Forest, XGBoost, CatBoost) và mạng nơ-ron (MLP, TabNet) trên cùng tập dữ liệu, kèm 95% CI, hiệu chuẩn và McNemar–Holm. |
## 2. Dữ liệu

| Bước | Số dòng | Số cột |
|---|---|---|
| Ghép 10 file .XPT theo SEQN | 3.996 | 136 |
| Lọc: có LDL, tuổi ≥ 18, BMI 10–90 | 3.115 | 136 |
| Loại biến theo miền (định danh, trọng số, cờ, đơn vị SI, nhãn; 72 cột) | 3.115 | 64 |
| Giữ cột số | 3.115 | 57 |
| One-hot RIDRETH3, bỏ RIDRETH1 | 3.115 | 61 |
| Thêm `LBXTLG_log` | 3.115 | **62** |

Phân bố lớp: Optimal 1.344 (43,15%) · Near optimal 941 (30,21%) · Borderline high 566 (18,17%) · High 209 (6,71%) · Very high 55 (1,77%).

Mã NHANES "từ chối/không biết" (7/9, 777/999/7777/9999) được đổi thành NaN. Không có TG > 400 mg/dL trong mẫu (TG max 399).

## 3. Phương pháp

- **Chia tập trước mọi bước fit:** `train_test_split(test_size=0.2, stratify=y, random_state=42)` → train 2.492, test 623 (Very high: 11 mẫu test).
- **Pipeline (ImbPipeline, fit lại trong từng fold):** lọc thiếu ≥ 40% → StandardScaler → KNNImputer (k = 5) → VarianceThreshold → lọc tương quan |r| > 0,85 → VIF > 10 → SelectKBest ANOVA F (k = 15) → SelectFromModel RF (≥ 0,5 × mean) → SMOTE (k thích ứng theo lớp nhỏ nhất) → mô hình.
- **Mô hình:** Logistic Regression, Random Forest, XGBoost (baseline); CatBoost, MLP, TabNet (nâng cao). Siêu tham số được tinh chỉnh bằng RandomizedSearchCV (20 tổ hợp, riêng TabNet 5; CV phân tầng 3-fold, chỉ trên tập train).
- **Đánh giá:** CV phân tầng 5-fold trên train; trên test: accuracy, macro-F1, balanced accuracy, QWK (vì nhãn có thứ tự), recall/F1 lớp Very high, khoảng tin cậy 95% bằng bootstrap phân tầng; so sánh cặp mô hình bằng McNemar + hiệu chỉnh Holm.
- **Kịch bản:** A = lipid + không xâm lấn (62 biến) · B = bỏ TG (60) · C = chỉ không xâm lấn (58).

### Đặc trưng được chọn (kịch bản A, fit trên toàn tập train)

| Bước | Vào | Ra | Bỏ |
|---|---|---|---|
| Missing-ratio | 62 | 44 | 18 |
| VarianceThreshold | 44 | 43 | 1 |
| Correlation | 43 | 31 | 12 |
| VIF | 31 | 30 | 1 |
| SelectKBest (ANOVA F) | 30 | 15 | 15 |
| Embedded (RF) | 15 | **9** | 6 |

9 biến cuối: TC, HDL, TG, tuổi, chiều cao, huyết áp tâm trương, mạch, chiều dài cánh tay, tỉ lệ thu nhập/ngưỡng nghèo. Qua 5 fold, TC, TG, HDL, huyết áp tâm trương, cánh tay và tỉ lệ thu nhập được chọn ở cả 5/5 fold; vận động mạnh 4/5, thời gian ngủ và mạch 3/5.

![Đặc trưng mô hình dùng - kịch bản A](figures/selection_feature_A.png)

*Hình 1. Độ quan trọng của các biến đặc trưng được chọn lọc cuối cùng, Kịch bản A.*

### Đặc trưng được chọn (kịch bản B, fit trên toàn tập train)

| Bước | Vào | Ra | Bỏ |
|---|---|---|---|
| Missing-ratio | 60 | 42 | 18 |
| VarianceThreshold | 42 | 41 | 1 |
| Correlation | 41 | 30 | 11 |
| VIF | 30 | 29 | 1 |
| SelectKBest (ANOVA F) | 29 | 15 | 14 |
| Embedded (RF) | 15 | **9** | 6 |

**9 biến cuối:** TC (`LBXTC`), HDL (`LBDHDD`), tuổi (`RIDAGEYR`), chiều cao (`BMXHT`), huyết áp tâm trương (`BPXODI1`), mạch (`BPXOPLS1`), chiều dài cánh tay (`BMXARML`), tỉ lệ thu nhập/ngưỡng nghèo (`INDFMPIR`), và tần suất vận động mạnh (`PAD790Q`). Trong đó, **Cholesterol toàn phần (`LBXTC`)** đóng góp mức độ quan trọng vượt trội (`RF importance = 0,4685`, `F-score = 1940,72`, $p < 0,0001$), theo sau là **HDL (`LBDHDD`)** (`RF importance = 0,0744`, $p = 0,0042$) và nhóm chỉ số nhân trắc – huyết áp.

![Đặc trưng mô hình dùng - kịch bản B](figures/selection_feature_B.png)

*Hình 2. Độ quan trọng của các biến đặc trưng được chọn lọc cuối cùng, Kịch bản B.*

### Đặc trưng được chọn (kịch bản C, fit trên toàn tập train)

| Bước | Vào | Ra | Bỏ |
|---|---|---|---|
| Missing-ratio | 58 | 40 | 18 |
| VarianceThreshold | 40 | 39 | 1 |
| Correlation | 39 | 28 | 11 |
| VIF | 28 | 27 | 1 |
| SelectKBest (ANOVA F) | 27 | 15 | 12 |
| Embedded (RF) | 15 | **10** | 5 |

**10 biến cuối:** chiều cao (`BMXHT`), tuổi (`RIDAGEYR`), huyết áp tâm trương (`BPXODI1`), chiều dài đùi trên (`BMXLEG`), chiều dài cánh tay (`BMXARML`), mạch (`BPXOPLS1`), tỉ lệ thu nhập/ngưỡng nghèo (`INDFMPIR`), thời lượng ngủ ngày thường (`SLD012`), tần suất vận động mạnh (`PAD790Q`), và trình độ học vấn (`DMDEDUC2`). Khi loại bỏ hoàn toàn các chỉ số lipid máu, mức độ đóng góp được phân bổ đồng đều hơn giữa nhóm chỉ số nhân trắc – huyết áp (`BMXHT`: `0,1106`; `RIDAGEYR`: `0,1104`; `BPXODI1`: `0,1065`, $p < 0,0001$) và các yếu tố lối sống – kinh tế xã hội (`INDFMPIR`: `0,0939`, $p = 0,0010$; `SLD012`: `0,0756`; `PAD790Q`: `0,0666`).

![Đặc trưng mô hình dùng - kịch bản C](figures/selection_feature_C.png)

*Hình 3. Độ quan trọng của các biến đặc trưng được chọn lọc cuối cùng, Kịch bản C.*

## 4. Kết quả

### 4.1 Kịch bản A (tập test n = 623)

| Mô hình | CV macro-F1 | CV QWK | Test acc | Test macro-F1 | Balanced acc | Test QWK | Recall VH | F1 VH | AUC OvR [95% CI] | Brier [95% CI] | Sensitivity (macro) [95% CI] | Specificity (macro) [95% CI] | PR-AUC OvR [95% CI] | 
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | **0,9695 ± 0,0129** | **0,9918** | **0,9791** | 0,9508 | **0,9568** | **0,9900** | **0,9091** | 0,8696 | **0.9996 [0.9992, 0.9999]** | **0.0329 [0.0241, 0.0418]** | 0.9568 [0.9134, 0.9873] | 0.9946 [0.9916, 0.9974] | 0.9953 [0.9854, 0.9997] |
| Random Forest | 0,8406 ± 0,0267 | 0,9499 | 0,8973 | 0,8864 | 0,8871 | 0,9507 | **0,9091** | 0,9091 | 0.9926 [0.9899, 0.9952] | 0.1286 [0.1066, 0.1494] | 0.8871 [0.8387, 0.9246] | 0.9705 [0.9639, 0.9776] | 0.9716 [0.9577, 0.9835] |
| XGBoost | 0,8556 ± 0,0080 | 0,9553 | 0,9213 | 0,9163 | 0,9083 | 0,9618 | **0,9091** | **0,9524** | 0.9941 [0.9916, 0.9963] | 0.1142 [0.0868, 0.1429] | 0.9083 [0.8627, 0.9437] | 0.9781 [0.9724, 0.9838] | 0.9748 [0.9613, 0.9862] |
| CatBoost | 0,8661 ± 0,0283 | 0,9634 | 0,9326 | 0,9022 | 0,9085 | 0,9677 | **0,9091** | 0,8696 | 0.9960 [0.9941, 0.9976] | 0.0913 [0.0720, 0.1125] | 0.9085 [0.8617, 0.9463] | 0.9818 [0.9766, 0.9870] | 0.9802 [0.9683, 0.9901] |
| MLP | 0,9157 ± 0,0308 | 0,9773 | 0,9695 | **0,9602** | 0,9523 | 0,9852 | **0,9091** | **0,9524** | 0.9990 [0.9982, 0.9996] | 0.0448 [0.0286, 0.0620] | 0.9523 [0.9078, 0.9823] | 0.9917 [0.9880, 0.9953] | 0.9957 [0.9918, 0.9984] |
| TabNet | 0,9205 ± 0,0276 | 0,9709 | 0,9502 | 0,9157 | 0,9292 | 0,9765 | **0,9091** | 0,8333 | 0.9977 [0.9964, 0.9987] | 0.0844 [0.0684, 0.1004] | 0.9292 [0.8850, 0.9633] | 0.9857 [0.9807, 0.9907] | 0.9858 [0.9718, 0.9951] |

**Khoảng tin cậy 95% (Bootstrap 2.000 lần lặp):**
* **Test macro-F1:** MLP `0,9268–0,9825`; Logistic Regression `0,9122–0,9846`; XGBoost `0,8806–0,9437`; TabNet `0,8730–0,9557`; CatBoost `0,8611–0,9414`; Random Forest `0,8458–0,9220`.
* **Test QWK:** Logistic Regression `0,9845–0,9954`; MLP `0,9784–0,9915`; TabNet `0,9686–0,9845`; CatBoost `0,9587–0,9765`; XGBoost `0,9517–0,9718`; Random Forest `0,9398–0,9622`.
* **AUC OvR:** Logistic Regression `0,9992–0,9999`; MLP `0,9982–0,9996`; TabNet `0,9964–0,9987`; CatBoost `0,9941–0,9976`; XGBoost `0,9916–0,9963`; Random Forest `0,9899–0,9952`.
* **Brier score:** Logistic Regression `0,0241–0,0418`; MLP `0,0286–0,0620`; TabNet `0,0684–0,1004`; CatBoost `0,0720–0,1125`; XGBoost `0,0868–0,1429`; Random Forest `0,1066–0,1494`.

![Calibration chung - Kịch bản A](figures/calib_A.png)

*Hình 4. Đường cong hiệu chuẩn của 6 mô hình Kịch bản A.*

### Kết quả đánh giá hiệu chuẩn (Calibration) tổng quát (95% CI bootstrap, $B = 2,000$)

| Mô hình | ECE | Intercept | Intercept 95% CI | Slope | Slope 95% CI | Brier đa lớp | Brier 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0,0226 | 0,9673 | [0,485, 1,688] | 3,7392 | [2,329, 8,379] | **0,0329** | [0,0241, 0,0418] |
| MLP | **0,0113** | -0,2763 | [-0,845, 0,406] | **0,8434** | [0,623, 1,299] | 0,0448 | [0,0286, 0,0620] |
| TabNet | 0,0441 | 0,8248 | [0,495, 1,267] | 1,7115 | [1,287, 2,444] | 0,0844 | [0,0684, 0,1004] |
| CatBoost | 0,0162 | **0,0829** | [-0,223, 0,447] | 1,3142 | [1,043, 1,732] | 0,0913 | [0,0720, 0,1125] |
| XGBoost | 0,0348 | -0,8577 | [-1,248, -0,423] | 0,7390 | [0,605, 0,922] | 0,1142 | [0,0868, 0,1429] |
| Random Forest | 0,0432 | 0,1769 | [-0,062, 0,467] | 1,8504 | [1,412, 2,555] | 0,1286 | [0,1066, 0,1494] |

**Kiểm định cặp mô hình (McNemar + Holm–Bonferroni):**
* **Logistic Regression** vượt trội có ý nghĩa thống kê so với 4 mô hình Random Forest, XGBoost, CatBoost ($p_{\text{Holm}} < 0,0001$) và TabNet ($p_{\text{Holm}} = 0,0205$), đồng thời tương đương về mặt thống kê với **MLP** ($p = 0,1796$, $p_{\text{Holm}} = 0,4055$).
* **MLP** đạt `Test macro-F1` cao nhất (`0,9602`) và khác biệt có ý nghĩa thống kê so với các mô hình cây quyết định gồm Random Forest ($p_{\text{Holm}} < 0,0001$), XGBoost ($p_{\text{Holm}} < 0,0001$) và CatBoost ($p_{\text{Holm}} = 0,0001$), nhưng không khác biệt có ý nghĩa với TabNet ($p_{\text{Holm}} = 0,2004$).
* **Random Forest** thấp hơn có ý nghĩa thống kê so với hầu hết các mô hình còn lại (CatBoost $p_{\text{Holm}} = 0,0075$; TabNet $p_{\text{Holm}} = 0,0001$; MLP và Logistic Regression $p_{\text{Holm}} < 0,0001$), ngoại trừ XGBoost ($p_{\text{Holm}} = 0,1185$).

**Phân tích**
* **Hiệu năng phân loại vượt trội:** **MLP** (`Test macro-F1 = 0,9602`, `AUC OvR = 0,9990`) và **Logistic Regression** (`Test accuracy = 0,9791`, `Test QWK = 0,9900`, `AUC OvR = 0,9996`) đạt kết quả cao nhất và tương đương nhau về mặt thống kê ($p_{\text{Holm}} = 0,4055$), vượt trội có ý nghĩa so với các mô hình cây quyết định (Random Forest, XGBoost, CatBoost với $p_{\text{Holm}} \le 0,0001$). Kết quả này phản ánh đặc trưng tuyến tính và trơn của ranh giới phân tầng LDL-C theo ngưỡng NCEP ATP III.
* **Khả năng nhận diện nhóm nguy cơ rất cao ($\text{LDL-C} \ge 190\text{ mg/dL}$):** Nhờ tích hợp SMOTE bên trong từng fold CV, cả 6 mô hình đều duy trì độ nhạy cao và ổn định (`Recall VH = 0,9091`), trong đó **MLP** và **XGBoost** đạt độ cân bằng tốt nhất ở nhóm thiểu số này (`F1 VH = 0,9524`).
* **Độ tin cậy xác suất dự báo (Calibration):** **MLP** (`ECE = 0,0113`) và **CatBoost** (`ECE = 0,0162`) có sai số hiệu chuẩn thấp nhất. Khoảng tin cậy 95% của hệ số góc chứa giá trị lý tưởng 1,0 ở MLP (`0,8434 [0,623; 1,299]`), nhưng không chứa ở CatBoost (`1,3142 [1,043; 1,732]`).
* **Giá trị tham chiếu:** Kịch bản A thiết lập **mốc hiệu năng chuẩn** khi có đầy đủ xét nghiệm lipid nền, làm cơ sở đối chiếu định lượng trực tiếp cho các kịch bản sàng lọc tiết kiệm chi phí và không xâm lấn (Kịch bản B và C).

![Ma trận nhầm lẫn kịch bản A](figures/cfm_A.png)

*Hình 5. Ma trận nhầm lẫn của 6 mô hình Kịch bản A.*

**Nhận xét ma trận nhầm lẫn:**

* **Tập trung cao trên đường chéo chính:** Cả 6 mô hình đều phân loại chính xác phần lớn mẫu ở mọi phân tầng nguy cơ, trong đó **Logistic Regression** và **MLP** ít điểm dự đoán lệch ngoài đường chéo.
* **Không xảy ra nhầm lẫn nghiêm trọng (lệch quá 1 bậc):** Toàn bộ các ca dự đoán sai chỉ rơi vào **các lớp liền kề trực tiếp** , đạt `within_1_class = 1,0000` (100% dự đoán nằm trong phạm vi $\pm 1$ bậc nguy cơ) và không có trường hợp nào bỏ sót từ nhóm nguy cơ cao sang nhóm bình thường.
* **Độ nhạy cao ở nhóm nguy cơ rất cao (*Very high*):** Tất cả 6 mô hình đều nhận diện chính xác **10/11 ca** thuộc nhóm *Very high* (`Recall = 90,91%`), ca duy nhất bị lệch chỉ rơi sang lớp kề cận là *High* nên vẫn giữ được cảnh báo nguy cơ ở mức cao trên lâm sàng.

![Learning curve kịch bản A](figures/learning_curve_A.png)

*Hình 5b. Learning curve (Train và Validation 5-fold) của 6 mô hình Kịch bản A.*

**Nhận xét learning curve (chỉ dùng tập train, macro-F1 tại cỡ mẫu lớn nhất n = 1.993):**

* **Logistic Regression** có khoảng cách Train – Validation nhỏ nhất (0,989 so với 0,962; chênh 0,027), tiếp theo là **TabNet** (0,955 so với 0,913; chênh 0,042) và **MLP** (0,993 so với 0,915; chênh 0,078), gợi ý mức quá khớp tương đối thấp.
* **Random Forest, XGBoost và CatBoost** có điểm Train rất cao (0,985–1,000) nhưng Validation thấp hơn (0,821–0,867; chênh 0,133–0,164), cho thấy nhóm mô hình cây có dấu hiệu quá khớp rõ hơn dù đã tinh chỉnh siêu tham số.
* Khi số mẫu tăng từ 597 lên 1.993, khoảng cách này giảm ở cả 6 mô hình và điểm Validation vẫn có xu hướng tăng, gợi ý rằng bổ sung dữ liệu có thể còn giúp cải thiện khả năng tổng quát hóa.
* Ở các cỡ mẫu nhỏ, độ lệch chuẩn giữa các fold khá lớn (ví dụ Logistic Regression ±0,122 tại n = 597), có thể do lớp *Very high* có rất ít ca, nên phần đầu của đường cong cần được diễn giải thận trọng.
* Siêu tham số được tinh chỉnh trên toàn bộ tập train trước khi vẽ, do đó điểm Validation có thể hơi lạc quan.

### 4.2 Ablation A/B/C

### Kết quả thực nghiệm Kịch bản B (Non-invasive + TC/HDL, không TG)

| Mô hình | CV macro-F1 | CV QWK | Test acc | Test macro-F1 | Balanced acc | Test QWK | Recall VH | F1 VH |  AUC OvR [95% CI] | Brier [95% CI] | Sensitivity (macro) [95% CI] | Specificity (macro) [95% CI] | PR-AUC OvR [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | **0,7792** | **0,9118** | 0,8507 | 0,8060 | 0,8505 | 0,9269 | **1,0000** | 0,7586 |  0,9765 [0,9703; 0,9825] | 0,2212 [0,1911; 0,2498] | 0,8505 [0,8167; 0,8837] | 0,9587 [0,9512; 0,9666] | 0,8833 [0,8428; 0,9240] |
| Random Forest | 0,7370 | 0,9063 | **0,8539** | 0,7895 | 0,8201 | **0,9299** | 0,8182 | 0,6667 | 0,9745 [0,9679; 0,9808] | 0,2254 [0,1934; 0,2568] | 0,8201 [0,7625; 0,8720] | 0,9601 [0,9527; 0,9678] | 0,8342 [0,7816; 0,9021] |
| XGBoost | 0,7537 | 0,9042 | 0,8459 | **0,8099** | **0,8529** | 0,9264 | **1,0000** | 0,7857 | **0,9773 [0,9716; 0,9830]** | 0,2191 [0,1884; 0,2483] | 0,8529 [0,8197; 0,8851] | 0,9576 [0,9500; 0,9655] | 0,8815 [0,8355; 0,9255] |
| CatBoost | 0,7701 | 0,9111 | 0,8459 | 0,7989 | 0,8485 | 0,9276 | **1,0000** | 0,7586 | 0,9764 [0,9705; 0,9821] | 0,2212 [0,1908; 0,2501] | 0,8485 [0,8140; 0,8820] | 0,9577 [0,9501; 0,9655] | 0,8482 [0,7956; 0,9087] |
| MLP | 0,7519 | 0,9042 | 0,8331 | 0,8093 | 0,8056 | 0,9209 | 0,8182 | **0,8571** | 0,9752 [0,9692; 0,9812] | 0,2407 [0,2028; 0,2774] | 0,8056 [0,7458; 0,8575] | 0,9517 [0,9437; 0,9600] | 0,8807 [0,8436; 0,9178] |
| TabNet | 0,7578 | 0,9021 | 0,8250 | 0,7663 | 0,7814 | 0,9163 | 0,7273 | 0,6957 |  0,9737 [0,9674; 0,9796] | 0,2410 [0,2133; 0,2692] | 0,7814 [0,7175; 0,8404] | 0,9511 [0,9431; 0,9593] | 0,8647 [0,8155; 0,9115] |

**Khoảng tin cậy 95% (Bootstrap 2.000 lần lặp):**
* **Test macro-F1:** XGBoost `0,7668–0,8571`; MLP `0,7569–0,8546`; Logistic Regression `0,7618–0,8541`; CatBoost `0,7550–0,8476`; Random Forest `0,7354–0,8434`; TabNet `0,7062–0,8200`.
* **Test QWK:** Random Forest `0,9167–0,9432`; CatBoost `0,9146–0,9411`; Logistic Regression `0,9133–0,9413`; XGBoost `0,9131–0,9398`; MLP `0,9076–0,9338`; TabNet `0,9020–0,9297`.
* **AUC OvR:** XGBoost `0,9716–0,9830`; Logistic Regression `0,9703–0,9825`; CatBoost `0,9705–0,9821`; MLP `0,9692–0,9812`; Random Forest `0,9679–0,9808`; TabNet `0,9674–0,9796`.
* **Brier score:** XGBoost `0,1884–0,2483`; Logistic Regression `0,1911–0,2498`; CatBoost `0,1908–0,2501`; Random Forest `0,1934–0,2568`; MLP `0,2028–0,2774`; TabNet `0,2133–0,2692`.

![Calibration chung - Kịch bản B](figures/calib_B.png)

*Hình 6. Đường cong hiệu chuẩn của 6 mô hình Kịch bản B.*

#### Kết quả đánh giá hiệu chuẩn (Calibration) Kịch bản B (95% CI bootstrap, $B = 2,000$)

| Mô hình | ECE | Intercept | Intercept 95% CI | Slope | Slope 95% CI | Brier đa lớp | Brier 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0,0226 | 0,1747 | [-0,039, 0,428] | **1,0369** | [0,806, 1,371] | 0,2212 | [0,1911, 0,2498] |
| Random Forest | 0,0302 | 0,0541 | [-0,187, 0,323] | 0,5562 | [0,360, 0,874] | 0,2254 | [0,1934, 0,2568] |
| XGBoost | **0,0217** | **-0,0444** | [-0,264, 0,213] | 1,0689 | [0,867, 1,363] | **0,2191** | [0,1884, 0,2483] |
| CatBoost | 0,0266 | 0,1172 | [-0,094, 0,367] | 1,2028 | [0,976, 1,501] | 0,2212 | [0,1908, 0,2501] |
| MLP | 0,0643 | -0,7380 | [-0,995, -0,457] | 0,6870 | [0,548, 0,871] | 0,2407 | [0,2028, 0,2774] |
| TabNet | 0,0219 | 0,0780 | [-0,132, 0,313] | 1,1176 | [0,827, 1,523] | 0,2410 | [0,2133, 0,2692] |

![Confusion matrix - Kịch bản B](figures/cfm_B.png)

*Hình 7. Ma trận nhầm lẫn của 6 mô hình Kịch bản B.*

---

### Kết quả thực nghiệm Kịch bản C (Chỉ Non-invasive, không lipid)

| Mô hình | CV macro-F1 | CV QWK | Test acc | Test macro-F1 | Balanced acc | Test QWK | Recall VH | F1 VH |  AUC OvR [95% CI] | Brier [95% CI] | Sensitivity (macro) [95% CI] | Specificity (macro) [95% CI] | PR-AUC OvR [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0,1891 | 0,0620 | 0,2584 | 0,2003 | 0,2604 | 0,0470 | **0,3636** | 0,0625 | 0,5615 [0,5138; 0,6081] | 0,7904 [0,7796; 0,8013] | 0,2604 [0,1979; 0,3297] | 0,8150 [0,8063; 0,8237] | 0,2393 [0,2269; 0,2711] |
| Random Forest | 0,2328 | 0,1442 | 0,3933 | 0,2753 | 0,2833 | 0,1960 | 0,0909 | 0,0541 | 0,5818 [0,5395; 0,6227] | 0,7018 [0,6856; 0,7189] | 0,2833 [0,2408; 0,3358] | 0,8304 [0,8200; 0,8406] | 0,2657 [0,2505; 0,2926] |
| XGBoost | 0,2296 | 0,1178 | **0,4109** | 0,2485 | 0,2499 | 0,1617 | 0,0000 | 0,0000 | 0,5862 [0,5392; 0,6315] | **0,6948 [0,6740; 0,7158]** | 0,2499 [0,2223; 0,2793] | 0,8239 [0,8132; 0,8343] | 0,2587 [0,2454; 0,2865] |
| CatBoost | **0,2423** | **0,1643** | 0,3997 | **0,2821** | **0,2950** | **0,2148** | 0,0909 | 0,0606 | **0,6087 [0,5687; 0,6498]** | 0,7050 [0,6902; 0,7199] | 0,2950 [0,2509; 0,3510] | 0,8334 [0,8230; 0,8440] | 0,2779 [0,2600; 0,3254] |
| MLP | 0,2330 | 0,1331 | 0,3210 | 0,2337 | 0,2584 | 0,1640 | 0,0909 | 0,0303 | 0,6070 [0,5640; 0,6476] | 0,7623 [0,7387; 0,7841] | 0,2584 [0,2144; 0,3143] | 0,8187 [0,8090; 0,8284] | 0,2485 [0,2366; 0,2747] |
| TabNet | 0,2038 | 0,1046 | 0,3066 | 0,2260 | 0,2671 | 0,1146 | 0,1818 | **0,0645** | 0,5698 [0,5282; 0,6105] | 0,7884 [0,7620; 0,8136] | 0,2671 [0,2137; 0,3305] | 0,8174 [0,8081; 0,8270] | 0,2443 [0,2311; 0,2807] |

**Khoảng tin cậy 95% (Bootstrap 2.000 lần lặp):**
* **Test macro-F1:** CatBoost `0,2465–0,3243`; Random Forest `0,2404–0,3124`; XGBoost `0,2192–0,2777`; MLP `0,2047–0,2644`; TabNet `0,1945–0,2610`; Logistic Regression `0,1733–0,2297`.
* **Test QWK:** CatBoost `0,1430–0,2915`; Random Forest `0,1239–0,2727`; MLP `0,0988–0,2340`; XGBoost `0,0882–0,2355`; TabNet `0,0482–0,1837`; Logistic Regression `-0,0091–0,1010`.
* **AUC OvR:** CatBoost `0,5687–0,6498`; MLP `0,5640–0,6476`; XGBoost `0,5392–0,6315`; Random Forest `0,5395–0,6227`; TabNet `0,5282–0,6105`; Logistic Regression `0,5138–0,6081`.
* **Brier score:** XGBoost `0,6740–0,7158`; Random Forest `0,6856–0,7189`; CatBoost `0,6902–0,7199`; MLP `0,7387–0,7841`; TabNet `0,7620–0,8136`; Logistic Regression `0,7796–0,8013`.

 ![Calibration chung - Kịch bản C](figures/calib_C.png)
 
 *Hình 8. Đường cong hiệu chuẩn của 6 mô hình Kịch bản C.*

#### Kết quả đánh giá hiệu chuẩn (Calibration) Kịch bản C (95% CI bootstrap, $B = 2,000$)

| Mô hình | ECE | Intercept | Intercept 95% CI | Slope | Slope 95% CI | Brier đa lớp | Brier 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | **0,0409** | -0,2071 | [-0,391, -0,034] | 0,3305 | [-0,317, 0,961] | 0,7904 | [0,7796, 0,8013] |
| Random Forest | 0,0429 | **-0,0061** | [-0,164, 0,143] | **1,1050** | [0,739, 1,493] | 0,7018 | [0,6856, 0,7189] |
| XGBoost | 0,0527 | -0,2180 | [-0,382, -0,066] | 0,9115 | [0,641, 1,227] | **0,6948** | [0,6740, 0,7158] |
| CatBoost | 0,0427 | 0,1705 | [0,013, 0,330] | 1,3244 | [0,908, 1,768] | 0,7050 | [0,6902, 0,7199] |
| MLP | 0,1163 | -0,5385 | [-0,717, -0,363] | 0,1894 | [-0,002, 0,556] | 0,7623 | [0,7387, 0,7841] |
| TabNet | 0,1475 | -0,6880 | [-0,867, -0,513] | 0,0968 | [-0,096, 0,405] | 0,7884 | [0,7620, 0,8136] |

![Confusion matrix - Kịch bản C](figures/cfm_C.png)

*Hình 9. Ma trận nhầm lẫn của 6 mô hình Kịch bản C.*

### So sánh hiệu năng phân loại qua các kịch bản (A, B, C)

| Mô hình | Macro-F1 (A) | Macro-F1 (B) | Macro-F1 (C) | QWK (A) | QWK (B) | QWK (C) | AUC (A) | AUC (B) | AUC (C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0,951 | 0,806 | 0,200 | **0,990** | 0,927 | 0,047 | **1,000** | **0,977** | 0,562 |
| Random Forest | 0,886 | 0,790 | 0,275 | 0,951 | **0,930** | 0,196 | 0,993 | 0,975 | 0,582 |
| XGBoost | 0,916 | **0,810** | 0,249 | 0,962 | 0,926 | 0,162 | 0,994 | **0,977** | 0,586 |
| CatBoost | 0,902 | 0,799 | **0,282** | 0,968 | 0,928 | **0,215** | 0,996 | 0,976 | **0,609** |
| MLP | **0,960** | 0,809 | 0,234 | 0,985 | 0,921 | 0,164 | 0,999 | 0,975 | 0,607 |
| TabNet | 0,916 | 0,766 | 0,226 | 0,977 | 0,916 | 0,115 | 0,998 | 0,974 | 0,570 |

**Nhận xét:**

* **Vai trò nền tảng của cặp chỉ số TC và HDL-C (Kịch bản B):** Hai chỉ số Cholesterol toàn phần (`TC`) và `HDL-C` đóng vai trò cốt lõi trong việc định hình ranh giới phân tầng nguy cơ. Ngay cả khi loại bỏ hoàn toàn Triglycerides ở **Kịch bản B**, các mô hình vẫn duy trì được khả năng phân biệt rất cao với `Macro-F1` đạt **0,766–0,810**, `QWK` đạt **0,916–0,930** và `AUC` đạt **0,974–0,977**, chứng tỏ cặp chỉ số `TC–HDL` kết hợp thông tin lâm sàng đã nắm giữ phần lớn thông tin phân biệt giữa các nhóm rối loạn lipid.
* **Vai trò tinh chỉnh ranh giới của Triglycerides (Kịch bản A so với B):** Việc bổ sung chỉ số Triglycerides (`TG`) ở **Kịch bản A** giúp hoàn thiện bức tranh chuyển hóa lipid, đẩy `Macro-F1` lên mức **0,886–0,960**, `QWK` đạt **0,951–0,990** và `AUC` tiệm cận mức tối đa **0,993–1,000** trên tất cả các mô hình (khoảng tin cậy 95% của macro-F1 ở A và B không chồng lấn ở cả 6 mô hình, ủng hộ giả thuyết **H1**). Sự cải thiện rõ rệt này cho thấy `TG` đóng vai trò quyết định trong việc giảm nhầm lẫn giữa các phân nhóm nguy cơ kề nhau.
* **Giới hạn của dữ liệu không xâm lấn trong sàng lọc cộng đồng (Kịch bản C):** Khi loại bỏ toàn bộ ba chỉ số xét nghiệm mỡ máu (**Kịch bản C**), hiệu năng phân tầng sụt giảm mạnh về sát ngưỡng ngẫu nhiên (`Macro-F1` đạt **0,200–0,282**, `QWK` đạt **0,047–0,215**, `AUC` đạt **0,562–0,609**) so với kịch bản đầy đủ (ủng hộ giả thuyết **H2**). Mặc dù các đặc trưng nhân trắc học và thông tin lâm sàng cơ bản có chứa tín hiệu phân loại, mức độ thông tin này chưa đủ mạnh để phân tách rạch ròi 5 mức nguy cơ LDL-C. Kết quả này khẳng định xét nghiệm sinh hóa máu là yêu cầu bắt buộc trong chẩn đoán xác định, giúp tránh nguy cơ bỏ sót bệnh nhân thuộc nhóm nguy cơ cao nếu chỉ dựa vào sàng lọc không xâm lấn.
  
### 4.3 SHAP (lớp Very high, kịch bản A)

![SHAP beeswarm 6 mô hình](figures/shap_a.png)

*Hình 10. SHAP beeswarm cho lớp Very high, kịch bản A.*

* **Biến chi phối hàng đầu:** **Total cholesterol (mg/dL)** đứng vị trí số 1 tuyệt đối trên tất cả 6 mô hình. Các điểm màu đỏ/hồng (giá trị cholesterol tổng cao) kéo lệch mạnh về phía bên phải trục hoành (SHAP value dương lớn), cho thấy đây là yếu tố quyết định trực tiếp đẩy dự đoán vào lớp *Very high*.
* **Các biến hỗ trợ chính:** **HDL cholesterol** và **Triglycerides** chiếm vị trí thứ 2 và thứ 3 trên cả 6 mô hình (HDL đứng thứ 2 ở nhóm cây quyết định *Random Forest, XGBoost, CatBoost*; Triglycerides đứng thứ 2 ở *Logistic Regression, MLP, TabNet*).
  * *HDL cholesterol:* Giá trị thấp (màu xanh) đẩy SHAP value về phía dương (tăng nguy cơ), trong khi giá trị cao (màu đỏ) kéo SHAP value về phía âm (giảm nguy cơ).
  * *Triglycerides:* Giá trị cao (màu đỏ) ở *Logistic Regression, MLP, TabNet* có xu hướng kéo về phía âm nhẹ hoặc phân tán, trong khi ở *CatBoost/XGBoost* có sự tương tác phi tuyến rõ rệt với HDL.
* **Nhóm biến phụ:** Các biến còn lại như `Family income-to-poverty ratio`, `Diastolic BP`, `Age`, `Standing height`, `Pulse`, `Upper arm length` có giá trị SHAP tập trung sát mốc `0.0`, đóng góp rất ít vào quyết định của mô hình.
#### Giải thích từng ca (Logistic Regression, kịch bản A)
 
![SHAP từng ca - kịch bản A](figures/shap_cases_A.png)
 
*Hình 10b. SHAP của 3 ca dự đoán đúng (TP), 1 ca bỏ sót (FN) và 2 ca báo nhầm (FP) ở lớp Very high.*
 
Trên tập test, mô hình nhận đúng 10 ca *Very high*, bỏ sót 1 ca và báo nhầm 2 ca.
 
* **Ca đúng (TP):** Cholesterol toàn phần đóng góp lớn nhất (SHAP từ +0,81 đến +0,98). Ca có xác suất thấp nhất (LDL-C 194 mg/dL, P = 0,84) có TG cao (307 mg/dL) kéo dự đoán xuống (−0,17).
* **Ca bỏ sót (FN):** LDL-C là 191 mg/dL, P(Very high) = 0,47 nên bị xếp vào lớp *High*. TG 152 mg/dL góp phần làm giảm xác suất (−0,14).
* **Ca báo nhầm (FP):** LDL-C là 188 và 187 mg/dL, P(Very high) lần lượt là 0,71 và 0,57. TG thấp (48 và 78 mg/dL) đẩy dự đoán lên lớp *Very high* (+0,29 và +0,11).
* Cả ba ca sai đều nằm trong khoảng 3 mg/dL quanh ngưỡng 190, gợi ý rằng lỗi có thể chủ yếu xảy ra ở sát ranh giới giữa hai lớp. Do số ca rất ít, nhận xét này chỉ mang tính minh họa.

### 4.4 SHAP (lớp Very high, kịch bản B)

 ![SHAP beeswarm 6 mô hình](figures/shap_b.png)

*Hình 11. SHAP beeswarm cho lớp Very high, kịch bản B.*

* **Biến chi phối hàng đầu:** **Total cholesterol (mg/dL)** vẫn giữ vững vị trí số 1 áp đảo trên toàn bộ 6 mô hình với biên độ SHAP value dương rất lớn khi chỉ số này cao.
* **Sự dịch chuyển vai trò các biến còn lại:**
  * Trên nhóm mô hình cây (*Random Forest, XGBoost, CatBoost*): **HDL cholesterol** và **Family income-to-poverty ratio** (tỷ lệ thu nhập so với ngưỡng nghèo) nổi lên giữ vị trí top 2–3. Đặc biệt, `Family income-to-poverty ratio` cao (màu đỏ) kéo nhẹ SHAP value về phía âm (giảm nguy cơ).
  * Trên nhóm mạng nơ-ron và tuyến tính (*MLP, TabNet, Logistic Regression*): **Vigorous activity** vươn lên đứng thứ 2 (ở *MLP, TabNet*) hoặc thứ 4 (ở *Logistic Regression*). Người ít vận động (màu xanh) có xu hướng bị đẩy nhẹ về phía nguy cơ cao hơn.
* **Biên độ tác động:** Khoảng giá trị SHAP (trục X) thu hẹp lại đôi chút ở nhóm cây quyết định (ví dụ *XGBoost* giảm từ mức tối đa ~8 ở kịch bản A xuống ~4–5 ở kịch bản B; *CatBoost* giảm từ >10 xuống ~5–7), cho thấy sự thiếu vắng `Triglycerides` làm giảm nhẹ độ tự tin/biên độ tách lớp của mô hình.

### 4.5 SHAP (lớp Very high, kịch bản C)

![SHAP beeswarm 6 mô hình](figures/shap_c.png)

*Hình 12. SHAP beeswarm cho lớp Very high, kịch bản C.*

* **Mất đi biến "át chủ bài":** Không còn bất kỳ biến nào tạo ra sự phân tách cực đoan như `Total cholesterol` ở kịch bản A và B. Biên độ giá trị SHAP trên trục X co hẹp đáng kể trên tất cả các mô hình (chỉ dao động quanh `[-0.2, 0.2]` ở *Logistic Regression, Random Forest, MLP, TabNet*, và `[-2, 1]` ở *XGBoost, CatBoost*).
* **Sự phân tán đóng góp:** Các biến san sẻ mức độ quan trọng cho nhau thay vì dồn vào 1–2 biến chính:
  * **Age (years):** Trở thành biến quan trọng nhất hoặc nhì trên hầu hết các mô hình (*XGBoost, CatBoost, MLP, Random Forest, TabNet*). Tuổi càng cao (màu đỏ) càng đẩy SHAP value về phía dương.
  * **Nhóm nhân trắc học (`Upper arm length`, `Upper leg length`, `Standing height`):** Đóng vai trò nổi bật bất ngờ ở *Logistic Regression* (`Upper arm length` đứng top 1) và *TabNet* (`Standing height` đứng top 1). Chiều dài chi trên/chi dưới ngắn hơn (màu xanh) hoặc cao hơn tạo ra sự phân tách hai chiều.
  * **Nhóm kinh tế - xã hội & lối sống (`Education level`, `Family income-to-poverty ratio`, `Sleep hours`, `Vigorous activity`):** Đóng góp đều đặn ở nhóm trung tâm bảng xếp hạng, đặc biệt rõ ở *Random Forest, XGBoost* và *CatBoost*.

## 5. Kiểm định thống kê (McNemar + Holm) và Phân tích độ nhạy (Sensitivity Analysis)

### 5.1 Kiểm định McNemar hiệu chỉnh Holm

Kiểm định McNemar hiệu chỉnh Holm (mức ý nghĩa $\alpha = 0.05$) được dùng để xác định sự khác biệt về độ chính xác giữa các cặp mô hình có thực sự mang ý nghĩa thống kê hay chỉ do ngẫu nhiên trên tập kiểm thử.

#### Kịch bản A

| Mô hình A | Mô hình B | A đúng B sai | A sai B đúng | p | p_Holm | Có ý nghĩa (p_Holm < 0.05)? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Random Forest | 57 | 6 | 0.0000 | 0.0000 | True |
| Logistic Regression | XGBoost | 40 | 4 | 0.0000 | 0.0000 | True |
| Logistic Regression | CatBoost | 32 | 3 | 0.0000 | 0.0000 | True |
| Logistic Regression | MLP | 10 | 4 | 0.1796 | 0.4055 | False |
| Logistic Regression | TabNet | 26 | 8 | 0.0029 | 0.0205 | True |
| Random Forest | XGBoost | 12 | 27 | 0.0237 | 0.1185 | False |
| Random Forest | CatBoost | 10 | 32 | 0.0009 | 0.0075 | True |
| Random Forest | MLP | 7 | 52 | 0.0000 | 0.0000 | True |
| Random Forest | TabNet | 12 | 45 | 0.0000 | 0.0001 | True |
| XGBoost | CatBoost | 10 | 17 | 0.2478 | 0.4055 | False |
| XGBoost | MLP | 4 | 34 | 0.0000 | 0.0000 | True |
| XGBoost | TabNet | 17 | 35 | 0.0175 | 0.1052 | False |
| CatBoost | MLP | 3 | 26 | 0.0000 | 0.0001 | True |
| CatBoost | TabNet | 17 | 28 | 0.1352 | 0.4055 | False |
| MLP | TabNet | 22 | 10 | 0.0501 | 0.2004 | False |

**Nhận xét kịch bản A:**
* **Nhóm mô hình tuyến tính và mạng nơ-ron (Logistic Regression, MLP) chiếm ưu thế rõ rệt:** Do có đầy đủ bộ lipid (đặc biệt là `Total cholesterol`, `HDL` và `Triglycerides`), mối quan hệ với LDL-C gần như tuyến tính. Do đó, *Logistic Regression* vượt trội có ý nghĩa thống kê trước toàn bộ nhóm mô hình cây (*Random Forest*, *XGBoost*, *CatBoost*) và *TabNet* ($p_{\text{Holm}} \le 0.0205$). *MLP* cũng thắng rõ rệt *Random Forest*, *XGBoost* và *CatBoost* ($p_{\text{Holm}} \le 0.0001$).
* **Không có sự khác biệt thống kê giữa Logistic Regression và MLP** ($p_{\text{Holm}} = 0.4055$), cho thấy ở kịch bản A một mô hình tuyến tính đơn giản đã đủ khai thác gần hết tín hiệu dữ liệu.
* **Trong nội bộ nhóm cây quyết định:** *Random Forest* yếu thế hơn rõ rệt so với *CatBoost* ($p_{\text{Holm}} = 0.0075$), *MLP* và *TabNet*, còn giữa *XGBoost* và *CatBoost* không có chênh lệch đáng kể ($p_{\text{Holm}} = 0.4055$).

#### Kịch bản B

| Mô hình A | Mô hình B | A đúng B sai | A sai B đúng | p | p_Holm | Có ý nghĩa (p_Holm < 0.05)? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Random Forest | 22 | 24 | 0.8830 | 1.0000 | False |
| Logistic Regression | XGBoost | 24 | 21 | 0.7660 | 1.0000 | False |
| Logistic Regression | CatBoost | 19 | 16 | 0.7359 | 1.0000 | False |
| Logistic Regression | MLP | 35 | 24 | 0.1925 | 1.0000 | False |
| Logistic Regression | TabNet | 40 | 24 | 0.0599 | 0.8392 | False |
| Random Forest | XGBoost | 18 | 13 | 0.4731 | 1.0000 | False |
| Random Forest | CatBoost | 24 | 19 | 0.5424 | 1.0000 | False |
| Random Forest | MLP | 38 | 25 | 0.1299 | 1.0000 | False |
| Random Forest | TabNet | 45 | 27 | 0.0444 | 0.6656 | False |
| XGBoost | CatBoost | 13 | 13 | 1.0000 | 1.0000 | False |
| XGBoost | MLP | 35 | 27 | 0.3742 | 1.0000 | False |
| XGBoost | TabNet | 37 | 24 | 0.1237 | 1.0000 | False |
| CatBoost | MLP | 32 | 24 | 0.3497 | 1.0000 | False |
| CatBoost | TabNet | 35 | 22 | 0.1112 | 1.0000 | False |
| MLP | TabNet | 37 | 32 | 0.6305 | 1.0000 | False |

**Nhận xét kịch bản B:**
* **Không có bất kỳ cặp mô hình nào khác biệt có ý nghĩa thống kê** (tất cả 15 cặp đều có $p_{\text{Holm}} \ge 0.6656$).
* **Ý nghĩa thực tiễn:** Khi loại bỏ `Triglycerides`, lợi thế tuyến tính tuyệt đối của *Logistic Regression* và *MLP* biến mất. Mọi kiến trúc mô hình đều đạt mức hiệu năng tương đương nhau vì tín hiệu còn lại chủ yếu dồn vào `Total cholesterol` và `HDL cholesterol`. (Cặp *Random Forest* vs *TabNet* có $p = 0.0444$ nhưng sau hiệu chỉnh Holm tăng lên $0.6656$ nên không đủ bằng chứng kết luận).

#### Kịch bản C

| Mô hình A | Mô hình B | A đúng B sai | A sai B đúng | p | p_Holm | Có ý nghĩa (p_Holm < 0.05)? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | Random Forest | 68 | 152 | 0.0000 | 0.0000 | True |
| Logistic Regression | XGBoost | 63 | 158 | 0.0000 | 0.0000 | True |
| Logistic Regression | CatBoost | 54 | 142 | 0.0000 | 0.0000 | True |
| Logistic Regression | MLP | 69 | 108 | 0.0042 | 0.0249 | True |
| Logistic Regression | TabNet | 91 | 121 | 0.0461 | 0.2307 | False |
| Random Forest | XGBoost | 54 | 65 | 0.3594 | 1.0000 | False |
| Random Forest | CatBoost | 54 | 58 | 0.7770 | 1.0000 | False |
| Random Forest | MLP | 105 | 60 | 0.0006 | 0.0040 | True |
| Random Forest | TabNet | 117 | 63 | 0.0001 | 0.0006 | True |
| XGBoost | CatBoost | 64 | 57 | 0.5856 | 1.0000 | False |
| XGBoost | MLP | 115 | 59 | 0.0000 | 0.0002 | True |
| XGBoost | TabNet | 127 | 62 | 0.0000 | 0.0000 | True |
| CatBoost | MLP | 90 | 41 | 0.0000 | 0.0002 | True |
| CatBoost | TabNet | 106 | 48 | 0.0000 | 0.0000 | True |
| MLP | TabNet | 84 | 75 | 0.5259 | 1.0000 | False |

**Nhận xét kịch bản C:**
* **Cục diện đảo chiều hoàn toàn — nhóm mô hình cây quyết định thống trị:** Khi mất toàn bộ các xét nghiệm lipid máu, *Random Forest*, *XGBoost* và *CatBoost* đều vượt trội có ý nghĩa thống kê trước *Logistic Regression* ($p_{\text{Holm}} < 0.0001$), *MLP* ($p_{\text{Holm}} \le 0.0040$) và *TabNet* ($p_{\text{Holm}} \le 0.0006$).
* **Tương đồng nội bộ trong từng nhóm:** Giữa 3 mô hình cây (*RF, XGBoost, CatBoost*) không có sự khác biệt thống kê ($p_{\text{Holm}} \ge 1.0000$). Tương tự, giữa 2 mô hình mạng nơ-ron (*MLP* và *TabNet*) cũng không có chênh lệch đáng kể ($p_{\text{Holm}} = 1.0000$). Điều này cho thấy với dữ liệu bảng phi lipid có tín hiệu yếu và quan hệ phi tuyến phức tạp, mô hình cây tổng hợp (ensemble trees) ổn định và hiệu quả hơn hẳn mạng nơ-ron hay hồi quy tuyến tính.

---

### 5.2 Phân tích độ nhạy (Sensitivity Analysis: Robustness of Scenarios A and C)

Các phân tích dưới đây dùng siêu tham số mặc định, nên chỉ so sánh trong nội bộ từng phân tích, không so trực tiếp với bảng kết quả ở Mục 4.

| Phân tích (thay đổi so với tham chiếu) | Kịch bản A macro-F1 (RF / XGB) | Kịch bản C macro-F1 (RF / XGB) | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Tham chiếu:** pipeline mặc định, SMOTE, 5 lớp | 0.8389 / 0.9262 | 0.2372 / 0.2184 | Mốc cơ sở cho mọi dòng bên dưới |
| **Gộp lớp High + Very high** (4 lớp) | 0.8516 / 0.9354 | 0.3035 / 0.2792 | Cải thiện nhẹ; kịch bản C vẫn gần mức ngẫu nhiên 4 lớp |
| **Không xử lý mất cân bằng lớp** | 0.7612 / 0.8930 | 0.2012 / 0.1994 | SMOTE giúp tăng +0.03 đến +0.08 ở kịch bản A, không tác dụng rõ ở kịch bản C |
| **class_weight='balanced'** (chỉ RF) | 0.8292 / — | 0.1938 / — | Tương đương SMOTE ở A, kém hơn ở C |
| **Hồi quy LDL-C, sau đó áp ngưỡng ATP III** (Ridge / RF regressor) | 0.9826 / 0.9169 | 0.1637 / 0.2065 | Ridge cao hơn RF và XGBoost tham chiếu ở A, không hiệu quả ở C |
| **Thêm khối sinh hóa BIOPRO** (+15 đặc trưng) | 0.8465 / 0.8786 | 0.2360 / 0.2424 | Cải thiện không đáng kể; XGBoost giảm ở A |
| **Loại bỏ từng bước chọn lọc đặc trưng (RF):** no corr / no VIF / no kbest / no embedded | 0.8042 / 0.8389 / 0.8026 / 0.8006 | 0.2083 / 0.2372 / 0.2474 / 0.2222 | Macro-F1 ở A giảm 0.035–0.038 khi bỏ corr, kbest hoặc embedded; các thay đổi ở C nằm trong biên độ nhiễu |

**Diễn giải kết quả phân tích độ nhạy:**
* **Gộp lớp (4 lớp):** Việc gộp hai lớp hiếm nhất (`High` và `Very high`) giúp macro-F1 tăng nhẹ ở cả A (RF: +0.0127, XGB: +0.0092) và C (RF: +0.0663, XGB: +0.0608). Tuy nhiên, điểm của kịch bản C (0.2792–0.3035) vẫn chỉ nhỉnh hơn mức đoán ngẫu nhiên của bài toán 4 lớp (0.25), khẳng định nút thắt của kịch bản C nằm ở việc *thiếu thông tin dự báo* chứ không chỉ do chia nhiều lớp hay mất cân bằng.
* **Chiến lược xử lý mất cân bằng lớp:** Ở kịch bản A, dùng **SMOTE** mang lại lợi ích rõ rệt (+0.0777 với RF và +0.0332 với XGB so với không xử lý) và nhỉnh hơn nhẹ so với `class_weight='balanced'` (RF: 0.8389 vs 0.8292). Ngược lại, ở kịch bản C cả SMOTE lẫn `class_weight` (0.1938) đều không tạo ra đột phá vì không gian đặc trưng phi lipid không tách biệt tốt các lớp.
* **Hướng tiếp cận hồi quy rồi áp ngưỡng (Regression-then-threshold):** Đạt kết quả rất ấn tượng ở kịch bản A, đặc biệt với **Ridge** (0.9826 — cao hơn các bộ phân loại trong cùng phân tích, có thể do khai thác trực tiếp bản chất tuyến tính của công thức Friedewald) và RF regressor (0.9169). Tuy nhiên ở kịch bản C, hướng này còn kém hơn phân loại trực tiếp (Ridge tụt xuống 0.1637, RF regressor còn 0.2065).
* **Bổ sung thêm 15 chỉ số sinh hóa máu (`BIOPRO`):** Không giúp cải thiện đáng kể hiệu năng chung. Ở kịch bản A, RF chỉ tăng rất nhẹ (+0.0076) trong khi XGBoost lại giảm mạnh (từ 0.9262 xuống 0.8786, tức -0.0476) do nhiễu chiều dữ liệu; ở kịch bản C, RF gần như giữ nguyên (0.2360) và XGBoost chỉ tăng nhẹ (+0.0240). Điều này cho thấy các chỉ số sinh hóa ngoài lipid chứa lượng tín hiệu bổ sung rất hạn chế đối với phân tầng LDL-C.
* **Tác động của từng bước chọn lọc đặc trưng (RF):** Ở kịch bản A, cả ba bước `corr`, `kbest` và `embedded` đều chứng minh được vai trò quan trọng khi loại bỏ bất kỳ bước nào cũng làm macro-F1 giảm khoảng 0.035–0.038 (lần lượt xuống 0.8042, 0.8026 và 0.8006), còn bỏ `VIF` không làm thay đổi kết quả (0.8389). Ở kịch bản C, các biến động đều rất nhỏ (0.2083–0.2474, nằm trong biên độ nhiễu). Kết quả này ủng hộ việc giữ nguyên pipeline mặc định.
## 6. Tự đánh giá theo bộ tiêu chuẩn FAIR, TRIPOD+AI và PROBAST+AI

## A.1 Quản trị dữ liệu theo chuẩn FAIR và Bảng mô tả dữ liệu tóm tắt

Dữ liệu và mã nguồn của nghiên cứu này được tự đánh giá theo các nguyên tắc **FAIR** (*Findable* – Có thể tìm thấy, *Accessible* – Có thể truy cập, *Interoperable* – Có khả năng tương tác, *Reusable* – Có thể tái sử dụng). Toàn bộ các bảng dữ liệu nguồn được thu thập từ bộ dữ liệu công khai **CDC NHANES 2021–2023** (hậu tố chu kỳ `_L`), tải trực tiếp từ cổng dữ liệu của CDC/NCHS (`wwwn.cdc.gov`) trong khoảng thời gian từ ngày 29/09/2026 đến ngày 03/10/2026.

### Bảng A.1. Tóm tắt bằng chứng tuân thủ nguyên tắc FAIR cho bộ dữ liệu NHANES 2021–2023

| Thành phần | NHANES 2021–2023 (Phân mẫu nhịn ăn, $n = 3,115$) |
| :--- | :--- |
| **F (Findable — Có thể tìm thấy)** | Công bố công khai bởi NCHS/CDC (các tệp chu kỳ `_L`: `DEMO_L`, `BMX_L`, `TRIGLY_L`, `TCHOL_L`, `HDL_L`, `SMQ_L`, `PAQ_L`, `SLQ_L`, `BIOPRO_L`, `BPXO_L`); mã băm SHA-256 của toàn bộ 10 tệp gốc `.xpt` (`data/CHECKSUMS.txt`) được lưu trữ cùng kho mã nguồn; nhật ký tải dữ liệu (`data/raw/download_log.txt`) và từ điển dữ liệu mô tả 62 biến đầu vào (`data/data_dictionary.md`) được tạo tự động khi chạy `download_data.py` và `make_data_dictionary.py`. |
| **A (Accessible — Có thể truy cập)** | Dữ liệu công khai mở phục vụ nghiên cứu y tế theo điều khoản sử dụng dữ liệu của NCHS/CDC; không sử dụng biến hạn chế truy cập và nghiêm cấm mọi nỗ lực tái định danh người tham gia khảo sát. |
| **I (Interoperable — Khả năng tương tác)** | Ghép nối qua mã định danh công khai duy nhất của người tham gia (`SEQN`); chuẩn hóa đơn vị đo lường (mg/dL, mmHg, $\text{kg/m}^2$, phút/ngày) và mã hóa biến mục tiêu 5 phân mức thứ tự theo chuẩn NCEP ATP III (từ 0 đến 4). |
| **R (Reusable — Có thể tái sử dụng)** | Hệ thống script tất định khép kín (`download_data.py`, `make_checksums.py`, `data_audit.py`, `ldl_common.py`, `run_analysis.py`) tái lập toàn bộ quá trình tải dữ liệu, kiểm toán tính toàn vẹn, tiền xử lý, huấn luyện mô hình tách biệt theo fold và đánh giá thống kê. |
| **Phiên bản & Mã băm (Checksum)** | Đã xác thực 10 tệp gốc `.xpt` thuộc chu kỳ 2021–2023; các chuỗi băm SHA-256 được ghi nhận tại `data/CHECKSUMS.txt` ngay tại thời điểm tải. Kho mã nguồn sẽ được công bố công khai sau khi bài báo được chấp nhận. |

### Bảng A.2. Mã băm SHA-256 kiểm tra tính toàn vẹn của các tệp nguồn NHANES 2021–2023 (`data/CHECKSUMS.txt`)

| Tên tệp dữ liệu (`.xpt`) | Nhóm biến khảo sát | Mã băm SHA-256 |
| :--- | :--- | :--- |
| `BIOPRO_L.xpt` | Sinh hóa máu chuẩn | `912b345aad6b71d53a3bc299a7f3bb0d5530e9fa5b6e76d2d00103979861a476` |
| `BMX_L.xpt` | Chỉ số nhân trắc học (BMI, chiều cao, cân nặng) | `44440c416d9ad709e8b1708a5975378ab4d5b18edc39eb5015c2ae7186500170` |
| `BPXO_L.xpt` | Huyết áp dao động ký & nhịp tim | `189aa9bed689d2c69cf8d780b01de85073276fea5694dd52cdf696229f9054a6` |
| `DEMO_L.xpt` | Nhân khẩu học | ca4374a158b493b8b0163e1388da21d57a18d1b9cecff2aa4e2fa2bec494fe23 |
| `HDL_L.xpt` | Cholesterol HDL (`LBDHDD`) | `c1bb43df5ca366f470b411c043f4aee7ae6552a7f4bca1178bc87b24fb9a7300` |
| `PAQ_L.xpt` | Hoạt động thể chất & thời gian tĩnh tại | `de34acfed4523f10f52bea06e64ed33c8db973cb38d3539eeceb2b68039248c8` |
| `SLQ_L.xpt` | Rối loạn & thời lượng giấc ngủ | `918c3258b2f466ac1cae55ea45330c736dbdc573ee4dc72306e3d2b222764741` |
| `SMQ_L.xpt` | Tình trạng hút thuốc lá | abbefebfa5585b1e19c079fa14be20c113a4649318070197214b258d05b93c50 |
| `TCHOL_L.xpt` | Cholesterol toàn phần (`LBXTC`) | `5c3312e555bb0706fd97cbd63fcbc9e78f00bda8d2d149732d9dd368169b25d3` |
| `TRIGLY_L.xpt` | Trọng số mẫu nhịn ăn (`WTSAF`) & Triglyceride & biến mục tiêu LDL-C (`LBDLDL`) | `77679864c33b98d9b6db528f3a0ac0a15ea34bde9731c04d23bc9801277975f4` |

### Bảng A.3. Bảng mô tả dữ liệu tóm tắt (Condensed Dataset Datasheet)

| Hạng mục | Chi tiết |
| :--- | :--- |
| **Mục tiêu (Motivation)** | Xây dựng và đối sánh quy trình học máy không rò rỉ dữ liệu cho bài toán phân tầng nguy cơ tim mạch 5 mức theo LDL-C xuyên suốt các kịch bản giảm dần đặc trưng lâm sàng (**Kịch bản A–C**). |
| **Cấu trúc mẫu (Composition)** | $N = 3,115$ người tham gia trưởng thành nhịn ăn ($\ge 18$ tuổi, có chỉ số `LBDLDL` hợp lệ và BMI nằm trong khoảng $10\text{–}90\text{ kg/m}^2$, được lọc từ 3,996 đối tượng thuộc phân mẫu nhịn ăn buổi sáng trong tệp `TRIGLY_L`; các mã phản hồi đặc biệt như từ chối/không biết `7, 9, 777, 999, 7777, 9999` được mã hóa lại thành `NaN`) tổng hợp từ 10 mô-đun NHANES; gồm **62 biến dự báo ứng viên** (4 chỉ số lipid và 58 biến phi lipid). |
| **Thu thập dữ liệu (Collection)** | Khảo sát cắt ngang đại diện cấp quốc gia do NCHS/CDC thực hiện tại Hoa Kỳ (giai đoạn 2021–2023) theo quy trình chuẩn hóa tại Trung tâm Khám lưu động (MEC) và xét nghiệm phòng thí nghiệm. |
| **Mục đích khuyến nghị** | Nghiên cứu học thuật về phân tầng nguy cơ lâm sàng, đối sánh hiệu năng khi loại trừ dần đặc trưng (feature-ablation) và kiểm toán phương pháp chống rò rỉ dữ liệu. |
| **Hạn chế (Limitations)** | Thiết kế cắt ngang đơn quần thể, chưa có kiểm chứng độc lập bên ngoài (bao gồm việc chưa có dữ liệu trên quần thể người Việt Nam); mất cân bằng lớp nghiêm trọng với phân nhóm LDL-C *Very high* rất nhỏ ($n = 55$ tổng thể; chiếm **1.77%**, và $n = 11$ trong tập kiểm tra), dẫn đến khoảng tin cậy rộng hơn ở các phân tầng cực trị; giá trị mục tiêu được tính từ TC, HDL-C và TG theo công thức Friedewald thay vì định lượng trực tiếp bằng phương pháp siêu ly tâm. |
| **Bảo mật & Đạo đức** | Dữ liệu công khai đã được ẩn danh hoàn toàn, chỉ giữ lại mã định danh ngẫu nhiên `SEQN`; không lưu trữ hay xử lý họ tên, tọa độ địa lý hoặc thông tin liên hệ cá nhân. |

---

## 6.2 TRIPOD+AI — Bảng kiểm báo cáo 27 mục

Do nghiên cứu này phát triển và kiểm định nội bộ các mô hình dự báo có giám sát cho bài toán phân tầng nguy cơ lâm sàng đa lớp, bộ tiêu chuẩn **TRIPOD+AI** (27 mục; D = phát triển mô hình, E = đánh giá mô hình) là khung chuẩn báo cáo phù hợp thay vì các hướng dẫn độ chính xác chẩn đoán (STARD-AI) hay triển khai lâm sàng giai đoạn sớm (DECIDE-AI). Bảng A.4 đối chiếu từng mục của TRIPOD+AI với các phần tương ứng trong bài báo theo 4 mức trạng thái **R**, **P**, **M** và **NA** (giải thích bên dưới).

### Bảng A.4. Đối chiếu mức độ tuân thủ TRIPOD+AI (27 mục)

Bộ tiêu chuẩn **TRIPOD+AI (27 mục chính)** quy định chuẩn báo cáo minh bạch cho nghiên cứu phát triển và kiểm định mô hình dự báo lâm sàng, áp dụng trực tiếp cho bài toán phân tầng 5 mức nguy cơ LDL-C của nhóm. Ký hiệu trạng thái: **R** = Đã báo cáo đầy đủ (*Reported*); **P** = Báo cáo một phần (*Partially reported*); **M** = Chưa có (*Missing*); **NA** = Không áp dụng (*Not applicable*).

| Mục | Chủ đề kiểm tra | Trạng thái | Bằng chứng / Vị trí trong báo cáo Git |
| :--- | :--- | :---: | :--- |
| **1** | Tiêu đề / nhận diện nghiên cứu | **R** | Tiêu đề nêu rõ bài toán phân loại mức LDL-C bằng học máy, nhóm biến không xâm lấn và nguồn dữ liệu (NHANES 2021–2023). |
| **2** | Tóm tắt (Abstract) | **P** | Phần mở đầu nêu mục tiêu, bộ dữ liệu ($N = 3,115$) và tính tái lập (`seed 42`); chưa trình bày theo cấu trúc tóm tắt 13 mục. |
| **3** | Bối cảnh y tế | **R** | Bối cảnh bệnh tim mạch ASCVD, phân tầng NCEP ATP III và tổng quan 13 nghiên cứu (khoảng trống G1–G4) nêu tại Mục 1. |
| **4** | Mục tiêu nghiên cứu | **R** | Đối sánh 6 mô hình qua 3 kịch bản (A–C) và kiểm định 2 giả thuyết H1, H2 về đóng góp từng nhóm biến (Mục 1). |
| **5** | Nguồn dữ liệu | **R** | Bộ dữ liệu công khai CDC NHANES 2021–2023 (10 tệp `.xpt` chu kỳ `_L`, xác thực SHA-256) ghi nhận tại Mục 2 & Mục 6 (Bảng A.1–A.2). |
| **6** | Đối tượng / tiêu chí chọn mẫu | **R** | Người trưởng thành nhịn ăn ($\ge 18$ tuổi, có LDL-C hợp lệ, BMI $10\text{–}90\text{ kg/m}^2$; lọc $3,996 \rightarrow 3,115$) tại Mục 2 & Bảng A.3. |
| **7** | Tiền xử lý dữ liệu | **R** | Mã hóa giá trị từ chối/không biết thành `NaN`, kiểm toán cột và chạy bộ test `test_pipeline` (Mục 2, Mục 3 & Mục 5). |
| **8** | Nguồn gốc / đo lường dữ liệu | **R** | Xét nghiệm chuẩn hóa của CDC; `LBDLDL` được tính từ TC, HDL-C và TG theo công thức Friedewald (nêu tại Mục 6 & Mục 7). |
| **9** | Định nghĩa biến kết cục | **R** | Phân loại 5 mức nguy cơ LDL-C theo ngưỡng lâm sàng NCEP ATP III tại thời điểm khám (Mục 1 & Mục 2). |
| **10** | Biến đầu vào | **R** | 62 biến (4 lipid + 58 không xâm lấn) phân chia thành Kịch bản A (62), B (60) và C (58) tại Mục 2 & Mục 3. |
| **11** | Cỡ mẫu / lực mẫu | **P** | Cố định theo phân mẫu nhịn ăn NHANES ($N = 3,115$; $n = 11$ ca *Very high* tập test); chưa tính lực mẫu tiên nghiệm (Mục 2, Mục 7). |
| **12** | Xử lý dữ liệu khuyết thiếu | **R** | Loại biến thiếu $\ge 40\%$ (bỏ 18 biến); điền khuyết `KNNImputer` ($k = 5$) khép kín trong từng fold (Mục 3). |
| **13** | Phương pháp phân tích & mô hình | **R** | `ImbPipeline` (chuẩn hóa, KNN, $\lvert r \rvert>0,85$, $\text{VIF}>10$, chọn lọc 2 tầng, SMOTE thích ứng) cho 6 mô hình tại Mục 3. |
| **14** | Chiến lược kiểm định | **R** | Chia phân tầng 80/20 theo cá nhân (`SEQN`: $2,492$ train / $623$ test, `seed 42`) + CV phân tầng trên train + 100-permutation test (Mục 3 & Mục 5). |
| **15** | Thước đo hiệu năng | **R** | Accuracy, macro-F1, Balanced acc, QWK, Recall/F1 (VH), AUC OvR, Brier, ECE, Slope/CITL, McNemar–Holm (Mục 3 & Mục 4.1–4.2). |
| **16** | Phát triển mô hình / siêu tham số | **R** | Tinh chỉnh siêu tham số và công bố danh sách biến được chọn cuối cùng (9 biến ở A/B, 10 biến ở C) tại Mục 3. |
| **17** | Cập nhật / hiệu chỉnh mô hình | **P** | Đã đánh giá độ hiệu chuẩn xác suất (đường cong calibration, ECE, Intercept, Slope, Brier) ở Mục 4.1–4.2; chưa tái hiệu chuẩn hậu nghiệm. |
| **18** | Khoa học mở / mã nguồn & dữ liệu | **R** | Mã nguồn tái lập (`src/`), mã băm SHA-256 (`data/CHECKSUMS.txt`) và hướng dẫn tại `README.md` (Phần mở đầu & Mục 6). |
| **19** | Tham gia của bệnh nhân / cộng đồng | **M** | Nghiên cứu thứ cấp trên dữ liệu khảo sát công khai NHANES; không có sự tham gia trực tiếp của bệnh nhân hay cộng đồng. |
| **20** | Lưu đồ đối tượng tham gia | **R** | Quy trình lọc mẫu ($3,996 \rightarrow 3,115$), tỷ lệ 5 lớp (43,15% đến 1,77%) và chia tập train/test nêu tại Mục 2 & Mục 3. |
| **21** | Đặc điểm mẫu & biến đầu vào | **P** | Báo cáo phân bố lớp, kiểm toán biến thiếu và tầm quan trọng đặc trưng (Mục 2–4); chưa kèm bảng thống kê mô tả nhân khẩu học nền. |
| **22** | Kết quả phát triển mô hình | **R** | Kết quả CV macro-F1, CV QWK và xếp hạng đóng góp đặc trưng của 6 mô hình được báo cáo tại Mục 3 & Mục 4.1–4.2. |
| **23** | Kết quả hiệu năng mô hình | **R** | Hiệu năng tập test kèm 95% CI (2.000 bootstrap), hiệu chuẩn, SHAP và kiểm tra rò rỉ SMOTE/hoán vị nhãn tại Mục 4 (4.1–4.3) & Mục 5. |
| **24** | Tính không đồng nhất / dưới nhóm | **M** | Chưa tách bảng hiệu năng theo phân nhóm nhân khẩu học hoặc trọng số `WTSAF`; đề xuất ở hướng phát triển (Mục 1 G1 & Mục 7). |
| **25** | Diễn giải kết quả & hạn chế | **R** | Phân tích vai trò TC/HDL/TG, giới hạn dữ liệu không xâm lấn, cỡ mẫu *Very high* nhỏ ($n = 11$) tại Mục 4.2 & Mục 7. |
| **26** | Ý nghĩa & khả năng khái quát hóa | **P** | Khẳng định ranh giới sàng lọc và xét nghiệm xác định; cần kiểm định ngoại suy đa chu kỳ và dữ liệu đo trực tiếp $\beta$-quantification (Mục 7). |
| **27** | Tính khả dụng / triển khai | **P** | Dừng ở mức đối sánh thuật toán nghiên cứu; chưa xây dựng giao diện lâm sàng hoặc kiểm thử triển khai thực tế (Mục 7). |

---

## 6.3 PROBAST+AI — Đánh giá nguy cơ sai lệch và tính ứng dụng

Nguy cơ sai lệch (*risk of bias*) và tính ứng dụng (*applicability*) được tự đánh giá bằng công cụ **PROBAST+AI** trên 4 miền, sử dụng các mã tín hiệu tiêu chuẩn: **Y** (*Có*), **PY** (*Có thể có*), **PN** (*Có thể không*), **N** (*Không*) và **NI** (*Không có thông tin*).

### Bảng A.5. Đánh giá nguy cơ sai lệch PROBAST+AI trên 4 miền

| Miền đánh giá | Phát hiện đánh giá chính | Kết luận mức độ rủi ro |
| :--- | :--- | :--- |
| **1. Đối tượng tham gia & Nguồn dữ liệu** | Xác định rõ ràng phân mẫu người trưởng thành nhịn ăn NHANES 2021–2023 ($n = 3,115$) với việc chia tách dữ liệu ở cấp độ cá nhân duy nhất `SEQN` (**Y**). Tuy nhiên, thiết kế khảo sát cắt ngang đơn quần thể tại Hoa Kỳ chưa có kiểm chứng ngoại suy làm hạn chế khả năng khái quát hóa sang các quần thể khác (Mục 7). | **Nguy cơ sai lệch thấp**; Lo ngại mức trung bình về tính ứng dụng |
| **2. Biến dự báo (Predictors)** | Toàn bộ 62 biến dự báo ứng viên được đo lường theo quy trình chuẩn hóa của CDC trước hoặc cùng thời điểm lấy mẫu máu (**Y**). Các bước chuẩn hóa, điền khuyết KNN, lọc tương quan/VIF và chọn lọc đặc trưng hai tầng (`SelectKBest` + `SelectFromModel`) được khớp hoàn toàn bên trong các fold huấn luyện (**Y**). | **Nguy cơ sai lệch thấp** |
| **3. Biến kết cục (Outcome)** | Các phân tầng kết cục tuân thủ ngưỡng lâm sàng chuẩn NCEP ATP III ($<100$, $100\text{–}129$, $130\text{–}159$, $160\text{–}189$, $\ge 190\text{ mg/dL}$) (**Y**). Tuy nhiên, giá trị `LBDLDL` được tính từ TC, HDL-C và TG theo công thức Friedewald thay vì đo trực tiếp bằng siêu ly tâm, do đó nghiên cứu đánh giá song song trên **3 kịch bản A, B và C** (**PY**). | **Nguy cơ sai lệch thấp – trung bình** |
| **4. Phân tích dữ liệu (Analysis)** | Tập kiểm tra giữ lại 20% phân tầng chỉ được sử dụng một lần duy nhất; siêu tham số tinh chỉnh qua 3-fold Stratified CV; thực hiện 2,000 lần lặp bootstrap 95% CI, kiểm định Exact McNemar–Holm và kiểm định hoán vị nhãn (`macro-F1 = 0.237` so với phân phối rỗng $0.197 \pm 0.013$, $p = 0.02$); có 8 bài kiểm thử đơn vị tự động ngăn chặn rò rỉ dữ liệu (**Y**). Tuy nhiên, phân tầng nguy cơ *Very high* chỉ có $n = 11$ ca kiểm tra, chưa tính cỡ mẫu tiên nghiệm và chưa thực hiện phân tích đường cong quyết định (**PN**). | **Nguy cơ sai lệch thấp – trung bình** *(Thấp về kiểm soát rò rỉ dữ liệu)* |

Nhìn chung, nguy cơ sai lệch phân tích ở mức **Thấp – Trung bình**: các cơ chế bảo vệ tự động của quy trình và việc đóng gói khép kín trong `ImbPipeline` đã loại bỏ hoàn toàn hiện tượng rò rỉ dữ liệu, trong khi các hạn chế còn lại bắt nguồn từ cấu trúc bộ dữ liệu — cụ thể là cỡ mẫu nhỏ ở phân tầng nguy cơ cực trị ($n = 11$ trong tập test) và việc thiếu kiểm định trên quần thể độc lập bên ngoài.

### Bảng A.6. Kiểm toán các lỗi phương pháp luận phổ biến

| Lỗi phương pháp luận phổ biến | Trạng thái trong nghiên cứu hiện tại |
| :--- | :--- |
| **Rò rỉ dữ liệu do tiền xử lý / SMOTE / chọn đặc trưng trước khi chia tập** | **Đã ngăn chặn.** Được xác minh qua 8 bài kiểm thử đơn vị tự động và `ImbPipeline`; thực nghiệm cố tình áp dụng SMOTE trước khi chia tập với mô hình RF xác nhận mức tăng ảo của hiệu năng (`macro-F1` tăng vọt từ $0.24 \rightarrow 0.78$ ở Kịch bản C), trong khi việc chọn đặc trưng trước khi chia tập không làm tăng chỉ số này ($0.20$). |
| **Chia dữ liệu theo dòng thay vì chia theo cá nhân người tham gia** | **Đã ngăn chặn.** Mỗi người tham gia (`SEQN`) chỉ xuất hiện một lần duy nhất; tỷ lệ chia phân tầng 80/20 ($n = 2,492$ train / $n = 623$ test) được áp đặt nghiêm ngặt ở cấp độ cá nhân. |
| **Sử dụng biến dự báo hậu nghiệm / thông tin tương lai** | **Đã ngăn chặn.** Toàn bộ biến dự báo đều xuất phát từ cùng một chu kỳ khám ban đầu; bộ lọc cột tự động loại bỏ hoàn toàn các biến suy xuất từ LDL-C. |
| **Chồng lấn toán học giữa biến mục tiêu và biến dự báo** | **Đã kiểm soát qua phân tích loại trừ.** Được tách bạch rõ ràng thông qua việc đánh giá 3 kịch bản loại trừ đặc trưng lũy tiến (**Kịch bản A–C**) và đối sánh khả năng phân tách tuyến tính bằng hồi quy Ridge. |
| **Nhãn kết cục thay thế chưa được thẩm định lâm sàng độc lập** | **Đã ghi nhận.** Sử dụng các giá trị xét nghiệm lipid chuẩn hóa của CDC mà không có đối chiếu hồ sơ bệnh án lâm sàng độc lập. |

---

## A.4 Tóm tắt nhanh kết quả kiểm toán

Tóm lại, công tác quản trị dữ liệu được ghi nhận đầy đủ thông qua bảng mô tả dữ liệu có cấu trúc (**Bảng A.3**), ẩn danh hóa nghiêm ngặt (chỉ sử dụng mã `SEQN`) và lưu trữ mã băm SHA-256 cho toàn bộ 10 tệp dữ liệu nguồn NHANES tại `data/CHECKSUMS.txt` (**Bảng A.1–A.2**). Đối chiếu với 27 mục của **TRIPOD+AI** (**Bảng A.4**), có 19 mục được báo cáo đầy đủ, 6 mục báo cáo một phần và 2 mục chưa có. Về mặt phương pháp luận, việc chia tập ở cấp độ cá nhân, tiền xử lý khép kín theo từng fold (`ImbPipeline`), 8 bài kiểm thử đơn vị tự động chống rò rỉ dữ liệu, kiểm định hoán vị nhãn ($p = 0.02$) và các phân tích độ nhạy đã đảm bảo tính giá trị nội tại cao; trong khi kiểm chứng ngoại suy đa trung tâm, ước lượng cỡ mẫu chính thức và phân tích đường cong quyết định (*decision-curve analysis*) là những ưu tiên hàng đầu cho hướng phát triển tiếp theo.

## 7. Thảo luận và hạn chế

* **Vai trò quyết định của nhóm đặc trưng sinh hóa (Kịch bản A & B):** Các chỉ số lipid đóng vai trò chi phối trong việc phân tầng nguy cơ. Chỉ với TC và HDL kết hợp đặc trưng lâm sàng (kịch bản B), mô hình đã đạt độ chính xác **0,83–0,85**; việc bổ sung Triglycerides (kịch bản A) giúp hoàn thiện thông tin đầu vào, đẩy độ chính xác lên **0,90–0,98**, chứng minh độ nhạy cao của các mô hình trong việc khai thác tương tác đa biến giữa các thành phần mỡ máu.
* **Giá trị thực tiễn từ nhóm đặc trưng không xâm lấn (Kịch bản C):** Các chỉ số nhân trắc học và lâm sàng đơn thuần có chứa tín hiệu phân loại (macro-F1 vượt mức cơ sở) nhưng chưa đủ mạnh để phân tách rạch ròi 5 mức LDL-C. Kết quả này khẳng định vai trò thiết yếu của xét nghiệm sinh hóa trong chẩn đoán chính xác, tránh rủi ro bỏ sót ca bệnh nếu chỉ sàng lọc bằng dữ liệu không xâm lấn.
* **Mô hình cuối và cách hiểu kịch bản A:** Logistic Regression được chọn làm mô hình cuối vì có CV macro-F1 cao nhất (0,970). Do nhãn LDL-C được tính từ TC, HDL-C và TG theo công thức Friedewald, kết quả kịch bản A nên được xem là cận trên và có thể chủ yếu phản ánh việc mô hình tái tạo lại công thức.
* **Hạn chế và hướng phát triển:** Nghiên cứu hiện đánh giá trên một lần chia tập dữ liệu độc lập, số mẫu nhóm nguy cơ rất cao (*Very high*) còn hạn chế ($n = 11$) và giải thích mô hình mạng nơ-ron qua xấp xỉ KernelExplainer. Hướng tiếp theo sẽ mở rộng sang dữ liệu LDL-C đo trực tiếp (*direct assay*/*$\beta$-quantification*), tích hợp trọng số khảo sát NHANES và kiểm định chéo trên nhiều chu kỳ dữ liệu để tối ưu khả năng khái quát hóa quần thể.

## AI Disclosure

Trong quá trình thực hiện dự án, nhóm có sử dụng công cụ AI hỗ trợ (Claude,Gemini) cho các tác vụ: hỗ trợ debug mã nguồn, gợi ý cấu trúc script đánh giá/vẽ biểu đồ và rà soát trình bày báo cáo.

Toàn bộ dữ liệu thực nghiệm (NHANES 2021–2023), quá trình chạy mô hình trên Google Colab, số liệu kết quả và phân tích đều do nhóm trực tiếp thực thi, kiểm tra và xác minh. Chi tiết lịch sử sử dụng AI được ghi nhận đầy đủ tại `docs/ai_disclosure_log.md`.
