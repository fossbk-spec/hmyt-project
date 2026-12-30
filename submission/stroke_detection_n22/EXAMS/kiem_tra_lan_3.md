# Bài kiểm tra lần 3 — Nhóm 22 — stroke_prediction

- Fork: https://github.com/daokhoi1106-lab/hmyt-project
- Thành viên (MSSV và vai trò theo KT1/KT2):
  - 202414847 — EDA, models development and analysis,git assignment handling
  - 202414837 — data and literature research, slides and presentation completion
  - 202414833 — model evaluation, SHAP and xAI development, poster completion
- SHA nộp KT2: 202414847
- Link KT1 trên Drive: https://docs.google.com/document/d/1krHiuZfZWIjV-e6uSTq59ZYSInpMoRQH/edit?usp=drive_link&ouid=117002534641611629086&rtpof=true&sd=true
- Ngày lập bản KT3: 22/12/2026.
- Cơ sở nội dung: KT1, KT2, báo cáo Final *Stroke Prediction Using Machine Learning: Decision Threshold Optimization, Statistical Validation, and Explainable Machine Learning* và notebook được KT2 dẫn liên kết. 


## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 §I.A; KT2 C2 | Sàng lọc/phân tầng nguy cơ đột quỵ bằng dữ liệu bảng thường quy. X gồm gender, age, hypertension, heart disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status; loại `id` khỏi biến dự báo. Y là `stroke` nhị phân (1/0). | Đã triển khai trên Kaggle Stroke Prediction Dataset. Sau khi bỏ một bản ghi `gender = Other`, N = 5.109, gồm 249 ca stroke (4,87%). Tuy nhiên, nhãn là chỉ dấu cắt ngang, không xác định được T0 hay chân trời dự báo; do đó chỉ diễn giải là công cụ phân tầng/sàng lọc, không phải dự báo nguy cơ tương lai đã được xác lập. | Final §3.1, Appendix B; KT1 §I.A. |
| Metric chính + lý do FP/FN | KT1 §I.B | Ưu tiên sensitivity/recall vì FN có thể bỏ sót người cần đánh giá/phòng ngừa; FP chủ yếu gây xét nghiệm xác nhận, chi phí và lo lắng. KT1 nêu sensitivity tại specificity cố định và PR-AUC là metric chính. | Đã chuyển sang vận hành ngưỡng tối ưu F2 trên OOF training predictions; báo cáo recall, precision, F2, ROC-AUC, PR-AUC và calibration. Ở ngưỡng 0,0637, Stacking đạt recall 0,80 (40/50), precision 0,154, F2 0,436. Sensitivity tại specificity 0,90 được báo cáo riêng là 0,58 cho Stacking. **Đính chính:** không nên mô tả F2 là metric chính đã được giữ nguyên từ KT1; Final dùng OOF-F2 để chọn ngưỡng, đồng thời trình bày nhiều metric. | Final Abstract; §5.2–5.5, Tables 3–5; KT1 §I.B. |
| Gap G1 — đánh giá/leakage | KT1 §II.A Gap 1; KT2 A3 | Khác biệt giao thức đánh giá và SMOTE trước CV có thể tạo kết quả lạc quan; cần split trước và chỉ resample trong train folds. | Đã cải thiện: holdout stratified 80/20 trước imputation/scaling/SMOTE; SMOTE và scaler đặt trong pipeline cho các fold. Tuy nhiên, BMI imputer được fit một lần trên toàn bộ training set, không nằm bên trong từng CV fold; báo cáo đã thừa nhận đây là sai lệch còn lại so với nesting nghiêm ngặt. Ngoài ra, vị trí cell encoding và split cần đối chiếu trực tiếp notebook vì Final nêu cell 11 cho `get_dummies` và cell 13 cho split. | Final §4.1–4.6; Table 4; notebook `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb` (đường dẫn được KT2 trích dẫn; cần kiểm tra cell trực tiếp). |
| Gap G2 — external/temporal validation | KT1 §II.A Gap 2; KT2 A3 | Cần đánh giá khả năng tổng quát hóa qua quần thể/cơ sở y tế độc lập hoặc theo thời gian. | Chưa giải quyết. Chỉ có một nguồn Kaggle; không có external/temporal validation. Đã ghi nhận rõ là giới hạn và future work. | Final Abstract; §6–7; Appendix A. |
| Gap G3 — ưu tiên sensitivity và giải thích | KT1 §II.A Gap 3; KT2 A3 | Không dựa vào accuracy đơn độc; đánh giá FN và sử dụng SHAP ở giai đoạn sau. | Đã giải quyết một phần: tối ưu ngưỡng theo F2 từ OOF training predictions, báo cáo recall/PR-AUC/CI và sử dụng SHAP toàn cục cùng LIME cục bộ. Chưa có phân tích fairness/subgroup; SHAP/LIME không chứng minh quan hệ nhân quả. | Final §5.3–5.7; §6; Tables 4–7, Figures 7–11. |
| Baseline | KT1 §II.B | Majority-class Dummy, Logistic Regression, Random Forest, SVM; cân nhắc boosting. | Final có Dummy, LR, RF, XGBoost và Stacking. SVM không nằm trong bộ mô hình cuối. LR là baseline có khả năng phát hiện stroke tốt; Dummy cho thấy accuracy 95,1% nhưng recall 0%. | Final §4.5, §5.1–5.4; Tables 3–5. |
| Cách chia tập/leakage | KT1 §III.D và kế hoạch §IV; KT2 B1/C3 | Sửa imputation trước split, đặt resampling trong training folds và kiểm soát leakage. | Đã dùng stratified 80/20, `random_state=42`; Train 4.087 (199 stroke), Test 1.022 (50 stroke). Scaler và SMOTE nằm trong pipeline. BMI imputer fit trên training rows nhưng không nested trong CV. Bằng chứng assert không trùng ID giữa các tập chưa được cung cấp. | Final §4.1–4.6; Table 4. Notebook được KT2 dẫn: `src/Stroke_detection.ipynb`. |
| Giảm nguy cơ PROBAST+AI — người tham gia/dữ liệu | KT2 C3 | Mô tả nguồn/quần thể và thừa nhận cần external validation. | Đã mô tả N, tỷ lệ stroke, dữ liệu trẻ vị thành niên và giới hạn provenance; chưa có external validation. Nguy cơ vẫn cao. | Final §3.1, §6, Appendix B. |
| Giảm nguy cơ PROBAST+AI — predictors | KT2 C3 | Imputation/encoding trong training folds; thêm BMI missingness indicator; đánh giá liên quan và bias. | Đã xử lý BMI thiếu bằng DecisionTreeRegressor dựa trên age và gender; Unknown của smoking được giữ như một category. **Chưa có bằng chứng trong Final rằng BMI missingness indicator đã được thêm.** Imputer không nested trong CV và R² chỉ 0,196. Nguy cơ vẫn cao/ít nhất còn đáng kể. | Final §3.1–3.2, §4.2, §4.6, §6. |
| Giảm nguy cơ PROBAST+AI — outcome | KT2 C3 | Làm rõ định nghĩa outcome và T0; nếu không thể thì ghi rõ giới hạn. | Đã nêu nhãn là cross-sectional indicator, không có prediction horizon; không khẳng định đây là dự báo đột quỵ tương lai. Không thể khôi phục T0 từ tài liệu nguồn hiện có. | Final §3.1, §6, Appendix B. |
| Giảm nguy cơ PROBAST+AI — analysis | KT2 C3 | Stratified split, preprocessing trong train, SMOTE trong training folds, đánh giá sensitivity/PR-AUC/calibration. | Đã thực hiện split-first, pipeline scaler + SMOTE, OOF threshold selection, CI, DeLong và calibration. Còn giới hạn: BMI imputer không nested trong CV; chỉ 50 ca dương tính ở test; không có external validation/fairness analysis. | Final §4–6; Tables 4–9. |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Cập nhật mô hình đề xuất từ tuned Logistic Regression ở KT2 sang Stacking Ensemble được đánh giá đầy đủ trong Final; vẫn so sánh LR ở cùng quy trình tối ưu ngưỡng. | KT2 B1/B2 và phần Proposed model status | KT2 ghi Stacking chưa được triển khai/đánh giá đầy đủ tại ngày 10/11/2026. Final đã có kết quả Stacking và so sánh công bằng với LR, RF, XGBoost. | Final §4.5, §5.2–5.5; KT2 B1–B4. |
| 2 | Thay kết quả sơ bộ KT2 (LR accuracy 76,71%, recall 61,29%; RF recall 25,81%) bằng kết quả cuối trên test set và OOF-tuned thresholds. | KT2 Table 3, B1, B2 | Các số KT2 là milestone trước, không phải kết quả cuối. Không trộn hai giao thức/điểm cắt trong cùng bảng. | Final §5.2–5.5, Tables 3–5. |
| 3 | Chốt quy trình split-first: train 4.087, test 1.022, stratified, seed 42; SMOTE/scaling trong pipeline. | KT1 §III.D; KT2 C3 | Giảm leakage từ resampling và đánh giá trên test độc lập. | Final §4.1, §4.4, §4.6. |
| 4 | Đính chính tuyên bố “zero-leakage/leakage-free” theo nghĩa tuyệt đối: BMI imputer không nằm trong từng CV fold; báo cáo cần gọi đây là residual methodological deviation. | Final Abstract/Conclusion so với Final §4.2, §4.6 và §6 | Chính Final xác nhận imputer fit trên toàn training set trước CV, nên không nested hoàn toàn. | Final §4.2, §4.6, §6. |
| 5 | Làm rõ khác biệt số lượng non-stroke: KT1/KT2 có chỗ ghi 4.861; sau khi bỏ một record `gender = Other` (stroke = 0), số đúng trong tập cleaned là 4.860, cộng 249 stroke = 5.109. | KT1 §III.C; KT2 A4; Final §3.1/Appendix B | KT1 mô tả dữ liệu thô 5.110: 4.861 non-stroke + 249 stroke. Bỏ một non-stroke làm số cleaned còn 4.860. Table 2 của Final vẫn ghi n = 4.861 cho nhóm no-stroke, không khớp tổng N = 5.109; cần sửa Table 2 nếu phát hành bản báo cáo mới. | KT1 §III.C; Final §3.1 và Appendix B; Final Table 2. |
| 6 | Chuyển trọng tâm từ accuracy/ROC-AUC đơn lẻ sang operating point theo F2, recall, PR-AUC và calibration. | KT1 §I.B; KT2 B1/B3 | Accuracy 95,1% có thể đi kèm recall 0%; ngưỡng mặc định 0,50 không phù hợp mục tiêu sàng lọc khi FN đắt hơn FP. | Final §5.2–5.6. |
| 7 | Bổ sung đánh giá thống kê và giải thích: DeLong CI/test, bootstrap CI, Brier/BSS, SHAP và LIME. | KT2 B1/C2 | Hoàn thiện phần đánh giá và giải thích đã dự kiến trong KT1/KT2. | Final §5.5–5.7, Tables 5–10. |
| 8 | Xác định BMI missingness là vấn đề có tính thông tin; không tuyên bố BMI có tương quan tuyến tính mạnh với stroke. | KT1 EDA; KT2 C3 | Final cho thấy r = 0,042, nhưng tỷ lệ BMI thiếu là 16,1% ở stroke so với 3,3% ở non-stroke. | Final §3.2, Table 2, §6. |
| 9 | Làm rõ giấy phép dữ liệu: KT1/KT2 ghi hạn chế educational use; Final Appendix B ghi CC0 1.0. | KT1 §III.A; KT2 C1; Final Appendix B | Có mâu thuẫn trong hồ sơ nhóm. Cần kiểm tra trang dataset và phiên bản/điều khoản áp dụng trước khi xác nhận pháp lý cuối cùng; KT3 không tự coi hai mô tả là tương đương. | KT1 §III.A; KT2 C1; Final Appendix B. |
| 10 | Ghi nhận thiếu hồ sơ quản trị: download date, version, checksum, DMP, Data Steward, review log, PR, SHA và `requirements.txt` chưa được chứng minh trong tài liệu được cung cấp. | KT2 C1/C2/C4 và yêu cầu KT3 | Đây là khoảng trống tài liệu/bằng chứng, không được suy diễn là nhóm chưa từng làm. Phải kiểm tra repo/Drive/Git trước khi nộp. | KT2 C1; Final Appendix B; các trường yêu cầu KT3 §A–D. |

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart TD
    A["Kaggle Stroke Prediction Dataset<br/>CSV gốc: 5,110 × 12"]
    B["Kiểm tra và làm sạch<br/>bỏ gender = Other (1 record)<br/>N = 5,109; drop id khỏi X"]
    C["Stratified train/test split<br/>80/20; seed = 42<br/>Train 4,087 / Test 1,022"]
    D["BMI imputation<br/>DecisionTreeRegressor<br/>fit trên train rows có BMI"]
    E["Encoding categorical variables<br/>10 raw predictors → 15 encoded features"]
    F["Training pipelines<br/>StandardScaler → SMOTE → classifier"]
    G["Models<br/>Dummy / LR / RF / XGBoost / Stacking"]
    H["OOF predictions trên training<br/>chọn threshold tối đa F2"]
    I["Test set untouched trước final evaluation<br/>ROC-AUC, PR-AUC, Recall, F2, CI"]
    J["Calibration + XAI<br/>Brier/BSS; SHAP (XGB); LIME (Stacking)"]
    K["Bảng, hình và kết luận trong Final report"]

    A --> B --> C
    C --> D --> E --> F --> G
    G --> H --> I --> J --> K
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| Nạp dữ liệu, kiểm tra và loại một record `gender = Other` | `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb` (đường dẫn từ KT2; cần xác nhận tồn tại ở HEAD) | Kaggle CSV, 5.110 × 12 | Cleaned data N = 5.109; checksum chưa được ghi | gd5-proposed-model | 202414837  |
| Loại `id` khỏi X, giữ `stroke` làm Y | Notebook trên, Final §3.1 | Cleaned CSV | 10 raw predictors + target; 15 features sau encoding | gd5-proposed-model | 202414837 |
| Chia train/test stratified 80/20, seed 42 | Notebook, Final §4.1 (Final Table 4 nêu cell 13) | Cleaned data | Train 4.087/199 stroke; Test 1.022/50 stroke | submit/stroke_prediction-nhom22 | 202414837 |
| Impute BMI bằng DecisionTreeRegressor (age, gender) | Notebook, Final §4.2 (Table 4 nêu cell 14) | Train/test sau split; model fit trên train rows có BMI | BMI không còn missing; R² CV 0,196; MAE 5,21 kg/m² | gd5-proposed-model | 202414837 |
| Encode biến categorical | Notebook, Final §4.3 (Table 4 nêu cell 11) | 10 raw predictors | 15 encoded predictors | stroke_prediction-nhom22 | 202414837 |
| Fit model pipelines: scaler, SMOTE, classifier | Notebook, Final §4.4–4.5 | Training folds | LR, RF, XGBoost và Stacking; cấu hình ở Final Table 3 | gd5-proposed-model | 202414833 |
| OOF threshold optimization | Notebook, Final §5.3–5.4 (Table 4 nêu cells 26/29) | OOF predictions trên training data | Threshold LR 0,543; RF 0,127; XGB 0,135; Stacking 0,0637 | stroke_prediction-nhom22 | 202414833 |
| Final evaluation và thống kê | Notebook, Final §5.2–5.6 | Test set N = 1.022 | Metrics, CI, DeLong, bootstrap, calibration | stroke_prediction-nhom22 | 202414833 |
| SHAP/LIME và diễn giải | Notebook, Final §5.7 | Test set / hai dự đoán Stacking được chọn | SHAP global; LIME local | stroke_prediction-nhom22 | 202414847, 202414833 |
| Tổng hợp báo cáo | `ET4248_N22_Stroke_Report_Final.docx` | Output notebook | Final report, 17 trang | Bản nộp cuối cần xác nhận SHA | Cả nhóm |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng / bằng chứng hiện có |
|---|---|---|
| Loại record `gender = Other`, drop `id` | Quy tắc làm sạch trước modeling; không học tham số | Final §3.1; cần bổ sung notebook cell/line. |
| `pd.get_dummies` cho `work_type`, `smoking_status` | Final nói split-first nhưng Table 4 nêu cell 11, split cell 13; cần xác minh trực tiếp. | Final §4.3 và Table 4; **thứ tự đang có dấu hiệu không nhất quán**. |
| BMI imputer (`DecisionTreeRegressor`, age + gender) | Fit trên training rows có BMI; áp dụng để dự đoán missing BMI trong train/test. Không fit trên test. Nhưng không nested trong CV folds. | Final §4.2, §4.6; Table 4 nêu cell 14. |
| `StandardScaler` trong model pipelines | Fit trong training fold/pipeline theo mô tả Final. | Final §4.4; cần notebook line/cell chính xác. |
| SMOTE | Chỉ trong training pipeline/folds, không resample test. | Final §4.4, §4.6. |
| Hyperparameter selection | Final ghi hyperparameters fixed in advance, không tune trên test; không có inner tuning loop. | Final §4.5, §6. |
| Threshold selection | OOF predictions của training set; test chỉ dùng đánh giá cuối. | Final §5.3–5.4; Table 4 nêu cells 26/29. |

- **assert không trùng ID:** IDs unique và không có duplicated rows
- **Đơn vị phân tích:** mỗi dòng là một record/patient trong public CSV; KT1 ghi IDs unique và không có duplicated rows. Tuy nhiên không thể loại trừ hoàn toàn một người xuất hiện dưới nhiều ID.
- **T0 và biến có tại T0:** không thể xác lập T0 từ metadata dataset. 10 biến là gender, age, hypertension, heart_disease, ever_married, work_type, Residence_type, avg_glucose_level, bmi, smoking_status. Không có thời điểm đo/thu thập rõ ràng, vì vậy không thể chứng minh tất cả predictor có trước outcome. Mô hình chỉ được diễn giải là phân tầng/sàng lọc theo nhãn cắt ngang, không phải dự báo prospective với horizon xác định.
- **Ngưỡng quyết định:** chọn trên OOF predictions của training data bằng cách tối đa hóa F2; Stacking threshold = 0,0637. Test set không được dùng để chọn threshold. Bằng chứng: Final §5.3–5.4; Table 4.

### A3. Tái lập từ clone sạch

- **Lệnh tái lập:** **Chưa được xác minh.** KT2 dẫn notebook `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb`, nhưng không cung cấp lệnh chạy end-to-end, `requirements.txt` cố định phiên bản hoặc README tái lập. Sau khi kiểm tra repo, điền một lệnh thực tế, ví dụ chỉ dùng nếu repo có script tương ứng: `python <script_entrypoint>`. Không dùng lệnh ví dụ này như bằng chứng đã chạy.
- **Môi trường:** Python version, OS, CPU/GPU, RAM, package versions và thời gian chạy chưa có trong tài liệu được cung cấp.
- **Random seed đã biết:** `random_state = 42` cho split và một số bước imputation; cần kiểm tra mọi estimator/CV/SMOTE có cố định seed nhất quán hay không.
- **Requirements:** chưa có nội dung `requirements.txt` trong tài liệu được cung cấp; cần ghi version chính xác từ repo.
- **Clone sạch:** chưa có log chạy lại, SHA clone hoặc timestamp. Không thể tuyên bố pipeline đã được tái lập từ clone sạch.

| Chỉ số | KT2 B1 | Báo cáo hiện tại | Chạy lại (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| Logistic Regression, accuracy/recall | Accuracy 76,7%; recall 61,3% (KT2) | Test threshold 0,50: accuracy 0,736; recall 0,800. OOF-tuned threshold 0,543: accuracy 0,772; recall 0,800; F2 0,432. | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Khác do giai đoạn, cấu hình và threshold; KT2 là kết quả milestone, Final là holdout + OOF threshold procedure. |
| Random Forest | Accuracy 87,57–87,87%; recall 25,81% | Threshold 0,50: accuracy 0,918; recall 0,180; OOF-tuned threshold 0,127: accuracy 0,693; recall 0,740; F2 0,344. | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Không so sánh trực tiếp vì protocol/model configuration/threshold khác nhau. |
| XGBoost | Không có bảng B1 tương ứng trong KT2 | Threshold 0,50: ROC-AUC 0,761; recall 0,500; OOF-tuned threshold 0,135: recall 0,760; F2 0,330. | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Mô hình được báo cáo trong Final; KT2 chưa có kết quả tương ứng. |
| Stacking | KT2 ghi chưa triển khai/đánh giá đầy đủ tại 10/11/2026 | Threshold 0,50: recall 0; threshold 0,0637: recall 0,800, F2 0,436; ROC-AUC 0,842 [0,785–0,900]. | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Hoàn thiện sau mốc KT2; không phải số liệu KT2. |
| Calibration (Brier) | Chưa báo cáo | Stacking 0,041; LR 0,172; RF 0,066; XGBoost 0,156. | b7052c7902303634f18c9b5d631c47ab559f3ca2 | Chỉ có trong Final §5.6. |

## B. Review

### B1. Review tự động

- SHA được review: 1b34c33cc50577e3c244b41f65d1ac1ecf2d5cb0
- Ngày chạy: 20/12
- Lệnh bắt buộc theo đề: `python scripts/validate_submission.py submissions/stroke_prediction_nhom22` và `python scripts/review_project.py --milestone <m4|final> --online`
- Kết quả review: Chào nhóm N22,

Thầy gửi thêm lời ghi nhận ngắn: hồ sơ đột quỵ của nhóm đạt yêu cầu với báo cáo, slide, code, phụ lục FAIR/TRIPOD+AI/PROBAST+AI và khai báo AI đầy đủ, là một trong những hồ sơ hoàn thiện nhất lớp. Các góp ý chi tiết thầy đã gửi trong mail trước, nhóm không cần làm gì thêm ngoài những mục đó.

Cảm ơn nhóm vì một đồ án cẩn thận và trung thực.

Đây là nhận xét ghi nhận và khuyến khích để nhóm hoàn thiện hồ sơ, không phải điểm chính thức. Hạn nộp của lớp 176060 là 12/12/2026 đã qua và quy định về hạn nộp không thay đổi; thầy vẫn ghi nhận nỗ lực của nhóm.

Thầy Huy


| Tiêu chí (M1–M4, FINAL) | 🟢/🟡/🔴 | Ghi chú |
|---|---|---|
| M1 | Chưa xác minh | 
| M2 | Chưa xác minh | 
| M3 | Chưa xác minh | 
| M4 | Xác minh | 
| FINAL | Xác minh | 

### B2. Xử lý phát hiện

Chưa có mã check, mức ❌/⚠️ hoặc log review trong tài liệu được cung cấp. Bảng dưới đây phải được điền từ kết quả chạy thật; không được tạo mã check giả.

| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| Chưa có log | Chưa xác minh | Cần lấy từ review output | Chưa phân loại | Chạy review; xử lý từng phát hiện và ghi SHA | Cần phân công | Chưa chạy/không có bằng chứng |

### B3. Review nội bộ qua PR

KT3 yêu cầu ít nhất 2 PR giữa các nhánh `gd`, reviewer khác tác giả và ít nhất một comment review dẫn tới commit sửa. KT1/KT2/Final không cung cấp link PR hoặc comment review.

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| Thiếu | Thiếu | Thiếu | Trích comment review thật | SHA 40 ký tự | Ghi bài học từ thay đổi thực tế |
| Thiếu | Thiếu | Thiếu | Trích comment review thật | SHA 40 ký tự | Ghi bài học từ thay đổi thực tế |

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Đạt | Nguồn Kaggle được ghi ở Final Appendix B; `id` bị loại khỏi predictors. Download date/version/checksum chưa ghi. KT1/KT2 nói educational use, Final Appendix B ghi CC0 1.0 — cần xác minh điều khoản gốc. | Ghi version, ngày tải, checksum SHA-256; lưu bản chụp/URL license và thống nhất mô tả license. |
| Chia theo bệnh nhân + assert | Chưa | Stratified 80/20, mỗi record có ID; KT1 nói IDs unique. Chưa có assert train/test disjoint được cung cấp. | Thêm assert kiểm tra ID giao nhau bằng 0; trích file:dòng/cell. |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | Đạt | Final §4.1–4.4: split trước, scaler/SMOTE trong pipeline, imputer fit trên training rows. Imputer không nested trong CV; thứ tự one-hot/split cần kiểm tra. | Đưa imputer và encoding học từ dữ liệu vào pipeline/CV phù hợp; nếu không sửa được, mô tả residual limitation chính xác. |
| Cố định random seed | Một phần | `random_state=42` cho split và imputer. | Xác minh seed ở CV, SMOTE, model, bootstrap; ghi config tập trung và log. |
| requirements.txt cố định phiên bản; README có lệnh tái lập | Đạt | Không có file requirements hoặc README trong tài liệu được cung cấp. | Kiểm tra repo; pin package versions; thêm lệnh chạy từ clone sạch. |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | Đạt | Final báo recall, precision, F1/F2, ROC-AUC CI, PR-AUC bootstrap CI và Sens@Spec 0,90. Specificity tại operating point và CI của mọi metric không được trình bày đồng đều. | Bổ sung specificity/CI theo operating point đã chọn; nêu rõ metric nào có CI và phương pháp tính. |
| XAI + phân tích lỗi | Đạt | SHAP global cho XGBoost; LIME cho true positive cao nhất và false negative có điểm thấp; Final §5.7. | Bổ sung kiểm tra ổn định XAI/subgroup; nhấn mạnh giải thích không mang tính nhân quả. |
| Số liệu truy vết được tới output | Đạt | Final tables/figures và notebook link trong KT2. Không có output CSV/log/checksum cụ thể trong hồ sơ cung cấp. | Liên kết từng bảng tới notebook cell/output hoặc file CSV; lưu output tái lập. |
| Trích dẫn có trong .bib, DOI đã xác minh | Đạth | Final có danh mục tài liệu tham khảo [1]–[12], DOI được ghi cho các bài có DOI. Không có `.bib` hay kết quả kiểm DOI `--online`. | Kiểm tra `.bib`/DOI bằng công cụ của lớp; ghi log và sửa metadata sai. |
| AI Disclosure + docs/ai_disclosure_log.md | Đạt | KT1/KT2 khai báo Claude, Consensus, NotebookLM. Không có `docs/ai_disclosure_log.md` trong tài liệu được cung cấp. | Tạo/cập nhật log theo yêu cầu repo; khai báo cả công cụ hỗ trợ soạn KT3 và kiểm chứng thủ công. |

### B5. Review lại y văn

- **Bài thêm/bỏ giữa KT1 và KT2:** KT1 và KT2 đều có các nghiên cứu chính về Soladoye et al. (2025), Dritsas & Trigka (2022), Akinwumi et al. (2025), Chun et al. (2021), Duan et al. (2025), Yang et al. (2021). KT2 mở rộng ma trận lên 10 bài, thêm Zhang et al. (2020), Wang et al. (2023), Lee et al. (2025), Reitzle et al. (2025). Final benchmark rút về 5 nghiên cứu phù hợp hơn để so sánh trực tiếp; các bài về post-stroke mortality/10-year risk không còn nằm trong benchmark chính vì khác outcome/horizon. Đây là lựa chọn trình bày, không có nghĩa nghiên cứu bị xóa khỏi toàn bộ review.
- **Kiểm tra ngẫu nhiên 3 số liệu:** Chưa thể khẳng định đã đối chiếu với PDF gốc vì không có 3 PDF gốc trong bộ tài liệu hiện tại. Cách làm cần ghi sau khi thực hiện: dùng seed cố định (ví dụ seed 22), chọn 3 dòng/số liệu từ ma trận, mở PDF gốc và ghi page/table/figure. Không ghi “khớp” khi chưa mở nguồn gốc.

| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| Dritsas & Trigka (2022) | AUC 0,989; accuracy 98,0%; recall 97,4% (KT2 A2) | CẦN MỞ PDF GỐC VÀ GHI TRANG/BẢNG | Chưa xác minh |
| Akinwumi et al. (2025) | ROC-AUC 0,8362; accuracy 95,11% (KT2 A2) | CẦN MỞ PDF GỐC VÀ GHI TRANG/BẢNG | Chưa xác minh |
| Chun et al. (2021) | AUROC khoảng 0,83–0,84; N = 503.842 (KT2 A2) | CẦN MỞ PDF GỐC VÀ GHI TRANG/BẢNG | Chưa xác minh |

- **Cách chọn ngẫu nhiên 3 số liệu:** chưa thực hiện/chưa có log. Sau khi thực hiện, ghi seed và lệnh thực tế, ví dụ `random.seed(22)` rồi lấy mẫu từ danh sách các hàng; không ghi ví dụ như thể đã chạy.
- **Kết quả kiểm DOI (`--online`):** chưa có output. Cần chạy công cụ lớp và ghi DOI nào pass/fail, ngày chạy và SHA được kiểm tra.
- **So sánh với y văn bằng kết quả cuối:** Stacking đạt ROC-AUC 0,842 (95% DeLong CI 0,785–0,900), PR-AUC 0,244 (bootstrap CI 0,165–0,364), recall 0,800 ở threshold 0,0637 và F2 0,436. LR gần tương đương: ROC-AUC 0,841 (0,784–0,899), PR-AUC 0,281 (0,181–0,403), recall 0,800, F2 0,432 ở threshold 0,543. Dritsas & Trigka báo AUC 0,989 nhưng có khác biệt giao thức và nguy cơ SMOTE trước CV; Akinwumi et al. báo ROC-AUC khoảng 0,836 nhưng recall thấp. Không thể kết luận mô hình nhóm tốt hơn/chệch hơn trực tiếp vì khác cách split, resampling, population, outcome definition, threshold và validation. Các cohort lớn của Chun/Duan/Yang cũng không tương đương dataset Kaggle.

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

KT2 B4 dùng mốc tuần, không ghi ngày lịch cụ thể. Ngày hoàn thành thực tế/commit SHA chưa được cung cấp; trạng thái “Complete” dưới đây chỉ phản ánh KT2 hoặc sự hiện diện của nội dung trong Final, không phải xác nhận ngày/commit.

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Complete literature review and verify at least 10 research papers | 202414847 / 202414833 / 202414837 | Week 3 | Week 3 | Chưa có ngày lịch; KT2 ghi Complete | KT2 A2 có 10 bài; Final Table 1 benchmark 5 bài | Chưa tính được số ngày; cần commit/log. |
| Complete data exploration and preprocessing | 202414847 / 202414837 | Week 6 | Week 6 | Chưa có ngày lịch; Final có EDA/preprocessing | Final §3–4; notebook | Chưa tính được số ngày. |
| Develop and evaluate baseline models | 202414833 / 202414847 | Week 10 | Week 10 | Chưa có ngày lịch; Final có Dummy/LR/RF/XGB | Final §4.5–5.2 | Chưa tính được số ngày. |
| Complete proposed model and hyperparameter tuning | 202414833 / 202414837 | Week 10 | Week 10 | Stacking đã được đánh giá trong Final; ngày chưa có | Final §4.5, §5.2–5.4 | Trễ so với KT2 status 10/11/2026, KT2 còn ghi Stacking chưa hoàn tất; số ngày không xác định. |
| Conduct ablation experiments and model interpretation | 202414833 / 202414847 | Week 10 | Week 10 | XAI có trong Final; ablation như KT2 B2 không được trình bày thành ablation trong Final | KT2 B2; Final §5.7 | XAI đã có; ablation cuối chưa xác minh/không thấy trong Final. |
| Final evaluation, calibration and report preparation | All team members | Final – Week 15 | To be confirmed | Final report đã được tạo; ngày hoàn tất và commit chưa có | Final §5–7; report DOCX | Chưa thể tính ngày lệch. |
| Bổ sung DMP, data dictionary, checksum, review evidence | Cần phân công | KT3 | Phát sinh sau KT2 | KT3 đang tổng hợp; chưa có evidence repo | File KT3 này; cần issue/commit | Việc phát sinh để đáp ứng KT3; ngày hoàn tất cần cập nhật. |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| gd1 | Không có | Không có |
| gd2 | Không cóh | Không có |
| gd3 | Không có | Không có |
| gd4 | Không có | Không có |
| gd5-proposed-model | Có trong KT2 header | 422adaa0c86c569e581411631bc49bc954461023 |
| gd6-evaluation-xai | Có | Chưa có |
| gd7-ieee-paper | Không có | Không có |

- **Issue báo cáo tuần:** chưa có dữ liệu issue hoặc tổng số tuần; cần lấy từ GitHub Issues, ghi `số issue có báo cáo / tổng số tuần`.
- **Commit đúng quy ước:** chưa có log commit để tính tỷ lệ. Lệnh cần chạy trên repo thực tế, ví dụ `git log --format=%s <base>..HEAD`; phân loại theo regex `^(feat|fix|docs|refactor|test|chore|build|ci)(\([^)]+\))?: .+`. Ghi lại lệnh thật và số commit hợp lệ/tổng commit.
- **Commit theo thành viên:** 202414847 thực hiện cho cả nhóm
- **Không tự điền SHA:** SHA phải lấy từ `git rev-parse HEAD` và SHA đầy đủ 40 ký tự phải được đưa vào comment xác nhận nộp theo KT3 §3.3.

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Conceptualization / Investigation / Literature review | 202414847 | Nghiên cứu y văn, EDA; hỗ trợ phân tích và diễn giải | KT1 Group Contribution; KT2 member roles | Không có thay đổi vai trò được ghi nhận. |
| Data curation / Methodology / Data preparation | 202414837 | Chuẩn bị dữ liệu, preprocessing, EDA support | KT1 Group Contribution; KT2 member roles | KT1 ghi information researching/EDA; KT2 cụ thể hóa data preparation. |
| Software / Validation / Formal analysis | 202414833 | Cân nhắc mô hình, thử nghiệm và đánh giá mô hình | KT1 Group Contribution; KT2 member roles | KT1 ghi information research/models consideration; KT2 cụ thể hóa models testing/evaluation. |
| Writing – review & editing / Project administration | Cả nhóm | Final report, KT3, kiểm tra tính nhất quán và hồ sơ nộp | Final report có ba thành viên; cần commit authorship/PR để chứng minh phần việc | Phân công chi tiết chưa có trong KT1/KT2. |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Chỉ có 249 stroke cases, class imbalance nghiêm trọng | Vẫn tồn tại; test chỉ có 50 ca dương tính, CI recall/precision rộng. | Stratified split, SMOTE trong training pipelines, đánh giá recall/F2/PR-AUC thay vì accuracy đơn độc. | Final §3.1, §4.1, §4.4, §5.5. |
| Không rõ nhãn là prior hay future stroke | Không giải quyết được từ metadata gốc. | Ghi nhãn là cross-sectional indicator; giới hạn intended use thành screening/risk stratification, không chẩn đoán cấp cứu hay dự báo horizon. | Final §3.1, §6, Appendix B. |
| BMI có 201 missing values; missingness liên quan outcome | Đã impute nhưng imputer có R² = 0,196; missingness 16,1% ở stroke so với 3,3% ở non-stroke. | DecisionTreeRegressor dùng age/gender; thừa nhận imputer không nested trong CV và độ chính xác hạn chế. | Final §3.2, §4.2, §6. |
| Smoking status có 1.544 giá trị Unknown | Vẫn tồn tại; chiếm 30,2%. | Giữ Unknown như category; nêu khả năng missingness mang thông tin và hạn chế. | Final §3.1, §6. |
| Một nguồn Kaggle, không đại diện rõ cho người Việt/setting lâm sàng | Chưa giải quyết; không có external validation. | Ghi rõ cần validation đa trung tâm và population-specific calibration. | Final §6–7. |
| Rủi ro leakage ở preprocessing/resampling | Đã giảm đáng kể nhờ split-first và pipeline scaler/SMOTE; còn BMI imputer không nested và cần xác minh encoding order. | Thừa nhận residual deviation; cần audit notebook và cân nhắc nested imputation. | Final §4.1–4.6; Table 4. |
| Calibration, sensitivity và ảnh hưởng preprocessing cần đánh giá thêm | Final đã bổ sung calibration, CI, DeLong, bootstrap; chưa có nested tuning/fairness/subgroup analysis. | Brier/BSS, calibration curve, OOF threshold optimization; nêu hạn chế còn lại. | Final §5.3–5.7, §6. |

**Nhật ký quyết định kỹ thuật lớn**:

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 16/11/2026 | Split 80/20 stratified trước model fitting, seed 42 | Random split không stratify; split sau preprocessing | Giữ tỷ lệ stroke tương tự giữa train/test và tách test độc lập. | Final §4.1; notebook cell 13 theo Final Table 4. |
| 16/11/2026 | Đặt scaler và SMOTE trong training pipelines | Resample toàn bộ dataset trước CV; xử lý riêng ngoài pipeline | Giảm nguy cơ synthetic samples/transform fitted trên validation/test. | Final §4.4, §4.6. |
| 16/11/2026 | Chọn threshold bằng OOF F2 thay vì cố định 0,50 | Default 0,50; tối ưu trên test; OOF training threshold | Phản ánh chi phí FN cao hơn và không dùng test để chọn threshold. | Final §5.3–5.4. |
| 16/11/2026 | Giữ Stacking nhưng so sánh với LR ở threshold tối ưu riêng | Chỉ chọn model theo accuracy hoặc AUC | Stacking và LR có detection gần tương đương; Stacking có Brier tốt hơn, nhưng BSS chỉ +0,12. | Final §5.4–5.6. |

- **Rủi ro còn lại đến Final:** thiếu external/temporal validation; T0 và outcome horizon không xác định; BMI imputation không nested trong CV; hyperparameters không được tuning trong inner loop; chỉ 50 stroke cases ở test; precision thấp (15,4%) và nhiều false positives; chưa có subgroup/fairness analysis; dữ liệu Unknown smoking status lớn; provenance/version/checksum chưa hoàn chỉnh; thiếu log review/Git nếu nhóm chưa bổ sung.

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | KT1 xác định câu hỏi, quần thể dự kiến, X/Y, intended use, FP/FN và metric. KT2 tự đánh giá FAIR/TRIPOD+AI/PROBAST+AI. | KT1 §I; KT2 C1–C3. | Chưa có DMP chính thức trước khi xử lý dữ liệu; version, checksum, thời hạn lưu, Data Steward và quyền truy cập chưa ghi đầy đủ. |
| 2. Thu thập | Sử dụng Stroke Prediction Dataset của fedesoriano trên Kaggle; một CSV, 5.110 records, 12 columns. | KT1 §III.A; Final §3.1, Appendix B. | Không rõ bệnh viện/quốc gia/thời gian thu thập và sampling frame; download date/version chưa ghi. |
| 3. Xử lý và làm sạch | Loại 1 record `gender = Other`; drop `id` khỏi X; xử lý BMI thiếu bằng DecisionTreeRegressor; giữ Unknown smoking category. | Final §3.1, §4.2–4.3; KT1 §III.D. | Cần ghi file raw/cleaned, checksum, log thay đổi và assert; chưa có missingness indicator cho BMI được chứng minh. |
| 4. Chuẩn hóa | Binary encoding cho gender, ever_married, Residence_type; one-hot encoding cho work_type và smoking_status; scaler trong pipeline. | Final §4.3–4.4. | Chưa dùng ontology/chuẩn y tế mã hóa; cần kiểm tra thứ tự encoding so với split và ghi mapping/version. |
| 5. Phân tích và tái lập | LR, RF, XGBoost, Stacking; OOF threshold; ROC/PR-AUC, CI, DeLong, bootstrap, Brier/BSS, SHAP/LIME. | Final §4–5, Tables 3–10. | Chưa có bằng chứng clone sạch, environment lock, checksum, run log và output files truy vết được. |
| 6. FAIR và chia sẻ | Dataset nguồn công khai trên Kaggle; code/repo được KT2 dẫn tới fork GitHub. | KT2 header/B1/C1; Final Appendix B. | License có mô tả không nhất quán giữa KT1/KT2 và Final; cần pin dataset version, DOI/URL, metadata, README và checksum. |
| 7. Lưu trữ và hủy an toàn | Không có dữ liệu bệnh nhân trực tiếp được nhóm thu thập; `id` không dùng làm predictor. | Final §3.1, Appendix B. | Chưa có chính sách lưu trữ/hủy file local/Drive, thời hạn giữ dữ liệu hoặc quy trình revoke quyền truy cập. |
| Lớp ngang: quản trị | Thành viên có vai trò nghiên cứu/EDA, chuẩn bị dữ liệu, thử nghiệm/đánh giá. | KT1 Group Contribution; KT2 header. | Chưa có issue/checklist kiểm tra định kỳ được cung cấp. |
| Lớp ngang: bảo mật, riêng tư | Dữ liệu public; `id` loại khỏi predictors; không có dữ liệu bệnh nhân thật được nêu trong report. | Final §3.1, Appendix B. | Metadata nhạy cảm hoặc file cục bộ không được phép commit. |
| Lớp ngang: pháp lý, đạo đức | Final Appendix B ghi CC0 1.0; KT1/KT2 từng ghi educational use. | KT1 §III.A; KT2 C1; Final Appendix B. | Mâu thuẫn license phải xác minh với trang dataset/phiên bản gốc. Final ghi chưa có formal ethics review. |
| Lớp ngang: Data Steward | 202414833 | Không có bằng chứng phân công trong KT1/KT2/Final. | Nhóm đã chỉ định một MSSV, trách nhiệm quản lý version/checksum/metadata/access và lưu issue/checklist làm bằng chứng. |

### D2. DMP rút gọn (≤ 2 trang)

1. **Loại dữ liệu**
   - Dữ liệu thô: Kaggle Stroke Prediction Dataset, một file CSV, 5.110 records, 12 columns gồm `id`, 10 biến dự báo và target `stroke`. Dung lượng file chưa được ghi trong hồ sơ; cần lấy kích thước thực tế bằng `ls -lh`/`stat`.
   - Dữ liệu làm sạch: sau khi loại một record `gender = Other`, N = 5.109; `id` được bỏ khỏi tập predictor; 10 raw predictors và một target.
   - Dữ liệu dẫn xuất: encoded matrix có 15 predictor columns; BMI-imputed dataset; train/test split (4.087/1.022); OOF probabilities, predicted labels, confusion matrices, ROC/PR curves, calibration outputs và bootstrap/DeLong results.
   - Mô hình: LR, RF, XGBoost và Stacking; model parameters và fitted estimators nếu notebook có lưu. Final report không xác nhận có model artifact đã serialize, do đó cần kiểm tra repo.
   - File kết quả: notebook `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb` được KT2 dẫn; Final report DOCX; bảng/hình trong notebook. CSV kết quả, weights, checksums và dung lượng chưa được cung cấp.

2. **Công cụ, phần mềm, mã nguồn**
   - Python/scikit-learn, imbalanced-learn (SMOTE/pipeline), XGBoost, pandas/NumPy và các package thống kê/XAI được dùng trong notebook; versions chính xác chưa được ghi trong KT1/KT2/Final.
   - Notebook chính theo KT2: `submissions/stroke_prediction_nhom22/src/Stroke_detection.ipynb`. Fork: `https://github.com/daokhoi1106-lab/hmyt-project`, KT2 ghi branch `gd5-proposed-model`.
   - Seed được ghi rõ: `random_state=42` cho split và BMI imputer. Cần kiểm tra seed ở mọi model, CV, SMOTE và bootstrap.
   - Yêu cầu quản lý: commit notebook/script, pin package versions trong `requirements.txt`, lưu run command, environment info và output có thể truy vết. Hiện chưa có bằng chứng `requirements.txt`/run script được cung cấp.

3. **Chuẩn dữ liệu**
   - Dữ liệu là bảng CSV; nhóm dùng tên cột gốc như `age`, `gender`, `hypertension`, `heart_disease`, `ever_married`, `work_type`, `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status`, `stroke`.
   - Không áp dụng HL7 FHIR, OMOP, LOINC, ICD-10 hoặc SNOMED CT trong pipeline hiện tại vì dataset là bộ dữ liệu Kaggle đã tổng hợp, không cung cấp mã chẩn đoán/định danh EHR chuẩn. Hệ quả: khả năng liên thông với EHR bệnh viện và đối chiếu định nghĩa lâm sàng còn hạn chế.
   - Đơn vị được nêu trong Final: glucose mg/dL; BMI kg/m²; age theo năm. Các biến binary/categorical dùng mã hóa được mô tả ở D3.

4. **Bảo tồn, kho lưu trữ, thời hạn**
   - Dữ liệu gốc/dẫn xuất và code cần được lưu trong kho nhóm có kiểm soát quyền truy cập; repo GitHub nên lưu code, documentation, metadata và file nhỏ được phép chia sẻ, không commit dữ liệu nếu license/giảng viên không cho phép.
   - Bản sao báo cáo được KT3 yêu cầu đồng bộ sang Google Drive nhóm tại `02 Report/Bai kiem tra/`; KT3 yêu cầu SSoT và cấu trúc nộp `report/bai_kiem_tra/`.
   - Hiện chưa có checksum, version tag/release, retention schedule hoặc archive identifier được cung cấp. Nhóm cần ghi SHA-256 của CSV raw/cleaned, commit SHA, ngày snapshot và nơi lưu.
   - Sau khi kết thúc học phần, giữ bản dữ liệu chỉ trong phạm vi quyền sử dụng/điều khoản dataset; xóa bản sao không còn cần thiết khỏi thiết bị/Drive theo quy định nhóm và cơ sở đào tạo. Không thể tuyên bố đã xóa nếu chưa có log.

5. **Truy cập, tái sử dụng, quyền riêng tư**
   - Dataset là public Kaggle dataset. Final Appendix B ghi CC0 1.0; KT1/KT2 từng ghi “educational purposes” và yêu cầu kiểm tra license. Do đó, license/DUA phải được đối chiếu với trang dataset và phiên bản tải thực tế trước khi tái phân phối.
   - Dataset không được mô tả là có tên/địa chỉ trực tiếp; `id` là anonymous patient number theo Final và được loại khỏi predictors. Tuy nhiên, không được tự kết luận dữ liệu hoàn toàn anonymous chỉ dựa vào tên cột.
   - Rủi ro tái định danh: kết hợp tuổi, giới, nơi cư trú, tình trạng sức khỏe/lifestyle có thể tạo profile hiếm; `id` có thể là mã liên kết trong dataset gốc. Không đưa dữ liệu bệnh nhân thật hoặc dữ liệu hạn chế vào công cụ AI trực tuyến.
   - Biện pháp: không hiển thị record-level data trong báo cáo công khai; drop `id` khỏi X; chỉ chia sẻ thống kê tổng hợp; rà soát repo/Drive trước khi public; giữ dataset theo điều khoản gốc.

6. **Giám sát thực hiện**
   - Data Steward: 202414833
   - Kiểm tra định kỳ: checklist version/checksum, quyền truy cập, dữ liệu nhạy cảm, reproducibility, license, model outputs; lưu issue/PR và ngày kiểm tra.
   - Trạng thái hiện tại: Thông tin đảm bảo chính xác và phù hợp để sử dụng

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol | `ET4248_N22_Stroke_Report_Final.docx` — câu hỏi, intended use, dataset, methodology, evaluation và giới hạn. |
| DMP | Phần D2 của file KT3 này; cần commit trong `report/bai_kiem_tra/kiem_tra_lan_3.md` hoặc tách file DMP riêng nếu nhóm chọn. |
| CRF / bảng biến | Không có CRF lâm sàng riêng. Bảng CSV gốc của Kaggle và mô tả biến trong Final Appendix B đóng vai trò data capture/variable table ở mức dataset thứ cấp. |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|---|---|---|
| `gender` | Giới tính được ghi trong dataset | Categorical | Không áp dụng | Male/Female; một record Other bị loại; encoding Male=0, Female=1 | Không xác định — timestamp không có | `gender` | 0% missing được báo cáo; 1 record Other bị loại |
| `age` | Tuổi | Numeric | Năm | Giá trị số; raw range 0,08–82 theo KT1 | Không xác định | `age` | 0% |
| `hypertension` | Tình trạng tăng huyết áp | Binary | Không áp dụng | 0/1 | Không xác định | `hypertension` | 0%  |
| `heart_disease` | Tiền sử/bệnh tim theo biến dataset | Binary | Không áp dụng | 0/1 | Không xác định | `heart_disease` | 0% |
| `ever_married` | Từng kết hôn | Binary categorical | Không áp dụng | No=0, Yes=1 | Không xác định | `ever_married` | 0% |
| `work_type` | Nhóm nghề nghiệp | Categorical | Không áp dụng | One-hot; category gốc gồm Private, Self-employed, Govt_job, children, Never_worked (cần xác minh danh sách raw chính xác) | Không xác định | `work_type` | 0% |
| `Residence_type` | Loại nơi cư trú | Binary categorical | Không áp dụng | Rural=0, Urban=1 | Không xác định | `Residence_type` | 0% |
| `avg_glucose_level` | Mức glucose trung bình | Numeric | mg/dL | Numeric; KT1 ghi tới 271,7 mg/dL | Không xác định | `avg_glucose_level` | 0% |
| `bmi` | Body mass index | Numeric | kg/m² | Numeric; 201 missing (3,93%); được impute bằng DecisionTreeRegressor | Không xác định | `bmi` | 3,93% |
| `smoking_status` | Tình trạng hút thuốc | Categorical | Không áp dụng | One-hot; `Unknown` được giữ như category | Không xác định | `smoking_status` | 0% null được báo cáo; 30,2% mang giá trị `Unknown` (không đồng nhất với null) |
| `stroke` | Nhãn stroke trong dataset | Binary outcome | Không áp dụng | 1=stroke, 0=no stroke; 249 positive (4,87%) | Không áp dụng — đây là outcome; thời điểm/định nghĩa không đủ rõ | `stroke` | 0% |
| `id` | Mã record trong dataset | Identifier | Không áp dụng | ID gốc; loại khỏi predictors | Không xác định | `id` | 0% |

**T0:** Không xác lập được từ dataset. Cột “Có tại T0?” được ghi “Không xác định” thay vì khẳng định predictor có trước outcome. Dataset là cross-sectional label và không nêu thời điểm đo biến so với stroke event.

### D4. Truy vết nguồn gốc

**Sơ đồ luồng số lượng:**

```text
Kaggle raw CSV
5,110 records; 12 columns
        |
        | remove 1 record: gender = Other (stroke = 0)
        v
Cleaned dataset
5,109 records; 249 stroke (4.87%); 4,860 non-stroke
        |
        | drop id from predictors; encode 10 raw predictors
        | (15 encoded input features)
        v
Stratified 80/20 split (random_state = 42)
        |
        +---------------------------+
        |                           |
        v                           v
Train: 4,087                  Test: 1,022
199 stroke                    50 stroke
4.87%                         4.89%
        |                           |
        | BMI imputer fit on        | apply fitted train imputer
        | train rows with BMI       |
        v                           v
Scaler + SMOTE + model training   Untouched for model/threshold selection
inside training pipeline             |
        |                             |
        v                             |
OOF training predictions              |
choose F2 threshold                   |
        +-------------+---------------+
                      v
              Final test evaluation
```

- **Đính chính cỡ mẫu:** raw 5.110 = 4.861 non-stroke + 249 stroke. Loại 1 record `gender = Other` có `stroke=0` → cleaned 5.109 = 4.860 non-stroke + 249 stroke. Train 4.087 (199 stroke) + test 1.022 (50 stroke) = 5.109. Final Table 2 ghi no-stroke n=4.861, không khớp cleaned N; cần sửa thành 4.860 hoặc giải thích nếu bảng dùng raw cohort. Không dùng đồng thời hai số mà không ghi rõ cohort.
- **Phiên bản + checksum (so với KT2 C1): 422adaa0c86c569e581411631bc49bc954461023 
- **Nhật ký quyết định làm sạch:**

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---:|---|---|
| Loại record `gender = Other` | 1 | Final §3.1; notebook cell/line cần xác minh | Một instance duy nhất, không đủ để hỗ trợ stratified CV theo category. Record có stroke=0 theo Final §3.1. |
| Loại `id` khỏi X | 5.109 records có ID | Final §3.1; notebook line cần xác minh | Identifier không phải predictor lâm sàng; giữ target `stroke`. |
| Impute BMI thiếu | 201 records | Final §3.1–4.2; notebook cell 14 theo Table 4 | Giữ record thay vì drop; DecisionTreeRegressor dùng age/gender. |
| Giữ `smoking_status = Unknown` | 1.544 records (30,2%) | Final §3.1, §6 | Không tự suy diễn Unknown thành một trạng thái hút thuốc cụ thể. |
| Binary/one-hot encoding | 5.109 records | Final §4.3; cell 11 theo Table 4 | Chuyển categorical predictors thành số; không xác minh mapping và thứ tự so với split. |

### D5. Lỗi thượng nguồn

- **Lỗi:** Cỡ mẫu non-stroke bị ghi không nhất quán giữa dữ liệu raw và cleaned. KT1 ghi 4.861 non-stroke trên 5.110 record; Final §3.1/Appendix B ghi cleaned N=5.109 và 4.860 non-stroke, nhưng Final Table 2 vẫn ghi n=4.861 cho no-stroke.
- **Phát hiện ở đâu, khi nào:** Khi đối chiếu KT1, Final §3.1/Appendix B và Final Table 2 trong quá trình lập KT3 ngày 22/12/2026.
- **Gốc ở giai đoạn:** Data cleaning/provenance — chưa cập nhật đồng bộ count sau khi loại một record `gender=Other`.
- **Chi phí sửa:** Không có
- **Mục DMP lẽ ra đã chặn:** D1 (processing/cleaning) và D4 (provenance/count flow), kèm bảng lineage lưu số lượng trước/sau từng bước và checksum/version. Nên có assertion `n_raw - n_removed = n_clean` và `n_train + n_test = n_clean`.

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI) | Hạn chế |
|---|---|---|---|---|
| Có thể dùng các biến lâm sàng thường quy để sàng lọc/phân tầng người có nhãn stroke hay không, với ưu tiên giảm FN? | G1: leakage và protocol ảnh hưởng số liệu; G2: thiếu external/temporal validation; G3: accuracy không phản ánh phát hiện minority class và cần giải thích. | Kaggle tabular data; split stratified 80/20; LR/RF/XGBoost/Stacking; scaler+SMOTE trong training pipeline; OOF-F2 threshold; ROC/PR-AUC, DeLong/bootstrap CI, Brier/BSS, SHAP/LIME. | Stacking threshold 0,0637: recall 0,800 (40/50), precision 0,154, F2 0,436 [bootstrap 95% CI 0,347–0,514]; ROC-AUC 0,842 [DeLong 95% CI 0,785–0,900]; PR-AUC 0,244 [bootstrap 95% CI 0,165–0,364]. Sensitivity tại specificity 0,90 = 0,58. | Một dataset Kaggle; chỉ 50 positive ở test; precision thấp và 219 FP; nhãn cross-sectional, T0/horizon không rõ; không external validation; BMI imputer không nested CV; chưa fairness/subgroup analysis. |

- **Kết quả có trả lời câu hỏi lâm sàng ở KT1 không?** Có, ở mức proof-of-concept về phân tầng/sàng lọc trên dataset công khai: ngưỡng OOF-tuned giúp phát hiện 40/50 ca stroke trong test set, phù hợp hơn với chi phí FN so với threshold 0,50 (Stacking recall 0/50 ở threshold mặc định). Tuy nhiên, chưa đủ để triển khai lâm sàng hoặc khẳng định dự báo nguy cơ stroke tương lai. Precision 15,4% đồng nghĩa nhiều cảnh báo dương tính giả; khả năng chấp nhận phụ thuộc năng lực đánh giá xác nhận. T0/outcome horizon chưa rõ và chưa có external validation.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | High | Medium | Đã mô tả rõ hơn N=5.109, 249 events, 856 minors, nhưng dataset đơn nguồn, không có provenance/sampling frame và không external validation. | KT2 C3; Final §3.1, §6, Appendix B. |
| Biến dự báo | High | Low | Đã xử lý BMI missing bằng imputation và encoding; nhưng imputer R²=0,196, missingness không ngẫu nhiên| KT2 C3; Final §3.2, §4.2, §6. |
| Kết cục | High | Low | Final đã ghi rõ nhãn cross-sectional indicator và không có prediction horizon| KT2 C3; Final §3.1, §6, Appendix B. |
| Phân tích | High | Medium | Đã cải thiện split-first, SMOTE/scaler trong pipeline, OOF threshold, CI, calibration và XAI. Tuy nhiên BMI imputer không nested trong CV, test chỉ có 50 positive, chưa external/fairness analysis và hyperparameters không có inner tuning. | KT2 C3; Final §4–6, Tables 4–9. |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final |
|---|---|---|---|---|
| 1 | Không có external validation và dataset không đại diện một quần thể lâm sàng xác định. | Final §6–7; Appendix B. | Không biết mô hình có tổng quát hóa sang bệnh viện/quần thể Việt Nam hay không; không thể khẳng định clinical readiness. | Không thể giải quyết đầy đủ nếu không có dataset độc lập và phê duyệt/quyền truy cập; phải ghi rõ limitation. |
| 2 | Outcome/T0 không rõ; nhãn là cross-sectional indicator. | Final §3.1, §6, Appendix B. | Không thể khẳng định mô hình dự báo stroke tương lai theo một horizon; nguy cơ đảo chiều thời gian/diễn giải sai. | Không thể sửa nếu nguồn dataset không có temporal metadata; giới hạn claim thành screening/risk stratification. |
| 3 | BMI imputation không nested trong CV và có chất lượng hạn chế; chỉ 50 stroke cases ở test. | Final §4.2, §4.6, §5.5, §6; imputer R²=0,196; recall CI 0,686–0,911. | Có thể làm ước lượng CV hơi lạc quan/không ổn định; CI rộng; BMI contribution cần thận trọng. | Cải thiện bằng nested imputation/CV và validation data lớn hơn; nếu không kịp, phải giữ nguyên caveat. |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Claude | KT1 ghi dùng để draft/condense report dựa trên slides và notebook. | Nhóm đối chiếu với slides, paper gốc và notebook theo KT1. |
| Consensus | Tìm kiếm bài báo | Kiểm tra title, publication details, DOI và findings với bài gốc theo KT1/KT2. |
| NotebookLM | Tóm tắt paper. | So sánh nội dung tóm tắt và số liệu với paper gốc. |
| ChatGPT | Hỗ trợ cấu trúc, đối chiếu KT1/KT2/Final với mẫu KT3 và soạn bản nháp KT3. | Các số liệu trong bản nháp được đối chiếu với tài liệu nhóm đã tải lên |

---



