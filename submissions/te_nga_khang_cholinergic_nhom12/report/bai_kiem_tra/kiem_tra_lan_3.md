# Bài kiểm tra lần 3 — N12 — `te_nga_khang_cholinergic`

- **Fork:** https://github.com/linhvvvvvvv/hmyt-project
- **Nhánh KT2:** `gd5-proposed-model`; **nhánh hoàn thiện cuối được ghi trong README:** `gd7-ieee-paper`.
- **Thư mục bài nộp:** `submissions/te_nga_khang_cholinergic_nhom12/report/bai_kiem_tra/`.
- **Thành viên:** NNA - 20233727; VHL - 20233775.
- **Phân công:** NNA phụ trách tổng quan y văn, đối chiếu tài liệu, tổng hợp và viết báo cáo; VHL phụ trách FAERS, chuẩn hóa thuốc, RxNorm, xây dựng và đánh giá mô hình.
- **SHA KT2:** `40aa2ec6c6d7c7c87b49ad8f0e468dcc9caa5556`.
- **Link KT1 trên Drive do nhóm cung cấp:** https://drive.google.com/file/d/1-dxseO4zaDQjzTku726xLlMsPMuxF-e6/view?usp=drive_link.
- **Ngày cập nhật KT3:** 28/12/2026.

**Kết quả chính.** Trên 39.975 báo cáo Test, RF M3 đạt ROC-AUC 0,628598 và AP 0,044361. Khi chạy lại với toàn bộ Train, nhóm tái hiện được hai chỉ số Validation của M3 đến sáu chữ số thập phân. Mục A3 tách kết quả chạy lại khỏi các chỉ số Test đã lưu.

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng tại KT3 | Bằng chứng |
|---|---|---|---|---|
| Bài toán | KT1 Phần I; KT2 C2 | Phân loại nhị phân báo cáo FAERS Q1–Q4/2025 ở người từ 65 tuổi; X gồm tuổi, giới, số mục thuốc, đặc trưng GerABS và DDI; Y=1 khi REAC ghi PT FALL | Giữ phạm vi ở cấp báo cáo. Y=0 chỉ có nghĩa báo cáo không ghi FALL, không chứng minh người đó chưa từng ngã. Không diễn giải thành dự báo nguy cơ ngã tương lai | Báo cáo Chương 3; `frozen_config.json`; metadata và cohort cuối |
| Metric chính và chi phí FP/FN | KT1 Phần I; KT2 B1 | ROC-AUC; AP được dùng để phản ánh lớp FALL hiếm. FN có thể bỏ sót báo cáo cần rà soát; FP làm tăng khối lượng rà soát | Giữ ROC-AUC và Average Precision (AP). Cohort cuối có 5.056/199.877 FALL (2,53%); accuracy đơn lẻ không phù hợp. AP không đồng nhất PR-AUC hình thang | `metrics_final.csv`; `bootstrap_ci95.csv`; `classification_threshold.csv` |
| G1 — giá trị ACB | KT1 II.2; KT2 A3 #1, #7, #10 | Kiểm tra vai trò tăng thêm của ACB 2012 | ACB 2012 được khảo sát nhưng không phải thang đo cuối. Nhóm mở rộng so sánh CALS và GerABS; mô hình cuối sử dụng GerABS. Không kết luận GerABS tốt hơn về lâm sàng | `07_THONG_KE(3).json`; metadata GerABS; báo cáo Mục 3–4 |
| G2 — giá trị thông tin thuốc | KT1 II.2; KT2 A3 #3, #5, #6, #9 | Chuẩn hóa thuốc, thêm GerABS/DDI và so với mô hình chỉ dùng thông tin cơ bản | RF M3 tăng AUC 0,022295 và AP 0,004313 so với RF M0 trên cùng Test. Mức tăng nhỏ; chưa có kiểm định ngoài | `metrics_final.csv`; `bootstrap_ci95.csv`; ablation Validation |
| G3 — cảnh báo và phân loại | KT1 II.2; KT2 A3 #4, #9 | Đánh giá riêng cảnh báo thuốc và phân loại FALL | Có 7 quy tắc R01–R07; 10.795/39.975 (27,00%) báo cáo Validation được đưa vào nhóm cần rà soát. Kiểm thử tích hợp lưu trong hồ sơ ghi nhận 15/15 đạt. Không chứng minh giảm té ngã hoặc lợi ích lâm sàng | `thong_ke_tung_luat.csv`; `thong_ke_hybrid.csv`; `kiem_thu_tich_hop.csv` |
| G4 — khả năng khái quát và báo cáo | KT1 II.2; KT2 A3 #1, #2, #3, #6, #8 | Báo cáo AUC/AP, calibration, CI và giới hạn FAERS; không so AUC khác quần thể như cùng thí nghiệm | Đã có bootstrap 1.000 lần, calibration và SHAP tổng thể. Chưa có kiểm định ngoài. Test nội bộ từng được xem trong vòng thực nghiệm trước, nên không gọi là external validation hoặc test hoàn toàn chưa tiếp xúc | `bootstrap_ci95.csv`; `calibration_bins_test.csv`; `shap_global.csv`; `metadata.json` |
| Baseline | KT1 II.2; KT2 B1 | Logistic Regression với tuổi, giới và số thuốc; AUC 0,6291, AP 0,0551 trên Test 68.590 báo cáo | Giữ nguyên số liệu KT2 như kết quả của giai đoạn trước. Baseline LR được đánh giá lại trên Validation cohort chung: AUC 0,613154, AP 0,038291. Kết quả cuối so sánh RF M0/M3 để giữ thuật toán cố định | `code/chay_baseline.py`; `results/bao_cao_baseline.txt`; `validation_metrics.csv`; `metrics_final.csv` |
| Chia tập và leakage | KT1 Phần IV; KT2 B1/C3 | Chia theo caseid; không để một caseid nằm ở nhiều tập; fit tham số học được chỉ trên Train | Cohort cuối 199.877, Train 119.927, Validation 39.975, Test 39.975; stratified 60/20/20, seed 42. Không có patient_id duy nhất nên chỉ chứng minh ở cấp caseid, không tuyên bố patient-level | `split_manifest.csv`; `frozen_config.json`; `cohort_coverage.csv` |
| Giảm nguy cơ — nguồn dữ liệu | KT2 C3 | Nêu tiêu chí chọn/loại, thiếu dữ liệu và phạm vi FAERS | Đã mô tả luồng từ 342.950 báo cáo đầu vào tới 199.877 báo cáo cohort cuối. Complete-case có thể gây selection bias; chưa có phân tích định lượng độ nhạy cho bias do loại mẫu | Báo cáo Chương 3 và 5; `cohort_coverage.csv` |
| Giảm nguy cơ — biến dự báo | KT2 C3 | Kiểm tra thời điểm thuốc, ánh xạ và loại biến hậu kết cục | Có chuẩn hóa RxNorm, GerABS, DDI và cột audit-only; không đưa `fall_reported` hoặc cột `_AUDIT_ONLY` vào X. Không xác định được thời điểm dùng thuốc trước FALL | `code/tinh_gerabs.py`; `code/tinh_ddi.py`; `frozen_config.json`; báo cáo Chương 3 |
| Giảm nguy cơ — kết cục | KT2 C3 | Định nghĩa kết cục ở cấp báo cáo, không diễn giải nhân quả | FALL=1 nếu REAC ghi PT FALL; FALL=0 nếu báo cáo không ghi nhận FALL. Không phải xác nhận không ngã ở bệnh nhân | `fall_reported`; báo cáo Chương 3 |
| Giảm nguy cơ — phân tích | KT2 C3 | Fit tiền xử lý đúng tập, Test bất biến, CI/calibration | Pipeline đặt imputer/encoder/scaler cùng mô hình; chọn mô hình/ngưỡng trên Validation. Test từng được xem trong vòng trước, nên giới hạn tính độc lập được công khai | `code/so_sanh_thuat_toan.py`; `code/danh_gia_cuoi.py`; `frozen_config.json`; metadata limitations |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi/đính chính | So với KT1/KT2 | Lý do | Bằng chứng |
|---|---|---|---|---|
| 1 | Cohort cuối đổi từ 342.948 báo cáo đủ tuổi ở baseline KT2 sang 199.877 báo cáo đủ điều kiện kỹ thuật | KT2 B1/C1 | Cần cohort chung có đầy đủ đặc trưng để so sánh M0/M3 | `cohort_coverage.csv`; báo cáo Chương 3 |
| 2 | Chia 80/20 đổi thành 60/20/20 | KT2 B1/C3 | Có Validation riêng để chọn cấu hình, hiệu chuẩn và ngưỡng | `frozen_config.json`; hash split; `cohort_coverage.csv` |
| 3 | Định nghĩa số thuốc đổi từ số hoạt chất/loại thuốc sang số mục `drug_seq` phân biệt trong báo cáo | KT2 B1 | Không gộp mất các mục thuốc có cùng hoạt chất ở nhiều `drug_seq`; không đồng nhất số mục thuốc báo cáo với số thuốc bệnh nhân thực dùng | Báo cáo Chương 3; `metadata.json`; `n_reported_drugs` |
| 4 | ACB 2012 không còn là đặc trưng cuối; GerABS 2018 được dùng trong M3 | KT2 A3 G1 | Khảo sát các thang ACB/CALS/GerABS; lựa chọn theo kết quả và độ phủ trong dữ liệu nhóm, không tuyên bố ưu việt lâm sàng | `07_THONG_KE(3).json`; metadata GerABS |
| 5 | DDInter được dùng cho đặc trưng DDI; DrugBank được khảo sát nhưng không dùng làm nguồn DDI cuối | KT2 A3 G2 | Chốt một nguồn đối chiếu và quy ước đếm theo cặp hoạt chất–mục thuốc; không khẳng định đồng dùng thực tế | `code/tinh_ddi.py`; `code/tinh_drugbank.py`; metadata DDI |
| 6 | Logistic Regression giữ vai trò baseline phương pháp; RF M0/M3 là cặp đối chứng cuối | KT2 B1/B2 | So sánh đóng góp đặc trưng trong cùng thuật toán và cùng Test | `validation_metrics.csv`; `metrics_final.csv` |
| 7 | Bổ sung calibration, bootstrap CI, SHAP, phân tích lỗi và nhánh luật R01–R07 | KT2 B4/C3 | Bổ sung đánh giá và phân biệt phân loại ML với rà soát bằng luật | `bootstrap_ci95.csv`; `shap_global.csv`; `classification_threshold.csv`; `thong_ke_hybrid.csv` |
| 8 | Loại các tệp dự đoán PRIVATE cũ khỏi bằng chứng kết quả cuối | Các lần chạy trung gian | `predictions_test_PRIVATE.csv` có 41.576 dòng/970 FALL, không khớp Test cuối 39.975/1.011; hybrid PRIVATE cũ có 54.872 dòng. Không dùng chúng để tính lại metric cuối | `kiem_tra_phien_ban.json` |
| 9 | Công khai giới hạn Test đã từng được xem ở vòng trước | KT2 C3 | Không thể gọi Test là đánh giá hoàn toàn độc lập hoặc external validation | `metadata.json` limitations; báo cáo Mục 5 |
| 10 | Hoàn thiện tài liệu và kiểm tra lại mô hình | KT3, 28/12/2026 | Bổ sung đường cong học, khóa phiên bản, sửa thông tin [35] và bổ sung các bản PDF. Xem A3, B1 và C2. |

**Đính chính cách đọc liên kết KT2.** Ba đường dẫn ở A1 dẫn tới trang toàn văn của Frontiers. Khi tra DOI, bỏ phần đường dẫn `/full` theo bảng B5. Nội dung KT2 được giữ nguyên.

## A. Pipeline end-to-end và tính tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart TD
 A["FAERS Q1–Q4/2025: DEMO, DRUG, REAC, THER"] --> B["Lọc tuổi, chọn caseversion cao nhất, tạo nhãn FALL"]
 B --> C["Tách hoạt chất và chuẩn hóa RxNorm"]
 C --> D["Tính ACB/CALS/GerABS theo danh mục"]
 C --> E["Đối chiếu DDInter và khảo sát DrugBank"]
 D --> F["Cohort chung đủ đặc trưng: 199.877 báo cáo"]
 E --> F
 F --> G["Manifest cố định: 60/20/20, seed 42"]
 G --> H["Fit tiền xử lý và mô hình trên Train"]
 H --> I["Validation: chọn đặc trưng/thuật toán, calibration, ngưỡng"]
 I --> J["Test: RF M0/M3, AUC/AP, bootstrap, calibration"]
 C --> K["R01–R07 trên Validation"]
 I --> L["Nhánh hybrid: ML và luật tách biệt"]
 K --> L
 J --> M["Bảng/hình báo cáo và IEEE Paper"]
 L --> M
```

| Bước | Script/notebook | Đầu vào | Đầu ra và phiên bản | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| Thu thập/tổng hợp | Tài liệu `README_VI.txt`; không có script lọc raw FAERS hoàn chỉnh trong gói hiện tại | FAERS 2025 Q1–Q4, DEMO/DRUG/REAC/THER | 342.950 báo cáo đầu vào; 1.710.030 dòng thuốc; raw SHA từng quý chưa được lưu trong hồ sơ | KT2 M3–M4 | VHL xử lý; NNA rà nguồn và tiêu chí |
| Tách hoạt chất | `code/tach_hoat_chat_csv.py` | Danh sách thuốc FAERS | Danh mục hoạt chất và bảng từng dòng thuốc đã tách | `gd5-proposed-model`, cập nhật ở `gd7-ieee-paper` | VHL |
| RxNorm | `code/xac_minh_rxnorm.py` | Danh mục hoạt chất | Bảng khớp, cần rà và snapshot; snapshot hash trong metadata là `a19f40f2c5b7d14a242fb8dda02fa1795e15a475c38f85b5030d3d6597695597` | gd5/gd7 | VHL |
| Thang kháng cholinergic | `code/tinh_acb.py`, `tinh_cals.py`, `tinh_gerabs.py` | Thuốc chuẩn hóa, ACB 2012/CALS 2022/GerABS 2018 | `07_THONG_KE(3).json`; bảng GerABS 48.342.278 byte theo metadata tệp | gd7 | NNA rà y văn/thang đo; VHL triển khai đặc trưng |
| DDI | `code/tinh_ddi.py`, `code/tinh_drugbank.py` | Thuốc chuẩn hóa, DDInter/DrugBank | `05_ML_GHEP_DDI.csv`; metadata DDI và đặc trưng cặp thuốc | gd7 | VHL |
| Cohort/split | `code/chay_baseline.py`, `code/so_sanh_thuat_toan.py`, `code/danh_gia_cuoi.py` | Đặc trưng, nhãn FALL, caseid | Manifest 199.877 báo cáo; Train 119.927, Validation 39.975, Test 39.975; hash split trong frozen config | gd7 | VHL |
| So sánh thuật toán/ablation | `code/so_sanh_thuat_toan.py`; `code/tong_hop_ablation.py` | Cohort chung và `validation_metrics.csv` | 12 cấu hình LR/RF/XGB trên Validation; ablation tổng hợp từ CSV đã lưu, không huấn luyện lại ở bước tổng hợp | gd7; gói bổ sung ngoài repo | VHL thực nghiệm; NNA tổng hợp |
| Rule-based/hybrid | `code/chay_rule_based.py`, `code/chay_hybrid.py` | Thuốc, DDI, điểm ML trên Validation | R01–R07; `thong_ke_hybrid.csv`; kiểm thử tích hợp 15/15 | gd7 | VHL triển khai; NNA rà quy tắc/y văn |
| Đánh giá cuối | `code/danh_gia_cuoi.py` | M0/M3 và đầu vào đóng băng | `metrics_final.csv`, `bootstrap_ci95.csv`, `shap_global.csv`, `frozen_config.json` | gd7 | VHL thực nghiệm; NNA phân tích |
| Báo cáo/Paper | `report/` | Output tổng hợp và nguồn y văn | Báo cáo, IEEE Paper, slide và poster | gd7 | NNA chủ trì; VHL kiểm tra số liệu |

### A2. Điểm kiểm soát trong pipeline

| Bước phụ thuộc dữ liệu | Cách xử lý và tập fit | Bằng chứng |
|---|---|---|
| Chia tập | Chia theo `caseid`, stratified 60/20/20, random_state=42; cùng manifest dùng cho các thực nghiệm cuối | `code/chay_baseline.py`; `code/so_sanh_thuat_toan.py`; `code/danh_gia_cuoi.py`; hash split trong `frozen_config.json` |
| Kiểm tra trùng | Mã kiểm tra `split.caseid.duplicated().any()` và nhãn split hợp lệ; manifest dùng `caseid` làm đơn vị chia. Đây là kiểm tra duy nhất của caseid trong manifest, không phải patient_id | `code/so_sanh_thuat_toan.py:L74`; header manifest gồm `primaryid`, `caseid`, `split` |
| Imputer | `SimpleImputer(strategy="median")` nằm trong pipeline và fit trên Train; áp dụng tham số đã fit cho Validation/Test | `code/so_sanh_thuat_toan.py`; `code/danh_gia_cuoi.py` |
| Encoder | `OneHotEncoder(handle_unknown="ignore")` cho giới tính, fit trong pipeline trên Train | `code/so_sanh_thuat_toan.py`; `code/danh_gia_cuoi.py` |
| Scaler | StandardScaler chỉ dùng trong nhánh Logistic Regression và nằm trong pipeline fit trên Train; RF/XGB không cần chuẩn hóa theo cùng cách | `code/chay_baseline.py`; `code/so_sanh_thuat_toan.py` |
| Chọn đặc trưng/thuật toán | So sánh M0/M1/M2/M3 và LR/RF/XGB trên Validation; không dùng Test để chọn cấu hình trong quy trình cuối | `code/so_sanh_thuat_toan.py`; `validation_metrics.csv` |
| SMOTE/oversampling | Không dùng SMOTE/augmentation trong pipeline mô hình cuối. LR/RF dùng class_weight; XGB dùng sample weight cân bằng | `code/so_sanh_thuat_toan.py`; `frozen_config.json` |
| Siêu tham số | RF: 100 cây, max_depth=8, min_samples_leaf=30, class_weight=balanced, seed 42, n_jobs=4. Cấu hình được cố định; không có tối ưu siêu tham số tự động | `code/so_sanh_thuat_toan.py`; `frozen_config.json` |
| Calibration | Sigmoid calibration trên Validation; M0 và M3 hiệu chuẩn riêng | `code/danh_gia_cuoi.py`; `frozen_config.json` |
| Ngưỡng | Chọn F1 cao nhất trên Validation; nếu hòa chọn ngưỡng cao hơn. Ngưỡng M3 ghi nhận là 0,039655783371618736 | `classification_threshold.csv`; `frozen_config.json`; `code/danh_gia_cuoi.py` |

**Kiểm soát giao nhau giữa tập.** Mã kiểm tra manifest phát hiện `caseid` trùng và nhãn split ngoài ba giá trị train/validation/test tại `code/so_sanh_thuat_toan.py:L74`; manifest cố định có 199.877 báo cáo, ba tập có tổng đúng 199.877. Điều này chỉ chứng minh không giao nhau ở cấp báo cáo `caseid`. FAERS không cung cấp patient_id duy nhất, vì vậy không thể khẳng định các tập độc lập theo bệnh nhân. Manifest có các trường `primaryid`, `caseid`, `split`, `n_reported_drugs`, `n_unique_meds_canonical`, `fall_reported_manifest`.

**T0 và biến có sẵn.** Không xác định được T0 tiền biến cố đáng tin cậy từ FAERS. Mô hình phân loại hồi cứu tại thời điểm báo cáo được ghi nhận; không tuyên bố dự báo tương lai. X gồm tuổi, giới, số mục thuốc báo cáo, tổng điểm GerABS theo mục thuốc và số cặp DDI theo quy ước hoạt chất–mục thuốc. `fall_reported` là nhãn, không đưa vào X. Các cột audit-only về phản ứng/ngày biến cố không được dùng làm biến dự báo. Không xác minh được mọi thuốc đã được dùng trước FALL hoặc dùng đồng thời.

### A3. Tái lập và đối chiếu kết quả

**Trạng thái tái lập.** Có cấu hình đóng băng, manifest, mã nguồn mô hình và các bảng metric tổng hợp. Tuy nhiên, chưa có bằng chứng một bản clone sạch đã chạy thành công toàn bộ từ dữ liệu FAERS raw đến kết quả cuối. Mã lọc trực tiếp từ các tệp ASCII gốc chưa được khôi phục đầy đủ; do đó quy trình hiện tại có thể truy vết các bước từ dữ liệu đã xử lý và output đã lưu, nhưng chưa chứng minh end-to-end từ raw. Lệnh chạy được ghi trong README của nhóm.

**Môi trường chạy bổ sung.** Windows, Python 3.13.14, NumPy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, XGBoost 3.4.1, matplotlib 3.11.2, SciPy 1.18.1 và SHAP 0.54.1.

| Chỉ số | KT2 B1 | Kết quả cuối được báo cáo | Tái lập độc lập từ clone sạch | Giải thích |
|---|---|---|---|---|
| Logistic Regression ROC-AUC | 0,6291; Test 68.590 báo cáo | 0,613154 trên Validation 39.975 | Chưa xác nhận | Khác cohort, split và cách định nghĩa số thuốc; không so trực tiếp |
| Logistic Regression AP | 0,0551 | 0,038291 trên Validation 39.975 | Chưa xác nhận | Khác cohort và tỷ lệ FALL |
| RF M0 Test | Chưa có ở KT2 | AUC 0,606302; AP 0,040048 | Chưa xác nhận | Đối chứng cuối trên Test 39.975, 1.011 FALL |
| RF M3 Test | Chưa có ở KT2 | AUC 0,628598; AP 0,044361 | Chưa xác nhận | Mô hình thêm GerABS và DDI trên cùng Test |
| M3 − M0 | Chưa có ở KT2 | ΔAUC +0,022295; ΔAP +0,004313 | Chưa xác nhận | Bootstrap ghép cặp; KTC 95% ΔAUC [0,012396; 0,031348], ΔAP [0,000854; 0,008834] |
| Calibration M3 | Chưa có | Brier giảm từ 0,229093 xuống 0,024517 | Chưa xác nhận | Hiệu chuẩn sigmoid trên Validation |
| Hybrid | Chưa có | 10.795/39.975 báo cáo Validation cần rà soát; 15/15 kiểm thử tích hợp đạt | Chưa xác nhận | Chỉ số độ bao phủ và kiểm thử logic, không phải độ chính xác lâm sàng |

**Ablation trên Validation.** Gói vòng 2 tổng hợp 12 cấu hình đã lưu tại `validation_metrics.csv`, cùng cohort Train 119.927, Validation 39.975 và 1.011 FALL. Bước tổng hợp không fit mô hình mới, không sử dụng Test. Δ được tính bằng cấu hình đang xét trừ cấu hình đầy đủ cùng thuật toán.

| Thuật toán | Cấu hình | ROC-AUC | AP | Δ AUC so với full | Δ AP so với full |
|---|---|---:|---:|---:|---:|
| LR | Full (M3) | 0,614490 | 0,038907 | 0,000000 | 0,000000 |
| LR | Remove GerABS | 0,614670 | 0,038890 | +0,000180 | -0,000016 |
| LR | Remove DDI | 0,613089 | 0,038300 | -0,001401 | -0,000607 |
| LR | Remove cả hai (M0) | 0,613154 | 0,038291 | -0,001336 | -0,000616 |
| RF | Full (M3) | 0,627213 | 0,042486 | 0,000000 | 0,000000 |
| RF | Remove GerABS | 0,618392 | 0,041919 | -0,008821 | -0,000567 |
| RF | Remove DDI | 0,614867 | 0,041513 | -0,012346 | -0,000974 |
| RF | Remove cả hai (M0) | 0,602303 | 0,039107 | -0,024910 | -0,003379 |
| XGB | Full (M3) | 0,626293 | 0,040938 | 0,000000 | 0,000000 |
| XGB | Remove GerABS | 0,624048 | 0,042339 | -0,002245 | +0,001401 |
| XGB | Remove DDI | 0,615340 | 0,040064 | -0,010953 | -0,000874 |
| XGB | Remove cả hai (M0) | 0,611751 | 0,040443 | -0,014543 | -0,000495 |

RF M3 có AUC/AP cao nhất trong 12 cấu hình Validation. Với RF, bỏ GerABS hoặc DDI đều làm giảm AUC và AP; bỏ cả hai làm giảm AUC 0,024910. Kết quả không đồng nhất giữa thuật toán: XGB có AP cao hơn khi bỏ GerABS. Đây là phân tích đóng góp trên Validation, không phải bằng chứng nhân quả. Kết quả ablation đã được tổng hợp từ output lưu, không phải một lần huấn luyện mới.

#### Đường cong học của RF M3

`code/kiem_tra_learning_curve.py` đối chiếu SHA-256 của `05_ML_GHEP_GerABS_2018.csv`, `05_ML_GHEP_DDI.csv` và `split_manifest.csv` với `results/danh_gia_cuoi/frozen_config.json` trước khi huấn luyện. Nhóm dùng mẫu phân tầng từ Train, seed 42, 100 cây, độ sâu tối đa 8 và ít nhất 30 quan sát mỗi lá. Tập Validation cố định có 39.975 báo cáo, gồm 1.011 FALL.

| Train | Số báo cáo | AUC Train | AP Train | AUC Validation | AP Validation | Giây fit |
|---|---:|---:|---:|---:|---:|---:|
| 20% | 23.985 | 0,707950 | 0,075877 | 0,611842 | 0,036526 | 0,708878 |
| 40% | 47.970 | 0,696843 | 0,082464 | 0,620520 | 0,039880 | 0,786944 |
| 60% | 71.956 | 0,677307 | 0,076271 | 0,620262 | 0,040268 | 1,160205 |
| 80% | 95.941 | 0,672038 | 0,077227 | 0,624018 | 0,042447 | 1,646475 |
| 100% | 119.927 | 0,667424 | 0,073480 | 0,627213 | 0,042486 | 2,067083 |

Chênh lệch AUC giữa Train và Validation giảm từ 0,096108 xuống 0,040211. AP Validation chỉ tăng 0,000039 từ mức 80% lên 100%. Một seed và một tập Validation chưa đủ để kết luận mô hình đã hết quá khớp. Lần chạy này không đánh giá lại Test. Ba tệp `learning_curve.csv`, `learning_curve.png` và `metadata.json` nằm trong `results/learning_curve/`.

## B. Review

### B1. Review tự động ngày 28/12/2026

Sau khi đẩy commit `c86345c` lên `gd7-ieee-paper`, nhóm thu được báo cáo trực tuyến của `review_project.py` v1.0.0. Log không in SHA đầy đủ. Công cụ quét 96 tệp, gồm 17 script Python, 6 tài liệu báo cáo và 41 mục BibTeX. Kết quả phân tích tĩnh gồm **37 đạt, 5 cảnh báo, 1 chưa đạt, 5 cần giảng viên đánh giá và 6 không áp dụng**. Công cụ thiếu pdftotext nên phạm vi đọc nội dung PDF bị hạn chế.

| Hạng mục FINAL | Kết quả tự động | Bằng chứng |
|---|---|---|
| IEEE Paper | 5/5 đạt | CRediT và khai báo AI trong Paper, kèm `docs/ai_disclosure_log.md` |
| Tái lập mã nguồn | 5/5 đạt | 34/34 gói khóa phiên bản và lệnh cài đặt tại README.md dòng 97 |
| Slide | 1/1 đạt | PDF và PPTX trong `slides/`, mã lớp 176336 |
| Vấn đáp | Giảng viên đánh giá | Phản biện trực tiếp |

Kết quả trên thay cho bảng trạng thái cũ tại `270a803a09fb03cf0047e9cf23deb43e56a515f2`. Kiểm tra cấu trúc bằng validator được ghi nhận đạt ở commit đường cong học. Bản có thêm KT3 cần được kiểm tra riêng.

### B2. Xử lý các phát hiện

| Mã và mức | Vị trí | Nhận định và xử lý | Phụ trách |
|---|---|---|---|
| I.CITATION_INTEGRITY · Chưa đạt | KT2 dòng 32, 33, 36 và references.bib | Tách hậu tố URL khi tra DOI. B5 giải trình thêm tám nguồn dùng URL. Scanner vẫn báo lỗi. | NNA |
| T.SYNTHETIC_DOC · Cảnh báo | KT3 A1, D1 | Mô hình dùng báo cáo FAERS thật. Các ví dụ kiểm thử logic không tham gia huấn luyện. | NNA |
| M1.GIT · Cảnh báo | Lịch sử thư mục nhóm | 4/57 commit đúng mẫu. Giữ lịch sử và ghi các mốc mới ở C2. | VHL, NNA |
| M3.ABLATION · Cảnh báo | Paper dòng 101, so_sanh_thuat_toan.py dòng 95–115 | Công cụ nhận diện một phần. Bảng A3 đối chiếu 12 cấu hình trên cùng Validation. | VHL |
| M3.TRACKING · Cảnh báo | chay_mo_hinh_ket_hop.py dòng 118 | Có CSV theo dõi chỉ số và thời gian. Chưa có dashboard hoặc lịch sử từng epoch. | VHL |
| I.RESULT_TRACE · Cảnh báo | KT2 dòng 54, 97 và KT3 D4 | Scanner khớp 7/21 số liệu. Tách số liệu y văn, baseline cũ và cohort cuối như dưới đây. | VHL, NNA |

Trong KT2, 1.197 là cỡ mẫu của Dinh. Baseline có 342.948 báo cáo, gồm 274.358 Train và 68.590 Test với 1.986 FALL trên Test (AUC 0,6291, AP 0,0551). Mốc 342.950 thuộc bước tổng hợp ban đầu. Cohort cuối có 199.877 báo cáo. Nhóm dùng bảng chỉ số cuối và loại bản dự đoán PRIVATE cũ khỏi phép đối chiếu.

### B3. Review nội bộ qua Pull Request

Chưa có đủ liên kết cho hai PR nội bộ để xác nhận tác giả, người review độc lập, nhận xét và commit sửa tương ứng. Các commit ở C2 chứng minh thay đổi trên fork. Việc đánh giá quy trình review còn mở.

### B4. Biomedical Reproducibility Checklist

| Mục | Đạt/Chưa | Bằng chứng | Trạng thái và giới hạn |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | Đạt một phần | FAERS Q1–Q4/2025; FDA; metadata RxNorm/GerABS/DDI | Nguồn FAERS được nêu; điều khoản DDInter/DrugBank và quyền phân phối từng bảng bên thứ ba cần được rà trước khi public. Không có patient_id duy nhất; không đăng tệp mức hồ sơ/PRIVATE |
| Chia theo bệnh nhân và assert | Chưa | Manifest chia theo caseid; 60/20/20; hash split | Không có patient_id duy nhất; chứng minh được ở cấp caseid, không thể tuyên bố patient-level |
| Scaler/imputer/encoder/chọn đặc trưng/SMOTE chỉ fit Train | Đạt một phần | `code/so_sanh_thuat_toan.py`; `code/danh_gia_cuoi.py` | Imputer/encoder/scaler nằm trong pipeline fit Train; chọn cấu hình/ngưỡng trên Validation; không dùng SMOTE. Test từng được xem ở vòng trước |
| Cố định random seed | Đạt theo cấu hình | `frozen_config.json`; metadata bootstrap | random_state=42; bootstrap seed=42; cần clone sạch để xác nhận tái lập |
| Môi trường và README | Đạt kiểm tra tĩnh | requirements.txt và README.md | 34 gói khóa phiên bản. Phạm vi chạy lại ở A3. |
| Sensitivity, specificity, F1, ROC-AUC, PR-AUC/AP và CI | Đạt một phần | `metrics_final.csv`; `bootstrap_ci95.csv`; `classification_threshold.csv` | Có AUC/AP, sensitivity/specificity/F1 tại ngưỡng và CI bootstrap cho chỉ số chính. AP không được đổi tên thành PR-AUC hình thang; CI của mọi metric tại ngưỡng chưa được xác nhận đầy đủ |
| XAI và phân tích lỗi | Đạt một phần | `shap_global.csv/png`; `classification_threshold.csv`; confusion matrix | Có SHAP tổng thể và ma trận nhầm lẫn; chưa xác minh ví dụ local SHAP đúng phiên bản cuối |
| Số liệu truy vết được tới output | Đạt một phần | `metrics_final.csv`; `bootstrap_ci95.csv`; `cohort_coverage.csv`; audit JSON | Bảng tổng hợp và confusion matrix đã được đối chiếu; không huấn luyện lại từ clone sạch |
| Truy vết tài liệu | Một phần | B5 | Còn cảnh báo về cách trích DOI và tám nguồn dùng URL. |
| Khai báo AI | Đạt kiểm tra tĩnh | Paper và docs/ai_disclosure_log.md | F.AI_DISCLOSURE được nhận diện. |

### B5. Review lại y văn và phép so sánh

**Đối chiếu KT1–KT2.** Bản KT1 PDF gồm 5 trang, không có ma trận 10 bài dạng bảng 8 trường; phần tài liệu cuối nêu Dinh et al. (2023) và Liu et al. (2025) là hai nghiên cứu chính, cùng nguồn FDA và tài liệu học phần. KT2 A2 có ma trận 10 bài khác nhau: Dinh, Lin, Liu, Delvallée, Kim, Larrañaga, Xu, Yang, Jøsendal và Vennard. Vì vậy, so với danh mục nghiên cứu có thể xác định trong bản KT1, KT2 mở rộng thêm Lin, Delvallée, Kim, Larrañaga, Xu, Yang, Jøsendal và Vennard; Dinh và Liu được giữ lại. Không có căn cứ ghi bài nào bị loại khỏi một ma trận KT1 10 bài vì ma trận đó không xuất hiện trong bản KT1 đang lưu. Kết luận này không thay thế việc đối chiếu workbook Literature Review gốc.

**Ba số liệu chọn kiểm tra:** dùng seed 42 trên 10 chỉ mục KT2 A2; các chỉ mục được chọn là #2, #1 và #5. Bảng ghi kết quả đối chiếu trước đây. Trong ba bài, bộ PDF cuối chỉ có bài Dinh.

| Bài | Số liệu được kiểm tra | Vị trí nguồn | Kết quả |
|---|---|---|---|
| #2 Lin et al. (2025) | Rural RF AUC 0,732; urban LR 0,727; urban RF 0,724 | DOI 10.3389/fpubh.2025.1597853, Table 3 | Khớp Table 3; abstract có cách nêu khác, nên giữ số theo bảng và ghi rõ |
| #1 Dinh et al. (2023) | Baseline AUC 0,712; mô hình tốt nhất 0,732; external 0,632 | DOI 10.1371/journal.pone.0280907, Table 2 và mục External validation | Khớp cách tách phát triển và kiểm định ngoài; không gộp hai tập |
| #5 Kim et al. (2026) | Logistic Regression AUC 0,705 | DOI 10.3390/jcm15155824, PDF trang 7/14, Table 2, independent test set | Khớp số liệu được trích trong KT2 |

**Đối chiếu trích dẫn.** Ba chuỗi mà công cụ gửi tra cứu kèm hậu tố đường dẫn trang toàn văn. Bảng sau ghi DOI riêng theo hai nguồn trong hồ sơ.

| Bài | KT2 A1 / A2 (dòng) | references.bib (dòng) | DOI |
|---|---|---|---|
| Lin | 32 / 55 | 315 | 10.3389/fpubh.2025.1597853 |
| Liu | 33 / 56 | 40 | 10.3389/fpubh.2025.1628493 |
| Larrañaga | 36 / 59 | 323 | 10.3389/frai.2026.1852439 |

Trong 41 mục, 33 mục có trường DOI. Bảy nguồn web gồm FDA [12], DailyMed [13], FAERS [14], MedDRA [15], RxNorm [16], FOSSBK [21] và DrugBank [30]. Bài của Lundberg và Lee [29] dùng arXiv:1705.07874. Việc đối chiếu định dạng chưa xác nhận độc lập toàn bộ nội dung trích dẫn.

**Đối chiếu 10 bài và [23].** STT 1–10 trong workbook cuối tương ứng [37], [38], [31], [3], [32], [33], [39], [34], [35], [36] trong báo cáo. STT 10 ứng với [36]. Tài liệu [23] là *Datasheets for Datasets* của Gebru và cộng sự. Hai bài chung giữa danh mục KT2 và workbook cuối là Dinh (#1 KT2) và Jøsendal (#9 KT2).

**So sánh với y văn bằng kết quả cuối.** RF M3 đạt AUC 0,628598, AP 0,044361 trên Test FAERS; Dinh báo cáo external c-statistic 0,632 trên đoàn hệ theo dõi FALL 6 tháng; Liu đạt AUC 0,8719 trên 977 người trong khảo sát cộng đồng; Lin dùng CHARLS; Kim dự đoán ADE nói chung; Larrañaga dùng EHR và outcome ngã theo thời gian. Các nghiên cứu khác nhau về quần thể, nguồn dữ liệu, outcome, tỷ lệ lớp, biến lâm sàng, thời điểm T0 và giao thức validation. Không thể kết luận mô hình N12 tốt/kém hơn trực tiếp. So sánh công bằng trong dự án là RF M3 với RF M0 trên cùng cohort và cùng Test.

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

Ngày hoàn tất tuyệt đối và số ngày trễ không được ghi trong timeline KT2 hoặc trong các commit/output hiện có. Cột ngày hoàn tất dưới đây ghi rõ mốc bằng chứng quan sát được, không tự suy ngày thực hiện công việc.

| Việc | Phụ trách | Mốc KT2 | Ngày dự kiến theo KT2 | Ngày xong thực tế có bằng chứng | Bằng chứng | Lệch và lý do |
|---|---|---|---|---|---|---|
| Rà nguồn/làm sạch FAERS, đối chiếu nhãn/caseid | VHL — 20233775 | M3 tuần 10; rà tiếp M4 | Đã thực hiện giai đoạn baseline; rà tiếp M4 | Output cuối có tại mốc đối chiếu 28/12/2026; ngày chạy không được lưu | `cohort_coverage.csv`; báo cáo Chương 3; README dữ liệu | Không tính được số ngày vì không có ngày dự kiến tuyệt đối và timestamp hoàn tất |
| Kiểm tra tên thuốc và ánh xạ RxNorm | VHL — 20233775 | M3–M4 | Tuần 12 | Có code, bảng khớp/cần rà và snapshot trong metadata; ngày hoàn tất không được lưu | `code/xac_minh_rxnorm.py`; `03_DA_KHOP_RXNORM.csv`; `rxnorm_snapshot.csv` | Không tính được số ngày; vẫn còn giới hạn QC tên/combination |
| Tính ACB 2012 và độ phủ | VHL — 20233775 | M4 tuần 12 | Tuần 12 | ACB được khảo sát; thang cuối chuyển sang GerABS; ngày quyết định không có log | `07_THONG_KE(3).json`; metadata GerABS; báo cáo Mục 4 | Thay đổi phạm vi từ ACB sang khảo sát nhiều thang; ngày trễ không xác định |
| Chọn nguồn DDI và tính đặc trưng | VHL — 20233775 | M4–Final | Sau chuẩn hóa thuốc, chưa chốt ngày | DDI và metadata đã có ở output cuối; ngày hoàn tất không được lưu | `code/tinh_ddi.py`; `07_THONG_KE.json`; `05_ML_GHEP_DDI.csv` | Không tính được số ngày do KT2 không có ngày tuyệt đối |
| So sánh mô hình, ablation, calibration và CI | VHL; NNA tổng hợp | M4–Final | Trước báo cáo cuối kỳ, chưa chốt ngày | Metrics cuối và ablation Validation đã được lưu; ngày chạy từng cấu hình không đầy đủ | `validation_metrics.csv`; `metrics_final.csv`; `bootstrap_ci95.csv`; `ablation_study.md` | Có thêm thời gian do đổi cohort/split và bổ sung đặc trưng; số ngày không xác định |
| Hoàn thiện Literature Review, báo cáo và GitHub | NNA; VHL phối hợp | M3–Final tuần 15 | Trước nộp cuối kỳ, chưa chốt ngày | Báo cáo/Paper/README và gói sửa có tại mốc 28/12/2026; ngày nộp cuối không được xác nhận | Báo cáo, Paper, `references.bib`, README, KT2 A2 | Không tính được số ngày; thiếu timestamp nộp và commit cuối |
| Phát sinh: đổi định nghĩa số mục thuốc, thêm GerABS/DDI | VHL; NNA rà phương pháp | Final | Không có trong timeline ban đầu | Được phản ánh trong metadata và báo cáo cuối | `n_reported_drugs`; GerABS/DDI metadata | Phát sinh do cần giữ đơn vị `drug_seq` và so sánh trên cohort chung |
| Phát sinh: R07 và kiểm thử Hybrid | VHL triển khai; NNA rà quy tắc | Final | Không có ngày dự kiến | Output luật/hybrid và kiểm thử 15/15 đã được lưu | `thong_ke_tung_luat.csv`; `thong_ke_hybrid.csv`; `kiem_thu_tich_hop.csv` | Không có timeline ngày nên không tính độ trễ |
| Phát sinh: KT3, DMP và review | NNA/VHL | Final | Không có ngày dự kiến | Bản KT3 và gói bổ sung được hoàn thiện/đối chiếu ngày 28/12/2026 | KT3; `N12_fix_review_v2.zip`; `N12_fix_cuoi.zip` | Review trực tuyến ghi tại B1. SHA nộp lấy sau khi đẩy bộ bài kiểm tra |

### C2. Kỷ luật Git

Công cụ ghi nhận 4/57 commit theo quy ước (7,02%) và một tác giả. Danh sách nhánh remote tại máy nhóm có `gd5-proposed-model`, `gd6-evaluation-xai-review` và `gd7-ieee-paper`. Chưa xác minh được các nhánh gd1–gd4 hoặc chuỗi Issue theo tuần.

| Commit trên gd7-ieee-paper | Thay đổi |
|---|---|
| `b2a6e976bbef1395c493b3608cebbae724c4c72c` | Thêm CSV, biểu đồ và metadata đường cong học |
| `5db9f0d` | Cập nhật README và requirements.txt |
| `2a027d4` | Hiệu chỉnh tiêu đề, tạp chí và tập của [35] |
| `c86345c` | Bổ sung slide PPTX/PDF và PDF báo cáo, Paper |

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Đối chiếu KT1 |
|---|---|---|---|---|
| Investigation / Literature Review | NNA — 20233727 | Tổng quan y văn, ma trận 10 bài ở KT2, research gaps, rà DOI | KT2 A1–A4; `references.bib`; `doi_review.md` | Phù hợp phân công viết tổng quan trong KT2; bản KT1 dự thảo không có bảng đóng góp đủ để đối chiếu thay đổi |
| Data curation | VHL — 20233775 | FAERS, tách hoạt chất, RxNorm, cohort và manifest | `tach_hoat_chat_csv.py`; `xac_minh_rxnorm.py`; metadata; manifest | Phù hợp phân công xử lý dữ liệu trong KT2 |
| Methodology / Software / Validation | VHL — 20233775 | GerABS, DDI, baseline, RF M0/M3, ablation, calibration, đánh giá cuối | `tinh_gerabs.py`; `tinh_ddi.py`; `so_sanh_thuat_toan.py`; `danh_gia_cuoi.py` | Mở rộng so với baseline/RxNorm ban đầu của KT2; không có log phân công theo từng commit |
| Writing / Visualization / Review | NNA — 20233727; VHL — 20233775 | Báo cáo, IEEE Paper, slide, poster, bảng kết quả và kiểm tra số liệu | Báo cáo/Paper trong `report/`; KT2 B4; README | NNA chủ trì tổng hợp; VHL kiểm tra số liệu theo phân công nhóm |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro KT2 B5 | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| FALL không phải té ngã tương lai | Nhãn được tạo từ REAC trong cùng báo cáo | Giới hạn mục tiêu thành phân loại báo cáo, không suy nhân quả hoặc nguy cơ tương lai | `fall_reported`; báo cáo Chương 3/5 |
| Không có T0 và patient_id | FAERS có caseid ở cấp báo cáo, không có patient_id duy nhất | Chia theo caseid; công khai giới hạn không chứng minh patient-level | Manifest; `cohort_coverage.csv`; metadata |
| Mất cân bằng/reporting bias | 5.056/199.877 báo cáo có FALL, khoảng 2,53% | Dùng class_weight, AP, calibration và bootstrap; không diễn giải tần suất báo cáo thành tỷ lệ ngã | `metrics_final.csv`; `frozen_config.json` |
| Tên thuốc, thiếu thời gian phơi nhiễm và DDI | Có mapping chưa giải quyết, không chứng minh thuốc dùng đồng thời | RxNorm, danh mục GerABS, DDInter; không gán 0 cho thuốc chưa xác minh; mô tả complete-case | `07_THONG_KE(3).json`; metadata DDI; báo cáo Chương 3 |
| Lệch phiên bản output | Predictions Test PRIVATE cũ không khớp cohort cuối; RxNorm snapshot cũ có hash khác hash đóng băng | Loại file cũ khỏi kết quả cuối; lưu audit tổng hợp; chỉ dùng metrics_final và metadata có cohort 39.975 | `kiem_tra_phien_ban.json`; frozen config |

| Ngày ghi nhận | Quyết định kỹ thuật | Phương án cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| 28/12/2026 — ngày ghi nhận trong hồ sơ, không khẳng định ngày quyết định ban đầu | Chốt split 60/20/20 | Giữ split 80/20 của KT2 hoặc tách Train/Validation/Test | Cần Validation để chọn mô hình/ngưỡng; lưu manifest để các thực nghiệm dùng cùng split | `frozen_config.json`; cohort coverage; manifest |
| 28/12/2026 — ngày ghi nhận trong hồ sơ | Chọn GerABS 2018 thay ACB 2012 làm đặc trưng kháng cholinergic cuối | ACB 2012, CALS 2022, GerABS 2018 | Khảo sát nhiều thang và dùng GerABS trong mô hình cuối; không tuyên bố thang nào tốt hơn lâm sàng | `07_THONG_KE(3).json`; metadata GerABS |
| 28/12/2026 — ngày ghi nhận trong hồ sơ | Chọn RF M0/M3 để so đóng góp đặc trưng cuối | LR, RF, XGB | Dùng cùng thuật toán để tách ảnh hưởng của GerABS/DDI khỏi khác biệt thuật toán; lựa chọn trước trên Validation | `validation_metrics.csv`; `metrics_final.csv` |
| 28/12/2026 — ngày ghi nhận trong hồ sơ | Giữ đếm theo `drug_seq` và không clipping tùy tiện | Đếm hoạt chất duy nhất hoặc loại giá trị lớn | Phản ánh mục thuốc báo cáo và giữ quy ước đặc trưng; không gọi là số thuốc thực dùng/liều | `metadata.json`; báo cáo Chương 3 |
| 28/12/2026 — ngày ghi nhận trong hồ sơ | Giữ nhánh ML và rule-based độc lập | Dùng xác suất ML làm hard-stop | Không để mô hình chưa kiểm định lâm sàng tự động quyết định cảnh báo cứng | `thong_ke_hybrid.csv`; báo cáo Chương 4 |

**Rủi ro còn lại:** chưa có kiểm định ngoài; complete-case có thể gây selection bias; FAERS không có T0/patient_id; không xác định được đồng dùng thuốc; chưa có tái lập raw-to-final từ clone sạch; chưa xác minh đủ hai PR nội bộ; chưa có log commit/Issue đầy đủ;  quyền phân phối dữ liệu bên thứ ba cần rà soát.

## D. Quản lý dữ liệu nghiên cứu (RDM)

### D1. Vòng đời dữ liệu

| Giai đoạn/lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch/DMP | Xác định FAERS 2025 Q1–Q4, tuổi ≥65, outcome FALL ở cấp báo cáo; mô tả Protocol trong báo cáo và KT2 | KT1/KT2; báo cáo Chương 1/3; datasheet | DMP chính thức theo RDA chưa có; D2 dưới đây là DMP rút gọn trong KT3 |
| 2. Thu thập | Dùng bảng DEMO/DRUG/REAC/THER từ FDA | FDA FAERS Quarterly Data Extract; `FAERS_2025_summary.json` | Ngày tải và raw SHA từng quý không được lưu trong hồ sơ hiện tại |
| 3. Xử lý/làm sạch | Chọn caseversion cao nhất; chuẩn hóa tuổi; giữ F/M; kiểm tra caseid, thuốc và nhãn FALL | `README_VI.txt`; báo cáo Chương 3; `cohort_coverage.csv` | Không có script lọc raw hoàn chỉnh và log file:dòng cho toàn bộ bước |
| 4. Chuẩn hóa | Dùng RxNorm; khảo sát ACB/CALS/GerABS; chọn GerABS; đối chiếu DDInter và khảo sát DrugBank | `xac_minh_rxnorm.py`; `tinh_gerabs.py`; `tinh_ddi.py`; metadata | Mapping combination/synonym/route cần QC; không phải mọi thuốc đều được xác minh |
| 5. Phân tích/tái lập | Cố định cohort/split; so sánh LR/RF/XGB trên Validation; RF M0/M3 trên Test; bootstrap, calibration, SHAP | `frozen_config.json`; `metrics_final.csv`; `bootstrap_ci95.csv`; `shap_global.csv` | Chưa xác nhận clone sạch và kiểm định ngoài; Test nội bộ từng được xem ở vòng trước |
| 6. FAIR/chia sẻ | Lưu code, datasheet, metadata, kết quả tổng hợp và báo cáo trên fork; tách file PRIVATE | Fork N12; README; `docs/ai_disclosure_log.md` | Rà điều khoản dữ liệu thứ ba và mọi tệp mức hồ sơ trước khi public |
| 7. Lưu trữ/hủy an toàn | Giữ dự đoán mức hồ sơ PRIVATE ngoài repo công khai; công khai bảng tổng hợp | Audit JSON; README; danh sách file PRIVATE cũ | Chưa có thời hạn lưu, quy trình hủy và kho lưu trữ dài hạn được nhóm phê duyệt |
| Lớp ngang: quản trị | Dùng nhánh Git, metadata, hash đầu vào và phân công NNA/VHL | KT2; README; `frozen_config.json` | Thiếu Issue, PR, shortlog và log quyết định có timestamp |
| Lớp ngang: bảo mật/riêng tư | Không công khai file predictions/hybrid PRIVATE; ưu tiên số tổng hợp | Tên file PRIVATE; audit tổng hợp | `caseid`/`primaryid` vẫn liên kết được báo cáo; cần rà từng file public và điều khoản chia sẻ |
| Lớp ngang: pháp lý/đạo đức | Dùng nguồn FAERS công khai; không dùng mô hình cho quyết định điều trị | FDA FAERS; báo cáo Chương 5 | DDInter/DrugBank và một số danh mục có điều khoản riêng; cần xác minh trước phân phối dữ liệu gốc |
| Lớp ngang: Data Steward | VHL phụ trách dữ liệu/kỹ thuật; NNA kiểm tra tài liệu và nguồn | Phân công KT2; README | Nhóm chưa có biên bản chỉ định Data Steward chính thức; trong dự án, VHL là đầu mối vận hành dữ liệu |

### D2. DMP rút gọn theo sáu thành tố

**1. Loại dữ liệu.** Dữ liệu thô là bảng FAERS Q1–Q4/2025 (DEMO, DRUG, REAC, THER), định dạng ASCII/bảng; tổng hợp ban đầu có 342.950 báo cáo và 1.710.030 dòng thuốc. Raw SHA và dung lượng từng quý chưa được lưu. Dữ liệu dẫn xuất gồm danh mục hoạt chất, RxNorm snapshot, bảng GerABS 2018 (tệp nhóm cung cấp 48.342.278 byte), bảng DDI, manifest 199.877 báo cáo, metadata JSON, metric CSV, hình ROC/PR/SHAP và báo cáo. Cohort cuối có 199.877 báo cáo, 5.056 FALL; Train 119.927, Validation 39.975, Test 39.975. File hybrid theo hồ sơ có 39.975 dòng và dung lượng ghi nhận 10.616.052 byte; tệp DDI từng được ghi nhận 50.604.394 byte. Không xác định được tệp trọng số mô hình đã serialize riêng; cấu hình và output metric được lưu. Predictions mức hồ sơ được giữ PRIVATE, không đưa vào repo công khai.

**2. Công cụ và mã nguồn.** Windows, Python 3.13.14, NumPy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, XGBoost 3.4.1, matplotlib 3.11.2, SciPy 1.18.1 và SHAP 0.54.1. Các gói được ghi trong `requirements.txt`. Mã ở `code/`, cấu hình và kết quả ở `results/`. Seed 42, bootstrap 1.000 lần.

**3. Chuẩn dữ liệu.** Dùng cấu trúc FAERS và tên cột gốc DEMO/DRUG/REAC/THER; `caseid`, `primaryid`, `drug_seq` làm khóa truy vết; RxNorm cho chuẩn hóa tên/hoạt chất; PT FALL của MedDRA làm tiêu chí nhãn; GerABS 2018 và DDInter làm danh mục tham chiếu. Dữ liệu là CSV/JSON/Markdown/PDF/DOCX. Không áp dụng DICOM, WFDB hoặc HL7 FHIR vì đây là dữ liệu báo cáo bảng, không phải ảnh/tín hiệu/EHR chuẩn hóa; hệ quả là không thể liên thông trực tiếp với hồ sơ bệnh án theo FHIR nếu không có bước mapping riêng.

**4. Bảo tồn, kho lưu trữ và thời hạn.** Code, tài liệu và kết quả tổng hợp được lưu trong fork GitHub của nhóm; các tệp dữ liệu có điều khoản riêng và predictions mức hồ sơ được giữ ngoài repo công khai. Hash SHA-256 và metadata được dùng để nhận diện phiên bản. Sau học phần, nhóm cần giữ raw/dẫn xuất trong kho nội bộ có phân quyền theo điều khoản của nguồn, chỉ chia sẻ code, datasheet và thống kê tổng hợp khi được phép; thời hạn lưu và hủy chưa có quyết định chính thức nên không ấn định thời gian giả.

**5. Truy cập, tái sử dụng và quyền riêng tư.** FAERS được FDA công bố; không đồng nhất điều khoản openFDA với điều khoản của từng gói FAERS và không suy rộng giấy phép sang RxNorm, DDInter, DrugBank hoặc danh mục thang đo. RxNorm và dữ liệu bên thứ ba cần tuân thủ điều khoản truy cập/phân phối riêng. Dữ liệu công bố không có patient_id duy nhất, nhưng `caseid`, `primaryid`, tuổi, giới, ngày, quốc gia và thuốc hiếm có thể liên kết lại một báo cáo hoặc làm tăng rủi ro tái nhận diện. Nhóm không đưa predictions/hybrid PRIVATE lên repo; chỉ dùng số tổng hợp trong báo cáo. Trước khi public phải rà file theo từng cột, loại dữ liệu mức hồ sơ và giữ thông tin tác giả theo quy định nộp bài.

**6. Giám sát thực hiện.** VHL là đầu mối Data Steward vận hành (theo phân công kỹ thuật hiện có); NNA kiểm tra tài liệu, nguồn và số liệu. Mỗi phiên bản cần ghi nguồn, phiên bản, hash, số dòng, số FALL, danh sách cột và commit; đối chiếu report/Paper/slide với `metrics_final.csv`. Tại thời điểm KT3, chưa có Issue/checklist định kỳ và biên bản chỉ định chính thức; kiểm tra phiên bản được thực hiện qua metadata và audit tổng hợp ngày 28/12/2026.

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm |
|---|---|
| Protocol | Báo cáo Chương 1 và Chương 3; KT2 C2 — mục tiêu, nguồn, tiêu chí chọn/loại, nhãn và kế hoạch phân tích |
| DMP | Datasheet FAERS và mục D2 trong KT3; chưa có maDMP JSON theo RDA |
| CRF/bảng biến | Bảng DEMO/DRUG/REAC/THER và bảng dẫn xuất GerABS/DDI theo báo cáo; không có CRF tiến cứu vì dùng dữ liệu thứ cấp |

| Tên biến/trường | Định nghĩa | Kiểu | Đơn vị | Miền/mã hóa | Có tại T0? | Nguồn gốc | % thiếu trong cohort cuối |
|---|---|---|---|---|---|---|---|
| `age_years` | Tuổi báo cáo quy về năm | Số | Năm | ≥65 và hợp lệ | Có trong báo cáo; không chứng minh trước FALL | DEMO age/age_cod | 0% theo cohort đủ điều kiện; không có raw row-level audit trong hồ sơ KT3 |
| `sex` | Giới tính ghi nhận | Category/one-hot | Không | F/M | Có trong báo cáo; không chứng minh trước FALL | DEMO sex | 0% trong cohort F/M đã chọn |
| `n_reported_drugs` | Số mục `drug_seq` phân biệt trong báo cáo | Integer | Mục thuốc | Số nguyên không âm | Có trong báo cáo; không chứng minh thuốc dùng trước FALL | DRUG drug_seq | 0% trong cohort đủ điều kiện |
| `gerabs_reported_entry_sum` | Tổng điểm đối chiếu GerABS theo quy ước mục thuốc của nhóm | Số | Điểm đặc trưng | Không âm; không gọi là điểm liều/điểm lâm sàng đã xác thực | Tính từ báo cáo và snapshot; thời điểm dùng thuốc không xác định | DRUG + RxNorm + GerABS 2018 | 0% trong cohort đủ đặc trưng; mapping chưa xác minh bị loại khỏi cohort |
| `ddi_reported_entry_pair_count` | Số cặp hoạt chất–mục thuốc được đối chiếu theo quy ước mở rộng | Integer | Cặp | Số nguyên không âm; không chứng minh đồng dùng/tương tác thật | Tính từ DRUG và DDInter; không chứng minh trước FALL | DRUG + RxNorm + DDInter | 0% trong cohort đủ đặc trưng |
| `fall_reported` | 1 nếu REAC có PT FALL; 0 nếu không ghi nhận FALL | Binary | Không | 0/1 | Là nhãn dùng huấn luyện/đánh giá, không phải biến đầu vào | REAC pt | 0% theo định nghĩa nhãn của cohort; 5.056 dương tính |
| `caseid` | Mã ca báo cáo FAERS, đơn vị chia tập | ID | Không | Mỗi caseid thuộc một split | Có trong dữ liệu báo cáo | DEMO caseid | 0% theo manifest và điều kiện cohort |
| `primaryid` | Mã phiên bản báo cáo FAERS | ID | Không | Mã báo cáo | Có trong dữ liệu báo cáo | DEMO primaryid | 0% theo manifest được cung cấp |
| `split` | Nhãn tập dữ liệu | Category | Không | train/validation/test | Được gán sau khi xác định cohort | Manifest | 0% theo cấu hình chia tập |
| `n_unique_meds_canonical` | Số hoạt chất canonical duy nhất theo quy ước snapshot | Integer | Hoạt chất | Số nguyên không âm | Đặc trưng audit trong manifest, không phải biến mô hình cuối | DRUG + RxNorm | 0% theo manifest; không so trực tiếp với `n_reported_drugs` vì khác đơn vị đếm |
| `fall_reported_manifest` | Bản nhãn FALL lưu trong manifest để kiểm tra nhất quán | Binary | Không | 0/1 | Nhãn dùng phân tầng/đối chiếu, không đưa vào X | REAC pt | 0% theo manifest |

Các tỷ lệ thiếu 0% ở trên là tỷ lệ trong cohort complete-case cuối theo metadata/cohort coverage, không phải tuyên bố rằng dữ liệu raw FAERS không thiếu. Các giá trị chưa xác minh thuốc không được thay bằng 0; chúng bị loại khỏi cohort hoặc được giữ ở trạng thái audit theo quy ước pipeline.

### D4. Truy vết nguồn gốc dữ liệu

```mermaid
flowchart TD
 A["342.950 báo cáo ban đầu; 10.499 FALL"] --> B["342.948 báo cáo sau kiểm tra tuổi; 10.499 FALL"]
 B --> C["328.108 báo cáo giới tính F/M; 10.285 FALL"]
 C --> D["290.870 báo cáo ánh xạ RxNorm đầy đủ; 8.398 FALL"]
 D --> E["286.709 báo cáo đủ GerABS; 8.173 FALL"]
 E --> F["199.877 báo cáo đủ điều kiện cohort chung; 5.056 FALL"]
 F --> G["Train 119.927; 3.034 FALL"]
 F --> H["Validation 39.975; 1.011 FALL"]
 F --> I["Test 39.975; 1.011 FALL"]
```

Đây là số báo cáo/caseid, không phải số bệnh nhân duy nhất. Cohort cuối giữ 199.877/342.950 = 58,28% báo cáo ban đầu. Các số baseline KT2 (342.948 báo cáo; Test 68.590; 1.986 FALL) thuộc cohort/split cũ và không được thay bằng số cuối hoặc so trực tiếp như cùng thí nghiệm.

**Phiên bản và checksum.** Các SHA-256 dưới đây là giá trị được ghi trong metadata/frozen configuration, không phải SHA commit Git. Hash snapshot là `a19f40f2c5b7d14a242fb8dda02fa1795e15a475c38f85b5030d3d6597695597`; hash GerABS là `ea8a574208d44d0ab75b3dc890f67593b3259df8954ad11c6fe12d72164351c2`; hash DDI là `2131278b9d8befb0a562b4b02b127893c1bf6f52282fd7ae73a1f4a0075497d0`; hash split là `abaa80e1b23cfcbabc42d5c93cd9d9adba04fe4283db942dbd922663f140a508`. `07_THONG_KE(3).json` cũng ghi snapshot SHA `a19f40...`; một snapshot RxNorm cũ đã được audit thấy không khớp hash đóng băng nên không dùng bản cũ đó làm đầu vào cuối.

| Quyết định làm sạch | Số báo cáo bị ảnh hưởng | Bằng chứng | Lý do |
|---|---:|---|---|
| Kiểm tra tuổi và loại báo cáo không hợp lệ | 2 bị loại giữa 342.950 và 342.948 | Báo cáo Chương 3; cohort coverage | Giữ đối tượng ≥65 theo tiêu chí |
| Chỉ giữ giới tính F/M | 14.840 bị loại giữa 342.948 và 328.108 | Báo cáo Chương 3 | Tạo cohort có giới tính mã hóa nhất quán; có thể gây selection bias |
| Giữ ánh xạ RxNorm đầy đủ | 37.238 bị loại giữa 328.108 và 290.870 | Báo cáo Chương 3; metadata RxNorm | Không coi thuốc chưa xác minh là không có hoạt chất |
| Giữ đủ GerABS | 4.161 bị loại giữa 290.870 và 286.709 | `07_THONG_KE(3).json`; báo cáo Chương 3 | Không gán 0 cho mapping chưa đầy đủ |
| Giữ đủ DDI/kiểm tra chéo | 86.832 bị loại giữa 286.709 và 199.877 | Metadata DDI; báo cáo Chương 3 | Cohort chung để so sánh M0/M3 |
| Không clipping tùy tiện | Không có số loại vì giá trị lớn được ghi nhận | Quy ước xử lý và báo cáo Chương 3 | Giữ dữ liệu và kiểm tra ngoại lai theo nguồn thay vì tự cắt |

### D5. Lỗi thượng nguồn

**Lỗi được phát hiện:** các tệp dự đoán Test PRIVATE cũ không khớp cohort cuối. `predictions_test_PRIVATE.csv` có 41.576 dòng và 970 FALL, trong khi Test cuối có 39.975 báo cáo và 1.011 FALL. Tệp hybrid PRIVATE cũ có 54.872 dòng, cũng không khớp cohort Validation cuối 39.975. Một snapshot RxNorm cũ có hash khác hash đóng băng. Các sai khác được phát hiện trong kiểm tra phiên bản ngày 28/12/2026.

**Gốc trong vòng đời dữ liệu:** quản lý phiên bản/provenance ở giai đoạn thu thập, chuẩn hóa và phân tích. Các file cùng tên nhưng khác snapshot/cohort có thể bị dùng lẫn nếu không khóa đồng thời hash đầu vào, manifest, số dòng và số FALL.

**Ảnh hưởng và cách xử lý:** không dùng predictions PRIVATE cũ để tính metric cuối, CI hoặc SHAP; giữ kết quả cuối theo `metrics_final.csv` và metadata cohort; tạo audit JSON ghi rõ hash và sự không tương thích. Tính lại từ tệp cũ cho M3 AUC/AP 0,617729/0,037041 chỉ minh họa sự không tương thích, không phải kết quả cuối. Chi phí giờ công và số commit sửa không được ghi trong log nên không đưa ra con số suy đoán.

**Mục DMP lẽ ra ngăn lỗi:** thành tố 1 (loại dữ liệu/định danh phiên bản), 2 (công cụ và mã nguồn), 4 (bảo tồn và kho lưu trữ), 6 (giám sát) phải quy định một nguồn sự thật duy nhất, hash đầu vào, số dòng/số nhãn, tên phiên bản và kiểm tra trước khi tính metric. Việc có metadata/hash hiện tại giúp phát hiện sai khác, nhưng chưa thay thế tái lập độc lập.

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi nghiên cứu | Gap | Phương pháp | Kết quả cuối và KTC 95% | Hạn chế |
|---|---|---|---|---|
| Thang gánh nặng kháng cholinergic có giúp phân loại FALL trong FAERS? | G1 | Khảo sát ACB 2012, CALS 2022 và GerABS 2018 trên dữ liệu nhóm | GerABS được chọn cho M3; chưa có KTC riêng so sánh tất cả thang trên cùng cohort cuối | Không chứng minh GerABS là thang lâm sàng tốt hơn; mapping và thời điểm phơi nhiễm còn hạn chế |
| GerABS/DDI có thêm thông tin so với tuổi/giới/số mục thuốc? | G2 | RF M3 so RF M0 trên cùng Test | M3 AUC 0,628598 [0,612825; 0,645240], AP 0,044361 [0,038907; 0,052981]. M0 AUC 0,606302, AP 0,040048. ΔAUC 0,022295 [0,012396; 0,031348]; ΔAP 0,004313 [0,000854; 0,008834] | Cải thiện nhỏ; AP thấp; không có kiểm định ngoài |
| Cảnh báo thuốc có thể tách khỏi phân loại FALL? | G3 | Luật R01–R07 và hybrid trên Validation | 10.795/39.975 (27,00%) báo cáo cần rà soát; 409 HARD_STOP_REVIEW, 9.287 PRIORITY_REVIEW, 1.094 MAJOR_REVIEW, 5 INCOMPLETE_REVIEW; kiểm thử tích hợp 15/15 | Luật chồng lấp; không có nhãn chuẩn hard-stop; không chứng minh giảm té ngã |
| Kết quả có khả năng chuyển giao không? | G4 | AUC/AP, calibration, bootstrap, SHAP | M3 Brier calibrated 0,024517 [0,023057; 0,026110]; sensitivity 0,194857, specificity 0,891926, precision 0,044691, F1 0,072707 tại ngưỡng đã chọn | Test nội bộ từng được xem ở vòng trước; chưa có external validation; SHAP không chứng minh nhân quả |

**Kết luận về câu hỏi lâm sàng.** Kết quả chỉ trả lời một phần câu hỏi ở mức phân loại báo cáo FAERS: bổ sung GerABS và DDI làm AUC/AP tăng nhẹ so với RF M0 trên cùng cohort. Nghiên cứu không chứng minh dự báo té ngã tương lai, không chứng minh thuốc gây té ngã, không xác định nguy cơ ở bệnh nhân riêng lẻ và không chứng minh cảnh báo làm giảm té ngã. Vì vậy, kết quả chỉ có ý nghĩa nghiên cứu dữ liệu báo cáo và ưu tiên rà soát, không dùng cho quyết định điều trị.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 C3 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao/không rõ ở đánh giá sơ bộ | Cao | FAERS tự nguyện, không đại diện quần thể; complete-case giữ 58,28% hồ sơ ban đầu | Báo cáo Chương 3/5; cohort funnel |
| Biến dự báo | Không rõ | Cao | Có chuẩn hóa RxNorm và đặc trưng GerABS/DDI; vẫn thiếu liều/thời gian phơi nhiễm và không xác định thuốc có trước FALL hay không | `frozen_config.json`; metadata GerABS/DDI; báo cáo Chương 3 |
| Kết cục | Cao nếu diễn giải thành nguy cơ tương lai | Cao | Nhãn chỉ là PT FALL có trong báo cáo; Y=0 không đồng nghĩa chưa từng ngã | REAC; `fall_reported`; báo cáo Chương 3 |
| Phân tích | Không rõ | Cao | Có split, calibration, CI và SHAP; nhưng Test nội bộ từng được xem, chưa có kiểm định ngoài và chưa tái lập clone sạch | `metadata.json` limitations; `bootstrap_ci95.csv`; audit phiên bản |

Tổng thể nguy cơ sai lệch vẫn cao. Việc bổ sung kỹ thuật đánh giá giúp minh bạch hơn nhưng không loại bỏ bias do nguồn FAERS, complete-case, outcome report-level và thiếu kiểm định ngoài.

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Có sửa trước Final không? |
|---|---|---|---|---|
| 1 | FAERS không có T0 tiền biến cố hoặc patient_id duy nhất; outcome là FALL được ghi trong báo cáo | REAC; caseid; metadata limitations | Không thể kết luận nguy cơ ngã tương lai, quan hệ nhân quả hoặc hiệu năng độc lập theo bệnh nhân | Không thể sửa bằng đổi thuật toán; cần nguồn dữ liệu theo dõi phù hợp |
| 2 | Complete-case và chuẩn hóa thuốc làm giảm mạnh cỡ mẫu; thiếu thời gian/liều và xác nhận đồng dùng | 199.877/342.950; RxNorm/GerABS/DDI metadata | Có thể gây selection bias và sai lệch đo lường; DDI không chứng minh tương tác thực tế | Có thể cải thiện báo cáo độ phủ/QC; không thể khôi phục thông tin không có trong FAERS |
| 3 | Hiệu suất phân biệt thấp và chưa kiểm định ngoài; Test nội bộ từng được xem | Test AP 0,044361; sensitivity 0,194857; metadata limitations | Không đủ cơ sở dùng làm công cụ lâm sàng hoặc ra quyết định điều trị | Cần cohort độc lập, thiết kế có T0 và xác nhận outcome; không thể khắc phục chỉ bằng diễn giải |

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm kiểm chứng lại bằng cách nào |
|---|---|---|
| ChatGPT (OpenAI) | Hỗ trợ tổ chức bản nháp KT3; đối chiếu cam kết KT1/KT2; diễn giải kết quả; rà lỗi nhất quán; chuẩn bị bảng ablation, BibTeX, README và log khai báo AI | Đối chiếu KT1/KT2, báo cáo, `metrics_final.csv`, `bootstrap_ci95.csv`, `classification_threshold.csv`, `frozen_config.json`, metadata, audit JSON và nguồn DOI. AI không được coi là nguồn khoa học độc lập. Các nội dung chưa có log commit/review/tái lập được ghi rõ là chưa xác nhận; lần chạy bổ sung chỉ dùng Train và Validation |

**Điểm thưởng.** Nhóm chưa đăng ký điểm thưởng cho hai hạng mục nâng cao. Cụ thể, nhóm chưa hoàn thiện maDMP JSON theo chuẩn RDA DMP Common Standard và chưa có minh chứng review chéo với nhóm khác theo định dạng `file:dòng`. Vì vậy, nhóm không kê khai điểm thưởng cho hai hạng mục này.
