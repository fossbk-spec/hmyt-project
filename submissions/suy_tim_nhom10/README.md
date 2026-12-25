# Heart Failure 30-Day Readmission Prediction

Đồ án học máy của **Nhóm 10** dự báo nguy cơ tái nhập viện do mọi nguyên nhân trong 30 ngày sau xuất viện ở người trưởng thành có chẩn đoán suy tim. Mỗi dự báo ứng với **một lượt xuất viện**. Trên tập Test nội bộ gồm 14.011 lượt, XGBoost đạt **ROC-AUC 0,6633** và **Average Precision (AP) 0,4143**. Ở ngưỡng 0,30, mô hình phát hiện 65,19% số lượt tái nhập viện và có 33,60% cảnh báo dương tính đúng.

## Dữ liệu, cohort và nhãn

Nguồn dữ liệu là module `hosp` của [MIMIC-IV Clinical Database v3.1 trên PhysioNet](https://physionet.org/content/mimiciv/3.1/). Nhóm lựa chọn các lượt nhập viện của bệnh nhân từ 18 tuổi trở lên, có chẩn đoán suy tim (ICD-9 `428*` hoặc ICD-10 `I50*`) tại bất kỳ vị trí chẩn đoán nào (any diagnosis position), bao gồm cả chẩn đoán chính và chẩn đoán phụ. Các lượt nhập viện được giữ lại khi thời gian nằm viện từ 24 giờ trở lên và bệnh nhân còn sống tại thời điểm xuất viện.

Script sắp xếp toàn bộ lượt nhập viện hợp lệ của từng bệnh nhân theo thời điểm nhập viện, dùng `hadm_id` để phân thứ tự khi trùng thời điểm. Trước khi lọc cohort suy tim, script tìm lượt liền kế tiếp và tính khoảng cách từ thời điểm xuất viện hiện tại đến thời điểm bắt đầu lượt đó. Nhãn `readmit_30d` bằng 1 khi khoảng cách lớn hơn 0 và không quá 30 ngày. Nhãn 0 nghĩa là **không ghi nhận tái nhập viện theo định nghĩa này trong dữ liệu nguồn**. Quy tắc này bao gồm cả lượt nhập viện theo kế hoạch nếu thỏa điều kiện thời gian.

| Tập | Fold | Lượt nhập viện | Bệnh nhân | Lượt có nhãn 1 |
|---|---|---:|---:|---:|
| Train | 2, 3, 4 | 42.045 | 16.904 | 10.517 |
| Validation | 1 | 14.010 | 5.745 | 3.503 |
| Test | 0 | 14.011 | 5.727 | 3.502 |
| **Tổng** | **0–4** | **70.066** | **28.376** | **17.522 (25,01%)** |

Nhóm dùng `StratifiedGroupKFold` với seed 42. Mọi lượt nhập viện của một `subject_id` thuộc cùng một fold. Kiểm tra trên bảng dữ liệu cuối xác nhận số bệnh nhân xuất hiện ở nhiều fold bằng 0.

## Đặc trưng và tiền xử lý

Bộ dữ liệu dùng cho kết quả chính là **`hf_model_dataset_final.csv.gz`**. Bản mở rộng `hf_model_dataset_v2_dynamic.csv.gz` bổ sung các biến về diễn biến xét nghiệm và có thể dùng cho thí nghiệm tiếp theo.

- **52 cột → 46 biến ứng viên.** Sáu cột phục vụ nhận dạng, mốc thời gian, nhãn và chia tập gồm `subject_id`, `hadm_id`, `admittime`, `dischtime`, `readmit_30d` và `cv_fold`.
- **46 → 41 biến dự báo.** EDA trên toàn cohort cho thấy năm biến OMR thiếu trên 60% gồm `egfr_last`, `sbp_last`, `dbp_last`, `bmi_last` và `weight_kg_last`. Nhóm loại năm biến này. Các nhóm biến giữ lại gồm nhân khẩu học, thông tin nhập/xuất viện, tiền sử nhập viện, chẩn đoán, thủ thuật, thuốc và xét nghiệm.
- **41 biến → 111 cột sau tiền xử lý.** Nhánh số dùng trung vị và `StandardScaler`. Bảy biến phân loại được điền bằng giá trị phổ biến nhất rồi mã hóa one-hot. Riêng `days_since_last_discharge` được điền 0 và chuẩn hóa. Biến `has_prior_admission` cho biết bệnh nhân có lượt nhập viện trước đó hay chưa.
- **Kiểm soát thời gian và rò rỉ dữ liệu.** Các xét nghiệm được lấy trong cửa sổ `admittime <= charttime <= dischtime`. Imputer, scaler và encoder được fit trong phần huấn luyện của từng fold khi tuning. Với đánh giá cuối, pipeline được fit trên Train rồi áp dụng cho Test.

## Huấn luyện và lựa chọn ngưỡng

Nhóm so sánh Logistic Regression, Random Forest, XGBoost và LightGBM trên Validation, đồng thời tinh chỉnh XGBoost và Logistic Regression. Với XGBoost, nhóm dùng `RandomizedSearchCV` thử 24 cấu hình trên ba fold nội bộ của Train. Tiêu chí chọn cấu hình là **Average Precision**, tính bằng `average_precision_score` và ghi là `pr_auc` trong các CSV. AP nội bộ tốt nhất đạt **0,4192**.

| Tham số XGBoost cuối | Giá trị | Tham số XGBoost cuối | Giá trị |
|---|---:|---|---:|
| n_estimators | 400 | learning_rate | 0.03 |
| max_depth | 3 | min_child_weight | 8 |
| subsample | 0.9 | colsample_bytree | 0.7 |
| reg_alpha | 0.01 | reg_lambda | 0.5 |
| scale_pos_weight | 1.5 | random_state | 42 |

Trên Validation, cấu hình cuối đạt ROC-AUC **0,6577** và AP **0,4076**. Ngưỡng **0,30** đạt F1 cao nhất trong dải khảo sát (**0,4430**). Nhóm khóa cấu hình và ngưỡng trước khi đánh giá trên Test.

## Kết quả Test nội bộ

Khoảng tin cậy (KTC) 95% dùng 1.000 lần bootstrap theo bệnh nhân. Mỗi lần lấy mẫu một bệnh nhân sẽ lấy kèm các lượt nhập viện của người đó.

| Chỉ số | Giá trị | KTC 95% |
|---|---:|---:|
| Độ nhạy | 0,6519 | 0,6282 đến 0,6746 |
| Độ đặc hiệu | 0,5707 | 0,5569 đến 0,5852 |
| Precision | 0,3360 | 0,3190 đến 0,3523 |
| Giá trị dự báo âm (NPV) | 0,8311 | 0,8220 đến 0,8396 |
| F1 | 0,4435 | 0,4242 đến 0,4623 |
| Accuracy | 0,5910 | 0,5812 đến 0,6015 |
| ROC-AUC | 0,6633 | 0,6492 đến 0,6772 |
| Average Precision | 0,4143 | 0,3831 đến 0,4459 |
| Brier score | 0,1791 | 0,1755 đến 0,1826 |
| Calibration intercept | -0,3749 | -0,4427 đến -0,3107 |
| Calibration slope | 1,0102 | 0,9392 đến 1,0786 |

| Kết cục quan sát | Dự báo âm | Dự báo dương |
|---|---:|---:|
| Không ghi nhận tái nhập viện | 5.998 | 4.511 |
| Có tái nhập viện | 1.219 | 2.283 |

Trong cả 10 nhóm chia theo phân vị điểm dự báo, nguy cơ dự báo trung bình cao hơn tỷ lệ biến cố quan sát. Kết quả này phù hợp với calibration intercept âm. Nhóm đánh giá calibration trên Test và giữ nguyên mô hình.

## Ablation study

Nhóm huấn luyện lại XGBoost trên cùng tập Train cho 7 cấu hình, gồm cấu hình đầy đủ 41 biến và 6 cấu hình lần lượt bỏ một nhóm đặc trưng. Các cấu hình sử dụng cùng cách chia dữ liệu theo bệnh nhân, bộ siêu tham số và ngưỡng cảnh báo 0,30.

**Kết quả chính.** Khi bỏ tiền sử nhập viện, Average Precision (AP) trên Validation giảm từ **0,4074 xuống 0,3429**. Đây là mức giảm lớn nhất trong 6 nhóm đã thử (Δ AP = −0,0645). Kết quả của cả 7 cấu hình và danh sách biến bị loại được lưu trong `ablation_rerun.csv`.

**Kiểm tra tái lập.** Trong cùng môi trường, cấu hình đầy đủ của ablation và script `09_final_test_xgboost.py` chạy riêng đều đạt **F1 = 0,4419 trên Test** tại ngưỡng 0,30. Kết quả đối chiếu được lưu trong `final_test_script09_rerun.csv`. F1 trên Test của lần đánh giá chính thức đã nộp là **0,4435**.

Hai tệp `ablation_results_full.csv` và `ablation_results_compact.csv` lưu kết quả ablation ban đầu để đối chiếu.

## Giải thích mô hình, phân tích lỗi và lợi ích quyết định

- **SHAP.** Trên mẫu 3.000 lượt Test, ba biến có trung bình trị tuyệt đối SHAP lớn nhất là `prior_admissions_1y`, `prior_admissions_90d` và `hemoglobin_last`. Nhóm dùng biểu đồ bar và beeswarm để giải thích toàn cục, cùng waterfall để xem xét từng ca trong môi trường xử lý dữ liệu được cấp quyền.
- **Sai số.** Trong các lượt thực sự tái nhập viện, nhóm bị bỏ sót có trung vị 0 lần nhập viện trong năm trước, so với 3 lần ở nhóm phát hiện đúng. Khoảng 43,97% lượt bị bỏ sót có điểm dự báo cách ngưỡng 0,30 tối đa 0,05.
- **Hiệu năng theo nhóm.** Độ nhạy ở nữ là 65,62% và ở nam là 64,79%. Ở nhóm từ 85 tuổi trở lên, độ nhạy là 55,43%, tương ứng tỷ lệ bỏ sót 44,57%. Trong nhóm có trường chủng tộc được gộp vào `Unknown`, mô hình phát hiện 3/37 lượt dương tính.
- **Decision Curve Analysis.** Tại ngưỡng 0,30, lợi ích ròng của mô hình là 0,02496 (KTC 95% 0,01283–0,03679), so với −0,07151 khi can thiệp cho tất cả và 0 khi không can thiệp. Theo giả định DCA, chênh lệch tương đương 22,51 can thiệp không cần thiết có thể tránh trên 100 **lượt nhập viện** so với can thiệp cho tất cả. Tác động trong thực hành cần được đánh giá tiến cứu.

## Feature Selection – Lựa chọn đặc trưng

Nhóm thực hiện phân tích bổ sung nhằm đánh giá khả năng
rút gọn bộ 41 biến đầu vào của XGBoost.

Các phương pháp được khảo sát độc lập:

- Phân tích tương quan Spearman trên Train, ngưỡng |ρ| ≥ 0,8.
- Lần lượt loại từng biến và đánh giá thay đổi AP trên Validation.
- Loại 5 biến chỉ báo sử dụng thuốc.
- Xếp hạng SHAP trên Train và thử nghiệm Top 10, 15, 20, 25, 30, 35 biến.

### Kết quả trên Validation

| Phương pháp | Số biến | AP |
|---|---:|---:|
| Full model | 41 | 0.40709 |
| Correlation filtering | 39 | 0.40749 |
| Drop drug flags | 36 | 0.40712 |
| Individual feature removal selection | 15 | 0.40148 |
| Top 20 SHAP | 20 | 0.40752 |

### So sánh trên Test

| Chỉ số | Full model | Top 20 SHAP |
|---|---:|---:|
| Số biến gốc | 41 | 20 |
| Số đặc trưng sau mã hóa | 111 | 82 |
| ROC-AUC | 0.6633 | 0.6645 |
| AP | 0.41428 | 0.41427 |
| Sensitivity | 0.6479 | 0.6511 |
| F1-score | 0.4411 | 0.4430 |
| Net Benefit tại 0.30 | 0.02375 | 0.02475 |

Cấu hình Top 20 SHAP giảm 51,22% số biến đầu vào.
Kiểm tra với ba random seed chưa cho thấy sự cải thiện
hiệu năng ổn định.

Hai cấu hình được huấn luyện lại trong cùng thí nghiệm.
Đây là phân tích bổ sung trên tập Test đã sử dụng trước đó.
Kết quả Final Test chính thức được giữ nguyên.

### Mã nguồn và kết quả thực nghiệm

Mã nguồn thực hiện lựa chọn đặc trưng được lưu tại
[16_feature_selection.py](src/16_feature_selection.py).

Các kết quả thực nghiệm được lưu trong thư mục `report/`:

| Tệp kết quả | Nội dung |
|---|---|
| [comparison.csv](report/comparison.csv) | So sánh hiệu năng của 10 cấu hình trên Validation và 2 cấu hình trên Test |
| [correlation.csv](report/correlation.csv) | Hệ số tương quan Spearman của 561 cặp đặc trưng trên Train |
| [feature_checks.csv](report/feature_checks.csv) | Đánh giá sự thay đổi hiệu năng khi lần lượt loại từng đặc trưng |
| [shap_train.csv](report/shap_train.csv) | Xếp hạng mức độ quan trọng của 41 đặc trưng gốc bằng SHAP trên Train |
| [selected.csv](report/selected.csv) | Danh sách 20 đặc trưng được giữ lại và 21 đặc trưng bị loại |
| [stability.csv](report/stability.csv) | Kiểm tra độ ổn định với ba random seed 42, 123 và 2026 |

Các biểu đồ minh họa:

- [Ma trận tương quan Spearman trên Train](report/Spearman_Train.png)
- [Top 20 đặc trưng theo SHAP trên Train](report/SHAP_Top20_Train.png)
- [Average Precision theo số lượng đặc trưng trên Validation](report/AP_Validation.png)

## Tái lập trên máy cục bộ

### 1. Môi trường và phiên bản thư viện

Môi trường Python được ghi nhận trên máy của nhóm khi chuẩn bị bản nộp cuối cùng.

- Hệ điều hành: Windows
- Phiên bản Python: 3.11.0
- Công cụ quản lý thư viện: pip

| Thư viện | Phiên bản | Vai trò |
|---|---|---|
| pandas | 2.3.3 | Đọc, xử lý và tổng hợp dữ liệu |
| numpy | 2.4.6 | Tính toán số học và xử lý mảng |
| scikit-learn | 1.8.0 | Tiền xử lý, huấn luyện, kiểm tra chéo và đánh giá mô hình |
| xgboost | 3.2.0 | Huấn luyện và tối ưu mô hình XGBoost |
| lightgbm | 4.7.0 | Huấn luyện mô hình LightGBM |
| shap | 0.51.0 | Giải thích dự đoán và mức độ đóng góp của đặc trưng |
| matplotlib | 3.10.7 | Trực quan hóa dữ liệu và kết quả thực nghiệm |

Phiên bản của bảy thư viện chính được cố định trong `requirements.txt` dựa trên kết quả `python -m pip freeze` để hỗ trợ tái lập thực nghiệm.

### 2. Chuẩn bị dữ liệu

1. Truy cập [MIMIC-IV v3.1 trên PhysioNet](https://physionet.org/content/mimiciv/3.1/) bằng tài khoản được cấp quyền.
2. Chuẩn bị các bảng `patients`, `admissions`, `diagnoses_icd`, `procedures_icd`, `prescriptions`, `d_labitems`, `labevents` và `omr` ở định dạng `.csv.gz` trong thư mục `hosp/`.
3. Giải nén mã nguồn nếu tải repository dưới dạng ZIP.

### 3. Cấu hình đường dẫn

Các script hiện sử dụng thư mục gốc mặc định `D:\MIMIC_IV_3_1`.

| Thư mục | Nội dung |
|---|---|
| `hosp/` | Dữ liệu MIMIC-IV gốc được cấp quyền |
| `processed/` | Dữ liệu trung gian và bộ dữ liệu sau tiền xử lý |
| `results/` | Kết quả huấn luyện, đánh giá và phân tích |
| `src/` | Mã nguồn Python của dự án |

Nếu dữ liệu được lưu tại vị trí khác, người dùng cần thay thế đường dẫn `D:\MIMIC_IV_3_1` trong các script thuộc `src/` và trong lệnh chạy ablation bên dưới bằng đường dẫn tương ứng trên máy cá nhân.

Dữ liệu bệnh nhân và dữ liệu dẫn xuất ở mức từng lượt nhập viện không được phân phối công khai trong repository.

### 4. Cài đặt thư viện và chạy thực nghiệm

Mở PowerShell tại thư mục chứa `README.md`, `requirements.txt` và `src/`.

Chạy lần lượt các lệnh bên dưới để cài đặt thư viện và thực hiện
các giai đoạn thực nghiệm:

- Script 01–14: Xây dựng dữ liệu, huấn luyện, tối ưu và đánh giá mô hình.
- Script 15: Thực hiện Ablation Study để đánh giá đóng góp của từng nhóm đặc trưng.
- Script 16: Thực hiện Feature Selection, huấn luyện lại các cấu hình rút gọn và kiểm tra độ ổn định.

```powershell
python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Cài đặt thư viện thất bại" }

$steps = Get-ChildItem -LiteralPath 'src' -Filter '*.py' |
    Where-Object { $_.Name -match '^(0[1-9]|1[0-4])_' } |
    Sort-Object Name
if ($steps.Count -ne 14) { throw "Cần đủ 14 script từ 01 đến 14" }
foreach ($step in $steps) {
    python $step.FullName
    if ($LASTEXITCODE -ne 0) { throw "Lỗi khi chạy $($step.Name)" }
}
python .\src\15_run_ablation.py "D:\MIMIC_IV_3_1\processed\hf_model_dataset_final.csv.gz" --output "D:\MIMIC_IV_3_1\results\ablation_rerun.csv"
if ($LASTEXITCODE -ne 0) { throw "Lỗi khi chạy Ablation Study" }

$script16 = (Resolve-Path ".\src\16_feature_selection.py").Path

$featureDir = "D:\MIMIC_IV_3_1\results\feature_selection"

New-Item -ItemType Directory -Force -Path $featureDir | Out-Null

Push-Location $featureDir

try {
    python $script16 "D:\MIMIC_IV_3_1\processed\hf_model_dataset_final.csv.gz"

    if ($LASTEXITCODE -ne 0) {
        throw "Lỗi khi chạy Feature Selection"
    }
}
finally {
    Pop-Location
}
```
Script 16 xuất sáu tệp CSV vào thư mục
`D:\MIMIC_IV_3_1\results\feature_selection` trên máy cục bộ.

Các bảng kết quả tổng hợp và biểu đồ minh họa đã được đưa vào thư mục `report/` của repository. Ba biểu đồ Feature Selection được tạo riêng từ kết quả thực nghiệm và chưa được tích hợp vào script 16.

### 5. Thứ tự thực hiện và chức năng của các script

Quy trình thực nghiệm gồm 16 script Python. Các script từ 01 đến 14 thực hiện quy trình chính từ xây dựng dữ liệu đến đánh giá và giải thích mô hình. Script 15 thực hiện Ablation Study nhằm đánh giá đóng góp của từng nhóm đặc trưng. Script 16 thực hiện Feature Selection nhằm khảo sát khả năng rút gọn bộ biến đầu vào thông qua phân tích tương quan Spearman, đánh giá đóng góp của từng biến, xếp hạng SHAP và kiểm tra độ ổn định của mô hình rút gọn.

| Script trong `src/` | Vai trò |
|---|---|
| `01_build_hf_preprocessing.py` | Xây cohort, nhãn, biến cơ sở, lịch sử nhập viện, xét nghiệm và fold. |
| `02_add_clinical_features.py` | Thêm bệnh đồng mắc, thuốc và OMR, kiểm tra chất lượng rồi xuất `processed/hf_model_dataset_final.csv.gz`. |
| `03_train_baseline.py` đến `06_train_lightgbm.py` | Huấn luyện và so sánh bốn mô hình trên Validation. |
| `07_tune_xgboost.py`, `08_tune_logistic_regression.py` | Tinh chỉnh hai mô hình trên Train và khảo sát ngưỡng trên Validation. |
| `09_final_test_xgboost.py` | Đánh giá cấu hình XGBoost cuối trên Test. |
| `10_evaluate_ci_calibration.py`, `11_shap_final_xgboost.py` | Tính khoảng tin cậy, calibration và SHAP. |
| `12_fairness_analysis.py` đến `14_decision_curve_analysis.py` | Đánh giá theo nhóm, phân tích lỗi và DCA. |
| `15_run_ablation.py` | Huấn luyện lại XGBoost cho cấu hình đầy đủ và 6 cấu hình bỏ nhóm biến. Xuất kết quả Validation và Test vào `ablation_rerun.csv`. |
| `16_feature_selection.py` | Phân tích tương quan, xếp hạng SHAP, đánh giá đóng góp từng biến và so sánh mô hình đầy đủ với mô hình rút gọn. |

### 6. Kiểm tra tính toàn vẹn của dữ liệu và kết quả tái lập

Sau khi hoàn thành bước tiền xử lý, kiểm tra mã SHA-256 của bộ dữ liệu cuối bằng PowerShell.

```powershell
Get-FileHash 'D:\MIMIC_IV_3_1\processed\hf_model_dataset_final.csv.gz' -Algorithm SHA256
```

Đối chiếu kết quả với mã SHA-256 được lưu trong `data/checksums.txt`.

Các kết quả thực nghiệm được phân biệt như sau.

| Tệp kết quả | Nội dung |
|---|---|
| `xgboost_final_test_results.csv` | Kết quả đánh giá chính thức của XGBoost trên tập Test |
| `ablation_results_full.csv` | Kết quả đầy đủ của thí nghiệm ablation ban đầu |
| `ablation_results_compact.csv` | Kết quả rút gọn của thí nghiệm ablation ban đầu |
| `ablation_rerun.csv` | Kết quả chạy lại ablation với cấu hình đầy đủ và sáu cấu hình loại nhóm đặc trưng |
| `final_test_script09_rerun.csv` | Kết quả đối chiếu khi chạy lại script 09 |
| `comparison.csv` | Kết quả so sánh các cấu hình lựa chọn đặc trưng trên Validation và Test |
| `correlation.csv` | Kết quả phân tích tương quan Spearman trên Train |
| `feature_checks.csv` | Kết quả đánh giá khi lần lượt loại từng đặc trưng |
| `shap_train.csv` | Thứ hạng SHAP của 41 đặc trưng gốc trên Train |
| `selected.csv` | Danh sách đặc trưng của cấu hình rút gọn |
| `stability.csv` | Kết quả đánh giá độ ổn định với ba random seed |

Trong lần kiểm tra tái lập, cấu hình đầy đủ của ablation và lần chạy độc lập của script 09 đều đạt F1 bằng 0,4419 trên Test tại ngưỡng 0,30. Kết quả đánh giá chính thức trước đó đạt F1 bằng 0,4435. Nhóm giữ riêng các kết quả để bảo đảm khả năng truy vết và chưa xác định được nguyên nhân chính xác của chênh lệch giữa các lần chạy.

Trong thí nghiệm Feature Selection, cấu hình đầy đủ 41 biến được huấn luyện lại để làm mốc so sánh nội bộ với các cấu hình rút gọn. Mô hình 41 biến và mô hình Top 20 SHAP lần lượt đạt F1 bằng 0,4411 và 0,4430 trên Test tại ngưỡng 0,30. Các kết quả này thuộc thí nghiệm bổ sung và được lưu riêng trong `comparison.csv`. Kết quả Final Test chính thức của nghiên cứu vẫn được giữ nguyên với F1 bằng 0,4435. Do tập Test đã được sử dụng trong lần đánh giá chính thức, kết quả so sánh mô hình rút gọn được xem là phân tích khám phá và cần được xác thực thêm trên dữ liệu độc lập.

## Tài liệu và phạm vi chia sẻ

| Tệp hoặc thư mục | Nội dung |
|---|---|
| `src/` | Mã nguồn Python phục vụ tiền xử lý, huấn luyện và đánh giá mô hình |
| `requirements.txt` | Danh sách thư viện Python đã cố định phiên bản |
| `submission.json` | Thông tin nhóm, đề tài và mốc nộp bài |
| `data/datasheet.md` | Mô tả nguồn dữ liệu, tiêu chí chọn mẫu, quyền truy cập và giới hạn sử dụng |
| `data/data_dictionary.csv` | Từ điển dữ liệu và định nghĩa các biến |
| `data/checksums.txt` | Mã SHA-256 phục vụ đối chiếu tính toàn vẹn dữ liệu |
| `report/` | Báo cáo nghiên cứu, bảng kết quả và hình minh họa tổng hợp |
| `report/references.bib` | Danh mục tài liệu tham khảo dưới định dạng BibTeX |
| `report/Phụ lục FAIR, TRIPOD+AI và PROBAST+AI` | Bảng kiểm đánh giá mức độ đầy đủ của báo cáo theo TRIPOD+AI |
| `report/kiem_tra_lan_2.md` | Nội dung tự kiểm tra tiến độ và đánh giá dự án |
| `slides/` | Slide thuyết trình của nhóm |
| `docs/ai_disclosure_log.md` | Nhật ký sử dụng công cụ AI và quá trình kiểm chứng của nhóm |

Nhóm sử dụng FAIR cho tài liệu dữ liệu, TRIPOD+AI cho báo cáo mô hình và PROBAST+AI cho tự thẩm định. Phần EDA khảo sát phân bố nhãn, nhân khẩu học, dữ liệu thiếu, tương quan và khác biệt giữa hai nhóm kết cục.

Bản GitHub dành cho mã nguồn, tài liệu và kết quả tổng hợp. Dữ liệu `hosp/`, các bảng dẫn xuất ở mức lượt nhập viện, dự báo theo từng ca, metadata SHAP có ID và biểu đồ waterfall cá thể được giữ trong môi trường có quyền truy cập. Khi tái lập cần tuân thủ các điều khoản sử dụng dữ liệu. [Hướng dẫn PhysioNet về dữ liệu và mô hình dẫn xuất từ MIMIC](https://physionet.org/news/post/mimic-derived-datasets-models/)

## Giới hạn sử dụng

Đây là đánh giá nội bộ trên một hệ thống y tế. Tái nhập viện ngoài hệ thống có thể bị bỏ sót. Quy trình gán nhãn chưa xử lý riêng tử vong sau xuất viện hoặc xác nhận đủ 30 ngày theo dõi ở cuối kỳ quan sát. Thời điểm xét nghiệm được lọc theo `charttime`; tính sẵn có của từng kết quả trong quy trình xuất viện thực tế cần được kiểm chứng thêm.

Nhóm sử dụng toàn bộ cohort đủ điều kiện, chưa tính cỡ mẫu trước khi phát triển mô hình. Các bước tiếp theo gồm kiểm định theo thời gian, kiểm định tại cơ sở khác và đánh giá tác động tiến cứu. Mô hình hiện phục vụ học tập và nghiên cứu về phân tầng nguy cơ.
