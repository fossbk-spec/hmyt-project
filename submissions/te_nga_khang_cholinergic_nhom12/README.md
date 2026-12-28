# N12 — Phân loại báo cáo FAERS có ghi nhận FALL ở người cao tuổi

- **Mã đề tài:** 3.3 — `te_nga_khang_cholinergic`
- **Mã nhóm:** `N12`
- **Nhánh nộp cuối kỳ:** `gd7-ieee-paper`
- **Fork:** https://github.com/linhvvvvvvv/hmyt-project
- **Thư mục bài nộp:** `submissions/te_nga_khang_cholinergic_nhom12/`

## 1. Thành viên và phân công

- **NNA - 20233727:** Literature Review, tổng hợp tài liệu và viết báo cáo.
- **VHL - 20233775:** Xử lý dữ liệu FAERS, huấn luyện baseline Logistic Regression, chuẩn hóa thuốc và RxNorm.

## 2. Mục tiêu và phạm vi nghiên cứu

Nhóm khảo sát khả năng phân loại báo cáo FAERS năm 2025 của người từ 65 tuổi có ghi nhận phản ứng FALL, sử dụng tuổi, giới tính, số mục thuốc, gánh nặng kháng cholinergic và tương tác thuốc. Nhóm khảo sát ACB 2012, CALS 2022, GerABS 2018, DDInter và DrugBank; mô hình cuối sử dụng Random Forest với GerABS và đặc trưng DDI từ DDInter. Nhánh luật R01–R07 và mô hình hybrid hỗ trợ rà soát thuốc, được đánh giá riêng với nhiệm vụ phân loại FALL.

Nhãn FALL phản ánh phản ứng được ghi nhận trong báo cáo FAERS. Đây không phải mô hình xác định nguy cơ té ngã tương lai, công cụ chẩn đoán hoặc bằng chứng quan hệ nhân quả ở bệnh nhân. Đơn vị phân tích là báo cáo, không phải bệnh nhân.

## 3. Cấu trúc tài liệu, mã nguồn và kết quả

- Datasheet FAERS: `data_docs/datasheet.md`
- Baseline: `code/chay_baseline.py`
- Tách hoạt chất: `code/tach_hoat_chat_csv.py`
- RxNorm: `code/xac_minh_rxnorm.py`
- Tính GerABS: `code/tinh_gerabs.py`
- Tính DDI: `code/tinh_ddi.py`
- So sánh thuật toán: `code/so_sanh_thuat_toan.py`
- Đánh giá cuối: `code/danh_gia_cuoi.py`
- Learning Curve: `code/kiem_tra_learning_curve.py`
- Cấu hình đóng băng: `results/danh_gia_cuoi/frozen_config.json`
- Metrics cuối: `results/danh_gia_cuoi/metrics_final.csv`
- Bootstrap CI: `results/danh_gia_cuoi/bootstrap_ci95.csv`
- Phân loại tại ngưỡng cố định: `results/danh_gia_cuoi/classification_threshold.csv`
- SHAP: `results/danh_gia_cuoi/shap_global.csv` và `shap_global.png`
- Cohort: `results/danh_gia_cuoi/cohort_coverage.csv`
- Kết quả Learning Curve: `results/learning_curve/`
- Rule-based: `results/rule_based/`
- Hybrid: `results/hybrid/`
- Báo cáo, IEEE Paper, slide và poster: `report/`
- Bộ bài kiểm tra: `report/bai_kiem_tra/`
- Khai báo AI: `docs/ai_disclosure_log.md`

Không commit dữ liệu mức hồ sơ, tệp PRIVATE hoặc dữ liệu bên thứ ba khi chưa xác minh quyền phân phối. Không dùng đầu ra PRIVATE cũ làm kết quả cuối.

## 4. Kết quả thực nghiệm cuối

Cohort chung gồm 199.877 báo cáo, chia Train/Validation/Test theo tỷ lệ 60/20/20, seed 42. M0 sử dụng tuổi, giới và số mục thuốc; M3 bổ sung GerABS và DDI. Hai mô hình dùng Random Forest trên cùng tập Test gồm 39.975 báo cáo, trong đó 1.011 báo cáo ghi nhận FALL.

| Mô hình | ROC-AUC | Average Precision |
|---|---:|---:|
| RF M0 | 0,606302 | 0,040048 |
| RF M3 | 0,628598 | 0,044361 |
| M3 − M0 | +0,022295 | +0,004313 |

Nhánh hybrid ghi nhận 10.795/39.975 báo cáo Validation cần rà soát. Chỉ số giữa các giai đoạn không được so sánh trực tiếp khi cohort, cách xác định số thuốc và cách chia tập khác nhau. Các kết quả trên là output cuối đã lưu; không tự diễn giải thành bằng chứng hiệu quả lâm sàng.

Tại mốc KT2, baseline Logistic Regression có ROC-AUC 0,6291 và AP 0,0551 trên Test gồm 68.590 báo cáo. Đây là kết quả của giai đoạn trước với cohort và cách định nghĩa biến khác, không so sánh trực tiếp với RF M0/M3 cuối kỳ.

## 5. Môi trường phần mềm

Môi trường đã dùng cho lần chạy Learning Curve ngày 28/12/2026:

| Thành phần | Phiên bản |
|---|---:|
| Python | 3.13.14 |
| NumPy | 2.5.3 |
| pandas | 3.0.6 |
| scikit-learn | 1.9.1 |
| XGBoost | 3.4.1 |
| matplotlib | 3.11.2 |
| SciPy | 1.18.1 |
| SHAP | 0.54.1 |

Danh sách package đã khóa theo `python -m pip freeze` của môi trường thực tế nằm trong `requirements.txt`. Cài đặt trên Windows PowerShell:

```powershell
python -m pip install -r requirements.txt
```

Python interpreter cần là Python 3.13.14; `requirements.txt` khóa package Python, không cài đặt Python interpreter.

## 6. Cấu hình thực nghiệm đóng băng

File: `results/danh_gia_cuoi/frozen_config.json`.

- Mô hình: Random Forest + GerABS + DDI.
- `n_estimators=100`
- `max_depth=8`
- `min_samples_leaf=30`
- `class_weight=balanced`
- `random_state=42`
- `n_jobs=4`

Cấu hình lưu ngưỡng và tham số calibration đã chọn trên Validation. Không điều chỉnh ngưỡng hoặc siêu tham số theo kết quả Test.

## 7. Tái lập từ dữ liệu đã xử lý sẵn

### 7.1. Đầu vào

Các CSV ghép có dung lượng lớn được giữ ngoài Git nếu vượt giới hạn repository. Đặt ba file đã xác minh SHA-256 trong thư mục cục bộ:

```text
%USERPROFILE%\Downloads\N12_inputs\
├── 05_ML_GHEP_GerABS_2018.csv
├── 05_ML_GHEP_DDI.csv
└── split_manifest.csv
```

Trước khi chạy, đối chiếu SHA-256 của ba file với `input_hashes` trong `frozen_config.json`. Ba file dùng trong lần chạy Learning Curve đã khớp hash đóng băng của cấu hình.

### 7.2. Learning Curve — Train/Validation only

Chạy từ root repository trên Windows PowerShell:

```powershell
python .\submissions\te_nga_khang_cholinergic_nhom12\code\kiem_tra_learning_curve.py `
  --config .\submissions\te_nga_khang_cholinergic_nhom12\results\danh_gia_cuoi\frozen_config.json `
  --gerabs "$HOME\Downloads\N12_inputs\05_ML_GHEP_GerABS_2018.csv" `
  --ddi "$HOME\Downloads\N12_inputs\05_ML_GHEP_DDI.csv" `
  --split "$HOME\Downloads\N12_inputs\split_manifest.csv" `
  --out .\submissions\te_nga_khang_cholinergic_nhom12\results\learning_curve
```

Lần chạy ngày 28/12/2026 đã hoàn thành đủ 5 mức dữ liệu Train (20%, 40%, 60%, 80%, 100%). Kết quả được lưu tại `results/learning_curve/`:
- `learning_curve.csv`
- `learning_curve.png`
- `metadata.json`

Kết quả Validation ở 100% Train: ROC-AUC 0,627213; Average Precision 0,042486. Ở 20% Train: ROC-AUC 0,611842; Average Precision 0,036526. Đây là phân tích bổ sung dùng một seed và một tập Validation cố định, không có dải bất định và không phải external validation.

**Giới hạn:** script chỉ dùng các tập Train/Validation, không đánh giá Test, không chọn lại mô hình/ngưỡng và không ghi đè metrics cuối. Learning Curve này là bằng chứng bổ sung về xu hướng học, không tự nó chứng minh không overfit hoàn toàn.

### 7.3. Kiểm tra đánh giá cuối từ processed inputs

`code/danh_gia_cuoi.py` có chế độ `--verification-only` để kiểm tra Validation và chế độ đánh giá cuối. Chỉ chạy khi đã có đủ các đầu vào được script yêu cầu và SHA khớp cấu hình. Lưu output vào thư mục tạm, không ghi đè kết quả đã nộp.

Ví dụ PowerShell (chạy từ thư mục submission sau khi đủ input):

```powershell
$out = Join-Path $env:TEMP ("N12_verification_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
python code/danh_gia_cuoi.py --verification-only --out "$out"
```

Không chạy đánh giá Test để lựa chọn siêu tham số/ngưỡng. Nếu cần xác minh kết quả Test đã công bố, chỉ chạy theo cấu hình đóng băng, lưu vào thư mục tạm mới và đối chiếu với `metrics_final.csv`.

### 7.4. Phạm vi tái lập

Các hướng dẫn trên tái lập bước Learning Curve và kiểm tra từ dữ liệu đã xử lý sẵn. Đây **không phải** một lệnh end-to-end từ FAERS raw đến toàn bộ bảng kết quả cuối. Quy trình tạo cohort từ FAERS raw cần các file nguồn, RxNorm snapshot, mapping và metadata tương ứng; chỉ tuyên bố raw-to-final reproduction khi toàn bộ đầu vào và các bước đó có sẵn, được kiểm tra và chạy thành công.

## 8. Kết quả kiểm tra mã nguồn và giới hạn

- 15 script Python được cung cấp đã qua kiểm tra biên dịch cú pháp (`compileall`).
- Script `kiem_tra_learning_curve.py` đã chạy thành công với GerABS, DDI và split manifest đúng SHA.
- Validator submission tại commit `b2a6e976bbef1395c493b3608cebbae724c4c72c` trả về `PASSED`.
- Review tự động tại cùng commit ghi nhận IEEE Paper 5/5 tiêu chí đạt; tính tái lập mã nguồn 3 đạt, 2 cần cải thiện. Hai mục cần cải thiện là khóa phiên bản package đầy đủ và hướng dẫn một lệnh tái lập toàn bộ.
- Learning Curve đã được commit/push trong `results/learning_curve/`. Kết quả này chỉ bổ sung minh chứng Train/Validation, không thay thế việc chạy clone sạch hoặc tái lập raw-to-final.
- Không có dashboard W&B/TensorBoard; nhóm hiện lưu metrics theo CSV. Không tuyên bố có dashboard nếu chưa triển khai.
- FAERS là hệ thống báo cáo tự nguyện, có thiếu dữ liệu và sai lệch báo cáo. FALL=0 chỉ có nghĩa báo cáo không ghi nhận FALL; không chứng minh người đó không ngã.

## 9. Tài liệu tham khảo và quản lý dữ liệu

Ma trận Literature Review 10 bài chính được lưu trong `01_Review_Papers/N12_Literature_Review_10_bai_chinh.xlsx` ở bộ hồ sơ nhóm. Reference [23] trong report là tài liệu phương pháp/RDM về Datasheets for Datasets, không được tính là một trong 10 nghiên cứu chính. Giữ citation [23] trong danh mục tham khảo và phân biệt rõ vai trò của nó với 10 bài nghiên cứu chính.

Không đưa PDF bài báo tham khảo có bản quyền lên repository công khai. Chỉ lưu thông tin trích dẫn, DOI, ma trận tổng hợp và các tài liệu nhóm có quyền phân phối.

## 10. Bài kiểm tra và hồ sơ nộp

Thư mục `report/bai_kiem_tra/` chứa:
- `README.md`
- `kiem_tra_lan_1.pdf`
- `kiem_tra_lan_2.md`
- `kiem_tra_lan_3.md`

File gộp KT1–KT3 và phụ lục FAIR/TRIPOD+AI/PROBAST+AI được lưu riêng trong `report/`. Đồng bộ cùng phiên bản với Google Drive theo yêu cầu giảng viên. SHA xác nhận KT3 được đăng tại Issue #47 sau khi chốt commit cuối: https://github.com/fossbk-spec/hmyt-project/issues/47
