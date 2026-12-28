# N12 — Phân loại báo cáo FAERS có ghi nhận FALL ở người cao tuổi

- **Mã đề tài:** 3.3 — `te_nga_khang_cholinergic`
- **Mã nhóm:** nhom12
- **Nhánh nộp cuối kỳ:** `gd7-ieee-paper`
- **Fork bài nộp:** https://github.com/linhvvvvvvv/hmyt-project
- **Bài nộp và mã nguồn:** https://github.com/linhvvvvvvv/hmyt-project/tree/gd7-ieee-paper/submissions/te_nga_khang_cholinergic_nhom12

## Thành viên và phân công

- **NNA - 20233727:** Literature Review, tổng hợp tài liệu và viết báo cáo.
- **VHL - 20233775:** Xử lý dữ liệu FAERS, huấn luyện baseline Logistic Regression, chuẩn hóa thuốc và RxNorm.

## Mục tiêu và phạm vi nghiên cứu

Nhóm khảo sát khả năng phân loại báo cáo FAERS 2025 của người từ 65 tuổi có ghi nhận phản ứng FALL, sử dụng thông tin tuổi, giới tính, số mục thuốc, gánh nặng kháng cholinergic và tương tác thuốc. Nhóm khảo sát ACB 2012, CALS 2022, GerABS 2018, DDInter và DrugBank; mô hình cuối sử dụng Random Forest với GerABS và đặc trưng DDI từ DDInter. Nhánh luật R01–R07 và mô hình hybrid hỗ trợ rà soát thuốc, được đánh giá riêng với nhiệm vụ phân loại FALL.

Nhãn FALL phản ánh phản ứng được ghi nhận trong báo cáo FAERS. Đây không phải mô hình xác định nguy cơ té ngã tương lai, công cụ chẩn đoán hoặc chứng cứ quan hệ nhân quả ở bệnh nhân.

## Tài liệu, mã nguồn và kết quả

- [Datasheet FAERS](data_docs/datasheet.md)
- [Mã nguồn baseline](code/chay_baseline.py)
- [Mã nguồn tách hoạt chất](code/tach_hoat_chat_csv.py)
- [Mã nguồn RxNorm](code/xac_minh_rxnorm.py)
- [Tính điểm GerABS](code/tinh_gerabs.py)
- [Tính đặc trưng DDI](code/tinh_ddi.py)
- [So sánh thuật toán](code/so_sanh_thuat_toan.py)
- [Đánh giá cuối](code/danh_gia_cuoi.py)
- [Tệp cấu hình thực nghiệm](results/danh_gia_cuoi/frozen_config.json)
- [Kết quả đánh giá cuối](results/danh_gia_cuoi/metrics_final.csv)
- [Khoảng tin cậy bootstrap](results/danh_gia_cuoi/bootstrap_ci95.csv)
- [Kết quả phân loại tại ngưỡng cố định](results/danh_gia_cuoi/classification_threshold.csv)
- [Kết quả rule-based](results/rule_based/)
- [Kết quả hybrid](results/hybrid/)
- [Báo cáo, IEEE Paper, slide thuyết trình (.pptx) và poster](report/) (slide có tên 176336_N12_Nguyễn Ngọc Anh_Vũ Hoàng Linh.pptx, lưu tại report/ theo yêu cầu học phần).
- [Tài liệu tham khảo BibTeX](report/references.bib)
- [Bài kiểm tra](report/bai_kiem_tra/)
- Báo cáo kiểm tra lần 2: bản đã nộp được lưu nguyên vẹn trong thư mục report/ (hoặc report/bai_kiem_tra/ sau khi di chuyển theo yêu cầu).
- [Khai báo công cụ AI](docs/ai_disclosure_log.md)

## Kết quả theo từng giai đoạn

Tại mốc kiểm tra lần 2, bộ dữ liệu baseline gồm 342.948 báo cáo từ 65 tuổi trở lên. Logistic Regression sử dụng tuổi, giới và số loại thuốc đạt ROC-AUC 0,6291, AP 0,0551 trên Test gồm 68.590 báo cáo. Các kết quả này được lưu như minh chứng của giai đoạn trước: [báo cáo baseline](results/bao_cao_baseline.txt), [confusion matrix](results/confusion_matrix.png), [dự đoán test cũ](results/du_doan_test.csv). Tại thời điểm đó nhóm đã có code tách hoạt chất và RxNorm, chưa hoàn thành đặc trưng ACB 2012, DDI hoặc mô hình kết hợp.

Trong thực nghiệm cuối kỳ, cohort chung gồm 199.877 báo cáo, được chia cố định Train/Validation/Test theo tỷ lệ 60/20/20, seed 42. M0 sử dụng tuổi, giới và số mục thuốc; M3 bổ sung GerABS và DDI. Code đánh giá cuối dùng SimpleImputer(strategy=median) cho nhóm biến số và OneHotEncoder(handle_unknown=ignore) cho giới tính, được fit cùng mô hình trên Train; Validation dùng lựa chọn mô hình, hiệu chuẩn sigmoid và ngưỡng. Cả hai dùng Random Forest trên cùng tập Test 39.975 báo cáo, trong đó 1.011 báo cáo ghi nhận FALL.

| Mô hình | ROC-AUC | Average Precision |
|---|---:|---:|
| RF M0 | 0,606302 | 0,040048 |
| RF M3 | 0,628598 | 0,044361 |
| M3 − M0 | +0,022295 | +0,004313 |

Nhánh hybrid ghi nhận 10.795/39.975 báo cáo Validation cần rà soát. Chỉ số giữa các giai đoạn không được so sánh trực tiếp khi cohort, cách xác định số thuốc và cách chia tập khác nhau. Các kết quả này là kết quả lưu trong output cuối, chưa được xác nhận bằng một lần huấn luyện lại từ clone sạch.

## Hướng dẫn tái lập thực nghiệm

### Phạm vi và tài liệu
Dữ liệu nghiên cứu là báo cáo FAERS Q1–Q4 năm 2025, không phải dữ liệu giả lập. Ví dụ kiểm thử logic không được dùng để ước lượng hiệu quả lâm sàng. Đơn vị phân tích là báo cáo, không phải bệnh nhân. Slide PPTX, báo cáo, IEEE Paper và poster nằm trong `report/` theo cách tổ chức nhóm sử dụng; xem tên file thực tế tại thư mục đó.

Tệp cấu hình cuối: `results/danh_gia_cuoi/frozen_config.json`. Kết quả chính thức: `metrics_final.csv`, `bootstrap_ci95.csv`, `classification_threshold.csv`, `shap_global.csv`, `cohort_coverage.csv` cùng thư mục. Không dùng đầu ra PRIVATE cũ làm kết quả cuối.

### Môi trường
Tại máy đã dùng chạy thực nghiệm, kiểm tra bốn phiên bản trong frozen_config trước, sau đó lưu đầy đủ môi trường bằng `python -m pip freeze`. Tệp requirements đã soạn chứa bốn phiên bản ghi nhận, chưa phải bản khóa đầy đủ; cần bổ sung Python, SHAP, matplotlib và các phụ thuộc từ môi trường gốc. Chưa xác nhận cài thành công trên máy mới.

### Đầu vào để chạy lại bước đánh giá
Chạy tại thư mục `submissions/te_nga_khang_cholinergic_nhom12` trong clone. Bảng là đường dẫn mặc định thực tế của code/danh_gia_cuoi.py, không phải khẳng định mọi file đã được public. Các đầu vào mức hồ sơ, dữ liệu có điều khoản phân phối và file PRIVATE lưu riêng, không commit.

| Tham số | Tệp |
|---|---|
| --gerabs | results/gerabs/05_ML_GHEP_GerABS_2018.csv |
| --ddi | results/ddi/05_ML_GHEP_DDI.csv |
| --gerabs-meta | results/gerabs/07_THONG_KE.json |
| --ddi-meta | results/ddi/07_THONG_KE.json |
| --split | BASELINE_KET_QUA/split_manifest.csv |
| --snapshot | results/rxnorm_snapshot.csv |
| --ml-meta | results/so_sanh_thuat_toan/metadata.json |
| --hybrid-meta | results/hybrid/metadata.json |
| --hybrid | results/hybrid/hybrid_theo_ho_so.csv |

Đối chiếu SHA-256 từng tệp với input_hashes của frozen_config.json trước khi chạy. Không dùng rxnorm_snapshot_cu.csv thay snapshot cuối. Cần đảm bảo đầu vào chính xác, phù hợp điều khoản sử dụng và đủ quyền truy cập. Mã lọc từ FAERS gốc chưa được khôi phục; quy trình tạo tập dữ liệu được mô tả trong README_VI.txt và FAERS_2025_summary.json.

### Kiểm tra Validation (PowerShell)

```powershell
$out = Join-Path $env:TEMP ("N12_verification_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
python code/danh_gia_cuoi.py --verification-only --out "$out"
```

Chế độ verification-only chỉ kiểm tra Validation, không phải kết quả Test chính thức. Sau khi khớp toàn bộ đầu vào, có thể chạy đánh giá Test vào thư mục cục bộ mới (không ghi đè kết quả đã nộp):

```powershell
$out = Join-Path $env:TEMP ("N12_test_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
python code/danh_gia_cuoi.py --out "$out"
```

Chỉ chạy với cấu hình đã đóng băng; không chọn lại tham số/ngưỡng theo kết quả Test. Kết quả mong đợi theo bảng cuối: 39.975 Test, 1.011 FALL; M3 ROC-AUC 0,628598, AP 0,044361. Chưa có log xác nhận tái lập thành công từ clone sạch.

### Kiểm tra lại số liệu từ dự đoán đã lưu
Script `code/kiem_tra_metrics_da_luu.py` chỉ tính metric và percentile bootstrap ghép cặp từ dự đoán Test đúng phiên bản, không huấn luyện lại. Tệp PRIVATE nhóm từng cung cấp có 41.576 dòng và 970 FALL, nên script sẽ từ chối. Giữ dự đoán ở ngoài repo.

```powershell
python code/kiem_tra_metrics_da_luu.py --predictions "C:\duong_dan_rieng\predictions_test_PRIVATE.csv" --config results/danh_gia_cuoi/frozen_config.json --out "$out"
```

Xem [kết quả audit tổng hợp (không có mã hồ sơ)](results/kiem_tra_lan_3/kiem_tra_phien_ban.json).

### Kiểm tra learning curve bổ sung (không dùng Test)

Chạy bằng đúng môi trường và bộ đầu vào đã đóng băng, tại thư mục nhóm. Script từ chối nếu ba hash đầu vào không khớp. Giữ nguyên cấu hình Random Forest M3; chỉ thay kích thước mẫu Train và đánh giá trên Validation cố định. Đây là đánh giá bổ sung, không chọn lại mô hình hay ngưỡng theo Test.

```powershell
python code/kiem_tra_learning_curve.py
```

Nếu thành công, kết quả tổng hợp lưu tại `results/learning_curve/` (CSV, PNG, JSON). Không có dữ liệu từng hồ sơ trong ba file. Chưa chạy thực nghiệm learning curve trên dữ liệu thật trong bản sửa này; chỉ bổ sung script. Kết quả kiểm tra mã nguồn và đầu ra đã lưu không thay cho log tái lập hoặc kết quả review tự động.

### Quy ước Git

Giữ nguyên thư mục report/ và tên slide theo yêu cầu nộp bài. File khai báo AI riêng tại docs/ai_disclosure_log.md; không chuyển data_docs/ sang docs/. Không chỉnh lịch sử commit hay sửa nội dung KT2 đã nộp. Các commit mới nên ghi thông điệp rõ phạm vi, ví dụ `docs: update final project evidence`. Chỉ commit file tổng hợp đã kiểm tra bảo mật; không commit file *_PRIVATE.csv, manifest mức hồ sơ, dữ liệu có điều kiện phân phối hoặc đường dẫn/thông tin xác thực cục bộ.
