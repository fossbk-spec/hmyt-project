# Datasheet — FAERS 2025, báo cáo người từ 65 tuổi

## 1. Nguồn và phiên bản dữ liệu

- Nguồn: FDA Adverse Event Reporting System (FAERS), Q1–Q4 năm 2025.
- Các bảng dữ liệu chính: DEMO, DRUG, REAC, THER; thông tin hoạt chất và chỉ định được mô tả qua PRODAI và INDI trong tài liệu nghiên cứu.
- Nguồn công khai:
  https://www.fda.gov/drugs/surveillance/fda-adverse-event-reporting-system-faers
- Ngày tải các tệp FAERS gốc: chưa được ghi nhận.
- Phiên bản dữ liệu dẫn xuất được kiểm soát bằng snapshot RxNorm, danh sách phân chia dữ liệu cố định và mã SHA-256.

## 2. Đối tượng và đơn vị phân tích

- Báo cáo FAERS có tuổi được chuẩn hóa về năm và từ 65 tuổi trở lên.
- Giữ phiên bản có caseversion cao nhất của mỗi caseid.
- Đơn vị phân tích: ca báo cáo FAERS, không đồng nhất với một bệnh nhân duy nhất.
- FALL = 1 khi báo cáo ghi nhận phản ứng FALL.
- FALL = 0 khi báo cáo không ghi nhận FALL; không có nghĩa người bệnh chưa từng té ngã.

## 3. Quy trình lọc dữ liệu

| Giai đoạn | Số hồ sơ |
|---|---:|
| Dữ liệu tổng hợp ban đầu | 342.950 |
| Tuổi hợp lệ | 342.948 |
| Đầy đủ thông tin giới tính | 328.108 |
| Đủ ánh xạ RxNorm | 290.870 |
| Đủ thông tin GerABS | 286.709 |
| Đủ thông tin DDInter và kiểm tra chéo | 199.877 |

Tập thực nghiệm cuối gồm 199.877 hồ sơ, trong đó có
5.056 hồ sơ ghi nhận FALL (khoảng 2,53%).

## 4. Phân chia tập dữ liệu

Sử dụng StratifiedKFold với 5 phần, shuffle=True,
random_state=42; ba phần Train, một phần Validation
và một phần Test.

| Tập dữ liệu | Số hồ sơ | Số FALL |
|---|---:|---:|
| Train (60%) | 119.927 | 3.034 |
| Validation (20%) | 39.975 | 1.011 |
| Test (20%) | 39.975 | 1.011 |
| Tổng | 199.877 | 5.056 |

Tất cả thực nghiệm cuối sử dụng cùng danh sách
phân chia cố định split_manifest.csv.

Validation dùng để lựa chọn mô hình, hiệu chuẩn
xác suất và xác định ngưỡng phân loại.

Test dùng để đánh giá nội bộ mô hình đã chốt.
Tập Test từng được khảo sát trong các vòng phát
triển trước, không phải tập kiểm định ngoài độc lập.

## 5. Các biến mô hình

| Biến trong mã nguồn | Mô tả |
|---|---|
| age_years | Tuổi quy về năm |
| sex | Giới tính trong báo cáo |
| n_unique_meds | Số mục thuốc drug_seq khác nhau trong báo cáo, không phải số hoạt chất duy nhất |
| gerabs_reported_entry_sum | Đặc trưng gánh nặng kháng cholinergic theo từng mục thuốc |
| ddi_reported_entry_pair_count | Số cặp tương tác tiềm tàng theo hoạt chất và mục thuốc |
| fall_reported | Nhãn ghi nhận FALL |

Hai đặc trưng GerABS và DDI là đặc trưng mở rộng
phục vụ thực nghiệm học máy, không phải thước đo
nguy cơ lâm sàng đã được xác thực.

Các biến có thể gây rò rỉ thông tin kết cục, như
n_reactions_AUDIT_ONLY, không được đưa vào
mô hình cuối.

## 6. Chuẩn hóa và khảo sát dữ liệu thuốc

- Tổng số tên thuốc trong danh mục: 27.926.
- Đã tra cứu RxNorm: 12.705.
- Ánh xạ thành công: 4.081.
- Khảo sát ACB 2012, CALS 2022 và GerABS 2018.
- Khảo sát hai nguồn tương tác thuốc DDInter và DrugBank.
- Lựa chọn GerABS 2018 và DDInter cho mô hình cuối.
- Giữ nguyên các giá trị đặc trưng lớn hợp lệ, không tự động cắt ngưỡng.

Mã nguồn:
- [Tách hoạt chất](../code/tach_hoat_chat_csv.py)
- [Chuẩn hóa RxNorm](../code/xac_minh_rxnorm.py)
- [Tính GerABS](../code/tinh_gerabs.py)
- [Tính DDI](../code/tinh_ddi.py)

## 7. Kiểm soát phiên bản và tái lập

SHA-256 của rxnorm_snapshot.csv:

a19f40f2c5b7d14a242fb8dda02fa1795e15a475c38f85b5030d3d6597695597

SHA-256 của split_manifest.csv dùng trong
thực nghiệm cuối:

abaa80e1b23cfcbabc42d5c93cd9d9adba04fe4283db942dbd922663f140a508

Thông tin cấu hình, mã băm các nguồn dữ liệu và
kết quả đánh giá được lưu tại:

- [Metadata thực nghiệm cuối](../results/danh_gia_cuoi/metadata.json)
- [Cấu hình cố định](../results/danh_gia_cuoi/frozen_config.json)
- [Kết quả đánh giá cuối](../results/danh_gia_cuoi/metrics_final.csv)

## 8. Giới hạn và bảo mật

- FAERS là dữ liệu báo cáo biến cố bất lợi, không phải
  dữ liệu theo dõi tiến cứu.
- Không suy luận quan hệ nhân quả giữa thuốc và té ngã.
- Không chứng minh các thuốc được báo cáo đã sử dụng
  đồng thời hoặc đã xảy ra tương tác thực tế.
- Dữ liệu có thể thiếu thông tin liều lượng, hàm lượng
  và thời điểm sử dụng thuốc.
- Có sai lệch báo cáo và sai lệch do lựa chọn hồ sơ
  đủ dữ liệu.
- Chưa có kiểm định độc lập bên ngoài FAERS.
- Ưu tiên công bố mã nguồn, metadata và kết quả tổng
  hợp; không công bố các file PRIVATE hoặc dữ liệu chi
  tiết từng hồ sơ chưa được rà soát.
- Dữ liệu đầu vào phải tuân thủ điều khoản sử dụng
  của từng nguồn.
- Chưa xác nhận đầy đủ mã nguồn tiền xử lý FAERS gốc
  trong repository và chưa xác nhận tái lập độc lập
  toàn bộ quy trình.
