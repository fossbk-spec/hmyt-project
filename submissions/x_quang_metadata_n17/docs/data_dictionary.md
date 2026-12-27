# Từ điển dữ liệu CheXchoNet N17

T0: ảnh CXR đã chụp và age/sex cùng lượt khám đã có; echo chỉ là kết cục. Thống kê thiếu tính cục bộ trên 71.589 dòng; không xuất dòng bệnh nhân. Nguồn: `results/kt3/metadata_aggregate.json`, `src/completed_20261211/retrain90/fusion_protocol.py`.

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị hoặc mã hóa | Có tại T0 | Nguồn | % thiếu |
|---|---|---|---|---|---|---|---|
| patient_id | Khóa nhóm bệnh nhân, không phải predictor | Chuỗi | Không áp dụng | Mã khử định danh 32 ký tự, giữ riêng tư | Khóa liên kết được dùng khi xử lý, không đầu vào dự đoán | metadata.csv/patient_id | 0 |
| cxr_filename | Khóa cặp ảnh–metadata | Chuỗi | Không áp dụng | Tên ảnh JPEG; không công khai giá trị | Có khi có ảnh; không predictor | metadata.csv/cxr_filename | 0 |
| age | Tuổi nguồn đã cắt ngọn | Số nguyên | Năm | 18–90 | Có | metadata.csv/age | 0 |
| age_scaled | (age−18)/72 | Số thực dẫn xuất | Không đơn vị | 0–1 | Có | age, prepare_frame | 0 vì age đủ |
| sex | Giới tính ghi trong nguồn | Chuỗi phân loại | Không áp dụng | F/M | Có | metadata.csv/sex | 0 |
| sex_binary | Mã hóa giới tính | Số nguyên dẫn xuất | Không đơn vị | F=0, M=1 | Có | sex, prepare_frame | 0 vì sex đủ |
| heart_transplant | Cờ ghép tim | Số nguyên | Không áp dụng | 0/1 | Chưa xác minh; loại khỏi nhánh hiện tại | metadata.csv/heart_transplant | 0 |
| lung_transplant | Cờ ghép phổi | Số nguyên | Không áp dụng | 0/1 | Chưa xác minh; loại khỏi nhánh hiện tại | metadata.csv/lung_transplant | 0 |
| pacemaker_or_icd | Cờ thiết bị | Số nguyên | Không áp dụng | 0/1 | Chưa xác minh; loại khỏi nhánh hiện tại | metadata.csv/pacemaker_or_icd | 0 |
| ivsd | Độ dày vách liên thất nguồn | Số thực | cm | Nguồn 0,0250305–9,88121; chưa loại ngoại lai theo ngưỡng lâm sàng | Không; kết cục/auxiliary train-only | metadata.csv/ivsd | 0; không đồng nghĩa không có giá trị bất hợp lý |
| lvpwd | Độ dày thành sau nguồn | Số thực | cm | 0–6,40455; giá trị ≤0 bị mask khi fit auxiliary trên train | Không | metadata.csv/lvpwd | 0; 2 giá trị train bị mask |
| lvidd | Đường kính trong thất trái nguồn | Số thực | cm | 0–9,72151; giá trị ≤0 bị mask khi fit auxiliary trên train | Không | metadata.csv/lvidd | 0; 1 giá trị train bị mask |
| slvh | Nhãn phì đại thất trái nặng | Số nguyên | Không áp dụng | 0/1 theo nguồn | Không | metadata.csv/slvh | 0 |
| dlv | Nhãn giãn thất trái | Số nguyên | Không áp dụng | 0/1 theo nguồn | Không | metadata.csv/dlv | 0 |
| composite_slvh_dlv | SLVH OR DLV | Số nguyên | Không áp dụng | 0/1; mục tiêu chính | Không | metadata.csv/composite_slvh_dlv | 0 |
| cxr_time_offset | Độ lệch thời gian theo mốc ngẫu nhiên nguồn | Chuỗi khi đọc CSV; cần giải mã trước phân tích thời gian | Thời gian tương đối; không phải CXR–echo lag | Không dùng làm predictor hoặc chia temporal test | Không suy ra thời gian lâm sàng tuyệt đối | metadata.csv/cxr_time_offset | 0 |
| split | Phân hoạch bệnh nhân lịch sử | Chuỗi dẫn xuất | Không áp dụng | train/val/test | Không áp dụng—biến thiết kế | make_protocol, seed42/43 | 0 sau kiểm tra |
| role | Vai trò phân tích tách bệnh nhân | Chuỗi dẫn xuất | Không áp dụng | train,branch_val,fusion_fit,calibration,threshold,historical_test | Không áp dụng—biến thiết kế | make_protocol, seed42/52/53/54 | 0 sau kiểm tra |
| patient_weight | Nghịch số ảnh train mỗi bệnh nhân, chuẩn hóa trung bình 1 | Số thực dẫn xuất | Không đơn vị | Dương; fit train | Không áp dụng—trọng số huấn luyện | training90, workflow90 | 0 trong train sau tạo |
| Expert probabilities | Xác suất composite/slvh/dlv từ DenseNet/EfficientNet và ML | Số thực dẫn xuất | Không đơn vị | [0,1], logit clip 1e−6 trước fusion | Có khi suy luận từ ảnh và age/sex | collect_development, feature_matrix | 0 sau kiểm tra ghép 1–1 |

Không có pixel-spacing trong đầu vào mô hình hoặc luật lọc hiện tại. Ảnh dùng JPEG RGB 224×224 (Retain90) hoặc xám 224×224 (CheXpert); ảnh không có % thiếu theo cột—phải kiểm tồn tại/giải mã riêng, không thay bằng kiểm CSV.
