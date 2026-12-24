# Datasheet: CirrMRI600+ (phần sử dụng)
## Mục đích
Nghiên cứu phân vùng gan và đánh giá xơ gan trên MRI. Nhóm chỉ dùng lại dữ liệu công bố.
## Thành phần
373 bệnh nhân, ảnh T2W dạng NIfTI kèm mask gan. F0 55, F1 131, F2 114, F3 73.
## Thu thập và gán nhãn
Xem bài công bố gốc. Nhãn theo đánh giá hình ảnh, không phải mô bệnh học.
## Tiền xử lý
Cắt lát, chuẩn hóa cường độ, chỉ giữ lát có gan >= 0,5% diện tích, phân vùng và trộn ảnh.
## Phân bố tuổi, giới
Tính từ Healthy_demographics.csv (F0) và T2_age_gender_evaluation.csv (F1-F3). Không thiếu giá trị tuổi, giới.

| Nhóm | n | Tuổi (TB ± ĐLC) | Trung vị (tứ phân vị) | Khoảng tuổi | Nữ | Nam |
|---|---|---|---|---|---|---|
| F0 | 55 | 62,8 ± 14,9 | 66 (53,5–75) | 23–87 | 34 (61,8%) | 21 (38,2%) |
| F1 | 131 | 59,6 ± 13,9 | 61 (51–69) | 20–92 | 54 (41,2%) | 77 (58,8%) |
| F2 | 114 | 60,2 ± 14,9 | 64 (54–72,75) | 20–84 | 47 (41,2%) | 67 (58,8%) |
| F3 | 73 | 60,9 ± 11,5 | 62 (55–69) | 28–80 | 27 (37,0%) | 46 (63,0%) |
| Tổng | 373 | 60,5 ± 13,9 | 63 (53–71) | 20–92 | 162 (43,4%) | 211 (56,6%) |

F1, F2, F3 tương ứng mức nhẹ, vừa, nặng theo đánh giá hình ảnh.
## Sai lệch có thể có
Mất cân bằng lớp; nhóm F0 có nguồn riêng; số lát mỗi bệnh nhân khác nhau.
## Sử dụng và phân phối
Theo giấy phép của nguồn: công bố chưa thống nhất. Trang OSF ghi "Other"; bản arXiv v1 ghi CC BY-SA 4.0, dùng thương mại phải được phép bằng văn bản. Nhóm áp dụng điều kiện của bản v1 (tra cứu ngày 23/12/2026). Không phân phối lại ảnh trong repo.
