# Kết quả Grad-CAM

Tạo bởi `Milestone3_E6_GradCAM.ipynb`, mô hình E1, tập test EyeQ.

## Cách chọn ảnh (139 ảnh)

Ảnh được lọc theo nhãn thật và dự đoán của mô hình E1, chia thành 4 nhóm:

| Nhóm | Số ảnh lấy | Cách lấy |
|---|---|---|
| Reject->Good | 79 | Lấy tất cả |
| Reject->Usable | 20 | Ngẫu nhiên, không lặp, seed 42 |
| Reject đúng | 20 | Ngẫu nhiên, không lặp, seed 42 |
| Good đúng | 20 | Ngẫu nhiên, không lặp, seed 42 |

Không chọn theo chất lượng ảnh hay độ tự tin của mô hình, và không có bước chọn tay (ô số 5 của notebook).

## `gradcam_selected.csv`

| Cột | Nội dung |
|---|---|
| `group` | Nhóm ảnh |
| `image` | Tên ảnh trong tập test EyeQ |
| `true` | Nhãn thật |
| `pred` | Nhãn mô hình dự đoán |
| `p_reject` | Xác suất Reject, đã hiệu chỉnh bằng nhiệt độ T = 0.831 (từ E2) |
| `map` | Tên file bản đồ Grad-CAM tương ứng |

## `e6_gradcam_results.json`

| Trường | Nội dung |
|---|---|
| `n_images` | Tổng số ảnh |
| `ms_median`, `ms_p95` | Thời gian mỗi ảnh (mili giây): trung vị và phân vị 95 |
| `layer` | Lớp của mạng dùng để tính Grad-CAM |
| `target` | Lớp được giải thích |
| `device` | Thiết bị chạy |
| `groups` | Số ảnh mỗi nhóm |

## Ảnh

Bản đồ Grad-CAM không đưa vào repo vì có chứa ảnh đáy mắt EyePACS.
