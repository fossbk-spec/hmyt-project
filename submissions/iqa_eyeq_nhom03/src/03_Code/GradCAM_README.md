# Kết quả Grad-CAM

Tạo bởi `Milestone3_E6_GradCAM.ipynb`, mô hình E1, tập test EyeQ.

## Cách chạy lại

1. Chuẩn bị trong Google Drive, thư mục `MyDrive/eyeq_dataset/`: `eyeq_512.zip`, `eyeq_labels.csv`, `milestone3_e1/fgrnet_e1_best.pth` (checkpoint E1).
2. Mở notebook trong Colab, chọn Runtime > Change runtime type > GPU.
3. Chọn Runtime > Run all.

Ảnh, file zip và checkpoint không có trong repo.

## Kiểm tra checkpoint (bước 4 của notebook)

Kết quả lần chạy đã lưu: macro-F1 = 0.812 (E1: 0.8121).

| Nhãn thật \ Dự đoán | Good | Usable | Reject |
|---|---|---|---|
| Good | 8064 | 406 | 1 |
| Usable | 782 | 3508 | 268 |
| Reject | 79 | 974 | 2167 |

So với ma trận của E1, mỗi ô lệch nhiều nhất 2 ảnh.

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
