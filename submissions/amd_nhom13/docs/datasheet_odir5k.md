# Datasheet: ODIR-5K dùng trong đề tài AMD / Normal

Ký hiệu **NI**: chưa có thông tin đã kiểm chứng. Số liệu sau khi lọc lấy từ lần chạy ngày 24/12/2026 (`results/run_config.json`, `results/split_summary.csv`, output notebook).

## 1. Mục đích và nguồn gốc

| Câu hỏi | Trả lời |
|---|---|
| Tên đầy đủ | Ocular Disease Intelligent Recognition (ODIR-5K, OIA-ODIR) |
| Mục đích ban đầu | Nhận diện nhiều bệnh mắt từ cặp ảnh đáy mắt trái và phải |
| Đơn vị thu thập | Shanggong Medical Technology, từ nhiều bệnh viện và trung tâm y tế ở Trung Quốc |
| Bài mô tả | Li và cộng sự, arXiv 2102.07978 (`li2021odir`) |
| Trang chính thức | <https://github.com/nkicsl/OIA-ODIR> |

## 2. Thành phần

| Câu hỏi | Trả lời |
|---|---|
| Quy mô gốc | 5.000 bệnh nhân, 10.000 ảnh (hai mắt) |
| Bản dùng trong đề tài | Hugging Face `bumbledeep/odir`, 6.392 ảnh, tải ngày 24/12/2026 |
| Thông tin kèm theo | Cột trong bản đã dùng: `patient_id`, `age`, `sex`, `label`, `image`, `label_code` |
| Nhãn | Normal, Diabetes, Glaucoma, Cataract, AMD, Hypertension, Myopia, Other |
| Nhãn giữ lại | Chỉ AMD (1) và Normal (0) |
| Số ảnh, số bệnh nhân sau khi lọc | 3.139 ảnh của 1.985 bệnh nhân: 266 ảnh AMD (154 bệnh nhân), 2.873 ảnh Normal (1.852 bệnh nhân) |
| Số ảnh mỗi bệnh nhân | 1.154 người có hai ảnh, 831 người có một ảnh |
| Bệnh nhân có một mắt AMD, một mắt Normal | 21 người |
| Giai đoạn AMD (sớm, trung gian, teo địa, ướt) | Không có trong nhãn nên không phân loại được |

## 3. Thu thập và gán nhãn

- Thiết bị: nhiều loại máy, gồm Canon, Zeiss và Kowa, nên độ phân giải và màu sắc không đồng đều.
- Nhãn dựa trên từ khóa chẩn đoán. Độ đồng thuận giữa người đọc: NI.
- Thời gian thu thập và tiêu chí chọn bệnh nhân: NI.

## 4. Xử lý trong đề tài

1. Bản phân phối lại đã được bên thứ ba xử lý trước. Các bước cụ thể: NI.
2. Lọc nhãn, chỉ chấp nhận nhãn ghi rõ AMD hoặc Normal; không suy diễn từ mã số.
3. Resize 224×224, chuẩn hóa ImageNet. Tăng cường dữ liệu chỉ trên train.
4. Chia theo `patient_id`; danh sách phân tập lưu trong `split_assignments.csv`.

## 5. Sử dụng phù hợp và không phù hợp

- **Phù hợp:** học tập, so sánh kiến trúc, minh họa quy trình chống rò rỉ dữ liệu.
- **Không phù hợp:** chẩn đoán, sàng lọc thật, kết luận về giai đoạn AMD, suy rộng cho người Việt Nam khi chưa kiểm định ngoài.

## 6. Thiên lệch và rủi ro

- Loại các bệnh mắt khác làm bài toán dễ hơn thực tế, kết quả có thể lạc quan.
- Tuổi có thể gây nhiễu: người mắc AMD thường lớn tuổi hơn người có mắt bình thường. Đề tài chưa phân tích theo tuổi và giới.
- Mô hình có thể học dấu vết của máy chụp thay vì tổn thương.
- Số ảnh AMD ít nên khoảng tin cậy của độ nhạy sẽ rộng.

## 7. Phân phối, quyền riêng tư, bảo trì

| Câu hỏi | Trả lời |
|---|---|
| Định danh | Trang chính thức cho biết thông tin định danh bệnh nhân được loại bỏ; đề tài chỉ dùng mã số |
| Giấy phép | NI. Nhóm cần đọc điều khoản tại trang nguồn đã dùng và ghi lại |
| Ảnh trong repo | Không commit bộ dữ liệu. Notebook, hình Grad-CAM và `sample_images.png` có một số ít ảnh minh họa đã ẩn danh |
| Phiên bản, checksum | NI. Bản trên Hugging Face và Kaggle có thể thay đổi theo thời gian |
