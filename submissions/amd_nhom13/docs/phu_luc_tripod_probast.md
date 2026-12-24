# Phụ lục: TRIPOD+AI và PROBAST+AI

Bản đầy đủ của phụ lục rút gọn trong báo cáo v3. Căn cứ: Collins và cộng sự 2024 (`collins2024tripodai`), Moons và cộng sự 2025 (`moons2025probastai`). Nội dung mục được diễn đạt lại bằng tiếng Việt; khi nộp chính thức cần đối chiếu với bảng kiểm gốc.

Tình trạng sau lần chạy thật ngày 24/12/2026. Ký hiệu: **Có**, **Một phần**, **Chưa**, **KAD** (không áp dụng).

## A. TRIPOD+AI

| Mục | Nội dung | Tình trạng | Bằng chứng hoặc việc còn thiếu |
|---|---|---|---|
| 1 | Tiêu đề nêu loại nghiên cứu, đối tượng, kết cục | Một phần | Tên đề tài nêu AMD và ảnh đáy mắt; chưa nêu là phát triển mô hình |
| 2 | Tóm tắt | Có | Mục Tóm tắt; chưa đối chiếu với bảng kiểm tóm tắt riêng của TRIPOD+AI |
| 3 | Bối cảnh, mục đích sử dụng, bất bình đẳng sức khỏe | Một phần | Chương 1; chưa bàn về bất bình đẳng |
| 4 | Mục tiêu | Có | Chương 1 |
| 5 | Nguồn và thời gian dữ liệu | Một phần | `docs/datasheet_odir5k.md`; thời gian thu thập chưa rõ |
| 6 | Địa điểm, tiêu chí chọn, điều trị | Một phần | Nhiều cơ sở ở Trung Quốc; tiêu chí chọn chưa rõ; điều trị KAD |
| 7 | Chuẩn bị dữ liệu | Có | Notebook, mục 1 đến 4 |
| 8 | Định nghĩa và cách xác định kết cục | Một phần | Nhãn theo từ khóa chẩn đoán; độ đồng thuận chưa rõ |
| 9 | Biến đầu vào | Có | Một ảnh RGB 224×224, không dùng tuổi, giới |
| 10 | Cỡ mẫu | Một phần | Dùng toàn bộ 3.139 ảnh hợp lệ, không tính cỡ mẫu trước; test chỉ có 31 ảnh AMD của 16 bệnh nhân |
| 11 | Dữ liệu thiếu | Một phần | Notebook dừng nếu thiếu mã bệnh nhân; ảnh kém chất lượng không bị loại |
| 12 | Phương pháp phân tích | Có | Notebook, mục 3 đến 8: chia tập, mô hình, chọn checkpoint, độ đo, bootstrap |
| 13 | Mất cân bằng lớp | Có | Lấy mẫu có trọng số trên train; đánh giá bằng PR-AUC và hiệu chuẩn |
| 14 | Công bằng | Chưa | Chưa phân tích theo tuổi, giới, thiết bị |
| 15 | Đầu ra và ngưỡng | Có | Xác suất AMD, ngưỡng 0,5 cố định trước |
| 16 | Khác biệt giữa dữ liệu phát triển và đánh giá | Có | Cùng nguồn, tách theo bệnh nhân; không phải kiểm định ngoài |
| 17 | Phê duyệt đạo đức | Một phần | Dữ liệu công khai đã ẩn danh; không thu thập mới |
| 18 | Tài trợ, xung đột lợi ích, đề cương, đăng ký, chia sẻ dữ liệu và mã | Một phần | Có mã và link dữ liệu; các khai báo khác nhóm cần bổ sung |
| 19 | Sự tham gia của bệnh nhân và công chúng | Chưa | Không có; cần nêu rõ trong báo cáo |
| 20 | Đặc điểm người tham gia | Một phần | Bảng 3.2; dữ liệu có tuổi, giới nhưng chưa mô tả |
| 21 | Số mẫu và số ca trong từng phân tích | Có | Bảng 3.2, `results/split_summary.csv` |
| 22 | Mô tả đầy đủ mô hình | Một phần | Có mã; trọng số không đưa lên GitHub |
| 23 | Hiệu năng kèm khoảng tin cậy | Một phần | Bảng 6.2, 7.3, 7.4; `results/test_metrics_ci95.csv`; chưa phân tích nhóm con |
| 24 | Cập nhật mô hình | KAD | Không cập nhật mô hình có sẵn |
| 25 | Diễn giải kết quả | Có | Mục 7.5, 7.6, 8.1, 8.2 |
| 26 | Hạn chế | Có | Mục 6.6 và 8.4 |
| 27 | Khả năng sử dụng, hướng nghiên cứu tiếp | Một phần | Mục 8.3 và Chương 9; chưa bàn về xử lý ảnh kém chất lượng khi sử dụng |

## B. PROBAST+AI

Bảng này tự đánh giá theo bốn miền, không thay cho việc trả lời đủ các câu hỏi tín hiệu của công cụ gốc (16 câu cho phát triển, 18 câu cho đánh giá mô hình).

| Miền | Phát triển mô hình | Đánh giá mô hình | Lý do |
|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Lo ngại cao | Nguy cơ cao | Chỉ giữ AMD và Normal nên không giống quần thể sàng lọc thật; tiêu chí chọn chưa rõ |
| Biến đầu vào | Chưa rõ | Chưa rõ | Ảnh từ nhiều thiết bị, đã qua xử lý của bên thứ ba |
| Kết cục | Chưa rõ | Chưa rõ | Nhãn do người đọc gán độc lập với mô hình; độ tin cậy chưa có |
| Phân tích | Chưa rõ | Nguy cơ cao | Có chia theo bệnh nhân, bootstrap, ba seed; nhưng ít ca AMD, một phép chia, chưa kiểm định ngoài |
| **Tổng thể** | **Lo ngại cao** | **Nguy cơ cao** | Kết quả chỉ nên xem là kiểm định nội bộ |

**Khả năng áp dụng:** lo ngại cao. Mô hình chưa gặp các bệnh mắt khác nên chưa phù hợp cho sàng lọc thực tế.
