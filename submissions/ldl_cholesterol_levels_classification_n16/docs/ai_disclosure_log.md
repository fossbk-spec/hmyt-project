# Nhật ký sử dụng AI - Nhóm N16

Đề tài: Phân loại mức LDL-Cholesterol trên dữ liệu NHANES 2021-2023.

File này ghi các lần nhóm dùng công cụ AI có ảnh hưởng đến code hoặc bài viết. Nhóm chịu trách nhiệm toàn bộ nội dung bài nộp.

| Công cụ và phiên bản | Ngày | Mục đích | Phần bị ảnh hưởng | Cách kiểm chứng | Sai sót đã phát hiện |
|---|---|---|---|---|---|
| Gemini | 20/09/2026 | Phản biện khoảng trống nghiên cứu, tìm từ khóa và tài liệu gợi ý tiền xử lý (làm sạch, chuẩn hóa, lọc đa cộng tuyến và chọn lọc đặc trưng trong bài toán y sinh) | phần tổng quan, phương pháp, kết quả và bàn luận trong báo cáo; slide. | Đối chiếu y văn, PubMed/IEEE Xplore và tài liệu scikit-learn.| Đề xuất một số tổ hợp đặc trưng tương tác phi tuyến chưa có căn cứ y văn lâm sàng rõ ràng. |
| Gemini | Tháng 11–12/2026 | Chống rò rỉ dữ liệu theo cá thể và phân tầng nhãn | Pipeline tiền xử lý & chia tập (`SEQN`, 80/20 split, 5-fold CV) | Kiểm tra giao tập `SEQN` giữa train/test và đối chiếu phân bố 5 lớp NCEP ATP III từng fold | Tiền xử lý/SMOTE nếu đặt ngoài vòng lặp fold có nguy cơ rò rỉ dữ liệu; nhóm nguy cơ rất cao (*Very high*) mất cân bằng |
| Gemini | Tháng 12/2026 | Đồng bộ danh sách mô hình và vai trò baseline/đề xuất |Models | Đối chiếu tên mô hình, metric và diễn giải giữa code huấn luyện, bảng kết quả và phần chữ | Nhầm lẫn/chưa tách rõ Random Forest & XGBoost (baseline) với CatBoost, Tabular MLP & TabNet (đề xuất) |
| Claude | 10/10/2026 – 20/11/2026; 06/12/2026 | Rà soát mã tiền xử lý và chọn đặc trưng/xuất kết quả mô hình (huấn luyện, dự đoán, tổng hợp metric); viết script xuất báo cáo; giải thích chỉ số (`macro-F1`, `QWK`) và khái niệm thống kê (bootstrap, McNemar, Holm, hoán vị nhãn); soạn báo cáo tiến độ và bản nháp các biểu mẫu trong repo. | `src/run_analysis.py`, `src/run_ablation.py`, các tệp biểu mẫu trong thư mục `docs/`, báo cáo Word. | Chạy kiểm thử mã nguồn trực tiếp trên dữ liệu NHANES thật (kiểm tra tiền xử lý và đầu ra từng mô hình); tính toán thủ công lại `accuracy`, `macro-F1` từ ma trận nhầm lẫn; đối chiếu 5 mã DOI qua Crossref; hai thành viên tự rà soát lại toàn bộ văn bản. | Có hiện tượng lệch tên cột dữ liệu thực tế (ví dụ tự suy đoán tên biến khác với mã gốc của NHANES) và đôi khi báo cáo nhầm số lượng đặc trưng giữa các kịch bản khi sinh bản nháp tài liệu. |


Chúng tôi chịu trách nhiệm hoàn toàn về bài nộp. Không đưa dữ liệu nhận diện được hoặc dữ liệu hạn chế truy cập vào công cụ AI. Toàn bộ phần nội dung trong repository và báo cáo có sự hỗ trợ soạn thảo từ công cụ AI đều đã được hai thành viên trong nhóm đọc, chỉnh sửa, kiểm chứng số liệu thực tế và chịu trách nhiệm trước khi nộp.
