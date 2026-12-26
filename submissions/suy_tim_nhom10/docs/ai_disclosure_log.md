# Nhật ký sử dụng AI (AI Disclosure Log)

**Nhóm 10 · Dự báo tái nhập viện trong 30 ngày ở bệnh nhân suy tim từ MIMIC-IV v3.1**

**Công cụ sử dụng** — ChatGPT (OpenAI), bao gồm môi trường Python trong một số phiên trao đổi.  
**Ngày tổng hợp** — 13/12/2026.

Nhóm sử dụng ChatGPT để hỗ trợ viết và rà soát mã Python, phân tích kết quả, tra cứu tài liệu và biên tập báo cáo, slide, README cùng các bảng kiểm. Nhóm chịu trách nhiệm về quyết định phương pháp, số liệu, trích dẫn và nội dung nộp cuối cùng.

Nhật ký được tổng hợp hồi cứu từ các trao đổi còn lưu. Các câu hỏi dưới đây đã được rút gọn và chuẩn hóa cách viết. Nhóm không có đủ thông tin để xác định phiên bản mô hình AI và thời điểm của từng lượt trao đổi.

## 1. Các yêu cầu quan trọng và cách kiểm chứng

| Mã | Yêu cầu gửi cho AI (tóm tắt) | Nội dung AI hỗ trợ | Căn cứ đối chiếu và giới hạn |
|---|---|---|---|
| 01 | Giải thích cách xác định quần thể suy tim, thời điểm dự báo và nhãn tái nhập viện 30 ngày. | Diễn giải mã ICD, quy tắc chọn lượt nhập viện và điều kiện gán nhãn. | Đối chiếu với `src/01_build_hf_preprocessing.py`. Thông tin sau xuất viện dùng để xác định kết cục. Nhãn 0 nghĩa là dữ liệu không ghi nhận lượt kế tiếp thỏa điều kiện. |
| 02 | Chia dữ liệu theo bệnh nhân và kiểm soát rò rỉ ở bước nào? | Rà soát cách chia tập, điền dữ liệu thiếu, mã hóa và chuẩn hóa. | Kiểm tra các lệnh `assert` về mã bệnh nhân và bước `fit_transform` trong `src/09_final_test_xgboost.py`. README ghi nhận việc khảo sát tỷ lệ thiếu của năm biến OMR trên toàn bộ quần thể. |
| 03 | Vì sao chọn XGBoost khi Logistic Regression có kết quả gần tương đương? Vì sao chọn ngưỡng 0,30? | Phân biệt tiêu chí so sánh mô hình, tối ưu cấu hình và chọn ngưỡng cảnh báo. | Đối chiếu kết quả Validation và các script 03–09. So sánh trực tiếp giữa các mô hình cần dùng cùng tập đánh giá. Ngưỡng được chọn trên Validation trước khi đánh giá Test. |
| 04 | Precision có phải Accuracy không? F1 khác PR-AUC thế nào? | Giải thích các chỉ số và kiểm tra phép tính từ ma trận nhầm lẫn. | Trên Test, Precision = 2.283 / 6.794 ≈ 33,60%, còn Accuracy = (2.283 + 5.998) / 14.011 ≈ 59,10%. Đối chiếu với kết quả của script 09 và bảng khoảng tin cậy của script 10. |
| 05 | Diễn giải calibration, DCA và độ nhạy thấp ở nhóm race_UNKNOWN như thế nào? | Gợi ý cách trình bày sai lệch xác suất, lợi ích ròng và hạn chế khi nhóm có ít ca dương tính. | Đối chiếu các bảng kết quả của script 10, 12 và 14. Nhóm race_UNKNOWN có 3/37 lượt dương tính được phát hiện. Giả thuyết về hồ sơ thiếu thông tin cần được kiểm chứng thêm. Hiệu chỉnh lại xác suất là đề xuất nghiên cứu tiếp theo. |
| 06 | Viết và chạy lại ablation để kiểm tra chênh lệch F1 giữa hai lần đánh giá. | Hỗ trợ xây dựng `15_run_ablation.py`, chạy đối chiếu trong môi trường Python và tổng hợp kết quả. | So sánh `ablation_rerun.csv` với `final_test_script09_rerun.csv`. Phân biệt kết quả chạy lại với kết quả chính thức như mục 2 bên dưới. |
| 07 | Tìm tham số đầu vào và giải thích ước tính cỡ mẫu theo Riley. | Hỗ trợ đọc các bảng kết quả, diễn giải ba tiêu chí và trình bày phân tích độ nhạy. | Đối chiếu `formal_sample_size_summary.csv` và `formal_sample_size_sensitivity.csv`. Mức 15.312 lượt là ước tính hồi cứu theo giả định đã chọn. Không dùng con số này để khẳng định cỡ mẫu tối thiểu riêng cho XGBoost. |


## 2. Kết quả có AI hỗ trợ chạy đối chiếu

Một phần thí nghiệm ablation ban đầu chạy trong môi trường Python của một phiên ChatGPT trước. Nhóm không khôi phục được mã của lần chạy đó nên chưa xác định được dòng «Full model» khi ấy được huấn luyện lại hay lấy từ mô hình đã lưu.

| Lần đánh giá | F1 trên Test | Cách sử dụng |
|---|---:|---|
| Cấu hình đầy đủ của ablation ban đầu | 0,4404 | Lưu để đối chiếu với kết quả cũ |
| Đánh giá chính thức của XGBoost | 0,4435 | Báo cáo hiệu năng chính thức |
| Chạy lại cấu hình đầy đủ của ablation và chạy độc lập script 09 | 0,4419 | Kiểm tra tính nhất quán giữa hai cách chạy trong cùng môi trường |

Hai cách chạy lại cho cùng F1 tại ngưỡng 0,30. Nguyên nhân chênh lệch với lần đánh giá chính thức vẫn chưa được xác định. Khi đánh giá đóng góp của từng nhóm biến, nhóm dùng cấu hình đầy đủ trong cùng lần chạy làm mốc. Việc bỏ tiền sử nhập viện làm AP trên Validation giảm từ 0,4074 xuống 0,3429, tương ứng mức giảm 0,0645.

## 3. Phạm vi công bố và trách nhiệm

Nhật ký công khai chỉ trình bày yêu cầu đã tóm tắt, tên tệp và kết quả tổng hợp. Nhóm không đưa hồ sơ từng bệnh nhân, mã định danh, thông tin đăng nhập hoặc nội dung hội thoại chứa dữ liệu nhạy cảm vào nhật ký này.

Khi rà soát bản nộp, nhóm cần đối chiếu số liệu với đầu ra thực nghiệm, kiểm tra trích dẫn bằng nguồn gốc và giữ riêng các kết quả chưa tái lập được. Phần khai báo ngắn trong báo cáo và mục D của `report/kiem_tra_lan_2.md` cần phản ánh cùng phạm vi sử dụng AI.
