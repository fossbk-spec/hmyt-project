# AI and AI-Assisted Technologies Disclosure — N12

Công cụ: ChatGPT (OpenAI). Nội dung dưới đây tổng hợp những nhiệm vụ có trong trao đổi của nhóm; không phải bản ghi nguyên văn toàn bộ prompt hoặc lịch sử đầy đủ.

| Giai đoạn | Yêu cầu sử dụng AI (tóm tắt) | Kiểm chứng / giới hạn |
|---|---|---|
| KT2 | Hỗ trợ sắp xếp bảng y văn, diễn giải PROBAST+AI, gợi ý gaps và trình bày baseline | Đối chiếu DOI, nội dung bài báo, output baseline; KT2 mục D. Không coi AI là nguồn khoa học độc lập. |
| Hoàn thiện báo cáo | Sửa văn phong, tổ chức bảng/hình, diễn giải nhãn FALL và giới hạn FAERS | Thành viên kiểm số liệu với kết quả thực nghiệm, chịu trách nhiệm về nội dung cuối. |
| KT3 | Đối chiếu cam kết KT2, hướng dẫn kiểm tra code, lập bảng review và gợi ý xử lý lỗi | Đối chiếu log validate/review ngày 28/12/2026 tại SHA 270a803a09fb03cf0047e9cf23deb43e56a515f2; các đề xuất chưa chạy được ghi riêng. |
| Kiểm tra phiên bản | So sánh cỡ mẫu, nhãn, checksum của tệp cục bộ và bảng tổng hợp cuối; chuẩn bị audit, script kiểm metric, README, BibTeX | Kết quả audit ghi tại results/kiem_tra_lan_3/kiem_tra_phien_ban.json. Không huấn luyện lại, không thay kết quả chính thức từ tệp cũ. |

Các thành viên xác nhận lại nội dung khai báo trước khi nộp. AI hỗ trợ diễn đạt, tổng hợp và kiểm tra; không được ghi là tác giả. Không khai báo PR, commit, kết quả thực nghiệm, ngày nộp hoặc xác minh mà nhóm chưa thực hiện. Không công khai dữ liệu mức hồ sơ hoặc tệp PRIVATE trong log.

Cập nhật 28/12/2026: hỗ trợ đối chiếu bản Paper trên GitHub với PDF cuối, sửa các chỉ số tham chiếu bị lệch, định dạng công thức Logistic và bổ sung BibTeX theo danh mục hiện có. Chuẩn bị script learning curve chỉ dùng Train/Validation; script mới kiểm tra cú pháp và trợ giúp dòng lệnh, chưa chạy trên đầu vào nghiên cứu thật. Nhóm phải xác nhận nội dung khai báo và vai trò tác giả trước khi nộp.

