# Rà soát kỹ thuật khi hoàn thiện N17

Ngày 28/12/2026. Codex hỗ trợ rà soát code và thực thi kiểm tra theo yêu cầu đại diện nhóm N17. Đây là rà soát kỹ thuật có AI hỗ trợ, không phải peer review độc lập.

## Phân bổ đóng góp nhóm xác nhận

202414821: 60% — phương pháp, code, mô hình, đánh giá, Data Steward và điều phối. 202414865: 20% — tổng hợp y văn, báo cáo. 202414845: 20% — slides, trình bày và đối chiếu đầu ra. Đây là khai báo do đại diện nhóm xác nhận, không suy từ Git authorship. Phân bổ này không thay thế bằng chứng reviewer khác tác giả tại KT3 B3.

## Phạm vi rà soát

- PR nháp #1: https://github.com/pthaianh2006-rgb/hmyt-project/pull/1, SHA df7ba3324067c324340151a1efea6aa8cadc389c.
- PR nháp #2: https://github.com/pthaianh2006-rgb/hmyt-project/pull/2, SHA 70ef9059cd84147266a18ddba3a73e4860c02e76.
- Bản sửa được tập hợp vào nhánh gd7 cho hồ sơ final. Không approve/merge PR hoặc tự tạo review dưới tài khoản thành viên khác.

## Phát hiện và xử lý

| Phát hiện | Bằng chứng trong bản sửa | Thay đổi | Kiểm tra |
|---|---|---|---|
| Python -O bỏ assert của checker gốc | src/verify_kt3_aggregate.py:9 | Dùng require và ValueError; mang thay đổi kỹ thuật từ PR nháp vào bản hoàn thiện | KT1/metric bị thay đổi phải fail ở normal và -O |
| Manifest nhận role không khai báo hoặc khóa không hợp lệ | src/verify_kt3_aggregate.py:16 | Kiểm schema, exact role set, khóa không rỗng, unique examination, mọi cặp patient-role và counts | Test giả lập extra/missing role, duplicate, overlap, malformed row và wrong count |
| Header CSV lặp khiến DictReader có thể ghi đè giá trị | src/verify_kt3_aggregate.py:23 | Từ chối header lặp hoặc không chuẩn trước đọc các dòng | test_duplicate_csv_headers_are_rejected |
| Receipt PASSED cũ còn lại sau validation failure | src/verify_kt3_aggregate.py:118 | Ghi RUNNING với run_id mới; khi lỗi ghi FAILED, khi thành công ghi PASSED; thay receipt atomically | test_failed_run_replaces_previous_passed_receipt; test_success_receipt_matches_stdout |
| --receipt có thể trỏ vào file đầu vào và ghi đè sau kiểm tra | src/verify_kt3_aggregate.py:65 | So sánh resolved paths với các input mà checker dùng, từ chối trước khi ghi | test_receipt_cannot_overwrite_input_file |

## Kết quả thực thi

13 test methods qua ở Python thường và Python -O. Chạy cùng test mới trên bản PR #2 trước sửa tái hiện failures/errors, sau sửa cả hai chế độ đều qua. Lệnh:

```sh
python -m unittest discover -s submissions/x_quang_metadata_nhom17/tests -p 'test_kt3_*.py'
python -O -m unittest discover -s submissions/x_quang_metadata_nhom17/tests -p 'test_kt3_*.py'
python submissions/x_quang_metadata_nhom17/src/verify_kt3_aggregate.py --receipt verification.json
```

Kiểm aggregate công khai vẫn qua: 71.589 ảnh, 24.689 bệnh nhân, 9.861 ảnh dương; retained TP199/FN86/FP571/TN1356. KT1 và KT2 giữ byte nguồn. Không chạy train, inference hay external evaluation mới; không suy CI mới từ counts. Chỉ dùng fixture tổng hợp và bản sao tài liệu trong regression tests; không đưa hàng bệnh nhân vào test hoặc log công khai.

Receipt có run_id để phân biệt lần chạy; vẫn phải kiểm exit code. Không coi file PASSED tồn tại là đủ bằng chứng nếu I/O của lần mới lỗi, lệnh chưa chạy hoặc receipt thuộc lần khác.

## Yêu cầu review độc lập của KT3

Yêu cầu reviewer khác tác giả và comment của reviewer dẫn tới commit sửa **chưa được đáp ứng**. Bản tự rà soát này không thay đổi sự thật đó. Các phiếu review chưa có chữ xác nhận không dùng làm bằng chứng đã review.

Khai báo AI: Codex thực hiện rà soát kỹ thuật, gợi ý và viết sửa, tests, tổng hợp kết quả trong phiên hỗ trợ theo yêu cầu đại diện. Không ghi nhận hai thành viên còn lại đã đọc/chạy/approve.
