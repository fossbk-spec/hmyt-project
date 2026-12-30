# Mục lục ba bài kiểm tra N17

| Bài | File | Ngày nộp gốc | Nơi nộp gốc | SHA hoặc link gốc | Ghi chú |
|---|---|---|---|---|---|
| KT1 | [kiem_tra_lan_1.pdf](kiem_tra_lan_1.pdf) | Chưa cung cấp; không lấy ngày xác nhận làm ngày nộp | Nhóm xác nhận Project Exam Answers là KT1; Teams/Drive gốc chưa đối chiếu | Link Drive chưa cung cấp | PDF 8 trang giữ nguyên; không tìm thấy họ tên ba thành viên trong text; PDF không có Author metadata |
| KT2 | [kiem_tra_lan_2.md](kiem_tra_lan_2.md) | 14/11/2026 21:37 +07 theo comment; commit ngày 11/11 | Fork, nhánh gd5-proposed-model | `9ba640266d7170bc37385fa0e8da931af91dcb98`; [comment gốc](https://github.com/fossbk-spec/hmyt-project/issues/20#issuecomment-6878946794) | Giữ từng byte; SHA-256 `01edff854323ac1b0ffe46e45c38ebf87dce5461adfd1a0fde8cdfc1fd1339b5` |
| KT3 | [kiem_tra_lan_3.md](kiem_tra_lan_3.md) | Soạn 27/12, cập nhật hoàn thiện 28/12/2026 | Nhánh gd7-ieee-paper trên fork | SHA chốt tại [comment issue #50](https://github.com/fossbk-spec/hmyt-project/issues/50#issuecomment-8143466979) | Giữ nguyên KT1/KT2; đóng góp nhóm xác nhận 60/20/20; independent review chưa đáp ứng |

Đường dẫn nộp: `submissions/x_quang_metadata_nhom17/report/bai_kiem_tra/`.

KT2 lấy đúng blob tại SHA gốc vì nhánh submit hiện tại không chứa file này. Đã tích hợp gd5 bằng merge 6ac25207192865faa62dacad402f4dcb16142502 và chuyển KT2 bằng git mv; kiểm byte-exact trước commit. Mọi đính chính chỉ ghi trong Phần 0 của KT3.

Không có PDF bài báo tham khảo trong bộ xuất này; chỉ có PDF bài làm KT1. Bản sao Drive phải đặt tại `02 Report/Bai kiem tra/` sau khi chốt cùng SHA trên fork.


Đóng góp nhóm xác nhận: 202414821 60%, 202414865 20%, 202414845 20%. Chi tiết tại KT3 C3; rà soát kỹ thuật và giới hạn review tại B3, docs/technical_review.md và results/kt3/technical_review_receipt.json. Bộ riêng, bản gộp và phụ lục trên Drive đồng bộ cùng lần chốt.

Cập nhật theo phản hồi GV: group_code nhom17; ngày nộp 2026-12-28; đường dẫn hiện tại submissions/x_quang_metadata_nhom17/report/bai_kiem_tra/. KT1/KT2 vẫn giữ byte gốc.
