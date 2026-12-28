# Hồ sơ 3 bài kiểm tra — Nhóm N02 — `roi_loan_nhip_tim`

Thư mục lưu trữ tập trung (Single Source of Truth) bản mềm của cả 3 bài kiểm tra học phần **Học máy trong Y tế (ET4248)**, đề tài **1.2 — Phân loại đa nhãn rối loạn nhịp tim từ ECG 12 chuyển đạo** (`roi_loan_nhip_tim`), nhóm **N02** (`20233789`, `20233778`).

| Bài | File | Ngày nộp gốc | Nơi nộp gốc | SHA / link gốc | Ghi chú (che tên, định dạng…) |
|---|---|---|---|---|---|
| KT1 | `kiem_tra_lan_1.pdf` | `16/10/2026` | MS Teams + Drive `02 Report/` | `https://drive.google.com/file/d/1kPEJuZViTtO-enjaAlvVFB6yU8D9MqCc/view?usp=drive_link` | Xuất PDF từ bản nộp gốc (4 trang, `193.575` byte). Đã kiểm tra cả nội dung và metadata PDF (`/Author (dx)`): không chứa họ tên sinh viên, không chỉnh sửa nội dung chuyên môn. |
| KT2 | `kiem_tra_lan_2.md` | `09/11/2026` | fork `jater522005-ops/hmyt-project`, nhánh `gd5-proposed-model` | `aece6cf39e9e7cd2aa30d9a64c4e0da4290efc12` | Khôi phục nguyên bản đúng từng byte từ SHA gốc (`43.207` byte; lệnh `git diff aece6cf:.../report/kiem_tra_lan_2.md HEAD:.../report/bai_kiem_tra/kiem_tra_lan_2.md` không in ra gì). Mọi đính chính và cập nhật tiến độ được ghi tại Phần 0 của `kiem_tra_lan_3.md` và `report/final.md`. |
| KT3 | `kiem_tra_lan_3.md` | `23/12/2026` | fork `jater522005-ops/hmyt-project`, nhánh `submissions/roi_loan_nhip_tim-n02` | *(SHA 40 ký tự ghi trong comment xác nhận trên issue theo dõi của lớp)* | Bài kiểm tra tổng hợp M1–Final + RDM/DMP + kết quả review tự động trước (`faa9ad3`) và sau khi sửa (`36d5f88`). |
| Thưởng maDMP | `dmp.json` | `23/12/2026` | fork `jater522005-ops/hmyt-project`, nhánh `submissions/roi_loan_nhip_tim-n02` | *(cùng commit với `kiem_tra_lan_3.md`)* | Chuyển đổi DMP Mục D2 sang chuẩn **RDA DMP Common Standard v1.2** (`maDMP-schema-1.2.json`), đã kiểm chứng hợp lệ `Draft202012Validator` + `FormatChecker` (`0` lỗi). |

## Ghi chú tuân thủ

- Không lưu trữ bất kỳ tệp PDF bài báo tham khảo bản quyền nào trong thư mục `bai_kiem_tra/` này (theo §3.2).
- Không ghi họ tên thật của sinh viên; toàn bộ hồ sơ chỉ sử dụng MSSV (`20233789`, `20233778`).
- Bản sao đồng bộ với thư mục Google Drive của nhóm tại `02 Report/Bai kiem tra/`.
