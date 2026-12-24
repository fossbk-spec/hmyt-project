# AI and AI-Assisted Technologies Disclosure – nhom13

> **Bản này chưa hoàn chỉnh.** Nhóm cần điền mục 2 và xác nhận mục 4 trước khi nghiệm thu.

## 1. Claude (Anthropic) – phiên làm việc ngày 24/12/2026

Theo sinh viên, giảng viên đã đồng ý cho dùng Claude để sửa thư mục bài nộp của nhóm.

| Hạng mục | Claude đã làm |
|---|---|
| Cấu trúc PR | Khôi phục thư mục ví dụ mẫu, gộp bài về `amd_nhom13`, đổi tên file sang MSSV |
| `README.md`, `submission.json`, `requirements.txt`, `run_all.sh` | Soạn mới hoặc sửa |
| Notebook | Viết lại từ bản của nhóm: thêm PR-AUC, khoảng tin cậy 95%, ablation ba seed, Brier, Grad-CAM, lưu kết quả; bỏ trọng số α của Focal Loss; thêm nguồn Kaggle dự phòng; sửa cách nhận diện nhãn. Chạy thử bằng dữ liệu giả, **chưa chạy trên ODIR-5K** |
| `references.bib`, `docs/xac_minh_trich_dan.md` | Tìm và đối chiếu DOI |
| `docs/datasheet_odir5k.md`, `docs/phu_luc_tripod_probast.md` | Soạn mới |
| `report/kiem_tra_lan_2.md` | Chỉ chép nguyên bản từ nhánh `gd5-proposed-model` (commit `97efd9b`), không sửa nội dung |
| Báo cáo `.docx`, slide `.pptx` | Đổi tên file, thay họ tên sinh viên bằng MSSV; chưa sửa nội dung khác |

**Yêu cầu chính của sinh viên:** sửa PR theo năm nhận xét của giảng viên (khôi phục thư mục mẫu; viết lại README; sửa `submission.json` và thân PR; chạy thật notebook; bổ sung tài liệu, PR-AUC và khoảng tin cậy 95%).

## 2. Các công cụ AI khác

*Nhóm cần khai báo: tên công cụ, phiên bản, dùng cho phần nào (báo cáo, slide, code, dịch, hình ảnh) và các prompt quan trọng. Nếu không dùng công cụ nào khác, ghi rõ "Không".*

## 3. Nội dung không do AI tạo ra

Mọi số liệu thực nghiệm phải lấy từ output của notebook đã chạy. Không dùng AI để tạo hoặc ước lượng kết quả.

## 4. Trách nhiệm

*Nhóm xác nhận sau khi tự đọc và kiểm tra:* Nhóm chịu trách nhiệm toàn bộ về nội dung, mã nguồn và số liệu trong bài nộp.

- [ ] MSSV 20233811 đã đọc, kiểm tra và xác nhận
