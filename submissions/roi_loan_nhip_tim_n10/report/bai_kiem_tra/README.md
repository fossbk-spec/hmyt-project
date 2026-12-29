# Hồ sơ Đầy đủ 3 Bài kiểm tra (KT1, KT2, KT3) — `ptbxl-mi-localization`

- **Mã nhóm:** `[CẦN NHÓM ĐIỀN <ma_nhom>]`
- **Thành viên (chỉ dùng MSSV / vai trò theo quy tắc PII §4):**
  - `202414827` — Data Steward, Feature Engineering, GBDT & Evaluation Lead
  - `202414843` — Deep Learning (`Tab-AMTL`), Multi-Label Stacking, Calibration & Reporting Lead
- **Bảo mật / PII:** Toàn bộ các tệp trong thư mục `bai_kiem_tra/` **không chứa họ tên đầy đủ** (chỉ dùng MSSV và vai trò).

## Mục lục 3 bài kiểm tra

| Bài | File | Ngày nộp gốc | Nơi nộp gốc | SHA / link gốc | Ghi chú (che tên, định dạng...) |
|---|---|---|---|---|---|
| KT1 | `kiem_tra_lan_1.docx` + `kiem_tra_lan_1.html` (xuất PDF bằng Ctrl+P → `kiem_tra_lan_1.pdf`) | `[CẦN ĐIỀN NGÀY NỘP KT1]` | MS Teams + Drive `02 Report/` | `[CẦN ĐIỀN LINK DRIVE KT1]` | Chuẩn IEEE 2 cột + bảng full-width 11 bài Q1/Q2 (2020–2023) có DOI xác minh; đã che họ tên thành MSSV `202414827`/`202414843`. |
| KT2 | `kiem_tra_lan_2.md` | `[CẦN ĐIỀN NGÀY NỘP KT2]` | fork, nhánh `gd5-proposed-model` | `[CẦN ĐIỀN SHA 40 KÝ TỰ KT2]` | Đúng mẫu tiếng Anh §4 Progress Test 2 (ma trận 11 bài khớp KT1, PROBAST+AI Paper #2, B1/B2/B3/B4/B5, C1–C4, D); không họ tên. |
| KT3 | `kiem_tra_lan_3.md` | `2026-12-25` (bản nháp cục bộ) | fork, nhánh `[gd6-evaluation-xai \| gd7-ieee-paper]` | `(SHA 40 ký tự ghi trong comment xác nhận)` | Đúng mẫu §6 (Phần 0, A–F) kèm `dmp.json` (maDMP +0.5đ), `phu_luc_fair_datasheet.md`, `tripod_ai_checklist.md`. |

## Tệp phụ lục đi kèm
- `dmp.json` — Kế hoạch Quản lý Dữ liệu dạng máy đọc được (RDA DMP Common Standard v1.1, +0.5đ).
- `phu_luc_fair_datasheet.md` — Tự đánh giá FAIR (`F1–R1.3`) & Datasheet đầy đủ (Gebru et al., 2021).
- `tripod_ai_checklist.md` — TRIPOD+AI (27 + 13 mục Abstracts), CITL/Slope Test Fold 10 & PROBAST+AI 4 miền.

## Việc cần làm trên fork GitHub trước khi nộp cuối
1. Lưu đủ 11 PDF gốc vào Google Drive `05 Reference papers/` theo quy tắc `[Index] Author_Title.pdf`, kiểm tra lại các ô `[Verify PDF]` và số hits tìm kiếm ở KT2 A1.
2. Xuất `kiem_tra_lan_1.html` sang PDF (`Ctrl+P -> Save as PDF -> kiem_tra_lan_1.pdf`).
3. Trên fork `hmyt-project`: điền URL fork, SHA KT1/KT2/KT3, chạy `validate_submission.py` và `review_project.py --milestone final --online`, đăng comment xác nhận trên issue theo dõi (#20 cho bản tiếng Anh / #19 cho bản tiếng Việt). **Không mở Pull Request cho các bài kiểm tra giữa kỳ.**
