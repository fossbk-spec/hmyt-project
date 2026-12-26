# Mục lục Hồ sơ 3 Bài Kiểm tra — `nhom04` (`sa_sut_tri_tue`)

- **Đề tài:** `3.2` — Xử lý dữ liệu khuyết trong phân loại tiến trình bệnh Alzheimer (`CN` / `MCI` / `AD`, ADNI baseline)
- **Thành viên (MSSV):** `20233800`, `20233740` (không ghi họ tên đầy đủ theo quy định repo công khai)
- **Fork:** `https://github.com/wolfbundau/hmyt-project`
- **Đồng bộ SSoT Google Drive:** `02 Report/Bai kiem tra/` *(cần nhóm đồng bộ sau khi duyệt đẩy Git)*

## Bảng mục lục 3 bài kiểm tra

| Bài | File | Ngày nộp gốc | Nơi nộp gốc | SHA / link gốc | Ghi chú (che tên, định dạng…) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **KT1** | `kiem_tra_lan_1.pdf` | `[CẦN ĐIỀN ngày nộp MS Teams]` | MS Teams + Drive `02 Report/` | `[CẦN ĐIỀN link Drive KT1]` | Xuất PDF 7 trang từ bản gốc `Bài làm kiểm tra tự luận - Học máy trong Y tế (ET4248).pdf`. **Đã che họ tên thành viên trên trang 1**, thay bằng `MSSV: 20233740`; giữ nguyên toàn bộ nội dung còn lại. |
| **KT2** | `kiem_tra_lan_2.md` | `2026-11-09` | fork, nhánh `gd5-proposed-model` | `f81f1f70f9753dd5b9b36afde5c0b558711b851f` | Chuyển nguyên bản byte-for-byte từ commit `f81f1f7` (SHA-256 file: `46e99871f6159920243acd03ed71ff301f5fb8728c8fda5c405ae0cdbb5eb2dc`). **Không chỉnh sửa nội dung** để đảm bảo `git diff` rỗng tuyệt đối; lưu ý bản gốc `f81f1f7` dòng 7 còn ghi họ tên cũ — xem giải trình tại KT3 §0.2. Bản cập nhật trung gian ở commit `f9cda6e` (Datasheet, Calibration, TRIPOD+AI) đã được kế thừa vào KT3 và `results/`. |
| **KT3** | `kiem_tra_lan_3.md` | `2026-12-26` *(bản nháp máy cục bộ)* | fork, nhánh `gd6-evaluation-xai` *(hoặc `gd7-ieee-paper`)* | *(SHA 40 ký tự ghi trong comment xác nhận nộp)* | Đầy đủ Phần 0, A, B, C, D, E, F theo mẫu §6; chỉ dùng MSSV, không chứa dữ liệu bệnh nhân ADNI. |

## File điểm thưởng kèm theo

- `dmp.json` — **maDMP (+0.5 điểm thưởng)** theo chuẩn **RDA DMP Common Standard v1.1**, nội dung khớp mục D2 của `kiem_tra_lan_3.md`, đã kiểm tra hợp lệ bằng `jsonschema`.

## Quy tắc kiểm tra toàn vẹn KT2

```bash
git diff f81f1f70f9753dd5b9b36afde5c0b558711b851f:"submissions/Xử lý dữ liệu khuyết thang điểm nhận thức (MMSEMoCA) trong sàng lọc Sa sút trí tuệ_Nhóm 4/report/kiem_tra_lan_2.md" \
         HEAD:submissions/sa_sut_tri_tue_nhom04/report/bai_kiem_tra/kiem_tra_lan_2.md
```
Lệnh trên phải **không in ra gì**.
