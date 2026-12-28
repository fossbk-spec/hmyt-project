# Nhật ký Khai báo Sử dụng Trí tuệ Nhân tạo (`ai_disclosure_log.md`)

- **Học phần:** Học máy trong Y tế (`ET4248`)
- **Đề tài:** `3.2` — `sa_sut_tri_tue` (Xử lý dữ liệu khuyết trong phân loại tiến trình bệnh Alzheimer, ADNI baseline)
- **Nhóm:** `nhom04` (`20233800`, `20233740`)
- **Nguyên tắc bắt buộc:** Tuyệt đối không đưa dữ liệu bệnh nhân ADNI thô/bảng có dòng dữ liệu cá thể vào công cụ AI trực tuyến (tuân thủ ADNI DUA và quy định PII/PHI của môn học).

## Nhật ký theo mốc thực hiện

| Ngày / Mốc | Công cụ AI | Mục đích & phạm vi hỗ trợ | Nội dung đầu vào có chứa dữ liệu ADNI thô? | Cách nhóm tự kiểm chứng độc lập |
| :--- | :--- | :--- | :---: | :--- |
| KT2 (`2026-11-09`) | Claude (Anthropic) | Soạn bản nháp `kiem_tra_lan_2.md` từ PDF đề, CSV ma trận 10 bài và các báo cáo `Mil 1–4`. | Không | Đánh dấu `⚠️` tại các ô chưa có nguồn, lưu nguyên bản tại commit `f81f1f70f9753dd5b9b36afde5c0b558711b851f` và rà soát toàn bộ bất nhất số liệu ở KT3 §0.2 & §C4. |
| M2–M4 (`2026-11`–`2026-12-12`) | Claude (Anthropic), Gemini / Antigravity (Google DeepMind) | Hỗ trợ rà soát cấu trúc module `src/src/*.py`, viết hàm `compute_binary_calibration` (CITL, Calibration Slope, Reliability Diagrams), gợi ý định dạng Markdown cho Datasheet/TRIPOD+AI/PROBAST+AI. | Không | Đọc lại toàn bộ mã nguồn Python, chạy kiểm thử trên máy cục bộ với `SEED=42` và `assert_no_rid_overlap`. |
| KT3 (`2026-12-26`) | Gemini / Antigravity (Google DeepMind) | Sửa lỗi cấu trúc thư mục `src/src_milstone/` → `src/src/`, thêm `src/run_all.py`, khóa `requirements.txt`, xác minh lại 21 DOI qua Crossref API (phát hiện & loại bỏ 2 mục sai khớp DOI là `wang2023`, `silva2023`), chạy tái lập toàn bộ pipeline M1→M4, che họ tên ở `kiem_tra_lan_1.pdf`, khôi phục nguyên bản `kiem_tra_lan_2.md` (`f81f1f7`), tạo `dmp.json` (RDA maDMP) và soạn thảo `kiem_tra_lan_3.md`. | Không (chỉ đọc thống kê tổng hợp, log và mã nguồn; không dán dòng dữ liệu bệnh nhân vào prompt) | Chạy thực tế `build_cohort.py` (kiểm tra khớp SHA-256 `a6572e75...38cd501`), `run_all.py`, `review_project.py --milestone m4 --online`, `validate_submission.py`, `jsonschema` cho `dmp.json`, và kiểm tra byte-for-byte `kiem_tra_lan_2.md`. |

## Lỗi từ bản nháp AI trước đây mà nhóm đã phát hiện và khắc phục

1. **Sai khớp DOI ở `report/references.bib` cũ (`f9cda6e`):** Hai mục `@wang2023` (`10.3390/brainsci13071024` thực tế là bài fMRI/tDCS bay) và `@silva2023` (`10.1016/j.artmed.2023.102611` thực tế là survey Medical VQA) không phải bài báo Alzheimer. Đã xóa cả hai và thay bằng `@haridas2024` (`10.1049/htl2.12091`) và `@aghili2022` (`10.1016/j.jneumeth.2022.109582`) đã xác minh trực tiếp qua Crossref REST API ngày `2026-12-26`.
2. **Sai khác siêu dữ liệu `chandrasekaran2024`, `mccombe2022`, `gasmi2026`, `nguyen2020`, `shishegar2021`:** Đã đồng bộ lại chính xác tiêu đề, tác giả, tập, số, trang từ phản hồi Crossref REST API.
