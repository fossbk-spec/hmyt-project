# AI and AI-Assisted Technologies Disclosure Log

- **Đề tài:** `thyroid_ultrasound_cross_dataset_augmentation` — *A Systematic Evaluation of Input Pipelines for Cross-Dataset Thyroid Nodule Classification: ROI Extraction, Preprocessing, and Augmentation*
- **Nhóm:** `n18` (ET4248 — Lớp 176060)
- **Thành viên (MSSV):** `202414875`, `202414879`

## Tuyên bố trách nhiệm

Nhóm `n18` chịu trách nhiệm 100% về tính chính xác khoa học, số liệu thực nghiệm, mã nguồn, trích dẫn tài liệu tham khảo và toàn bộ nội dung báo cáo nộp cuối kỳ. Công cụ AI **không** được sử dụng để tạo dữ liệu bệnh nhân, bịa số liệu thực nghiệm hoặc tự sinh danh mục trích dẫn.

## Nhật ký sử dụng công cụ AI

| Công cụ AI | Phạm vi / Mục đích sử dụng | Cách nhóm kiểm chứng độc lập |
|---|---|---|
| **Antigravity / Gemini** | Rà soát cấu trúc tài liệu (`README.md`, `docs/`), hỗ trợ viết script kiểm toán calibration/resize, đồng bộ cấu trúc thư mục nộp bài trên fork `hmyt-project`, và tổng hợp khung trình bày Bài kiểm tra 3 | Đối chiếu trực tiếp từng con số, đường dẫn `file:dòng`, mã băm SHA-256/MD5 và kết quả từ `summary_metrics.json`, `calibration_per_run.csv`, `git log` trong kho mã nguồn thực tế; loại bỏ mọi nhận định không có tệp bằng chứng |
| **ChatGPT / Trợ lý lập trình trong IDE** | Gợi ý mã nguồn boilerplate (unit tests, vẽ biểu đồ Matplotlib, định dạng bảng Markdown/LaTeX), hỗ trợ phác thảo từ khóa Boolean tìm kiếm y văn và biên tập ngôn ngữ học thuật | Chạy thực thi toàn bộ mã nguồn trên môi trường `.venv` cục bộ, kiểm thử unit tests (`unittest`) đạt và đối soát chéo giữa hai thành viên (`202414875` và `202414879`) |

## Nguyên tắc kiểm chứng trích dẫn

- 100% tài liệu tham khảo trong `docs/03_LITERATURE_REVIEW_TEMPLATE.md` và `report/references.bib` được nhóm tự tìm kiếm trên cơ sở dữ liệu học thuật (PubMed/PMC, IEEE Xplore, SpringerLink, Nature Portfolio, ScienceDirect, MDPI, Frontiers, arXiv) và xác minh thủ công trực tiếp qua DOI/PMID/URL của nhà xuất bản.
- Ghi nhận đầy đủ tại `report/bai_kiem_tra/kiem_tra_lan_3.md` (Mục F) và `docs/03_LITERATURE_REVIEW_TEMPLATE.md`.
