# AI disclosure log (team06)

Nhóm chịu trách nhiệm toàn bộ nội dung. Nhóm phải tự đọc lại và bổ sung nhật ký này trước khi nộp.

## Công cụ và phạm vi

| Công cụ | Dùng cho | Kiểm chứng |
|---|---|---|
| Claude (Anthropic) | Tóm tắt y văn (khai ở KT2 phần D) | Nhóm khai đã đọc PDF 11 bài (KT2 D) |
| Claude | Mã: AUC/Brier/calibration, `run_official_disjoint.py`, `make_figures.py`, lệnh ablation | Nhóm chạy trên Colab (KT2 D); ngày 25/12/2026 đối chiếu 25/25 dòng bảng KT2 B1 với `results.csv`, không lệch |
| Claude | Slide, phụ lục datasheet/FAIR/TRIPOD+AI/PROBAST+AI, README, requirements, bài báo IEEE | Nhóm cần tự rà soát |
| Claude | Bản nháp Bài kiểm tra 3; `assert` chống trùng bệnh nhân; `run_all.sh`; `dmp.json`; script và hướng dẫn đưa lên GitHub; bỏ họ tên khỏi tài liệu | Ngày 25–26/12/2026 chạy thử trên dữ liệu giả và bản sao repo cục bộ; nhóm cần chạy lại trên dữ liệu thật |
| Gemini | Khai ở KT2 phần D | Một lần sinh dữ liệu bịa; nhóm phát hiện và loại bỏ toàn bộ |

## Yêu cầu chính đã đưa cho Claude (tóm lược)

1. Thay nội dung "88 đặc trưng" trong slide bằng đúng các mô hình của nhóm.
2. Viết phụ lục datasheet một trang, checklist TRIPOD+AI, bảng timeline, nêu bệnh nhân trùng 156/218.
3. Viết README ghi lệnh chạy lại và requirements.txt khóa phiên bản.
4. Cập nhật bài báo IEEE theo nội dung slide mới.
5. Viết phụ lục FAIR, TRIPOD+AI, PROBAST+AI.
6. Làm Bài kiểm tra 3 và giải thích yêu cầu.
