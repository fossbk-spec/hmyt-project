# AI and AI-Assisted Technologies Disclosure – nhom13

> Nhóm cần tự đọc lại và đánh dấu mục 5 trước khi nghiệm thu.

## 1. ChatGPT (OpenAI) và Gemini (Google)

Theo khai báo của sinh viên: dùng để hướng dẫn cách chạy mô hình baseline và mô hình đề xuất.

*Nhóm bổ sung nếu còn lưu: phiên bản, thời gian dùng và các prompt quan trọng.*

## 2. Claude (Anthropic) – ngày 24/12/2026

Theo sinh viên, giảng viên đã đồng ý cho dùng Claude để sửa thư mục bài nộp của nhóm.

| Hạng mục | Claude đã làm |
|---|---|
| Cấu trúc PR | Khôi phục thư mục ví dụ mẫu, gộp bài về `amd_nhom13`, đổi tên file sang MSSV |
| `README.md`, `submission.json`, `requirements.txt`, `run_all.sh` | Soạn mới hoặc sửa |
| Notebook | Viết lại từ bản của nhóm: thêm PR-AUC, khoảng tin cậy 95%, ablation ba seed, Brier, Grad-CAM, lưu kết quả; bỏ trọng số α của Focal Loss; thêm nguồn Kaggle dự phòng; sửa cách nhận diện nhãn. Sau khi sinh viên chạy, chỉ đánh số lại tiêu đề các mục |
| `src/ve_hinh_bao_cao.py`, `results/hinh_bao_cao/` | Viết mã vẽ hình từ file kết quả |
| Báo cáo v3 | Thay số liệu cũ và số dự kiến bằng kết quả chạy thật; viết lại các đoạn liên quan ở các chương; viết mới phần Tóm tắt, Chương 8 Thảo luận, mục CRediT, mục AI Disclosure, tài liệu tham khảo và phụ lục; viết nhận xét Grad-CAM từ quan sát hình |
| Slide v3 | Cập nhật bảng, biểu đồ, nhận xét; thêm slide khảo sát y văn, Ablation và Grad-CAM |
| Khảo sát y văn: Bảng 2.1 của báo cáo, `report/ma_tran_y_van.md`, slide 3 và 4 | Tìm kiếm, tóm tắt 14 công trình từ trang bài báo hoặc phần tóm tắt, viết khoảng trống nghiên cứu. Nhóm cần tự đọc các bài trước khi bảo vệ |
| `references.bib`, `docs/xac_minh_trich_dan.md` | Tìm và đối chiếu DOI; thay tài liệu [1] |
| `docs/datasheet_odir5k.md`, `docs/phu_luc_tripod_probast.md` | Soạn mới |
| `report/kiem_tra_lan_2.md` | Chỉ chép nguyên bản từ nhánh `gd5-proposed-model` (commit `97efd9b`), không sửa nội dung |

**Yêu cầu chính của sinh viên:** sửa PR theo năm nhận xét của giảng viên (khôi phục thư mục mẫu; viết lại README; sửa `submission.json` và thân PR; chạy thật notebook; bổ sung tài liệu, PR-AUC và khoảng tin cậy 95%).

## 3. Phần sinh viên thực hiện trong ngày 24/12/2026

Sinh viên tự chạy toàn bộ notebook trên Google Colab và cung cấp notebook đã chạy cùng thư mục kết quả.

## 4. Nguồn của số liệu

Mọi số liệu thực nghiệm lấy từ output của lần chạy trên, không dùng AI để tạo hoặc ước lượng. Các độ đo trong `results/test_metrics_all_seeds.csv` đã được tính lại từ `results/test_probabilities.csv` và khớp.

## 5. Trách nhiệm

Nhóm chịu trách nhiệm 100% về nội dung, mã nguồn và số liệu trong bài nộp.

- [ ] MSSV 20233811 đã đọc, kiểm tra và xác nhận
