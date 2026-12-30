# AI Disclosure Log — Nhóm 33 (`breast_cancer`)

Tài liệu này ghi nhận chi tiết việc sử dụng công cụ AI tạo sinh trong quá trình thực hiện đồ án *"Predicting Breast Cancer Outcomes: An Evidence-Based Machine Learning Pipeline on the SEER Clinical Cohort"* nhằm đảm bảo tính minh bạch và liêm chính học thuật.

## 1. Nguyên tắc sử dụng & bảo mật dữ liệu
- **Tuân thủ DUA (SEER Data Use Agreement):** Tuyệt đối **không** tải dữ liệu gốc mức bản ghi (`SEER_Breast_Cancer.csv` hoặc các file chứa `Patient ID`) lên bất kỳ công cụ AI nào.
- **Phạm vi chia sẻ:** Chỉ gửi metadata (tên cột, phiên bản thư viện), đoạn mã nguồn (code snippet), kết quả tổng hợp (metric, bảng báo cáo) và bản thảo văn bản.
- **Trách nhiệm học thuật:** Nhóm chịu trách nhiệm 100% về độ chính xác của mã nguồn, kết quả thực nghiệm, số liệu và nội dung khoa học trong báo cáo.

## 2. Nhật ký sử dụng công cụ AI

| Giai đoạn | Công cụ | Mục đích & Prompt tóm tắt | Cách nhóm kiểm chứng lại |
|---|---|---|---|
| **M1 — Literature & Problem** | Google Gemini, Claude | Trau chuốt tiếng Anh học thuật, chuẩn hóa cấu trúc bảng so sánh 20 bài y văn (IEEE format). | Đối chiếu thủ công với PDF gốc và kiểm tra 25 DOI qua Crossref (`--online`). |
| **M2/M3 — Coding & Reproducibility** | Google Gemini | Tối ưu hóa mã nguồn (`scikit-learn`, `imbalanced-learn`, `shap`), đối chiếu `pip freeze` với các lệnh `import` của 3 notebook để tổng hợp `requirements.txt` chuẩn phiên bản và bổ sung lệnh tái lập vào `README.md`. | Chạy trực tiếp trên môi trường Colab/local và kiểm tra bằng `validate_submission.py`. |
| **M4/Final — Verification & Audit** | Claude, Google Gemini | Rà soát checklist FAIR, TRIPOD+AI, PROBAST+AI; phát hiện sai lệch giữa báo cáo và output code (số lần bootstrap, số/định nghĩa CITL, giấy phép DUA); rà soát báo cáo từ `review_project.py` để hoàn thiện `kiem_tra_lan_3.md` và bổ sung `CRediT` / `AI Disclosure`. | Kiểm tra lại output thực tế trong 3 notebook (`eda.ipynb`, `preprocessing.ipynb`, `Model_selection.ipynb`), sửa trực tiếp báo cáo Word và chạy lại công cụ review. |