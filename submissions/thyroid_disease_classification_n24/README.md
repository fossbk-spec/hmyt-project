# Thyroid-CDSS — Phân loại Suy giáp 3 lớp & Hệ thống Hỗ trợ Quyết định Lâm sàng Giải thích được

- **Môn học:** ET4248 — Học máy trong Y tế (Lớp `176060`)
- **Đề tài:** Three-Class Hypothyroidism Classification & Explainable Clinical Decision Support System (`Thyroid-CDSS`)
- **Nhóm:** `n24` (`202414878`, `202414880`)
- **Mô hình chính:** `HistGradientBoostingClassifier` (`TH2` — 21 đặc trưng lâm sàng) + `TreeSHAP` + Hệ quy tắc `C5.0` (Quinlan 1987) + `DEC-004` Clinical Safety Override + Hybrid RAG (`ChromaDB` + Okapi `BM25`) + `Gemini 3.1 Flash-Lite` (kèm `TemplateExplainer` 0-token dự phòng).
- **Kết quả nổi bật trên Held-out Test (`data/allhypo.test`, N = 972):**
  - **Accuracy:** `99.59%` | **Macro-Recall:** `99.85%` (`95% CI: 99.70–99.96%`) | **Macro-F1:** `98.19%` (`95% CI: 96.35–99.57%`)
  - **OvR PR-AUC:** `99.78%` (`95% CI: 99.37–100.00%`) | **OvR ROC-AUC:** `99.98%` (`95% CI: 99.95–100.00%`)
  - **Minority Recall:** `100.0%` (`40/40` `compensated hypothyroid`, `31/31` `primary hypothyroid`)
  - **TreeSHAP Additivity Verification:** `100%` pass trên `8.253` lượt đánh giá (sai số cực đại $4.62 \times 10^{-14} < 10^{-7}$; độ trễ nhân C++ `2.305 ms`).

> **Tuyên bố miễn trừ trách nhiệm:** Hệ thống chỉ phục vụ mục đích nghiên cứu khoa học và học tập, **chưa được xác nhận để sử dụng trong chẩn đoán hoặc điều trị lâm sàng thực tế**. Lớp `secondary hypothyroid` ($N=2$ ở tập train, $N=0$ ở tập test) nằm ngoài phạm vi phân loại thống kê 3 lớp và được xử lý thông qua cảnh báo an toàn `DEC-004`.

---

## Cấu trúc thư mục

- `submission.json` — Thông tin đề tài, mã nhóm (`n24`) và danh sách MSSV thành viên.
- `README.md` — Tài liệu tổng quan và hướng dẫn tải dữ liệu / tái lập kết quả.
- `data/datasheet.md` — Datasheet mô tả nguồn gốc, thành phần, tiền xử lý, checksum và giới hạn của bộ dữ liệu UCI Allhypo (`CC BY 4.0`).
- `requirements.txt` — Danh sách thư viện đã cố định phiên bản (`==`).
- `docs/ai_disclosure_log.md` — Nhật ký khai báo sử dụng công cụ AI theo Phần VII quy định môn học.
- `report/` — Báo cáo khoa học chuẩn IEEE (`.docx`, `.pdf`), file trích dẫn `references.bib`, và bảng kiểm `TRIPOD_AI_Checklist.docx`, `PROBAST_AI_Assessment.docx`.
- `slides/` — Slide thuyết trình cuối kỳ (`N24_Final_Thyroid_CDSS_Slides.pdf`).
- `src/` — Mã nguồn đầy đủ và dữ liệu công khai:
  - `src/machine_learning/` — Pipeline tiền xử lý chống rò rỉ dữ liệu (`StatelessCleaner`, `KNNImputerWrapper`, `SkewTransform`, `ThyroidPreprocessor`), huấn luyện 15-fold CV & held-out test, đánh giá calibration & 95% CI Bootstrap, và kết quả JSON (`test_results.json`, `calibration_and_ci_results.json`...). File trọng số `.joblib` được tái tạo trực tiếp qua `python -m machine_learning.train` (không commit file nặng lên Git).
  - `src/xai/` — Module `ThyroidTreeExplainer` (`shap.TreeExplainer`, `tree_path_dependent`) và script kiểm chứng toán học / benchmark.
  - `src/rule_based/` — 9 quy tắc `C5.0` nguyên bản (`c5_original_rules.json`), kiểm toán trùng lặp lịch sử (`88.5%`), và động cơ đối chiếu nhất quán.
  - `src/rag/` — Kho tri thức 183 chunks (`ETA 2018`, `BTA`, `ATA`, tài liệu dự án), `ChromaDB` (`all-MiniLM-L6-v2`) + Okapi `BM25` + Reciprocal Rank Fusion.
  - `src/llm/` — `GeminiClient` / `TemplateExplainer` fallback và `ResponseValidator` 7 tiêu chí.
  - `src/backend/`, `src/backend_api/`, `src/frontend_v2/` — Dịch vụ điều phối (`CDSSService`), máy chủ FastAPI và giao diện web Zero-npm SPA.
  - `src/notebooks/` — 3 notebook EDA, tiền xử lý và mô hình hóa (`TH1` và `TH2`).
  - `src/tests/` — Bộ kiểm thử tự động (`unittest` / `pytest`) kiểm chứng 0% Data Leakage và parity 100 ca.
  - `src/download_data.py` — Script tải bộ dữ liệu UCI Allhypo từ nguồn chính thức và kiểm chứng SHA-256.
  - `src/data/` — Thư mục đích lưu `allhypo.data`, `allhypo.test`, `allhypo.names` sau khi chạy `download_data.py` (không commit dữ liệu thô lên repo).

---

## Nguồn dữ liệu

- **UCI Machine Learning Repository — Thyroid Disease (`allhypo`):** https://archive.ics.uci.edu/dataset/102/thyroid+disease (UCI Dataset ID: `102`, DataCite ID: `C5D010`, giấy phép `CC BY 4.0`).
- Xem mô tả chi tiết tại [data/datasheet.md](data/datasheet.md). Để giữ repo gọn nhẹ và chuẩn quy định, dữ liệu thô và trọng số `.joblib` **không** được commit trực tiếp mà được tải và tái tạo bằng script bên dưới.

---

## Cách chạy lại (Reproducibility)

### 1. Cài đặt môi trường

```bash
cd src
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r ../requirements.txt
```

### 2. Tải dữ liệu từ UCI & tái lập toàn bộ mô hình + đánh giá (CV 15-fold + Held-out Test)

```bash
python download_data.py
python -m machine_learning.train
```

Lệnh trên tự động tải 3 tệp `allhypo.*` từ UCI (kèm kiểm chứng SHA-256), tái lập toàn bộ 15-fold `RepeatedStratifiedKFold` (`random_state=42`), huấn luyện và lưu lại 4 pipeline `.joblib` (`TH1`/`TH2` × `HistGradientBoosting`/`RandomForest`), đánh giá trên tập held-out `src/data/allhypo.test` ($N=972$) và xuất kết quả ra `src/machine_learning/artifacts/test_results.json`.

### 3. Tái lập đánh giá Calibration, Bootstrap 95% CI, XAI & Kiểm thử

```bash
python -m machine_learning.eval_calibration_and_ci
python -m xai.run_xai_experiments
python -m rule_based.evaluate_rules
python -m pytest -q
```

### 4. Khởi chạy hệ thống Web Thyroid-CDSS cục bộ

*(Tùy chọn: thiết lập biến môi trường `GEMINI_API_KEY` nếu dùng Cloud LLM; nếu bỏ trống, hệ thống tự động dùng `TemplateExplainer` 0-token.)*

```bash
python -m backend_api.run
```

Sau khi khởi động, mở trình duyệt tại `http://127.0.0.1:8000` (tài liệu OpenAPI tại `http://127.0.0.1:8000/docs`).
