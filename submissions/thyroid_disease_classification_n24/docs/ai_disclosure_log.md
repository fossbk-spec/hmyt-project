# AI Disclosure Log — Nhóm N24 (ET4248 - Lớp 176060)

- **Đề tài:** Three-Class Hypothyroidism Classification & Explainable Clinical Decision Support System (`Thyroid-CDSS`)
- **Thành viên (MSSV):** `202414878`, `202414880`
- **Nguyên tắc:** Tuân thủ Chính sách Sử dụng AI Minh bạch (Phần VII — Khung Quản Lý & Rubric ET4248) và `AGENTS.md` (§4, §6, §7). Không đưa dữ liệu bệnh nhân thật hay thông tin định danh cá nhân (PII/PHI) vào bất kỳ prompt nào; toàn bộ số liệu thực nghiệm trong báo cáo được sinh trực tiếp từ mã nguồn và kiểm chứng qua `machine_learning/artifacts/*.json`, `xai/outputs/*`, và bộ test tự động.

---

## 1. Công cụ AI sử dụng trong quy trình nghiên cứu & phát triển

| Công cụ AI | Phạm vi & Mục đích sử dụng | Kiểm chứng bởi con người |
| :--- | :--- | :--- |
| **Google Gemini (`gemini-3.1-flash-lite`)** | Tích hợp trực tiếp vào tầng diễn giải ngôn ngữ tự nhiên của ứng dụng (`src/llm/cloud_client.py`) để tóm tắt bằng chứng y văn từ Hybrid RAG (`ETA 2018`, `BTA`, `ATA`) thành giải thích ca bệnh và trả lời hội thoại theo dõi. **Không** tham gia dự đoán nhãn ML hay thay đổi kết quả C5.0 / DEC-004. | Ràng buộc qua `ResponseValidator` 7 tiêu chí (`src/llm/response_validator.py`) + fallback tất định `TemplateExplainer` khi lỗi/hết quota. |
| **Claude / ChatGPT / Antigravity** | Hỗ trợ cấu trúc hóa mã nguồn modular (`FastAPI`, `TreeSHAP`, `ChromaDB` + `BM25`), gỡ lỗi tương thích thư viện (`scikit-learn 1.9.1`, `shap 0.54.1`), rà soát văn phong học thuật tiếng Anh, định dạng bảng biểu IEEE, kiểm tra quy chuẩn nộp bài `hmyt-project`. | Nhóm tự chạy lại toàn bộ pipeline huấn luyện/đánh giá, 33 bài test tự động (`tests/`, `xai/tests/`), kiểm tra Crossref DOI và chịu trách nhiệm 100% nội dung báo cáo và mã nguồn. |

---

## 2. Nhật ký các Prompt & Tác vụ quan trọng

### Entry 01 — Thiết kế Pipeline ML chống rò rỉ dữ liệu (`0% Data Leakage`)
- **Mục tiêu:** Chuyển đổi notebook thực nghiệm `TH1`/`TH2` thành module Python có thể kiểm thử (`src/machine_learning/preprocessing.py`, `train.py`, `evaluate.py`).
- **Tóm tắt prompt:** Yêu cầu tách riêng bước làm sạch phi tham số (`StatelessCleaner`) khỏi các bộ biến đổi học từ dữ liệu (`KNNImputerWrapper`, `SkewTransform`, `StandardScaler`), đóng gói vào `sklearn.pipeline.Pipeline` trong 15-fold `RepeatedStratifiedKFold`, tuyệt đối giữ nguyên tập kiểm thử `data/allhypo.test` ($N=972$).
- **Kiểm chứng:** Viết và chạy unit test `test_zero_data_leakage_across_train_and_validation` trong `src/tests/test_machine_learning.py`, xác nhận đầu ra trên test bất biến khi thay đổi tập validation.

### Entry 02 — Kiểm định và hiện thực TreeSHAP (`xai/`)
- **Mục tiêu:** Thay thế xếp hạng heuristic cũ bằng giá trị Shapley chính xác (`shap.TreeExplainer`, `tree_path_dependent`) cho mô hình `HistGradientBoostingClassifier`.
- **Tóm tắt prompt:** Rà soát tương thích `shap==0.54.1` với `scikit-learn==1.9.1` và `numpy==2.5.5`, kiểm chứng phương trình cộng tính $f_c(x) = \phi_{0,c} + \sum \phi_{i,c}(x)$ trên toàn bộ 2.751 ca × 3 lớp (8.253 lượt đánh giá).
- **Kiểm chứng:** Chạy `src/xai/run_xai_experiments.py` và `src/xai/tests/test_xai.py`; lưu kết quả gốc tại `src/xai/outputs/XAI_MATHEMATICAL_VERIFICATION.json` và `XAI_BENCHMARK_RESULTS.json`.

### Entry 03 — Số hóa bộ quy tắc C5.0 & cơ chế cảnh báo an toàn `DEC-004`
- **Mục tiêu:** Tái lập 9 quy tắc C5.0 của Quinlan (1987) và thiết kế cơ chế phát hiện điểm mù suy giáp trung ương (`SUSPECT_SECONDARY_HYPOTHYROID` khi $TSH \le 6.0$ nhưng $TT4 \le 61.0$ hoặc $FTI \le 65.0$).
- **Tóm tắt prompt:** Yêu cầu giữ nguyên toàn bộ ngưỡng gốc của 9 quy tắc C5.0 trong `c5_original_rules.json`, tách riêng lớp cảnh báo an toàn `DEC-004` mà không ghi đè nhãn thống kê của mô hình ML.
- **Kiểm chứng:** Kiểm thử đối chiếu 100 ca phân tầng từ `allhypo.test` trong `src/tests/test_parity_100_cases.py`.

### Entry 04 — Tích hợp Hybrid RAG, `ResponseValidator` & đánh giá Calibration / 95% CI
- **Mục tiêu:** Xây dựng kho tri thức 183 chunks (BM25 + `all-MiniLM-L6-v2` trên `ChromaDB`), bổ sung bootstrap 95% CI ($B=2000$) và phân tích calibration slope / Brier score.
- **Tóm tắt prompt:** Triển khai đánh giá sau huấn luyện (`eval_calibration_and_ci.py`) trên mô hình đã lưu (không chỉnh ngưỡng, không huấn luyện lại), và viết bộ kiểm định 7 tiêu chí cho văn bản LLM sinh ra để chặn suy diễn thông số không có trong đầu vào.
- **Kiểm chứng:** Lưu kết quả tại `src/machine_learning/artifacts/calibration_and_ci_results.json` và `src/rag/documents/verification_reports/`.

### Entry 05 — Rà soát chuẩn nộp bài Final (`hmyt-project`)
- **Mục tiêu:** Chuẩn hóa cấu trúc `submissions/thyroid_disease_classification_n24/`, ẩn danh họ tên thành MSSV, kiểm tra giới hạn kích thước tệp, tạo `references.bib`, `requirements.txt`, `README.md`, chạy `validate_submission.py` và `review_project.py`.
- **Tóm tắt prompt:** Đối chiếu dự án với quy định của `fossbk-spec/hmyt-project`, loại bỏ khóa API/đường dẫn máy cục bộ, chuyển DOI arXiv sang URL chuẩn để tránh lỗi Crossref 404.
- **Kiểm chứng:** Chạy trực tiếp `scripts/validate_submission.py` và `scripts/review_project.py --online`, kiểm tra toàn bộ log kết quả trước khi tạo Pull Request.

---

**Tuyên bố trách nhiệm:** Hai thành viên nhóm N24 (`202414878`, `202414880`) đã trực tiếp kiểm tra, thực thi và chịu trách nhiệm 100% về tính chính xác, tính tái lập và tính liêm chính học thuật của toàn bộ mã nguồn, số liệu thực nghiệm và báo cáo khoa học trong bài nộp này.
