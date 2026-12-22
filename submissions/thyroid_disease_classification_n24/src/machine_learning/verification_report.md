# Báo cáo Kiểm định và Nghiệm thu Module Machine Learning & Tích hợp Hệ thống (`machine_learning/`)

- **Vai trò kiểm định:** Scientific Verifier (`@verifier`)
- **Phạm vi:** Module `machine_learning/`, bộ kiểm thử mới [`tests/test_machine_learning.py`](file:///d:/2026.1/H%E1%BB%8Dc%20m%C3%A1y%20trong%20y%20t%E1%BA%BF/Thyroid-CDSS/tests/test_machine_learning.py), tích hợp `backend/service.py` (`ConsistencyInput`, `AGREEMENT`/`DISAGREEMENT`) + `llm/`, và kiểm thử hồi quy toàn dự án (`tests/`, `rule_based/tests/`, `rag/tests/`, `backend/tests/`, `llm/tests/`).
- **Môi trường thực thi:** `.venv\Scripts\python.exe` (`scikit-learn 1.9.1`, `joblib 1.6.0`, chạy `unittest`, không cài `pytest`).
- **Kết luận tổng quát:** Module `machine_learning/` và tích hợp `backend/` đạt chuẩn kỹ thuật và khoa học (**0% Data Leakage**, tái lập đầy đủ chỉ số CV 15-fold và held-out test, tích hợp đầy đủ với Rule Engine & LLM). Toàn bộ **65/65** test thuộc 4 suite xác định (`tests/`, `rule_based/tests/`, `rag/tests/`, `backend/tests/`) **PASS 100%**. Suite `llm/tests/` đạt **20/21 PASS, 1 FAIL** tại `test_auto_fallback_when_ollama_offline` do Ollama cục bộ đang chạy trực tiếp trên máy chủ và không được mock offline trong test cũ của module `llm/`.

---

## 1. Bảng Ma trận Kiểm định (`PASS` / `FAIL` / `INCONCLUSIVE`)

| Mã tiêu chí | Tiêu chí kiểm định | Trạng thái | Bằng chứng xác minh | Ghi chú của Verifier |
| :--- | :--- | :--- | :--- | :--- |
| `ML-01` | Tách dữ liệu train/test và bảo toàn dữ liệu gốc (`data/allhypo.*`) | **PASS** | `model_metadata.json` (`prep_log`), `StatelessCleaner` trong `machine_learning/preprocessing.py`, test `test_stateless_cleaner_counts_and_outlier_handling` | Train: `2800 -> 2751` (loại `2` ca `secondary` và `47` bản ghi trùng nội bộ train); `age=455.0` chuyển thành `NaN`; Test giữ nguyên `972` dòng (`0` bị xóa). Dữ liệu gốc không bị sửa đổi. |
| `ML-02` | Chống rò rỉ dữ liệu (**0% Data Leakage**) trong tiền xử lý và CV | **PASS** | `machine_learning/preprocessing.py` (`ThyroidPreprocessor`, `KNNImputerWrapper`, `SkewTransform`), `machine_learning/evaluate.py` (`run_repeated_cv`), test `test_zero_data_leakage_across_train_and_validation` | Các bước học tham số (`KNNImputer`, `SkewTransform`, `StandardScaler`) chỉ `fit()` trên tập train hoặc từng fold train trong Stratified Repeated CV (`5 folds × 3 repeats = 15 folds`). Kiểm chứng bằng đối chứng giá trị imputed không thay đổi khi đổi phân phối tập validation. |
| `ML-03` | Huấn luyện đa kịch bản (`TH1`/`TH2` × `HistGradientBoosting`/`RandomForest`) và lưu trữ artifact | **PASS** | `machine_learning/config.py`, `machine_learning/models.py`, `machine_learning/train.py`, `machine_learning/artifacts/test_results.json`, `model_metadata.json` | Đủ 4 tổ hợp model lưu dưới dạng `.joblib` với `RANDOM_STATE=42`, `class_weight="balanced"`; `TH1` gồm `25` features (`NUM_COLS` 6 + `sex` + `COMMON_FLAG_COLS` 14 + `MEASURED_COLS` 4), `TH2` gồm `21` features (bỏ 4 cờ `*_measured`). |
| `ML-04` | Suy luận (`ThyroidMLPredictor`) và xử lý đầu vào thiếu giá trị | **PASS** | `machine_learning/inference.py` (`MLPrediction`, `ThyroidMLPredictor`), `tests/test_machine_learning.py` (`TestModelsAndInference`: 3 tests PASS) | Nạp đúng cả 4 mô hình, dự đoán hợp lệ trên ca Negative, Primary, Compensated và ca thiếu dữ liệu xét nghiệm (`TT4=None`, `FTI=None`, `T4U=None`), xác suất tổng bằng `1.0`. |
| `ML-05` | Tích hợp Backend (`CDSSService`), đối chiếu Rule–ML (`AGREEMENT`/`DISAGREEMENT`) và truyền vào LLM | **PASS** | `backend/service.py`, `backend/schemas.py`, `llm/prompt_templates.py`, `llm/template_explainer.py`, `tests/test_machine_learning.py` (`TestBackendMLIntegration`: 2 tests PASS), `backend/tests/` (`6/6 PASS`) | `CDSSService` nạp `TH2:hist_gradient_boosting`, tạo `ConsistencyInput` chính xác; đã kiểm chứng thực tế ca bất đồng thuận (`TSH=25.0, TT4=None, FTI=None, T3=1.8, T4U=None`): Rule=`negative`, ML=`compensated (p=0.999965)`, `status="DISAGREEMENT"`, được đưa vào prompt và lời giải thích mẫu của LLM. |
| `ML-06` | Tính đầy đủ và trung thực của tài liệu mô tả module | **PASS** (kèm lưu ý nhỏ) | `machine_learning/README.md`, `machine_learning/preprocessing.py:267` | `README.md` phản ánh đúng kiến trúc, bảng điểm CV/Test và lưu ý xác suất chưa hiệu chỉnh. Phát hiện lỗi docstring nhỏ ở `preprocessing.py:267` ghi `TH1 (27 features) hoặc TH2 (23 features)` trong khi thực tế là `25` và `21` features. |
| `ML-07` | Kiểm thử hồi quy toàn dự án (`tests/`, `rule_based/`, `rag/`, `backend/`, `llm/`) | **FAIL** (ngoại biên `llm/tests`) | Kết quả chạy `unittest` trực tiếp trong `.venv` (chi tiết Mục 4) | **4/5 suite PASS 100%** (`65/65` tests). Riêng `llm/tests/` đạt `20/21 PASS, 1 FAIL` tại `test_auto_fallback_when_ollama_offline` (`llm/tests/test_integration.py:206`) do có dịch vụ Ollama đang chạy thật trên `localhost:11434`. |

---

## 2. Xác minh Tiền xử lý, Không rò rỉ dữ liệu & Kết quả Thực nghiệm

### 2.1. Dữ liệu và Tiền xử lý (`machine_learning/preprocessing.py`, `model_metadata.json`)
- **Dữ liệu gốc:** `data/allhypo.data` (`2,800` dòng) và `data/allhypo.test` (`972` dòng).
- **Làm sạch không trạng thái (`StatelessCleaner`):**
  - Loại `2` bản ghi lớp `secondary` trên tập train (ngoài phạm vi 3 lớp theo `AGENTS.md`).
  - Xử lý ngoại lai tuổi ngoài `[0, 110]`: chuyển `1` giá trị `age = 455.0` thành `NaN` (`age_set_to_nan`).
  - Loại `47` bản ghi trùng lặp nội bộ trong tập train (`2,800 - 2 - 47 = 2,751` dòng train sạch).
  - Tập test giữ nguyên `972` dòng sạch để đánh giá độc lập.
- **Xử lý suy luận (`clean_patient_dict`):** Tự động tính `FTI = TT4 / T4U` khi thiếu `FTI` nhưng có đủ `TT4` và `T4U` (`T4U > 0`).
- **Kiểm chứng `0% Data Leakage`:** `ThyroidPreprocessor` đóng gói `SkewTransform` (`log1p` trên `TSH` sau clip `>= 1e-3`), `KNNImputerWrapper` (`k=5`, `weights="distance"`), và `StandardScaler` chỉ `fit` trên tập huấn luyện. Test `test_zero_data_leakage_across_train_and_validation` đã xác minh output biến đổi của cùng một mẫu chuẩn không bị thay đổi bởi các mẫu cực trị nằm ở tập validation.

### 2.2. Kết quả Cross-Validation (5-fold × 3 repeats = 15 folds) & Held-out Test (`n = 972`)
Số liệu trích xuất và đối chiếu trực tiếp từ `machine_learning/artifacts/test_results.json`:

| Tổ hợp (`Feature Set \| Model`) | CV Macro F1 (%) | Test Macro F1 (%) | Test Macro Recall (%) | Test OvR PR-AUC (%) | Test Accuracy (%) | Confusion Matrix (`[neg, comp, prim]`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `TH1 \| hist_gradient_boosting` | `96.2 ± 1.9` | `99.0223` | `99.9260` | `99.6176` | `99.7942` | `[[899, 1, 1], [0, 40, 0], [0, 0, 31]]` |
| `TH1 \| random_forest` | `95.6 ± 2.9` | `97.2597` | `99.7780` | `99.9197` | `99.3827` | `[[895, 4, 2], [0, 40, 0], [0, 0, 31]]` |
| `TH2 \| hist_gradient_boosting` | `95.6 ± 2.2` | `98.1919` | `99.8520` | `99.7774` | `99.5885` | `[[897, 3, 1], [0, 40, 0], [0, 0, 31]]` |
| `TH2 \| random_forest` | `95.0 ± 3.2` | `96.8676` | `99.7410` | `99.1277` | `99.2798` | `[[894, 5, 2], [0, 40, 0], [0, 0, 31]]` |

- Cả 4 mô hình đều đạt **100% recall** cho hai lớp thiểu số `compensated` (`40/40`) và `primary` (`31/31`) trên `allhypo.test`.
- **Ghi chú khoa học (`AGENTS.md` §6):** Xác suất đầu ra của `HistGradientBoostingClassifier` và `RandomForestClassifier` chưa qua bước hiệu chỉnh xác suất (calibration), không nên diễn giải trực tiếp là xác suất mắc bệnh thực tế.

---

## 3. Xác minh Tích hợp Backend (`backend/service.py`) và Bất đồng thuận Rule–ML

- `CDSSService` nạp mặc định cấu hình `TH2:hist_gradient_boosting` qua `ThyroidMLPredictor`.
- `ConsistencyInput` nhận đầu ra song song từ `RuleEngine` và `ThyroidMLPredictor`, xác định trạng thái `AGREEMENT`, `DISAGREEMENT`, hoặc `ML_NOT_READY`, sau đó đưa vào `ThyroidExplainer` (`llm/prompt_templates.py` & `llm/template_explainer.py`).
- **Kiểm chứng thực tế ca bất đồng thuận (`DISAGREEMENT`):** Với hồ sơ thiếu `TT4`, `FTI`, `T4U` (`TSH=25.0, T3=1.8, TT4=None, FTI=None, T4U=None`), `RuleEngine` trả về `negative` (do không đủ dữ liệu kích hoạt luật `FTI`/`TT4`), trong khi `TH2:hist_gradient_boosting` dự đoán `compensated` với xác suất `{'negative': 0.0, 'compensated': 0.999965, 'primary': 3.5e-05}`. `CDSSService` gắn cờ `DISAGREEMENT` và đưa đầy đủ thông tin đối chiếu vào phần giải thích cuối cùng.

---

## 4. Kết quả Chạy Toàn bộ Bộ Kiểm thử (Test Suites)

Tất cả các suite được chạy bằng `.venv\Scripts\python.exe -u -m unittest discover ... -v` (đặt `HF_HUB_OFFLINE=1` và `TRANSFORMERS_OFFLINE=1` cho `rag/tests/` và `backend/tests/`):

| Test Suite | Số lượng test | Kết quả | Thời gian | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| `tests/` ([`test_machine_learning.py`](file:///d:/2026.1/H%E1%BB%8Dc%20m%C3%A1y%20trong%20y%20t%E1%BA%BF/Thyroid-CDSS/tests/test_machine_learning.py)) | 9 | **9 PASS** | `9.873s` | Bộ test mới kiểm tra preprocessing, 0% leakage, inference 4 mô hình, tích hợp backend & disagreement. |
| `rule_based/tests/` | 27 | **27 PASS** | `0.740s` | Kiểm thử data adapter, rule boundaries, inference, parity trên `allhypo.test`. |
| `rag/tests/` | 23 | **23 PASS** | `9.255s` | Kiểm thử offline Fact Sheets, vector/BM25 hybrid retriever, citations. |
| `backend/tests/` | 6 | **6 PASS** | `6.672s` | Kiểm thử `CDSSService`, tự động tính FTI, 4 ca lâm sàng và trạng thái hệ thống. |
| `llm/tests/` | 21 | **20 PASS, 1 FAIL** | `104.995s` | **1 FAIL** tại `test_auto_fallback_when_ollama_offline` (`llm/tests/test_integration.py:206`). |
| **Tổng cộng** | **86** | **85 PASS, 1 FAIL** | — | **65/65 PASS** trên 4 suite xác định; 1 lỗi môi trường ở `llm/tests`. |

### Phân tích chi tiết lỗi `test_auto_fallback_when_ollama_offline` (`llm/tests/test_integration.py:206`)
- Trong [`llm/tests/test_integration.py`](file:///d:/2026.1/H%E1%BB%8Dc%20m%C3%A1y%20trong%20y%20t%E1%BA%BF/Thyroid-CDSS/llm/tests/test_integration.py#L186-L207), hàm test tạo `LLMConfig(mode="auto", ollama_base_url="http://localhost:11434")` mà không mock trạng thái offline của Ollama.
- Khi máy chủ có sẵn dịch vụ Ollama cục bộ đang chạy tại `http://localhost:11434`, `ThyroidExplainer` chạy ở chế độ `"ollama"` (LLM thật) thay vì fallback về template, và câu trả lời sinh ra bởi mô hình LLM cục bộ không chứa chính xác chuỗi con `"suy giáp nguyên phát"` (dòng 206), dẫn đến `AssertionError`.
- Đây là lỗi thiết kế test nhạy cảm môi trường có sẵn trong module `llm/`, **không xuất phát từ `machine_learning/` hay `backend/`**.

---

## 5. Vấn đề tồn đọng & Đề xuất bước tiếp theo

1. **Docstring nhỏ tại `machine_learning/preprocessing.py:267`:** Cập nhật lại mô tả `TH1 (25 features) hoặc TH2 (21 features)` thay cho `27 / 23` để đồng bộ hoàn toàn với `config.py` và `model_metadata.json`.
2. **Ổn định test `llm/tests/test_integration.py:186`:** Cần sửa test (ví dụ mock `OllamaClient.is_available` hoặc dùng port không hoạt động trong test offline fallback) ở bước bảo trì module `llm/` để `llm/tests/` pass tất cả trong mọi môi trường.
3. **Đề xuất nghiệm thu:** Có thể **nghiệm thu module `machine_learning/` và phần tích hợp `backend/`** (đạt tất cả tiêu chí `ML-01` đến `ML-06`); ghi nhận rõ lỗi môi trường `llm/tests` (`ML-07`) để xử lý tách biệt nếu cần `100%` xanh khi Ollama đang bật.
