# Module Machine Learning (`machine_learning/`)

Module phân loại suy giáp 3 lớp (`negative`, `compensated hypothyroid`, `primary hypothyroid`) bằng Machine Learning trên bộ dữ liệu UCI Allhypo cho hệ thống **Thyroid-CDSS**, tuân thủ quy trình tiền xử lý chống rò rỉ dữ liệu (0% Data Leakage) và hỗ trợ suy luận thời gian thực cho Backend.

> **Lưu ý phạm vi:** Lớp `secondary hypothyroid` (2 bản ghi trong `data/allhypo.data`) bị cô lập khỏi bài toán phân loại 3 lớp theo `AGENTS.md` Mục 1. Hệ thống phục vụ nghiên cứu và học tập, chưa được xác nhận để sử dụng lâm sàng.

---

## 1. Kiến trúc thành phần

- [`__init__.py`](__init__.py): Xuất giao diện công khai `ThyroidMLPredictor` và `MLPrediction`.
- [`config.py`](config.py): Cấu hình tập trung đường dẫn tương đối (`ML_ROOT_DIR`, `ARTIFACTS_DIR`, `TRAIN_DATA_PATH`, `TEST_DATA_PATH`), siêu tham số (`RANDOM_STATE = 42`, `N_SPLITS = 5`, `N_REPEATS = 3`, `AGE_MIN = 0`, `AGE_MAX = 110`, `KNN_K = 5`, `KNN_WEIGHTS = "distance"`, `TSH_CLIP_MIN = 1e-3`), định nghĩa hai tập đặc trưng và bảng ánh xạ nhãn (`CLASSES`, `SHORT_CLASS_MAP`):
  - **TH1 (`TH1_FEATURES`, 25 đặc trưng):** 6 biến số (`age`, `T3`, `TT4`, `T4U`, `FTI`, `TSH`), `sex`, 14 cờ lâm sàng (`COMMON_FLAG_COLS`), và 4 cờ đo lường (`TSH_measured`, `T3_measured`, `TT4_measured`, `T4U_measured`).
  - **TH2 (`TH2_FEATURES`, 21 đặc trưng):** Bỏ 4 cờ `*_measured` để mô hình chỉ dựa trên giá trị xét nghiệm và đặc điểm lâm sàng, phù hợp cho giao diện nhập liệu lâm sàng.
- [`preprocessing.py`](preprocessing.py):
  - `read_allhypo_raw`: Đọc tệp dữ liệu Allhypo định dạng 30 trường (`<29 features>,<class>.|<id>`).
  - `StatelessCleaner`: Chuẩn hóa `'?' -> NaN`, loại `secondary hypothyroid` (2 ca trên train), đưa `age` ngoài `[0, 110]` về `NaN` (`age = 455.0`), loại bỏ `TBG`, `TBG_measured`, `FTI_measured`, mã hóa `t/f -> 1.0/0.0` và `sex F/M -> 0.0/1.0`, và loại 47 bản ghi trùng lặp nội bộ trên tập train (còn 2.751 bản ghi huấn luyện; giữ nguyên 972 bản ghi kiểm thử). Phương thức `clean_patient_dict()` chuẩn hóa bản ghi `dict` đầu vào và tự tính `FTI = TT4 / T4U` nếu `FTI` bị khuyết nhưng có đủ `TT4` và `T4U > 0`.
  - `KNNImputerWrapper`: Điền khuyết các biến số bằng `KNNImputer(n_neighbors=5, weights="distance")` trong không gian `ln(TSH.clip(lower=1e-3)) + z-score`, khôi phục về thang đo gốc (giữ nguyên mọi giá trị đã quan sát) và điền khuyết biến nhị phân bằng `mode` học từ tập huấn luyện.
  - `SkewTransform`: Biến đổi `ln(TSH.clip(lower=1e-3))`.
  - `ThyroidPreprocessor`: Ghép tuần tự `KNNImputerWrapper` $\rightarrow$ `SkewTransform` $\rightarrow$ `StandardScaler` (trên `NUM_COLS`), chỉ `fit()` trên tập/fold huấn luyện tương ứng.
- [`models.py`](models.py): `create_model()` khởi tạo hai mô hình hỗ trợ dữ liệu mất cân bằng với `class_weight="balanced"` và `random_state=42`:
  - `HistGradientBoostingClassifier(class_weight="balanced", random_state=42)`
  - `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)`
- [`evaluate.py`](evaluate.py): `compute_multiclass_metrics()` tính Macro-Recall, Macro-F1, OVR PR-AUC, Accuracy, Balanced Accuracy, Recall/Precision từng lớp và Confusion Matrix; `run_repeated_cv()` thực thi 15-fold `RepeatedStratifiedKFold` (5-fold $\times$ 3 repeats) với `Pipeline` fit riêng trong từng fold.
- [`train.py`](train.py): Chạy 15-fold CV, huấn luyện 4 `Pipeline` cuối cùng trên 100% tập phát triển đã làm sạch (2.751 bản ghi), đánh giá trên held-out `data/allhypo.test` (972 bản ghi) và lưu toàn bộ kết quả vào `artifacts/`.
- [`inference.py`](inference.py): `ThyroidMLPredictor` (mặc định `feature_set="TH2"`, `model_name="hist_gradient_boosting"`) tải `.joblib` và trả về `MLPrediction(predicted_class, predicted_class_full, probabilities, top_features, model_name, feature_set)` với `predicted_class` dùng nhãn ngắn `"negative" | "compensated" | "primary"` đồng bộ với `RuleEngine`.
- `artifacts/`: Chứa 4 pipeline đã huấn luyện (`th1_hist_gradient_boosting.joblib`, `th1_random_forest.joblib`, `th2_hist_gradient_boosting.joblib`, `th2_random_forest.joblib`), [`model_metadata.json`](artifacts/model_metadata.json) và [`test_results.json`](artifacts/test_results.json).

---

## 2. Bảng đối chuẩn hiệu năng

Kết quả thực nghiệm được ghi nhận trong [`artifacts/test_results.json`](artifacts/test_results.json) và [`artifacts/model_metadata.json`](artifacts/model_metadata.json) (`scikit-learn 1.9.1`, `joblib 1.6.0`, `random_state = 42`).

### 2.1. Đánh giá chéo 15-fold CV (`5-fold × 3 repeats` trên `data/allhypo.data`, N = 2.751 sau làm sạch)

| Tập đặc trưng | Mô hình | Macro-F1 (%) | Macro-Recall (%) | OVR PR-AUC (%) | Recall Primary (%) | Precision Primary (%) | Recall Compensated (%) | Recall Negative (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TH1** | `HistGradientBoosting` | 96.2 ± 1.9 | 97.1 ± 2.2 | 99.0 ± 0.9 | 93.8 ± 6.4 | 92.1 ± 5.4 | 97.8 ± 1.9 | 99.6 ± 0.3 |
| **TH1** | `RandomForest` | 95.6 ± 2.9 | 98.1 ± 2.3 | 98.9 ± 1.5 | 95.9 ± 6.2 | 90.9 ± 8.6 | 99.4 ± 1.3 | 99.2 ± 0.4 |
| **TH2** | `HistGradientBoosting` | 95.6 ± 2.2 | 96.8 ± 2.4 | 97.8 ± 1.7 | 93.8 ± 7.0 | 92.6 ± 5.8 | 97.4 ± 3.0 | 99.3 ± 0.4 |
| **TH2** | `RandomForest` | 95.0 ± 3.2 | 97.5 ± 2.4 | 97.7 ± 2.0 | 94.3 ± 6.6 | 91.0 ± 9.2 | 99.1 ± 1.8 | 99.1 ± 0.5 |

### 2.2. Đánh giá trên tập Held-out Test (`data/allhypo.test`, N = 972)

| Tập đặc trưng | Mô hình | Macro-F1 (%) | Macro-Recall (%) | OVR PR-AUC (%) | Accuracy (%) | Balanced Acc (%) | Recall (`neg` / `comp` / `prim`) (%) | Precision (`neg` / `comp` / `prim`) (%) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TH1** | `HistGradientBoosting` | 99.02 | 99.93 | 99.62 | 99.79 | 99.93 | 99.78 / 100.00 / 100.00 | 100.00 / 97.56 / 96.88 |
| **TH1** | `RandomForest` | 97.26 | 99.78 | 99.92 | 99.38 | 99.78 | 99.33 / 100.00 / 100.00 | 100.00 / 90.91 / 93.94 |
| **TH2** | `HistGradientBoosting` | 98.19 | 99.85 | 99.78 | 99.59 | 99.85 | 99.56 / 100.00 / 100.00 | 100.00 / 93.02 / 96.88 |
| **TH2** | `RandomForest` | 96.87 | 99.74 | 99.13 | 99.28 | 99.74 | 99.22 / 100.00 / 100.00 | 100.00 / 88.89 / 93.94 |

---

## 3. Hướng dẫn sử dụng

### 3.1. Huấn luyện lại mô hình và tái lập kết quả CV / Test

Chạy từ thư mục gốc của dự án bằng Python trong `.venv`:

```bash
.venv\Scripts\python.exe -m machine_learning.train
```

Lệnh trên thực hiện 15-fold CV, huấn luyện lại cả 4 mô hình (`TH1`/`TH2` $\times$ `hist_gradient_boosting`/`random_forest`), đánh giá trên `data/allhypo.test` và cập nhật thư mục `machine_learning/artifacts/`.

### 3.2. Suy luận ca bệnh đơn lẻ bằng `ThyroidMLPredictor`

```python
from machine_learning import ThyroidMLPredictor

predictor = ThyroidMLPredictor(
    feature_set="TH2",
    model_name="hist_gradient_boosting",
)

patient = {
    "age": 48,
    "sex": "F",
    "TSH": 32.5,
    "TT4": 34.0,
    "T3": 0.9,
    "T4U": 0.95,
    "thyroid_surgery": "f",
    "on_thyroxine": "f",
}

result = predictor.predict(patient)
print(result.predicted_class)       # "primary"
print(result.predicted_class_full)  # "primary hypothyroid"
print(result.probabilities)         # {"negative": ..., "compensated": ..., "primary": ...}
print(result.top_features)
```

---

## 4. Lưu ý kỹ thuật và Giới hạn

- **Xác suất chưa hiệu chỉnh:** Giá trị `probabilities` do `predict_proba()` trả về phản ánh phân bố điểm số của mô hình trên dữ liệu cân bằng trọng số (`class_weight="balanced"`), không đồng nhất với xác suất mắc bệnh thực tế trong dân số (`AGENTS.md` Mục 6).
- **Trích xuất `top_features`:** `RandomForestClassifier` cung cấp độ quan trọng toàn cục `feature_importances_`, trong khi `HistGradientBoostingClassifier` không có thuộc tính này mặc định nên `ThyroidMLPredictor` trả về 5 chỉ số sinh hóa lõi (`TSH`, `FTI`, `TT4`, `T3`, `T4U`) kèm giá trị thô quan sát (`importance=None`); giải thích mức đóng góp cục bộ từng ca bệnh thuộc phạm vi module `xai/`.
- **Đơn vị xét nghiệm:** Mô hình được huấn luyện trực tiếp trên thang đo của UCI Allhypo (`TSH` theo mIU/L; `TT4`, `T3` và `FTI = TT4 / T4U` theo thang đo SI quan sát của bộ dữ liệu Garvan 1987). Dữ liệu đầu vào phải đồng nhất thang đo với tập huấn luyện.
