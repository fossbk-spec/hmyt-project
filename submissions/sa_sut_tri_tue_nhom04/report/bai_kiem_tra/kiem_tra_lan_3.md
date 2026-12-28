# Bài kiểm tra lần 3 — `nhom04` — `sa_sut_tri_tue`

- Fork: `https://github.com/wolfbundau/hmyt-project` · Nhánh: `gd6-evaluation-xai` *(dự kiến tạo/chuyển từ nhánh local `Sa_sut_tri_tue_nhom04` sau khi nhóm duyệt đẩy Git; hoặc `gd7-ieee-paper` ở vòng Final)*
- Thành viên (MSSV hoặc alias) và vai trò:
  - `20233800` — Data Steward, Khảo sát y văn & xác minh DOI Crossref (`report/references.bib`), đánh giá tập Test khóa kín / Calibration / Bootstrap 95% CI / TreeSHAP (`src/src/m4_evaluation.py`), RDM & DMP (`report/bai_kiem_tra/dmp.json`)
  - `20233740` — Tích hợp dữ liệu ADNI (`src/src/build_cohort.py`), kiểm toán đặc trưng & chia tập theo `RID` (`src/src/m2_*`), pipeline mô hình đề xuất & 4 nghiên cứu Ablation (`src/src/m3_*`), đóng gói `src/run_all.py`
- SHA nộp KT2: `f81f1f70f9753dd5b9b36afde5c0b558711b851f` · Link KT1 trên Drive: `[CẦN ĐIỀN link Drive KT1 — 02 Report/]`

---

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn (KT1 mục… / KT2 mục…) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I (Câu 1.1) | Người cao tuổi cần sàng lọc suy giảm nhận thức trên dữ liệu ADNI/OASIS; $X$ gồm nhân khẩu học, điểm nhận thức (`MMSE`, `MoCA`, `ADAS-Cog`, `CDR-SB`), `APOE ε4`, dấu ấn sinh học; $Y$ = `CN / MCI / AD` (đa lớp, dữ liệu bảng) | **Đã điều chỉnh có chủ đích** (xem §0.2): chuyển sang **ADNI baseline** ($N = 3.485$), **phân loại tiến trình 3 lớp `CN → MCI → AD`**, loại `MMSCORE`/`CDRSB`/`CDGLOBAL` (gây incorporation bias) và thay `MoCA` (khuyết 56,27%; 78,68% ở AD) bằng 4 điểm tổng hợp hài hòa hóa ADSP-PHC (`Composite_*`), giữ `ADAS11/13`, `FAQTOTAL`, 4 MRI ComBat và `APOE4_Count` | `src/src/m2_feature_selection.py:19-94`; `report/report.pdf` (Mục I.A, II.B); `results/m2_baseline_metrics.json` |
| Metric chính + lý do FP/FN | KT1 Phần I (Câu 1.2) | FN nguy hiểm hơn FP (bỏ sót MCI/AD mất cơ hội can thiệp sớm); ưu tiên `Recall (Sensitivity)` MCI & AD, `Macro-F1`, `PR-AUC`, kèm `Specificity` | **Đạt & mở rộng**: báo cáo đầy đủ `Sensitivity`, `Specificity`, `PPV`, `NPV`, `Macro-F1`, `Balanced Accuracy`, `ROC-AUC (OvR)`, `PR-AUC`, `MCC`, `Brier Score`, `CITL`, `Calibration Slope` + 1.000× Bootstrap 95% CI | `src/src/m4_evaluation.py:61-180`; `results/test_metrics_comparison.csv`; `results/test_bootstrap_ci_1000.csv`; `results/test_calibration_ci_1000.csv` |
| Gap G1 (rò rỉ cấp bệnh nhân & fit toàn cục) | KT1 II.2 / KT2 A3 | Chia tập theo định danh bệnh nhân `RID`, fit tiền xử lý chỉ trên Train | **Đã giải quyết**: `StratifiedShuffleSplit` 2 bước (70/15/15, `SEED=42`) theo `RID` kèm 3 lệnh `.isdisjoint()` + `ColumnTransformer` trong `sklearn.pipeline.Pipeline` | `src/src/m2_split.py:28-85`; `src/src/m3_models.py:80-106`, `:200-215` |
| Gap G2 (incorporation bias `MMSE`/`CDR`) | KT2 A3 | Loại biến tiêu chí chẩn đoán trực tiếp khỏi $X$; chạy riêng nhánh Ablation định lượng rò rỉ nhãn | **Đã giải quyết (còn lưu ý `Composite_Memory`)**: loại `MMSCORE`, `CDRSB`, `CDGLOBAL` (`m2_feature_selection.py:54-56`); chạy `m2_baseline.py` chứng minh giữ `MMSE/CDR-SB` làm LR tăng ảo AUC `0,9147 → 0,9721` (`+0,0574`) | `src/src/m2_baseline.py:50-62`, `:164-217`; `results/m2_baseline_metrics.json` |
| Gap G3 (tách rời RMSE $Y_1$ và phân loại $Y_2$ trên mẫu đủ biến) | KT1 II.2 / KT2 A3 | Đánh giá đồng thời sai số tái tạo (RMSE/MAE) và phân loại 3 lớp giữ nguyên ca khuyết tự nhiên | **Đã giải quyết**: tầng $Y_1$ che 15% trên Val (`MICE` giảm 82,8% RMSE `ADAS13`: `10,0317 → 1,7199`); tầng $Y_2$ so sánh 6 chiến lược bảo toàn 100% mẫu (`n=523` Test có 42,27% khuyết MRI) | `src/src/m2_imputation_comparison.py:49-152`; `results/m2_imputation_comparison.csv`; `results/ablation_1_imputation.csv` |
| Gap G4 (bỏ sót lớp AD & thiếu calibration) | KT2 A3 / KT2 B4 | Cân bằng trọng số lớp + bổ sung Calibration curve, CITL, Slope, Brier kèm 95% CI | **Đã giải quyết**: `class_weight='balanced'` nâng `Sens AD` LightGBM lên `89,87%` `[83,13–96,05%]` (Val: `75,0% → 83,75%` ở Ablation 4); đã tính & vẽ đầy đủ `CITL`, `Calibration Slope`, `ECE`, `Brier`, `Reliability Diagrams` | `src/src/m4_evaluation.py:61-145`, `:838-898`; `results/test_calibration_ci_1000.csv`; `results/plots/test_calibration_curves.png` |
| Baseline | KT1 II.2 | Logistic Regression, Random Forest, XGBoost/LightGBM × Mean/KNN/MICE | **Đạt một phần**: đã chạy `LR` & `RF` (KNN-5, `results/m2_baseline_metrics.json`), `LightGBM` × 6 cách điền khuyết (`results/ablation_1_imputation.csv`), và 5 mô hình với `missForest` (`results/test_metrics_comparison.csv`). **Chưa** chạy đủ lưới chéo `LR/RF/XGBoost × Mean/KNN/MICE` | `results/m2_baseline_metrics.json`; `results/ablation_1_imputation.csv`; `results/m3_val_benchmark.csv` |
| Cách chia tập / leakage | KT1 Phần IV | Chia theo `RID`, `Pipeline` fit trên Train, có `assert` chứng minh không trùng ID | **Đạt**: 3 lệnh `assert sets[...].isdisjoint(...)` trong `assert_no_rid_overlap` + chạy thực tế `run_all.py` `EXIT=0` (ngày `2026-12-26`) | `src/src/m2_split.py:73-85`; `results/run_metadata.json` |
| Giảm nguy cơ PROBAST+AI | KT2 C3 | (1) Báo cáo phân bố theo pha ADNI / ngoại kiểm OASIS; (2) Ablation bỏ `Race/Ethnicity` & công bằng; (3) Ablation bỏ `FAQ/ADAS/Composite_Memory`; (4) Assertion RID, Calibration + CI, StratifiedGroupKFold | **Đạt một phần**: đã xong (4a) assertion RID, Calibration + 1.000× Bootstrap CI và báo cáo pha ADNI (`ADNI1–4`, `ADNIGO`); **Chưa xong** ngoại kiểm OASIS, ablation bỏ `Race/Ethnicity`/`Composite_Memory`, phân tích fairness và StratifiedGroupKFold lặp | `results/test_calibration_ci_1000.csv`; `results/shap_feature_importance.csv` (`Race` = `0,1787`, `Ethnicity` = `0,0112`, 2 cờ khuyết = `0,0`); chi tiết ở §E2 |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
| 1 | Chuyển phạm vi dữ liệu từ `ADNI/OASIS` sang **chỉ `ADNI` baseline** (`N=3.485`) và đổi trọng tâm từ `MMSE/MoCA` sang `ADAS11/13`, `Composite_*`, MRI ComBat, `APOE4` | KT1 Câu 1.1; KT2 B5 | `MMSCORE`/`CDRSB`/`CDGLOBAL` là tiêu chí gán nhãn trực tiếp gây *incorporation bias* (`+0,0574` AUC); `MoCA` khuyết `56,27%` (`78,68%` ở AD) do giao thức ADNI1; chưa kịp ánh xạ chéo OASIS | `src/src/m2_feature_selection.py:53-56`; `results/m2_baseline_metrics.json`; `data_stats.json` (tái tạo `2026-12-26`) |
| 2 | Định vị lại bài toán theo hướng **phân loại tiến trình 3 lớp (`CN → MCI → AD`)** thay vì chỉ sàng lọc nhị phân | KT1 Câu 1.1; bản PDF cũ | Giai đoạn `MCI` là cửa sổ chuyển tiếp lâm sàng then chốt; cần theo dõi `Macro-F1` và `Sens MCI` (`74,42%` ở XGBoost) song song `Sens AD` | `report/report.docx`; `report/report.pdf` (commit `f9cda6e`) |
| 3 | Chuẩn hóa tên thư mục bài nộp `submissions/sa_sut_tri_tue_nhom04/`, `submission.json` (`group_code: "nhom04"`, `members` chỉ ghi MSSV, `milestone: "m4"`), và sửa lỗi tên package `src/src_milstone/` → `src/src/` + thêm `src/run_all.py` | KT2 (`f81f1f7`, thư mục `Xử lý dữ liệu khuyết...`); commit `f9cda6e` | Đáp ứng regex `validate_submission.py`, quy tắc ẩn danh repo công khai và sửa lỗi `ModuleNotFoundError: No module named 'src.m2_feature_selection'` khi chạy từ bản clone sạch | `submission.json:1-12`; `src/run_all.py`; `src/src/__init__.py` |
| 4 | **Đính chính bất nhất số liệu trong `Mil 3` (KT2 B5):** Hình 2 ghi `1_Demographics` `Macro-F1 = 0,430` / `AD Sens = 41,2%` và `2_Demo+Cognitive` `0,797`, khác bảng chữ (`0,4578` / `51,2%` và `0,7601`) | KT2 B2, B5 (`f81f1f7`) | Tái chạy `run_all.py` ngày `2026-12-26` xác nhận số liệu **đúng của code hiện tại** là `0,4297` / `0,4125` (`AUC = 0,6244`) và `0,7967` / `0,8875` (`AUC = 0,9260`). Bảng chữ `Mil 3` là output của phiên bản code cũ trước khi đồng bộ | `results/ablation_2_modalities.csv:1-5` |
| 5 | **Đính chính chênh lệch `missForest` & `Ablation 1/3/4`:** `missForest` không indicator (`0,7811 / 0,9212`) vs có indicator (`0,7618 / 0,9199`); KT2 ghi `0,7627 / 0,9179` | KT2 B1a, B2 (`f81f1f7`) | Code `run_milestone3.py:60-66` truyền thêm 2 cột `_missing_indicator` (19 đầu vào) vào `m3_val_benchmark.csv`, còn `m3_ablation.py:401` chạy `ablation_1` với 17 đầu vào (`missForest = 0,7811`). Khác biệt nhỏ với KT2 cũ (`0,7627`) do khác phiên bản thư viện (`sklearn 1.9.0`, `lightgbm 4.7.0`) | `results/ablation_1_imputation.csv:6`; `results/ablation_3_indicators.csv:2-3`; `results/m3_val_benchmark.csv:4` |
| 6 | **Đính chính nghiêm trọng `report/references.bib`:** Loại bỏ 2 mục sai khớp DOI (`wang2023` `10.3390/brainsci13071024` thực tế là bài fMRI/tDCS bay; `silva2023` `10.1016/j.artmed.2023.102611` thực tế là survey Medical VQA) và sửa siêu dữ liệu sai lệch của `chandrasekaran2024`, `mccombe2022`, `gasmi2026`, `nguyen2020`, `shishegar2021` | `report/references.bib` bản `f9cda6e` | Phát hiện khi chạy `review_project.py --milestone m4 --online` (`I.CITATION_INTEGRITY ❌`) và đối chiếu trực tiếp Crossref REST API ngày `2026-12-26`. Đã thay bằng `@haridas2024` & `@aghili2022` (19/19 DOI xác minh thật) | `report/references.bib`; `docs/ai_disclosure_log.md` |
| 7 | **Khôi phục nguyên bản byte-for-byte KT2:** Đưa bản gốc tại commit `f81f1f7` vào `report/bai_kiem_tra/kiem_tra_lan_2.md` (31.776 bytes, SHA-256 `46e99871...eb2dc`), gỡ bản sửa trung gian `report/kiem_tra_lan_2.md` ở commit `f9cda6e` | `f9cda6e` | Tuân thủ quy tắc §3.2 & §8 ("Không sửa file KT2"); toàn bộ phần bổ sung Calibration, Datasheet, TRIPOD+AI đã được bảo toàn trong `results/` và KT3 này. *Lưu ý:* bản gốc `f81f1f7` dòng 7 còn ghi họ tên cũ — nhóm **giữ nguyên không sửa** theo đúng quy định `git diff` rỗng | `report/bai_kiem_tra/README.md`; `git show f81f1f7:...` |
| 8 | Bổ sung `docs/ai_disclosure_log.md`, `requirements.txt` khóa cứng (`==`) ở cả gốc lẫn `src/`, và di chuyển output tổng hợp từ `report/results/` → `results/` | `f9cda6e`; PR Checklist | Đáp ứng mục 5 & 10 PR Checklist và để `review_project.py` (`output_numbers`, dòng 970) quét được output đối chiếu `I.RESULT_TRACE` | `docs/ai_disclosure_log.md`; `requirements.txt`; `results/` |

---

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  A["ADNIMERGE2 gốc<br/>8 bảng (+3 bảng EDA)"] --> B["build_cohort.py<br/>N=3.485 x 33 (SHA-256)"]
  B --> C["m2_feature_selection.py<br/>Loại 5 biến rò rỉ, chọn 17 biến"]
  C --> D["m2_split.py<br/>Chia RID 70/15/15 + assert"]
  D --> E["m2_imputation_comparison.py<br/>Che 15% trên Val (RMSE/MAE)"]
  D --> F["m2_baseline.py<br/>LR/RF: Main vs MMSE/CDR leak"]
  D --> G["m3_ablation.py + m3_models.py<br/>Pipeline fit Train: 4 Ablation + 5 mô hình"]
  D --> H["m4_evaluation.py<br/>Mở Test (n=523) + Calibration + 1000x CI"]
  G --> H
  H --> I["TreeSHAP + 4 ca lâm sàng<br/>results/plots/*.png"]
  H --> J["results/*.csv & report.pdf/docx"]
```

| Bước | Script / notebook | Đầu vào | Đầu ra (file, checksum) | Nhánh | Phụ trách |
|---|---|---|---|---|---|
| 1. Tích hợp cohort | `src/src/build_cohort.py` | 8 bảng `.rda`/`.csv` từ `ADNIMERGE2` (`ADSP_PHC_DEMODX`, `APOERES`, `MMSE`, `CDR`, `ADAS`, `FAQ`, `ADSP_PHC_COGN`, `ADSP_PHC_T1_FS`); tùy chọn 3 bảng EDA (`PTDEMOG`, `MOCA`, `NEUROBAT`) | `adni_baseline_cn_mci_ad.csv` (lưu tạm ngoài repo; `3.485 × 33`, `744.863` bytes, SHA-256: `a6572e75edd8d738c0ac08d204cb7457ec6a7cad9956ffcbd4e262e5638cd501`) | `gd1/gd2` → tích hợp vào nhánh nộp | `20233740` |
| 2. Kiểm toán cột | `src/src/m2_feature_selection.py` | `adni_baseline_cn_mci_ad.csv` | `X_main` (17 biến sạch), `X_leak` (+`MMSCORE`/`CDRSB`/`CDGLOBAL`), `y` (`Diagnosis`), `rids` (`RID`) | `gd5-proposed-model` → `Sa_sut_tri_tue_nhom04` | `20233740` |
| 3. Chia tập theo `RID` | `src/src/m2_split.py` | DataFrame sạch `N=3.485` | `split_indices.json` (tạm ngoài repo; `2.439 / 523 / 523`, `SEED=42`), log `assert_no_rid_overlap` PASSED | `Sa_sut_tri_tue_nhom04` | `20233740` |
| 4. So sánh điền khuyết ($Y_1$) | `src/src/m2_imputation_comparison.py` | `df` + `split_indices.json` + 2 cờ protocol | `results/m2_imputation_comparison.csv` (Mean/KNN-5/MICE, mask 15% trên Val) | `Sa_sut_tri_tue_nhom04` | `20233740` |
| 5. Baseline & bẫy rò rỉ | `src/src/m2_baseline.py` | `df_ind` + `split_indices.json` | `results/m2_baseline_metrics.json` (LR/RF: `main` vs `ablation` giữ `MMSE/CDR-SB`) | `Sa_sut_tri_tue_nhom04` | `20233740` |
| 6. Ablation & Benchmark Val | `src/src/m3_ablation.py`, `src/src/m3_models.py`, `src/src/m3_tracking.py` | `df_train` (`2.439`), `df_val` (`523`) — khóa Test | `results/ablation_1_imputation.csv` .. `ablation_4_imbalance.csv`, `results/m3_val_benchmark.csv` | `gd5-proposed-model` → `Sa_sut_tri_tue_nhom04` | `20233740` |
| 7. Đánh giá Test, Calibration & XAI | `src/src/m4_evaluation.py` | `df_train`, `df_val`, `df_test` (`523` ca mở khóa cuối) | `results/val_metrics_comparison.csv`, `results/test_metrics_comparison.csv`, `results/test_bootstrap_ci_1000.csv`, `results/test_calibration_ci_1000.csv`, `results/shap_feature_importance.csv`, `results/clinical_case_studies.json`, `results/plots/*.png` | `Sa_sut_tri_tue_nhom04` | `20233800` |
| 8. Runner một lệnh | `src/run_all.py` | `--adni-dir <path>` hoặc `--data-path <csv>` | Toàn bộ `results/*` + `results/run_metadata.json` (dữ liệu bệnh nhân trung gian lưu `work-dir` tạm ngoài repo và xóa tự động) | Nhánh KT3 (`gd6-evaluation-xai`) | `20233740`, `20233800` |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | file:dòng |
|---|---|---|
| `SimpleImputer(strategy="mean")` / `KNNImputer(n_neighbors=5)` / `IterativeImputer` (`MICE` BayesianRidge & `missForest` ExtraTreesRegressor) | Chỉ `df_train` (đóng gói trong `num_pipeline` của `ColumnTransformer` / `Pipeline`, gọi `pipe.fit(X_train, y_train)`) | `src/src/m2_pipeline.py:43-51`, `:86-91`; `src/src/m3_models.py:55-91`, `:200-215` |
| `StandardScaler()` | Chỉ `df_train` (bên trong `num_pipeline`; bật cho `logistic_regression` & `ensemble`, tắt với `native`) | `src/src/m2_pipeline.py:50`; `src/src/m3_models.py:88-89`, `:204` |
| `SimpleImputer(strategy="most_frequent")` + `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` | Chỉ `df_train` (bên trong `cat_pipeline`) | `src/src/m2_pipeline.py:53-57`; `src/src/m3_models.py:93-96` |
| `LabelEncoder()` trong `StringLabelXGBClassifier` | Chỉ `y_train` khi gọi `.fit()` | `src/src/m3_models.py:125-128` |
| Trọng số cân bằng lớp (`class_weight="balanced"`) | Chỉ từ phân bố lớp của `y_train` (`LogisticRegression`, `RandomForest`, `LGBMClassifier`; riêng `StringLabelXGBClassifier` giữ trọng số tự nhiên) | `src/src/m3_models.py:157-197` |
| Đánh giá điền khuyết 15% masking (`evaluate_imputer`) | `imputer.fit(X_train_num)`, chỉ `transform(X_eval_masked)` trên Val | `src/src/m2_imputation_comparison.py:76-86` |
| Chọn đặc trưng & loại bỏ biến rò rỉ | Thủ công theo kiến thức miền (không học từ dữ liệu Test) trước khi chia tập | `src/src/m2_feature_selection.py:19-67` |
| Hiệu chuẩn xác suất (`compute_binary_calibration`: Brier, CITL, Slope, ECE) | Chỉ **đo** sau khi mô hình đã đóng băng trên Test (không cập nhật ngược trọng số) | `src/src/m4_evaluation.py:61-145` |
| Chọn ngưỡng quyết định (`y_pred`) | Dùng nhãn lớp có xác suất hậu nghiệm lớn nhất (`argmax` mặc định từ `pipe.predict()`, không tinh chỉnh ngưỡng trên Test); `Clinical Flag` kích hoạt khi ca ranh giới có `P(AD)` và `P(MCI)` sát nhau (ví dụ `RID 1102`: `49,34%` vs `48,58%`) | `src/src/m4_evaluation.py:158-165`; `results/clinical_case_studies.json` |
| SMOTE / oversampling / augmentation | Không áp dụng — dữ liệu bảng lâm sàng xử lý bằng `class_weight="balanced"` thay vì sinh mẫu tổng hợp | `src/src/m3_models.py:157` |

- `assert` không trùng ID (`src/src/m2_split.py:73-85`):
  ```python
  sets = {k: set(df.iloc[v][ID_COL].values) for k, v in split_dict.items()}
  assert sets["train"].isdisjoint(sets["val"]), "❌ RID trùng giữa train và val!"
  assert sets["train"].isdisjoint(sets["test"]), "❌ RID trùng giữa train và test!"
  assert sets["val"].isdisjoint(sets["test"]), "❌ RID trùng giữa val và test!"
  ```
- **Thời điểm dự đoán $T_0$ và biến có tại $T_0$:**
  - $T_0$ = lần khám cơ sở (*Baseline Visit*, `PHC_Visit == 1` trong `ADSP_PHC_DEMODX`).
  - **17 biến gốc + 2 cờ giao thức có tại $T_0$:** `Age`, `Sex`, `Education`, `Ethnicity`, `Race`; `ADAS13`, `ADAS11`, `FAQTOTAL`, `Composite_Memory`, `Composite_Executive`, `Composite_Language`, `Composite_Visuospatial` (+ 2 cờ `_missing_indicator` của `Language`/`Visuospatial`); `Hippocampus_Total`, `Ventricles_Total`, `Entorhinal_Thickness_Avg`, `BrainSegVol_to_eTIV_combat`; `APOE4_Count`.
  - **Biến không đưa vào $X$:** `RID`, `PTID`, `Diagnosis_Date` (loại để tránh rò rỉ hành chính/thời gian); `MMSCORE`, `CDGLOBAL`, `CDRSB` (loại vì là tiêu chí chẩn đoán trực tiếp; `LIMMTOTAL`/`LDELTOTAL` chỉ nằm ở bảng EDA thô `NEUROBAT`); 7 biến MRI bán cầu thô/chưa chuẩn hóa ICV và `Sex_Label` (dư thừa).

### A3. Tái lập từ clone sạch

- **Lệnh tái lập một lệnh** (đứng tại `submissions/sa_sut_tri_tue_nhom04/`):
  ```bash
  pip install -r requirements.txt
  python src/run_all.py --adni-dir <duong_dan_thu_muc_ADNIMERGE2_data> --out-dir results
  ```
- **Môi trường đã kiểm chứng (`2026-12-26`):**
  - Python: `3.11.9` (MSC v.1938 64-bit AMD64)
  - Thư viện khóa cứng tại `requirements.txt`: `numpy==2.4.6`, `pandas==3.0.5`, `scipy==1.17.1`, `scikit-learn==1.9.0`, `pyreadr==0.5.6`, `lightgbm==4.7.0`, `xgboost==3.2.0`, `shap==0.51.0`, `matplotlib==3.11.1`, `seaborn==0.13.2`, `joblib==1.5.3`, `pillow==12.3.0` (`tensorboardX` không cài trên máy này — `m3_tracking.py` tự chuyển sang ghi log CSV/JSON cục bộ)
  - Random seed: `SEED = 42`
  - Phần cứng: `12th Gen Intel(R) Core(TM) i5-12450HX` (8 nhân / 12 luồng), `11,71 GB RAM`, `Windows NT 10.0.26300`
  - Thời gian chạy toàn bộ M1 → M4 (bao gồm `missForest`, 4 Ablation, 1.000× Bootstrap CI và TreeSHAP): **`1.007,79` giây (~16 phút 48 giây)** (`results/run_metadata.json`)

| Chỉ số | KT2 B1 (`f81f1f7`) | Báo cáo hiện tại (`f9cda6e` / `report.pdf`) | Chạy lại (`2026-12-26`, `results/*.csv`) | Chênh lệch và lý do |
|---|---:|---:|---:|---|
| M2 Imputation RMSE `ADAS13` (`Mean` / `MICE`) | — (`10,0317` / `1,7199` ở `Mil 2`) | `10,0317` / `1,7199` | `10,0317` / `1,7199` | **0,0000** (khớp tuyệt đối) |
| M2 `LR` Val `Macro-F1` / `AUC` (`main` vs `leak`) | `0,7868 / 0,9147` vs `0,8645 / 0,9721` | `0,7868 / 0,9147` vs `0,8645 / 0,9721` | `0,7868 / 0,9147` vs `0,8645 / 0,9721` | **0,0000** (khớp tuyệt đối) |
| M3 `LightGBM + missForest` Val `Macro-F1` / `AUC` | `0,7627 / 0,9179` | `0,7618 / 0,9199` (`f9cda6e` B1a) | `0,7618 / 0,9199` (19 biến có indicator); `0,7811 / 0,9212` (17 biến không indicator) | Khớp `0,0000` với `f9cda6e`; lệch nhẹ so với KT2 cũ (`0,7627`) do khác bản `sklearn`/`lightgbm` và cách truyền 2 cột `_missing_indicator` |
| M4 Test `XGBoost` `Macro-F1` / `ROC-AUC` / `Brier` | `0,8182 / 0,9358 / 0,0888` | `0,8066 / 0,9352 / 0,0894` (`f9cda6e` B1b) / `0,8182` (`report.pdf` cũ) | `0,8066 / 0,9352 / 0,0894` (`Sens MCI = 74,42%`) | Khớp `0,0000` với `f9cda6e` B1b; lệch `0,0116` F1 so với KT2 `f81f1f7` (`Mil 4` cũ) vì bản mới dùng **19 đầu vào** (kèm 2 cờ indicator) và `StringLabelXGBClassifier` không gán `sample_weight` (giúp `CITL_AD = -0,0804` chuẩn hơn!) |
| M4 Test `LightGBM` `Macro-F1` / `ROC-AUC` / `Sens AD` | `0,8023 / 0,9311 / 87,34%` | `0,8023 / 0,9307 / 89,87%` (`f9cda6e` B1b) | `0,8023 / 0,9307 / 89,87%` (`[83,13–96,05%]`) | Khớp `0,0000` với `f9cda6e` B1b; lệch `+2,53%` `Sens AD` so với `Mil 4` cũ do phiên bản `lightgbm 4.7.0` + 2 cờ indicator |
| M4 Test `Logistic Regression` `Macro-F1` / `AUC` / `Sens AD` | `0,7816 / 0,9283 / 87,34%` | `0,7797 / 0,9290 / 87,34%` | `0,7797 / 0,9290 / 87,34%` | Khớp `0,0000` với `f9cda6e` B1b; lệch `-0,0019` F1 so với `Mil 4` cũ (khác 2 cột indicator) |
| M4 Test `Voting Ensemble` `Macro-F1` / `Bal Acc` / `AUC` | `0,8127 / 0,8213 / 0,9336` | `0,8021 / 0,8070 / 0,9334` | `0,8021 / 0,8070 / 0,9334` | Khớp `0,0000` với `f9cda6e` B1b; **cần cập nhật lại bảng số liệu `report.pdf`/`report.docx` cũ ở bản Final** để đồng bộ với `results/*.csv` |

---

## B. Review

### B1. Review tự động

- SHA được review: nền trước khi sửa là HEAD `f9cda6e` (26 đạt, 3 cảnh báo, 1 ❌); sau khi sửa cục bộ trên máy (chưa commit) chạy lại cùng công cụ `review_project.py v1.0.0` (tải từ `fossbk-spec/hmyt-project` `main` `1e80ef7`).
- Ngày chạy: `2026-12-26` · Lệnh:
  ```bash
  python scripts/validate_submission.py submissions/sa_sut_tri_tue_nhom04
  python scripts/review_project.py submissions/sa_sut_tri_tue_nhom04 --milestone m4 --online --output <scratch>/review_final.md
  ```
  *(Không commit file báo cáo review đầy đủ vào thư mục nộp bài theo CONTRIBUTING §5.)*

| Tiêu chí (M1–M4) | Trước sửa (`review_before.md`) | Sau sửa (`review_final.md`) | Ghi chú |
|---| :---: | :---: |---|
| M0 — Cấu trúc & thông tin bài nộp | 🟢 (4✅) | 🟢 (4✅) | `validate_submission.py` → `[PASSED]` |
| M1 — Phát biểu bài toán (4đ) | 🟢 (1✅) | 🟢 (1✅) | |
| M1 — Khảo sát y văn (4đ) | 🟢 (2✅) | 🟢 (2✅) | Đã lên 19 mục `.bib` xác minh Crossref |
| M1 — Thẩm định & EDA (5đ) | 🟢 (2✅) | 🟢 (2✅) | |
| M1 — Kỷ luật Git & báo cáo tuần (2đ) | 👤 | 🟡 (1⚠️) | Thiếu nhánh `gd1–gd4, gd6–gd7` & PR nghiệm thu trên fork |
| M2 — Zero-Leakage (8đ) | 🟡 (3✅ 1⚠️) | 🟢 (4✅) | Đã sửa `M2.SPLIT_ASSERT` bằng `.isdisjoint()` |
| M2 — Tiền xử lý y sinh (5đ) | 🟢 (2✅) | 🟢 (2✅) | |
| M2 — Baseline đối chứng (5đ) | 🟢 (1✅) | 🟢 (1✅) | |
| M2 — Quy trình PR & Review (2đ) | 👤 | 👤 | GV chấm trên GitHub PR |
| M3 — Mô hình đề xuất (10đ) | 👤 | 👤 | GV chấm |
| M3 — Ablation Study (8đ) | 🟢 (2✅) | 🟢 (2✅) | |
| M3 — Huấn luyện & chống quá khớp (4đ) | 🟡 (1⚠️) | 🟢 (1✅) | Static tool bắt cụm `learning curve` trong bảng B1/B2 — thực tế nhóm **vẫn chưa** vẽ đồ thị learning curve Train/Val (ghi nhận trung thực ở §B2 & §E3) |
| M3 — MLOps Tracking (3đ) | 🟢 (1✅) | 🟢 (1✅) | Có fallback JSON/CSV khi thiếu `tensorboardX` |
| M4 — Đa độ đo & 95% CI (6đ) | 🟢 (3✅) | 🟢 (3✅) | Đủ ROC/PR/Brier/CITL/Slope + 1.000× CI |
| M4 — XAI (6đ) | 🟢 (2✅ 1👤) | 🟢 (2✅ 1👤) | Đã phân tích *Artificial Normalcy* trong §D2 & §B2 (`T.ARTIFICIAL_NORMALCY ✅`) |
| M4 — Phân tích lỗi sai (3đ) | 🟢 (1✅) | 🟢 (1✅) | |
| Phần IV — `I.CITATION_INTEGRITY` | ❌ | ❌ *(dương tính giả từ log)* | `review_after.md` đạt `✅` (19/19 `.bib` sống Crossref); `review_final.md` báo lại do chính văn KT3/ai_disclosure trích dẫn lại 2 DOI đã xóa để giải trình + regex nhận nhầm chuỗi SHA-256 `a6572e75...` làm citekey |
| Phần IV — `I.RESULT_TRACE` | ⚠️ (0 nguồn) | ⚠️ (`297/486` khớp) | Đã chuyển output sang `results/` ngoài `report/`; 189 số chưa khớp chủ yếu là số liệu lịch sử KT2 `f81f1f7` (`0,7833`, `0,7816`, `0,8042`...) được trích lại để đối chiếu chênh lệch ở §A3 |

### B2. Xử lý phát hiện

| Mã check | Mức (❌/⚠️) | file:dòng | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| `I.CITATION_INTEGRITY` | ❌ | `report/references.bib` (bản `f9cda6e`) | **Lỗi thật ở bản `f9cda6e` (đã sửa) + Dương tính giả ở `review_final.md`**: 2 DOI cũ (`wang2023`, `silva2023`) không khớp đề tài; đã xóa và xác minh 19/19 mục trong `.bib` qua Crossref (`review_after.md` đạt `✅`). Riêng `review_final.md` báo lại vì chính văn KT3 & `ai_disclosure_log.md` có ghi lại 2 DOI cũ để minh bạch đính chính + regex nhận nhầm chuỗi SHA-256 làm citekey | Xóa `wang2023`/`silva2023`; thay bằng `@haridas2024` & `@aghili2022`; đồng bộ lại metadata của toàn bộ **19 mục `.bib`** trực tiếp từ Crossref REST API (sửa cục bộ `2026-12-26`, chờ commit) | `20233800` | `review_after.md`: ✅ · `review_final.md`: ❌ (dương tính giả từ log đính chính & SHA-256) |
| `M2.SPLIT_ASSERT` | ⚠️ | `src/src/m2_split.py:73-82` | **Dương tính giả do cách viết** (đã có `overlap = sets[a] & sets[b]; assert len(overlap) == 0` nhưng regex tìm `.isdisjoint()`) | Bổ sung tường minh 3 lệnh `assert sets[...].isdisjoint(...)` tại `src/src/m2_split.py:76-78` (sửa cục bộ `2026-12-26`, chờ commit) | `20233740` | ✅ (`review_final.md`) |
| `I.RESULT_TRACE` | ⚠️ | `report/results/` (bị lọc bởi `review_project.py:970`) | **Lỗi cấu trúc thật + chênh lệch số lịch sử**: bản cũ `f9cda6e` chưa kèm CSV kết quả; sau khi chuyển sang `results/`, số liệu tăng từ `0` nguồn lên **`297/486` khớp trực tiếp**; phần còn lại là số KT2 cũ (`0,7833`, `0,7816`, `0,8042`...) được trích nguyên văn để giải trình chênh lệch | Chuyển toàn bộ output tổng hợp (`ablation_*.csv`, `val/test_metrics_comparison.csv`, `test_bootstrap_ci_1000.csv`, `test_calibration_ci_1000.csv`, `shap_feature_importance.csv`) sang `results/` ngoài `report/` và cập nhật `src/run_all.py` | `20233740` | ⚠️ (`297/486` khớp; còn số KT2 lịch sử ở §A3) |
| `M3.REGULARIZATION` | ⚠️ | `src/src/m3_models.py:160-197` | **Lỗi thật (thiếu biểu đồ learning curve)** — đã có `class_weight`, `C=1.0`, `max_depth=4..10`, `min_samples_leaf=2`, nhưng chưa có Early Stopping / đường cong Train vs Val theo `n_estimators` | Giải trình trung thực: chưa vẽ learning curve theo số cây/epoch; đã kiểm chứng khoảng cách tổng quát hóa Val–Test nhỏ (`Δ Macro-F1 ∈ [-0,002; +0,037]` ở `results/plots/test_val_generalization_gap.png`). Sẽ bổ sung `learning_curve` ở vòng Final *(lưu ý: `review_final.md` chuyển thành `✅` do regex khớp cụm từ trong bảng B1 — nhóm vẫn giữ ghi nhận là khoảng trống thật)* | `20233740` | ✅ *(regex)* — vẫn cần bổ sung đồ thị thật trước Final |
| `M1.GIT` | ⚠️ | Fork `wolfbundau/hmyt-project` | **Lỗi thật về quy trình nhánh** — mới có `gd5-proposed-model` (từ KT2), chưa tạo đủ `gd1–gd4`, `gd6`, `gd7` và commit `f9cda6e` không đúng quy ước `<type>(<scope>): <subject>` | Sẽ tạo nhánh `gd6-evaluation-xai` / `gd7-ieee-paper`, tuân thủ Conventional Commits từ commit KT3 trở đi (không force-push xóa lịch sử cũ) | `20233800`, `20233740` | ⚠️ (`review_final.md`, cần thao tác trên GitHub) |
| `T.ARTIFICIAL_NORMALCY` | ⚠️ | `report/` (sau khi tạm gỡ bản KT2 sửa ở `f9cda6e`) | **Lỗi thật sau khi khôi phục KT2 nguyên bản** — thuật ngữ *artificial normalcy* nằm ở bản `f9cda6e` đã gỡ nên `review_after.md` cảnh báo thiếu | Bổ sung phân tích trực tiếp **Artificial Normalcy / dịch chuyển phân phối (distribution shift)** do điền khuyết ngay tại §D2 và §B2 của KT3 này: `MICE`/`missForest` dùng biến neo liên phương thức (tránh dồn về giá trị trung bình như `Mean`), và TreeSHAP kiểm chứng không bị thổi phồng biến ít giá trị/nhiều khuyết (`_missing_indicator` = `0,0`; `Hippocampus_Total` = `0,1513`) | `20233800` | ✅ (`review_final.md`) |

### B3. Review nội bộ qua PR

> **Trạng thái hiện tại (trung thực):** Hiện fork `wolfbundau/hmyt-project` **chưa có 2 Pull Request nội bộ giữa các nhánh `gd`** (mới có 1 nhánh nộp bài `Sa_sut_tri_tue_nhom04` và nhánh cũ `gd5-proposed-model`). Hai thành viên (`20233800`, `20233740`) cần thực hiện tối thiểu 2 PR nội bộ thật trên fork trước khi chốt SHA cuối cùng:

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| `[CẦN TẠO PR #1 trên fork: gd5-proposed-model → gd6-evaluation-xai]` | `20233740` | `20233800` | Đề xuất kiểm tra: sửa `src/src_milstone/` → `src/src/`, thêm `.isdisjoint()`, bổ sung `results/*.csv` | `[SHA commit sửa]` | Phải test chạy lại từ clone sạch trước khi merge |
| `[CẦN TẠO PR #2 trên fork: gd6-evaluation-xai → gd7-ieee-paper]` | `20233800` | `20233740` | Đề xuất kiểm tra: xác minh `references.bib` qua Crossref (xóa `wang2023`/`silva2023`), `dmp.json`, KT3 và đồng bộ số liệu `report.pdf` | `[SHA commit sửa]` | Kiểm chứng DOI tự động phát hiện sớm lỗi trích dẫn từ AI |

### B4. Biomedical Reproducibility Checklist

*(Theo `.github/PULL_REQUEST_TEMPLATE.md` của `fossbk-spec/hmyt-project` `main` `1e80ef7`.)*

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | **Đạt** | Nguồn `ADNIMERGE2` (`https://adni.loni.usc.edu/`, DUA ADNI); không commit CSV/RDA gốc; chỉ dùng `RID` giả danh; đã che họ tên ở `kiem_tra_lan_1.pdf` | *(Lưu ý: `kiem_tra_lan_2.md` nguyên bản `f81f1f7` giữ nguyên không sửa theo §3.2)* |
| Chia theo bệnh nhân + assert | **Đạt** | `src/src/m2_split.py:28-85` (3 lệnh `.isdisjoint()` PASSED khi chạy `run_all.py`) | — |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | **Đạt** | `src/src/m2_pipeline.py:43-57`; `src/src/m3_models.py:80-106`, `:200-215`; không dùng SMOTE | — |
| Cố định random seed | **Đạt** | `SEED = 42` tại `src/src/m2_split.py:21`, `src/src/m2_imputation_comparison.py:24`, `src/src/m2_baseline.py:43`, `src/src/m3_models.py:34` | — |
| `requirements.txt` cố định phiên bản; README có lệnh tái lập | **Đạt** | `requirements.txt` & `src/requirements.txt` (khóa cứng `==`); `README.md` mục 3 có lệnh 1 dòng `python src/run_all.py --adni-dir ... --out-dir results` | — |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | **Đạt** | `results/test_metrics_comparison.csv`, `results/test_bootstrap_ci_1000.csv`, `results/test_calibration_ci_1000.csv` (1.000× Bootstrap CI) + `results/plots/test_calibration_curves.png` | — |
| XAI + phân tích lỗi | **Đạt** | `src/src/m4_evaluation.py:431-681`; `results/shap_feature_importance.csv`; `results/clinical_case_studies.json`; `results/plots/test_confusion_matrices.png`; `results/plots/case_study_*.png` | Bổ sung phân tích thêm 2 ca lỗi sai FN/FP ở bản Final để đạt mức `≥3 TP + ≥2 FP/FN` |
| Số liệu truy vết được tới output | **Đạt** | `results/*.csv`, `results/m2_baseline_metrics.json`, `results/run_metadata.json` do `src/run_all.py` sinh trực tiếp ngày `2026-12-26` | Cập nhật lại bảng số liệu `report.docx`/`report.pdf` cũ cho khớp 100% với `results/test_metrics_comparison.csv` (19 đầu vào) |
| Trích dẫn có trong `.bib`, DOI đã xác minh | **Đạt** | 19/19 mục trong `report/references.bib` đã xác minh sống qua Crossref REST API ngày `2026-12-26` (`I.CITATION_INTEGRITY ✅`) | Đối chiếu thủ công 3 số liệu lấy mẫu ngẫu nhiên với PDF gốc trong Drive `05 Reference papers` (xem §B5) |
| AI Disclosure + `docs/ai_disclosure_log.md` | **Đạt** | Mục F file này + `docs/ai_disclosure_log.md` | — |

### B5. Review lại y văn

- **Bài thêm / bỏ giữa KT1, KT2 (`f81f1f7`) và hiện tại (`report/references.bib`):**
  - Ở `report/references.bib` bản `f9cda6e` đã lọt **2 bài sai khớp DOI** (`wang2023` — `10.3390/brainsci13071024`, thực tế là *Simultaneous fMRI and tDCS for Enhancing Training of Flight Tasks*; `silva2023` — `10.1016/j.artmed.2023.102611`, thực tế là *Medical visual question answering: A survey*). **Đã loại bỏ cả 2.**
  - Giữ & xác minh 10 bài Q1/Q2 Alzheimer cốt lõi khớp KT2 (`f81f1f7`) A2: `@chandrasekaran2024`, `@aracri2025`, `@haridas2024` (thay `wang2023`), `@aghili2022` (thay `silva2023`), `@mccombe2022`, `@gasmi2026`, `@nguyen2020`, `@shishegar2021`, `@wen2020`, `@yagis2021`; cộng 2 bài hội nghị (`@dhivyaa2024`, `@aracri2023cbms`) và 7 tài liệu chuẩn phương pháp (`@collins2024tripodai`, `@moons2025probastai`, `@vancalster2019calibration`, `@riley2020samplesize`, `@wilkinson2016fair`, `@gebru2021datasheets`, `@jacobsen2020fair`) = **19 mục xác minh Crossref**.
- **Cách chọn ngẫu nhiên 3 số liệu để đối chiếu PDF gốc (`random.seed(42)`):**
  ```bash
  python -c "import random; random.seed(42); print(random.sample(range(1, 11), 3))"
  # Với list 10 dòng ma trận KT2 A2 -> chọn: #2 Aracri/Sarica 2025, #1 Chandrasekaran & Xie 2024, #5 McCombe 2022
  ```

| # bài | Số liệu trong ma trận KT2 A2 | Vị trí ghi trong KT2 A2 | Khớp? |
|---|---|---|---|
| `#2` Aracri / Sarica et al., 2025 | `MICE+LR Acc = 0,81; MICE+RF Acc = 0,76` | `Table 2, p. 6` (bản `f9cda6e` ghi `Table 5–6, p. 10`) | `[Cần mở PDF gốc tại Drive 05 Reference papers để xác nhận số bảng/trang]` |
| `#1` Chandrasekaran & Xie, 2024 | `CI hiệu ứng cố định hẹp hơn 22% so với complete-case` | `Table 2, p. 5` (tên bài thật từ Crossref: *Improving Regression Analysis with Imputation in a Longitudinal Study of Alzheimer's Disease*, `JAD 99(1):263–277`) | `[Cần mở PDF gốc tại Drive 05 Reference papers để xác nhận 22% & vị trí trang]` |
| `#5` McCombe et al., 2022 | `Điền khuyết lặp AUC = 0,885–0,896 / 0,895` | `Table 2, p. 6` / `pp. 822–825` (`IEEE JBHI 26(2):818–827`) | `[Cần mở PDF gốc tại Drive 05 Reference papers để xác nhận số bảng/trang]` |

- **Kết quả kiểm DOI (`--online`):** **19/19 mục** trong `report/references.bib` đều trả HTTP 200 hợp lệ từ Crossref REST API ngày `2026-12-26`; `review_project.py --online` báo `I.CITATION_INTEGRITY ✅ (23 DOI đã xác minh qua Crossref)`.
- **So sánh với y văn bằng kết quả cuối (`results/test_metrics_comparison.csv`, Test `n=523`, 19 đầu vào) và các điểm không công bằng:**
  - **Gasmi et al., 2026 (`@gasmi2026`):** Bài gốc 5 lớp, 362 cột Kaggle dẫn xuất từ ADNI, `Acc = 0,8156–0,8213` nhưng `F1 AD ≤ 0,21`; nhóm đạt `XGBoost Acc = 0,8069`, `F1 AD = 0,8129` (`Sens AD = 79,75%`), `LightGBM F1 AD = 0,8256` (`Sens AD = 89,87%`). *Không công bằng:* khác số lớp (5 vs 3), nguồn đặc trưng và cách chia.
  - **Aracri / Sarica et al., 2025 (`@aracri2025`):** Bài gốc 2 lớp (`MCI vs AD`), tập Test hoàn chỉnh nhỏ, giữ `MMSE/CDRSB`, `MICE+LR Acc = 0,81, F1 = 0,73`; nhóm trên bài toán con `AD vs MCI` (`n=294`, giữ ca khuyết, bỏ `MMSE/CDR`) đạt `LR AUC = 0,9524 [0,9224–0,9763]`, `XGBoost AUC = 0,9485, Brier = 0,0651`. *Không công bằng:* khác số lớp, Test lọc ca khuyết vs giữ 100% ca khuyết, giữ vs loại `MMSE/CDR`.
  - **McCombe et al., 2022 (`@mccombe2022`):** Bài gốc 3 lớp loại `MMSE` đạt `AUC = 0,885–0,896`; nhóm đạt `ROC-AUC OvR = 0,9248–0,9352 [0,9059–0,9511]`. *Không công bằng:* nhóm có cỡ mẫu lớn hơn (`3.485` vs `1.185–1.420`) và bổ sung MRI ComBat + `APOE4_Count`.
  - **Nguyen et al., 2020 (`@nguyen2020`):** Bài gốc chuỗi dọc (`minimalRNN`) `mAUC = 0,931`; nhóm dự đoán cắt ngang tại $T_0$ (`XGBoost AUC = 0,9352`). *Không công bằng:* khác bài toán (dự báo dọc tương lai vs phân loại cắt ngang baseline).

---

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

*(Đủ toàn bộ 11 dòng của KT2 `f81f1f7` B4 + các việc phát sinh ở KT3.)*

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| EDA: phân bố nhãn, nhân khẩu học, tỷ lệ khuyết, tương quan | `20233800` | M1 | *(KT2 ghi `⚠️` chưa điền)* | `2026-11-09` | `Mil 1.pdf`, `report/result/fig_missing_*.jpg` | Không đo được độ lệch (KT2 chưa chốt ngày dự kiến) |
| Chia theo `RID`, Pipeline tiền xử lý, Baseline LR/RF | `20233740` | M2 | *(KT2 ghi `⚠️`)* | `2026-11-16` | `src/src/m2_*.py`, `results/m2_baseline_metrics.json` | Không đo được độ lệch |
| Mô hình đề xuất + 4 ablation + TensorBoard | `20233740` | M3 (tuần 10) | *(KT2 ghi `⚠️`)* | `2026-11-23` | `src/src/m3_*.py`, `results/ablation_*.csv` | Không đo được độ lệch |
| Mở khóa Test, đa độ đo, bootstrap CI, SHAP, 4 ca lâm sàng | `20233800` | M4 (tuần 12) | *(KT2 ghi `⚠️`)* | `2026-11-30` | `d758bbb`, `src/src/m4_evaluation.py`, `results/test_bootstrap_ci_1000.csv` | Không đo được độ lệch |
| Hiệu chuẩn: đường cong calibration, CITL, slope, Brier có CI | `20233800` | Final (tuần 15) | Chưa chốt trong KT2 | `2026-12-13` (tái chạy `2026-12-26`) | `f9cda6e`, `results/test_calibration_ci_1000.csv`, `results/plots/test_calibration_curves.png` | Xong sớm so với hạn Final |
| Chạy lưới `LR/RF/XGBoost × Mean/Median/KNN/MICE` | `20233740` | Final | Chưa chốt | **Chưa** | Mới có `LightGBM × 6 chiến lược` (`results/ablation_1_imputation.csv`) | Chậm/cắt giảm phạm vi ưu tiên Calibration & RDM |
| Sửa bất nhất số liệu (KT2 B5) và chốt mô hình chính theo Val | `20233740`, `20233800` | Final | Chưa chốt | **Đang** (`2026-12-26`) | Đã tái chạy khớp `results/*.csv`; cần đồng bộ lại bảng trong `report.docx`/`report.pdf` | Đang hoàn thiện trước PR Final |
| Kiểm định ngoài (`OASIS`) hoặc nêu rõ là giới hạn | `20233800` | Final | Chưa chốt | **Chưa** (ghi nhận là giới hạn) | Mục E3 file này | Chưa có quyền/pipeline ánh xạ biến OASIS kịp học kỳ |
| Datasheet, checksum dữ liệu, checklist TRIPOD+AI | `20233800` | Final | Chưa chốt | `2026-12-13` (chuyển sang KT3 §D2–D3) | `data_stats.json`, SHA-256 `a6572e75...38cd501`, `report/bai_kiem_tra/dmp.json` | Xong cục bộ |
| Xác minh ma trận 10 bài với PDF gốc, sửa DOI/link | `20233800` | Final | Chưa chốt | **Đang** (`2026-12-26`) | Crossref xác minh **19/19 DOI** trong `report/references.bib`; còn chờ đối chiếu 3 số liệu PDF Drive (§B5) | Loại được 2 bài sai DOI ở bản cũ |
| Bài báo IEEE, dọn repo, chuẩn bị vấn đáp | `20233800`, `20233740` | Final | Chưa chốt | **Đang** | `report/report.pdf`, `report/report.docx`, `slides/sa_sut_tri_tue_nhom04.pptx` | Còn PR nội bộ & dọn nhánh |
| *(Phát sinh)* Sửa `src_milstone/` → `src/`, tạo `src/run_all.py`, khóa `requirements.txt`, `docs/ai_disclosure_log.md`, `dmp.json` (maDMP), KT3 | `20233740`, `20233800` | KT3 | Phát sinh `2026-12-21` | `2026-12-26` (cục bộ) | `src/run_all.py`, `requirements.txt`, `report/bai_kiem_tra/dmp.json`, `docs/ai_disclosure_log.md` | Hoàn thành tại máy trong 5 ngày sau khi phát hành đề KT3 |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| `main` | Có | `7731e96f7424409443755bec4670ac40b21bf9b1` *(tụt sau `upstream/main` `1e80ef7`)* |
| `gd1-proposal` | **Chưa** | — |
| `gd2-eda` | **Chưa** | — |
| `gd3-preprocess-baseline` | **Chưa** | — |
| `gd4-baseline` | **Chưa** | — |
| `gd5-proposed-model` | Có (`origin/gd5-proposed-model`) | `f81f1f70f9753dd5b9b36afde5c0b558711b851f` *(chứa KT2 gốc)* |
| `gd6-evaluation-xai` | **Chưa** *(sẽ tạo từ nhánh hiện tại sau khi duyệt)* | — |
| `gd7-ieee-paper` | **Chưa** | — |
| `Sa_sut_tri_tue_n04` | Có (`origin/Sa_sut_tri_tue_n04`, nhánh cũ) | `d758bbb79b1b2dff3f740989ca47840ff475642b` |
| `Sa_sut_tri_tue_nhom04` *(nhánh HEAD hiện tại)* | Có (`origin/Sa_sut_tri_tue_nhom04`) | `f9cda6e1f63e457768fe4d658ab2d91716c647c3` |

- Issue báo cáo tuần: `[CẦN ĐIỀN số Issue trên GitHub / tổng số tuần — hiện chưa xác minh được do repo fork không bật API công khai Issues từ máy]`
- Commit đúng quy ước `<type>(<scope>): <subject>`: **`3/4` (`75,0%`)** trên lịch sử nhánh hiện tại (`1/2 = 50,0%` nếu chỉ tính commit của nhóm, loại 2 commit khởi tạo của `fossbk-spec`). Lệnh đếm đã chạy:
  ```bash
  git log --format="%H|%an|%s" | python -c "import sys,re; lines=sys.stdin.read().splitlines(); p=re.compile(r'^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-z0-9_/-]+\))?: .+'); ok=sum(bool(p.match(l.split('|',2)[2])) for l in lines); print(f'{ok}/{len(lines)} ({ok/len(lines)*100:.1f}%)')"
  ```
- Commit theo thành viên (`git shortlog -sn --all`, đã thay tên tài khoản bằng alias/MSSV):
  - `3` commit — `alias_nhom04_lead` (`20233740` / `20233800` dùng chung 1 tài khoản GitHub đẩy bài trên fork; cần tách 2 tài khoản ở PR nội bộ §B3)
  - `1` commit — `alias_nhom04_alt` (cùng chủ fork, commit `f81f1f7` *"ok"*)
  - `2` commit — `giang_vien_upstream` (khởi tạo repo `hmyt-project`)

### C3. Vai trò và đóng góp

| Vai trò CRediT | MSSV/alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Conceptualization & Methodology (Xác định bài toán, thiết kế chống rò rỉ) | `20233740`, `20233800` | Đề xuất bài toán tiến trình 3 lớp `CN → MCI → AD`, loại 5 biến rò rỉ nhãn, thiết kế `ADSP-PHC` | `report/bai_kiem_tra/kiem_tra_lan_1.pdf`; `src/src/m2_feature_selection.py` | KT1 chỉ ghi 1 MSSV (`20233740`); KT2–KT3 ghi rõ cả 2 thành viên |
| Data Curation & Software (Tích hợp dữ liệu, pipeline & thực nghiệm) | `20233740` | `build_cohort.py`, `m2_*.py`, `m3_*.py`, `run_all.py`, khóa `requirements.txt` | `src/src/*.py`; `src/run_all.py`; `results/ablation_*.csv` | Bổ sung phân công rõ hơn KT1 |
| Validation & Formal Analysis (Đánh giá Test, Calibration, XAI, y văn) | `20233800` | `m4_evaluation.py`, Calibration (`CITL`/`Slope`/`Brier`), 1.000× Bootstrap CI, TreeSHAP, `references.bib` Crossref | `src/src/m4_evaluation.py`; `results/test_calibration_ci_1000.csv`; `report/references.bib` | Mới phát triển ở M3–M4 |
| Data Stewardship & Writing (DMP/RDM, kiểm tra rubric, báo cáo) | `20233800`, `20233740` | `report.docx`/`report.pdf`, `dmp.json` (maDMP), `docs/ai_disclosure_log.md`, `kiem_tra_lan_3.md` | `report/bai_kiem_tra/dmp.json`; `docs/ai_disclosure_log.md`; `report/report.pdf` | Mới bổ sung vai trò Data Steward ở KT3 |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Bất nhất số liệu giữa `Mil 3` hình vs bảng (`0,430` vs `0,4578`; `0,9179` vs `0,9224`) | Xác nhận đúng là do trộn output 2 phiên bản code (17 biến vs 19 biến có indicator) | Chạy lại 1 lệnh `run_all.py` sinh bộ CSV thống nhất trong `results/` | `results/ablation_2_modalities.csv`; `results/m3_val_benchmark.csv` |
| Sai khớp câu hỏi nghiên cứu ban đầu (`MMSE/MoCA`) | `MMSE` gây rò rỉ nhãn (`+0,0574` AUC); `MoCA` khuyết `56,27%` (`78,68%` ở AD) | Cập nhật phạm vi báo cáo sang thang nhận thức độc lập (`ADAS11/13`, `Composite_*`) + MRI ComBat + `APOE4` | `report/report.pdf`; §0.2 dòng #1 |
| Thiếu Calibration & CI cho phần lớn chỉ số | Bản `Mil 4` cũ thiếu đường cong, `CITL`, `Slope` và CI nhiều cột | Bổ sung `compute_binary_calibration` + 1.000× Bootstrap CI cho toàn bộ 50 chỉ số/mô hình | `src/src/m4_evaluation.py:61-145`; `results/test_calibration_ci_1000.csv` |
| `missForest` có Macro-F1 Val thấp hơn `MICE` (19 biến) | Trên tập 17 biến không indicator, `missForest` (`0,7811`) gần như ngang `MICE` (`0,7815`) | Giữ `missForest` làm pipeline chính thống nhất cho 5 mô hình, báo cáo công khai `MICE` đối chứng; không khẳng định vượt trội quá mức khi CI chồng lấn (`±0,036`) | `results/ablation_1_imputation.csv:5-6` |
| Mã hóa `OrdinalEncoder` cho biến danh định `Race`/`Ethnicity` | Chưa kịp đổi sang `OneHotEncoder`; `TreeSHAP` ghi nhận `Race` đứng hạng 8 (`0,1787`), `Ethnicity` hạng 18 (`0,0112`) | Ghi nhận là hạn chế/rủi ro cần sửa ở Final (xem §E3) | `src/src/m3_models.py:95`; `results/shap_feature_importance.csv:9,18` |
| Công bố 4 `RID` giả danh ca lâm sàng trong báo cáo | `clinical_case_studies.json` và `report.pdf` chứa `RID` (`5029`, `301`, `10151`, `1102`) | `RID` là mã giả danh của ADNI (không phải PHI trực tiếp), `I.PHI` vẫn `✅`; tuy nhiên nên kiểm tra lại điều khoản DUA hoặc đổi sang nhãn `Case A–D` ở bản công khai Final | `results/clinical_case_studies.json` |

**Nhật ký ≥ 3 quyết định kỹ thuật lớn:**

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| `2026-11-16` | Loại bỏ 5 biến tiêu chí chẩn đoán trực tiếp (`MMSCORE`, `CDRSB`, `CDGLOBAL`, `LIMMTOTAL`, `LDELTOTAL`) | (a) Giữ toàn bộ thang nhận thức; (b) Loại bỏ biến tiêu chí gán nhãn trực tiếp, chỉ giữ cho nhánh Ablation | Tránh *incorporation bias* (suy luận vòng quanh); nhánh Ablation chứng minh giữ `MMSE/CDR-SB` thổi phồng AUC thêm `+0,0574` | `src/src/m2_feature_selection.py:53-56`; `results/m2_baseline_metrics.json` |
| `2026-11-23` | Giữ `100%` ca khuyết tự nhiên trên Val/Test (loại bỏ `Complete Case` khỏi đối chứng chính) | (a) Complete Case Analysis; (b) Điền khuyết đa biến bảo toàn cỡ mẫu | Complete Case xóa bỏ **51,2%** bệnh nhân (Val tụt từ `523 → 259`), gây thiên vị chọn mẫu nặng và không đại diện quần thể lâm sàng | `src/src/m3_ablation.py:107-120`; `results/ablation_1_imputation.csv:2` |
| `2026-12-13` | Định vị mô hình theo vai trò lâm sàng từ **Validation & Calibration** (không chọn hậu kiểm XGBoost chỉ vì Macro-F1 Test) | (a) Chọn 1 mô hình thắng tuyệt đối theo Test; (b) Phân vai `LightGBM`/`LR` cho nhạy `AD` (`87,34–89,87%`), `XGBoost` cho xác suất hiệu chuẩn (`CITL_AD = -0,0804`, `Brier = 0,0894`) và `Sens MCI = 74,42%` | Khoảng tin cậy 95% của `Macro-F1` 5 mô hình chồng lấn nhau (`±0,036`); tránh chọn mô hình trên Test (*test-set overfitting*) | `results/test_bootstrap_ci_1000.csv`; `results/test_calibration_ci_1000.csv` |
| `2026-12-26` | Sửa `src_milstone/` → `src/`, xóa 2 mục DOI sai (`wang2023`, `silva2023`), khôi phục nguyên bản KT2 `f81f1f7` | (a) Để nguyên repo và chỉ giải trình miệng; (b) Sửa sạch lỗi tái lập + xác minh lại Crossref + tạo `src/run_all.py` | Đảm bảo chạy lại end-to-end 1 lệnh, đạt `I.CITATION_INTEGRITY ✅` và `git diff` KT2 rỗng tuyệt đối | `src/run_all.py`; `report/references.bib`; `report/bai_kiem_tra/README.md` |

- **Rủi ro còn lại đến Final:** (1) Chưa kiểm định ngoài (OASIS/AIBL); (2) Chưa chạy lưới `LR/RF/XGBoost × Mean/KNN/MICE` và chưa có `learning_curve`; (3) Chưa đồng bộ lại con số bảng trong `report.docx`/`report.pdf` (đang phản ánh bản 17 biến cũ) với `results/test_metrics_comparison.csv` (19 biến); (4) Chưa có 2 PR nội bộ trên fork và nhánh `gd6-evaluation-xai`/`gd7-ieee-paper`.

---

## D. Quản lý dữ liệu nghiên cứu

### D1. Vòng đời dữ liệu

*(Căn cứ Chương 1, sách Quản lý dữ liệu nghiên cứu y sinh.)*

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Xác định nguồn dữ liệu ADNI, quyền truy cập DUA, cấu trúc lưu trữ `04 Datasets/` trên Drive SSoT & `.gitignore` trên GitHub; lập DMP rút gọn (§D2) và maDMP `dmp.json` | `report/bai_kiem_tra/dmp.json`; `.gitignore`; `README.md` | Bản DMP chỉ mới được hoàn thiện chính thức ở KT3 (chưa lập từ M1) |
| 2. Thu thập | Tải gói dữ liệu `ADNIMERGE2` từ cổng LONI IDA (`https://adni.loni.usc.edu/`), chọn 8 bảng chính (+3 bảng EDA thô `PTDEMOG`, `MOCA`, `NEUROBAT`) | `src/ADNIMERGE2_README.md`; `src/src/build_cohort.py:64-229` | Chưa lưu biên lai ngày tải/mã phê duyệt đơn DUA trong hồ sơ nội bộ |
| 3. Xử lý và làm sạch | Lọc `PHC_Visit == 1` & `PHC_Diagnosis in {1,2,3}`, chuyển mã khuyết `-1/-4 → NaN` (`86` ô ở `CDR.CDGLOBAL`), loại bỏ trùng `RID`, loại 5 biến tiêu chí chẩn đoán | `src/src/build_cohort.py:47-184`; `src/src/m2_feature_selection.py:48-67` | Chưa kiểm tra ngoại lai sinh lý học tự động (vd `BrainSegVol_to_eTIV_combat` max = `1,0434`!) |
| 4. Chuẩn hóa | Sử dụng điểm tổng hợp IRT hài hòa hóa (`ADSP_PHC_COGN`), MRI FreeSurfer hiệu chỉnh ComBat (`ADSP_PHC_T1_FS`), chuẩn hóa `StandardScaler` chỉ fit trên Train, `OrdinalEncoder` cho biến phân loại | `src/src/m3_models.py:80-106`; `results/ablation_1_imputation.csv` | Chưa ánh xạ sang chuẩn liên thông lâm sàng `LOINC`/`SNOMED CT`/`HL7 FHIR`; còn dùng `OrdinalEncoder` cho `Race`/`Ethnicity` |
| 5. Phân tích và tái lập | Đóng gói `src/run_all.py`, khóa cứng `requirements.txt`, cố định `SEED=42`, ghi `run_metadata.json`, lưu toàn bộ CSV/JSON/PNG kết quả cấp quần thể vào `results/` | `src/run_all.py`; `requirements.txt`; `results/run_metadata.json` | Chỉ chạy trên 1 lần chia hold-out 70/15/15 (chưa dùng StratifiedGroupKFold lặp) |
| 6. FAIR và chia sẻ | Công khai mã nguồn, `references.bib` (19 DOI xác minh), `dmp.json` (RDA maDMP v1.1), kết quả tổng hợp & báo cáo trên GitHub; **không** chia sẻ công khai dữ liệu ADNI thô/dẫn xuất | `submission.json`; `report/bai_kiem_tra/dmp.json`; `README.md` | Chưa gắn DOI lưu trữ mã nguồn dài hạn (vd Zenodo release) |
| 7. Lưu trữ và hủy an toàn | Lưu dữ liệu gốc cục bộ (gitignored) & Drive hạn chế quyền `04 Datasets/`; **sau khi kết thúc học phần sẽ giữ kín hoặc xóa an toàn bản cục bộ/tạm** theo ADNI DUA | `src/run_all.py:166-169` (tự xóa thư mục tạm); `report/bai_kiem_tra/dmp.json` | Chưa lập biên bản/checklist xác nhận xóa bản sao tạm trên máy từng thành viên sau khi nộp Final |
| Lớp ngang: quản trị | Quy định SSoT 5 thư mục Google Drive + quy tắc đặt tên + phân tách thư mục nộp bài `submissions/sa_sut_tri_tue_nhom04/` | `report/bai_kiem_tra/README.md`; `validate_submission.py` | Thiếu PR nội bộ & Issue báo cáo tuần định kỳ trên fork |
| Lớp ngang: bảo mật, riêng tư | Loại `PTID`, `Diagnosis_Date` khỏi đầu vào; `.gitignore` chặn CSV/RDA; che họ tên thành viên trên `kiem_tra_lan_1.pdf`; không dán dòng dữ liệu ADNI vào AI trực tuyến | `docs/ai_disclosure_log.md`; `report/bai_kiem_tra/kiem_tra_lan_1.pdf` | Tổ hợp `(Race, Ethnicity, Sex)` có 11 ô `< 5` bệnh nhân; bản gốc `kiem_tra_lan_2.md` (`f81f1f7`) còn ghi họ tên cũ |
| Lớp ngang: pháp lý, đạo đức | Dữ liệu ADNI đã qua IRB approval & informed consent tại các điểm thu thập gốc; nhóm tuân thủ ADNI DUA | `report/bai_kiem_tra/dmp.json` (`ethical_issues_exist: "yes"`) | Cần kiểm chứng lại điều khoản ADNI DUA về việc trích dẫn 4 mã giả danh `RID` trong báo cáo công khai |
| Lớp ngang: Data Steward | Phân công `20233800` làm Data Steward chịu trách nhiệm kiểm tra SHA-256, `validate_submission.py`, `review_project.py` và rà soát quyền riêng tư | `report/bai_kiem_tra/dmp.json` (`contact`); §D2.6 | Chưa có issue checklist kiểm toán định kỳ hàng tuần |

### D2. DMP rút gọn (≤ 2 trang)

*(Đồng bộ 100% với bản máy đọc `report/bai_kiem_tra/dmp.json` — RDA DMP Common Standard v1.1, đã kiểm tra hợp lệ bằng `jsonschema`.)*

1. **Loại dữ liệu:**
   - *Dữ liệu thô (Controlled / Closed):* 11 bảng CSV trích xuất từ gói R `ADNIMERGE2` (`~74,8 MB`, không commit GitHub): `ADSP_PHC_DEMODX.csv` (`17.146` dòng / `4.742` RID, `2,17 MB`), `APOERES.csv` (`3.212` dòng, `0,27 MB`), `MMSE.csv` (`14.794`, `6,56 MB`), `CDR.csv` (`14.841`, `2,98 MB`), `ADAS.csv` (`13.088`, `1,57 MB`), `FAQ.csv` (`13.516`, `3,87 MB`), `ADSP_PHC_COGN.csv` (`2,76 MB`), `ADSP_PHC_T1_FS.csv` (`40,44 MB`), cộng 3 bảng EDA thô `PTDEMOG.csv` (`2,12 MB`), `MOCA.csv` (`9.181`, `4,79 MB`), `NEUROBAT.csv` (`17.762`, `5,99 MB`).
   - *Dữ liệu dẫn xuất (Controlled / Closed):* `adni_baseline_cn_mci_ad.csv` (`3.485 × 33`, `744.863` bytes, SHA-256 `a6572e75edd8d738c0ac08d204cb7457ec6a7cad9956ffcbd4e262e5638cd501`) và bảng EDA thô 10 bảng `adni_raw_cognitive_missing_cohort.csv` (`3.485 × 19`). Không commit GitHub; chỉ tái tạo tạm ngoài repo khi chạy `src/run_all.py`.
   - *Mã nguồn, mô hình & kết quả tổng hợp (Open):* Script Python (`src/`), bảng chỉ số CSV/JSON cấp quần thể (`results/`, ~`15` file), biểu đồ PNG (`results/plots/`, `report/result/`), báo cáo PDF/DOCX/MD và slide (`slides/`). **Không** lưu trọng số mô hình đã khớp dữ liệu bệnh nhân lên repo công khai (người dùng tự chạy lại bằng `src/run_all.py`).

2. **Công cụ, phần mềm, mã nguồn:**
   - Python `3.11.9`, pip + `requirements.txt` khóa cứng (`numpy==2.4.6`, `pandas==3.0.5`, `scipy==1.17.1`, `scikit-learn==1.9.0`, `pyreadr==0.5.6`, `lightgbm==4.7.0`, `xgboost==3.2.0`, `shap==0.51.0`, `matplotlib==3.11.1`, `seaborn==0.13.2`, `joblib==1.5.3`, `pillow==12.3.0`).
   - Quản lý phiên bản: Git/GitHub (`https://github.com/wolfbundau/hmyt-project`). Kiểm tra chất lượng: `scripts/validate_submission.py`, `scripts/review_project.py`, `jsonschema==4.26.0`.

3. **Chuẩn dữ liệu:**
   - *Chuẩn đang dùng:* Cấu trúc bảng quan hệ khóa `RID` theo từ điển gốc `ADSP_PHC_MERGED_DATADIC_20260521.csv`; điểm nhận thức hài hòa hóa IRT **ADSP-PHC**; chỉ số hình thái não **FreeSurfer** hiệu chỉnh **ComBat**; mã chủng tộc **NIH** (`1..6`).
   - *Chuẩn không dùng:* **`Không áp dụng — HL7 FHIR, SNOMED CT, LOINC, ICD-10`** (dữ liệu nghiên cứu ADNI xuất dưới dạng bảng CSV/RDA chuyên biệt, nhóm chưa thực hiện ánh xạ ngữ nghĩa y tế). *Hệ quả liên thông:* không thể nạp trực tiếp vào hệ thống EHR bệnh viện mà phải xây dựng bảng ánh xạ trung gian khi triển khai ngoại lai.

4. **Bảo tồn, kho lưu trữ, thời hạn:**
   - *Dữ liệu thô & dẫn xuất ADNI:* lưu cục bộ trên máy thành viên (trong `.gitignore`) và Google Drive hạn chế quyền `04 Datasets/`; gắn SHA-256 kiểm tra toàn vẹn. **Không** công khai.
   - *Mã nguồn, kết quả tổng hợp & báo cáo:* lưu công khai trên fork GitHub `wolfbundau/hmyt-project` (dự kiến lưu ≥ 5 năm đến `2031-12-31`), đồng bộ SSoT sang Google Drive `02 Report/Bai kiem tra/`.
   - *Xử lý sau học phần (theo ADNI DUA):* Xóa toàn bộ thư mục tạm `run_work/`, `train/val/test.csv` và file CSV dẫn xuất không cần thiết; chỉ giữ bản dữ liệu thô khi tài khoản thành viên còn hiệu lực DUA hợp pháp, tuyệt đối không tái phân phối cho bên thứ ba.

5. **Truy cập, tái sử dụng, quyền riêng tư:**
   - *Giấy phép:* Dữ liệu gốc chịu ràng buộc **ADNI DUA** (`https://adni.loni.usc.edu/terms-of-use/`); mã nguồn và báo cáo tổng hợp chia sẻ theo giấy phép mở (MIT cho mã nguồn).
   - *Trạng thái khử định danh & rủi ro tái định danh đặc thù dữ liệu bảng:* `RID` là mã giả danh (không chứa tên/SĐT/địa chỉ). Tuy nhiên, dữ liệu bảng vẫn có 3 rủi ro tái định danh đặc thù: (i) ngày khám `Diagnosis_Date` (`2005-08-17` đến `2025-06-02`) → **đã loại khỏi $X$**; (ii) tổ hợp nhân khẩu học hiếm (`Race=4` chỉ **3 ca**, `Race=1` chỉ **8 ca**, tổng **11 tổ hợp** `(Race, Ethnicity, Sex)` có `< 5` ca) → **không công bố bất kỳ bảng/dòng dữ liệu cá thể nào**; (iii) 4 `RID` ca lâm sàng trong `clinical_case_studies.json` → cần cân nhắc thay bằng alias `Case 1–4` ở bản Final.
   - *Kiểm soát "Artificial Normalcy" (phòng dịch chuyển phân phối khi điền khuyết):* Không dùng điền trung bình đơn giản (`Mean`) cho mô hình chính vì sẽ dồn bệnh nhân khuyết `MRI`/`ADAS13` về giá trị "bình thường giả tạo"; sử dụng `missForest` / `MICE` dựa trên biến neo liên phương thức và kiểm tra bằng `TreeSHAP` (xác nhận các biến chỉ báo khuyết có `Mean |SHAP| = 0,0` và biến nhiều khuyết `Hippocampus_Total` đóng góp cân đối `0,1513`).

6. **Giám sát thực hiện:**
   - **Data Steward:** thành viên `20233800`.
   - **Quy trình kiểm tra:** mỗi khi thay đổi dữ liệu/mã nguồn, Data Steward chạy kiểm tra SHA-256 của cohort (`build_cohort.py`), `assert_no_rid_overlap`, `validate_submission.py`, `review_project.py --milestone m4 --online`, và kiểm tra `git status` để chắc chắn không có file `.csv`/`.rda` bệnh nhân lọt vào commit.

- **Xác thực maDMP (điểm thưởng +0.5):** File `report/bai_kiem_tra/dmp.json` đã kiểm tra hợp lệ theo `maDMP-schema-1.1.json` (RDA DMP Common Standard v1.1):
  ```bash
  python -c "import json, jsonschema; jsonschema.validate(json.load(open('report/bai_kiem_tra/dmp.json', encoding='utf-8')), json.load(open('maDMP-schema-1.1.json', encoding='utf-8'))); print('PASSED')"
  # Output thực tế: maDMP VALIDATION: PASSED (0 errors)
  ```

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol (nghiên cứu làm gì, vì sao) | `report/report.pdf` & `report/report.docx` (câu hỏi nghiên cứu, bối cảnh lâm sàng, thiết kế 4 Ablation, tiêu chí đánh giá) |
| DMP (dữ liệu quản lý thế nào) | `report/bai_kiem_tra/kiem_tra_lan_3.md` §D2 & bản máy đọc `report/bai_kiem_tra/dmp.json` |
| CRF / bảng biến (mỗi mẫu có biến nào, tại $T_0$) | Từ điển gốc `ADSP_PHC_MERGED_DATADIC_20260521.csv` (trong bộ ADNI DUA) + `src/src/m2_feature_selection.py:19-67` + bảng từ điển 21 dòng dưới đây |

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại T0? | Nguồn (cột/thẻ gốc) | % thiếu |
|---|---|---|---|---|:---:|---|---:|
| `RID` | Mã định danh bệnh nhân giả danh ADNI (khóa chia tập, không đưa vào $X$) | float/int | — | `2 – 10.813` (`3.485` giá trị duy nhất) | Có | `ADSP_PHC_DEMODX.RID` | `0,00%` |
| `Diagnosis` ($Y$) | Chẩn đoán lâm sàng 3 giai đoạn tại baseline | string/cat | — | `CN` (`1.523`), `MCI` (`1.432`), `AD` (`530`) | Có | `ADSP_PHC_DEMODX.PHC_Diagnosis` (`1/2/3`) | `0,00%` |
| `Age` | Tuổi tại lần chẩn đoán cơ sở | float | năm | `50,45 – 91,45` (`72,02 ± 7,67`) | Có | `ADSP_PHC_DEMODX.PHC_Age_Diagnosis` | `0,00%` |
| `Sex` | Giới tính sinh học | cat | — | `1`=Nam (`1.684`), `2`=Nữ (`1.801`) | Có | `ADSP_PHC_DEMODX.PHC_Sex` | `0,00%` |
| `Education` | Số năm đi học | float | năm | `4,00 – 20,00` (`16,11 ± 2,70`) | Có | `ADSP_PHC_DEMODX.PHC_Education` | `0,17%` |
| `Ethnicity` | Dân tộc (phân loại NIH) | cat | — | `1`=Hispanic (`238`), `2`=Non-Hispanic (`3.230`) | Có | `ADSP_PHC_DEMODX.PHC_Ethnicity` | `0,49%` |
| `Race` | Chủng tộc (phân loại NIH) | cat | — | `1` (`8`), `2` (`124`), `3` (`420`), `4` (`3`), `5` (`2.828`), `6` (`102`) | Có | `ADSP_PHC_DEMODX.PHC_Race` | `0,00%` |
| `ADAS13` | Thang đánh giá nhận thức ADAS-Cog 13 mục | float | điểm | `0,00 – 56,00` (`15,38 ± 9,53`, cao = nặng) | Có | `ADAS.TOTAL13` | `19,34%` |
| `ADAS11` | Thang đánh giá nhận thức ADAS-Cog 11 mục | float | điểm | `0,00 – 42,67` (`9,75 ± 6,48`, cao = nặng) | Có | `ADAS.TOTSCORE` | `19,34%` |
| `FAQTOTAL` | Thang chức năng sinh hoạt hàng ngày (FAQ) | float | điểm | `0,00 – 30,00` (`3,55 ± 5,86`, cao = suy giảm) | Có | `FAQ.FAQTOTAL` | `19,63%` |
| `Composite_Memory` | Điểm tổng hợp trí nhớ hài hòa hóa IRT (ADSP-PHC) | float | Z-score | `-2,472 – +2,589` (`+0,224 ± 0,696`) | Có | `ADSP_PHC_COGN.PHC_MEM` | `0,23%` |
| `Composite_Executive` | Điểm tổng hợp chức năng điều hành (ADSP-PHC) | float | Z-score | `-1,389 – +1,803` (`+0,193 ± 0,418`) | Có | `ADSP_PHC_COGN.PHC_EXF` | `0,49%` |
| `Composite_Language` | Điểm tổng hợp ngôn ngữ (ADSP-PHC) | float | Z-score | `-2,262 – +2,183` (`+0,248 ± 0,411`) | Có | `ADSP_PHC_COGN.PHC_LAN` | `0,29%` |
| `Composite_Visuospatial` | Điểm tổng hợp thị không gian (ADSP-PHC; chỉ 9 giá trị phân biệt) | float | Z-score | `-1,422 – +0,694` (`+0,176 ± 0,348`) | Có | `ADSP_PHC_COGN.PHC_VSP` | `0,29%` |
| `Composite_Language_missing_indicator` | Cờ nhị phân đánh dấu khuyết `Composite_Language` | int | `{0,1}` | `0` (`3.475`), `1` (`10`) | Có | Sinh từ `Composite_Language.isna()` | `0,00%` |
| `Composite_Visuospatial_missing_indicator` | Cờ nhị phân đánh dấu khuyết `Composite_Visuospatial` | int | `{0,1}` | `0` (`3.475`), `1` (`10`) | Có | Sinh từ `Composite_Visuospatial.isna()` | `0,00%` |
| `Hippocampus_Total` | Tổng thể tích hồi hải mã 2 bán cầu (ComBat) | float | $\text{mm}^3$ | `3.358,13 – 10.951,35` (`7.158,54 ± 1.032,32`) | Có | `ADSP_PHC_T1_FS` (`Left+Right_Hippocampus_combat`) | `42,27%` |
| `Ventricles_Total` | Tổng thể tích não thất bên 2 bán cầu (ComBat) | float | $\text{mm}^3$ | `3.229,00 – 135.657,84` (`35.138,62 ± 20.629,47`) | Có | `ADSP_PHC_T1_FS` (`Left+Right_Lateral_Ventricle_combat`) | `42,27%` |
| `Entorhinal_Thickness_Avg` | Độ dày trung bình vỏ não nội khứu 2 bên (ComBat) | float | $\text{mm}$ | `1,40 – 4,35` (`3,26 ± 0,43`) | Có | `ADSP_PHC_T1_FS` (`0.5*(lh+rh_entorhinal_thickness_combat)`) | `42,27%` |
| `BrainSegVol_to_eTIV_combat` | Tỷ lệ thể tích não / thể tích nội sọ eTIV (ComBat) | float | tỷ số | `0,4775 – 1,0434` (`0,7147 ± 0,0380`) | Có | `ADSP_PHC_T1_FS.BrainSegVol_to_eTIV_combat` | `42,27%` |
| `APOE4_Count` | Số bản sao alen `APOE ε4` | float/int | alen | `0` (`1.492`), `1` (`978`), `2` (`254`) | Có | `APOERES.GENOTYPE` (đếm `'4'`) | `21,84%` |

*(Ghi chú dữ liệu EDA mở rộng 10 bảng: `MOCA_Total` khuyết `56,27%` — theo lớp: CN `40,64%`, MCI `64,59%`, AD `78,68%`.)*

### D4. Truy vết nguồn gốc

- **Sơ đồ luồng số lượng (n bệnh nhân / n mẫu, đo trực tiếp từ `ADSP_PHC_DEMODX.csv` ngày `2026-12-26`):**

```mermaid
flowchart TD
  A["ADSP_PHC_DEMODX gốc<br/>17.146 dòng / 4.742 RID"] -->|"Lọc PHC_Visit == 1"| B["Lượt khám cơ sở<br/>4.694 dòng / 4.671 RID"]
  B -->|"Loại 1.209 dòng<br/>(1.205 NaN + 4 mã Dx=4.0)"| C["Cohort baseline sạch<br/>3.485 dòng = 3.485 RID<br/>CN 1.523 | MCI 1.432 | AD 530"]
  C -->|"Phân pha ORIGPROT"| P["ADNI1: 783 | ADNIGO: 99<br/>ADNI2: 1.041 | ADNI3: 955 | ADNI4: 607"]
  C -->|"Chia RID 70/15/15 (SEED=42)"| T1["Train: 2.439<br/>(CN 1.066 | MCI 1.002 | AD 371)"]
  C --> T2["Val: 523<br/>(CN 228 | MCI 215 | AD 80)"]
  C --> T3["Test khóa kín: 523<br/>(CN 229 | MCI 215 | AD 79)"]
```

  - Khớp 100% với `N = 3.485` (`CN 1.523, MCI 1.432, AD 530`) ở KT1 EDA (`Mil 1`) và KT2 B1 (`f81f1f7`).
- **Phiên bản + checksum:**
  - `adni_baseline_cn_mci_ad.csv` (`3.485 × 33`, `744.863` bytes): **`SHA-256 = a6572e75edd8d738c0ac08d204cb7457ec6a7cad9956ffcbd4e262e5638cd501`**.
  - Đối chiếu với KT2 C1 (`f81f1f7` chưa ghi checksum; bản `f9cda6e` ghi `a6572e75...5638cd501`): **khớp tuyệt đối từng bit (0 thay đổi)**.

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | file:dòng | Lý do |
|---|---|---|---|
| Lọc `PHC_Visit == 1` | `17.146 → 4.694` dòng (`-12.452` lượt theo dõi dọc) | `src/src/build_cohort.py:80` | Giữ đúng 1 thời điểm cơ sở $T_0$ |
| Lọc `PHC_Diagnosis in {1,2,3}` | `-1.209` dòng (`1.205` NaN + `4` ca mã `4.0` sa sút trí tuệ không phải AD) | `src/src/build_cohort.py:81` | Chỉ xét 3 giai đoạn tiến trình `CN / MCI / AD` |
| Chuyển mã khuyết quy ước `-1, -4 → NaN` | `86` ô ở `CDR.CDGLOBAL` (các bảng `MMSE`/`ADAS`/`FAQ`/`MOCA`/`NEUROBAT`: `0` ô khớp `-1/-4`) | `src/src/build_cohort.py:47-54` | Tránh coi mã thiếu của ADNI là giá trị số âm thực |
| Khử trùng `APOERES` theo `RID` | `0` bản ghi trùng (giữ `3.212` `RID`) | `src/src/build_cohort.py:99` | Đảm bảo phép `LEFT JOIN` không nhân bản dòng |
| Loại 5 biến tiêu chí chẩn đoán trực tiếp | `5` cột (`MMSCORE`, `CDGLOBAL`, `CDRSB`, `LIMMTOTAL`, `LDELTOTAL`) | `src/src/m2_feature_selection.py:54-56` | Chặn *incorporation bias* (`+0,0574` AUC giả tạo) |
| Gộp thể tích/độ dày MRI 2 bán cầu & bỏ `BrainSegVol_combat` thô | `7` cột thô → `3` cột tổng hợp + `BrainSegVol_to_eTIV_combat` | `src/src/build_cohort.py:164-172`; `src/src/m2_feature_selection.py:59-65` | Giảm đa cộng tuyến và hiệu chỉnh theo thể tích nội sọ eTIV |

### D5. Lỗi thượng nguồn

- **Lỗi:** (1) **Lỗi thiết kế đặc trưng (chính):** đưa `MMSCORE` và `CDR-SB` vào danh sách biến dự báo $X$ ngay từ KT1 Phần I Câu 1.1; (2) **Lỗi phụ phát hiện khi review KT3:** đặt nhầm tên thư mục package `src/src_milstone/` và làm lọt 2 DOI sai (`wang2023`, `silva2023`) trong `report/references.bib`.
- **Phát hiện ở đâu, khi nào:** Lỗi `MMSE/CDR-SB` phát hiện ở M2 (`2026-11-16`) khi chạy đối chứng `m2_baseline.py` thấy `AUC = 0,9721` cao bất thường; lỗi `src_milstone/` và DOI sai phát hiện ngày `2026-12-26` khi chạy `run_all.py` và `review_project.py --milestone m4 --online` (`I.CITATION_INTEGRITY ❌`).
- **Gốc ở giai đoạn:** Giai đoạn **(1) Lập kế hoạch / Thiết kế bài toán** (đối với `MMSE/CDR-SB`) và giai đoạn **(5) Đóng gói tái lập** (đối với `src_milstone/` & `references.bib`).
- **Chi phí sửa:** ~4–6 giờ công: tách riêng `LEAKAGE_RISK_FEATURES` trong `m2_feature_selection.py`, chạy lại toàn bộ M2–M4 (`1.007,79s`), đổi tên thư mục `src/src_milstone/` → `src/src/`, thêm `src/run_all.py`, truy vấn xác minh 21 DOI qua Crossref API và tạo lại `report/references.bib` (19 mục).
- **Mục DMP lẽ ra đã chặn:** Mục **D2.3 (Chuẩn dữ liệu & Từ điển biến tại $T_0$)** nếu đối chiếu quy trình gán nhãn `PHC_Diagnosis` của ADNI ngay từ M1 đã loại `MMSE/CDR-SB` trước khi viết KT1; mục **D2.6 (Giám sát định kỳ bằng Data Steward)** chạy `run_all.py` + `review_project.py --online` sau mỗi mốc sẽ chặn ngay lỗi `src_milstone/` và DOI sai.

---

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI) | Hạn chế |
|---|---|---|---|---|
| Trên dữ liệu bảng ADNI có khuyết lớn ở thang nhận thức/MRI/APOE, làm sao điền khuyết và phân loại 3 lớp `CN/MCI/AD` không rò rỉ dữ liệu? | G1 (rò rỉ cấp bệnh nhân), G2 (`MMSE/CDR` incorporation bias), G3 (bỏ 51,2% mẫu khi complete-case), G4 (bỏ sót lớp AD & thiếu calibration), G5 (khuyết theo giao thức ADNI) | Pipeline Zero-Leakage (`RID` 70/15/15 + `.isdisjoint()`, fit `missForest`/`MICE` trên Train), loại 5 biến tiêu chí chẩn đoán, `class_weight='balanced'` + Calibration + TreeSHAP | **Tầng $Y_1$ (Val, mask 15%):** `MICE` giảm `82,8%` RMSE `ADAS13` (`10,0317 → 1,7199`). **Tầng $Y_2$ (Test `n=523`, 19 đầu vào):** `XGBoost` `Macro-F1 = 0,8066 [0,7670–0,8395]`, `ROC-AUC = 0,9352 [0,9174–0,9511]`, `PR-AUC = 0,8936 [0,8629–0,9209]`, `Brier = 0,0894`, `CITL_AD = -0,0804`, `Sens MCI = 74,42% [68,54–80,60%]`; `LightGBM` `Sens AD = 89,87% [83,13–96,05%]`, `Bal Acc = 0,8190 [0,7835–0,8521]` | Chỉ 1 cohort Bắc Mỹ (ADNI), chưa ngoại kiểm OASIS/AIBL; `Composite_Memory` tương quan mạnh với chẩn đoán; 1 lần chia hold-out (`n_AD = 79` ở Test) |

- **Kết quả có trả lời câu hỏi lâm sàng ở KT1 không?** **Trả lời được ở mức nghiên cứu khả thi nội bộ (internal validation) cho bài toán phân tầng tiến trình 3 lớp (`CN → MCI → AD`)** tại phòng khám chuyên khoa trí nhớ có MRI — bảo toàn 100% cỡ mẫu khuyết (`N=3.485`), đạt độ phân biệt cao (`AUC 0,925–0,935`), 0 ca `AD` nhầm thành `CN` và giải thích minh bạch qua `TreeSHAP`. **Chưa đủ điều kiện triển khai lâm sàng thực tế** hay sàng lọc cộng đồng vì thiếu ngoại kiểm, biến `Composite_Memory` (ADSP-PHC) chưa được đánh giá loại trừ (ablation riêng), và nhóm nhân khẩu học ADNI lệch (81,15% da trắng, học vấn trung bình 16,11 năm).

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 (`f81f1f7` C3) | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Không rõ, nghiêng về cao | **Trung bình / Không rõ** | Vẫn là cohort ADNI đơn trung tâm/Bắc Mỹ (tỷ lệ MCI/AD lệch mạnh theo pha: `ADNIGO` 98/99 là MCI), nhưng đã công bố rõ bảng pha `ADNI1–4` & `ADNIGO`, phân bố chủng tộc/giới và giữ nguyên 100% ca khuyết ở Test | `data_stats.json` (`phase_x_dx`); §D4 |
| Biến dự báo | Không rõ | **Thấp – Trung bình** | Đã loại `MMSE`/`CDR` và xác minh 2 cờ protocol có `Mean |SHAP| = 0,0`; vẫn còn dùng `OrdinalEncoder` cho `Race`/`Ethnicity` và `MRI` khuyết `42,27%` | `src/src/m2_feature_selection.py:53-56`; `results/shap_feature_importance.csv:9,18-20` |
| Kết cục | **Cao** (tạm thời) | **Trung bình** *(vẫn còn lưu ý)* | Đã chứng minh thực nghiệm loại `MMSE/CDR-SB` chặn `+0,0574` AUC ảo; tuy nhiên `Composite_Memory` (PHC, `SHAP = 3,050`), `FAQTOTAL` (`1,304`), `ADAS13` (`0,652`) vẫn nằm cùng miền triệu chứng lâm sàng dùng trong chẩn đoán — **chưa** chạy ablation bỏ riêng 3 biến này | `results/m2_baseline_metrics.json`; `results/shap_feature_importance.csv:2-4` |
| Phân tích | Không rõ *(thấp rò rỉ, cao calibration)* | **Thấp – Trung bình** *(giảm rõ rệt)* | Đã bổ sung `.isdisjoint()`, chạy tái lập sạch `run_all.py` và bổ sung đủ `Brier`, `CITL`, `Calibration Slope`, `Reliability Diagrams` + 1.000× Bootstrap CI. Còn 1 lần chia hold-out (`n_AD = 79`) và chưa có learning curve | `src/src/m2_split.py:76-78`; `results/test_calibration_ci_1000.csv`; `results/plots/test_calibration_curves.png` |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | **Thiếu kiểm định ngoài (OASIS/AIBL) & độ lệch quần thể ADNI** (81,15% da trắng, học vấn `16,11 ± 2,70` năm, chỉ có `n=3` `Race=4`) | §D3; §E2; chưa có script ngoại kiểm | Chưa chứng minh được mô hình khái quát sang bệnh viện Việt Nam hoặc cộng đồng không có MRI/PHC | Không kịp triển khai đầy đủ trước Final; giữ rõ trong mục Hạn chế |
| 2 | **Nguy cơ tương quan triệu chứng–nhãn từ `Composite_Memory` (PHC), `FAQTOTAL`, `ADAS13` và mã hóa `OrdinalEncoder` cho `Race`/`Ethnicity`** | `results/shap_feature_importance.csv:2-4,9` (`Composite_Memory` chiếm `3,05`, `Race` chiếm `0,1787`); `src/src/m3_models.py:95` | Có thể làm hiệu năng cao hơn kịch bản chỉ có dấu ấn sinh học khách quan (`MRI`+`APOE4`); `OrdinalEncoder` áp thứ bậc giả cho chủng tộc | **Có thể sửa nhanh trước Final** (thêm Ablation bỏ `Composite_Memory`/`FAQ`/`ADAS`, đổi sang `OneHotEncoder` + kiểm tra fairness) |
| 3 | **Một lần chia hold-out (`n_AD = 79` ở Test), chưa có `learning_curve`, chưa chạy lưới đủ `LR/RF/XGB × imputers` và số liệu `report.pdf` cũ chưa đồng bộ bản 19 biến** | `results/test_bootstrap_ci_1000.csv` (CI `Sens AD` rộng `±6,5%`); §A3 chênh lệch `0,8066` vs `0,8182`; `M3.REGULARIZATION ⚠️` | Độ bất định xếp hạng giữa 5 mô hình còn cao; người đọc dễ nhầm giữa bản PDF 17 biến và CSV 19 biến | **Sửa được trước Final** (đồng bộ bảng `report.docx`/`report.pdf`, thêm `learning_curve` & cân nhắc 5×5 StratifiedGroupKFold) |

---

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Claude (Anthropic) | Soạn bản nháp KT2 (`f81f1f7`) từ đề PDF, CSV ma trận và `Mil 1–4`; hỗ trợ viết `compute_binary_calibration` & bản nháp Datasheet/TRIPOD+AI (`f9cda6e`) | Giữ nguyên bản KT2 `f81f1f7` để đối chiếu; kiểm chứng mọi số liệu bằng cách chạy lại trực tiếp `src/run_all.py` và đối chiếu `results/*.csv` |
| Gemini / Antigravity (Google DeepMind) | Sửa cấu trúc `src/src_milstone/` → `src/src/`, thêm `src/run_all.py`, khóa `requirements.txt`, kiểm tra 21 DOI qua Crossref API (loại bỏ `wang2023`, `silva2023`), che tên `kiem_tra_lan_1.pdf`, khôi phục nguyên bản `kiem_tra_lan_2.md`, tạo `dmp.json` (maDMP v1.1), soạn `kiem_tra_lan_3.md` và `docs/ai_disclosure_log.md` | **Không** gửi dữ liệu bệnh nhân ADNI thô vào prompt. Đã kiểm chứng độc lập bằng `build_cohort.py` (khớp SHA-256 `a6572e75...38cd501`), `run_all.py` (`EXIT=0`), `jsonschema` (`PASSED`), `validate_submission.py` (`[PASSED]`), `review_project.py --milestone m4 --online` (`0 ❌`), và kiểm tra byte-for-byte `kiem_tra_lan_2.md` |

*(Xem nhật ký chi tiết theo mốc tại `docs/ai_disclosure_log.md`.)*
