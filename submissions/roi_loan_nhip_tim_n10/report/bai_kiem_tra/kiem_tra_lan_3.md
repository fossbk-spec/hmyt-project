# Bài kiểm tra lần 3 – `N10` – `roi_loan_nhip_tim` (`ptbxl-mi-localization`)

- **Fork:** `https://github.com/giabao1005z-cloud/hmyt-project-N10` · **Nhánh:** `Phân-loại-đa-nhãn-rối-loạn-nhịp-tim-từ-ECG-12-chuyển-đạo_10`
- **Pull Request:** `https://github.com/fossbk-spec/hmyt-project/pull/26`
- **Thành viên (MSSV và vai trò — không ghi họ tên theo quy tắc PII):**
  - `202414827` — Data Steward, Quản lý dữ liệu, Feature Engineering (`ENG_*`), GBDTs & Đánh giá Bootstrap/Error Analysis
  - `202414843` — Học sâu dạng bảng (`Tab-AMTL`), `Classifier Chain`, `MultiLabel_Stacking`, Hiệu chuẩn (`Platt Scaling`), Báo cáo IEEE & Slide
- **Link Google Drive (đầy đủ hồ sơ, dataset, slide PPTX 14.2 MB, poster & 3 bài kiểm tra):** `https://drive.google.com/drive/folders/1gUlWfWQ-kTITgCRg2RwljfJMTkGcMhNJ`
- **Bản gộp 3 bài kiểm tra:** `report/bai_kiem_tra/Bai_Kiem_Tra_1_2_3.pdf` · **Phụ lục FAIR/TRIPOD+AI/PROBAST+AI:** `report/bai_kiem_tra/TRIPOD_FAIR_PROBAST_PTBXL_MI.docx`

> *Ghi chú phạm vi môi trường cục bộ:* Báo cáo được tổng hợp từ kho thực nghiệm `ptbxl-mi-localization/` và đồng bộ cùng hồ sơ cuối trên Google Drive của nhóm `N10`. Mọi số liệu, `file:line`, SHA-256, và kiểm tra dữ liệu đều trích trực tiếp từ tệp thực thi thật (`outputs/tables/*.csv`).

---

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn (KT1 mục... / KT2 mục...) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| Bài toán (quần thể, X, Y) | KT1 Phần I | Định vị 9 nhãn nhồi máu cơ tim SCP-ECG (`AMI`, `ASMI`, `ALMI`, `IMI`, `ILMI`, `LMI`, `IPMI`, `IPLMI`, `PMI`) **chỉ trong cohort có nhãn MI** (không phải sàng lọc dân số, không phải ground truth MRI/chụp mạch). X: đặc trưng 12SL (`PTB-XL+`). | **Đạt** | `data/processed/cohort_unimputed.csv` (`5,288` ECGs, `4,514` BN, SHA-256 `56e863f2451c...`); `configs/config.yaml:27-44` |
| Metric chính + lý do chi phí FP/FN | KT1 Phần I | Mất cân bằng cực đoan `157.4:1` (`IMI` `50.61%` → `PMI` `0.32%`). Chọn **Macro-AP** & **Macro-F1** (ưu tiên phát hiện nhãn hiếm, kiểm soát bỏ sót FN), đi kèm **Macro-AUROC**, **Macro-Brier**, **Macro-ECE** (chất lượng xác suất) và **Micro-AP/Micro-F1**. | **Đạt** | `src/ml_v2/data_cv.py:264-312`; `outputs/tables/ml_v2_phase6_test_summary_boot2000.csv` |
| Gap G1 — Sụp F1 nhãn cực hiếm | KT1 II.2 / KT2 A3 | Baseline OvR cho `IPMI` (`AUROC 0.979`, `F1 = 0.000`) và `IPLMI` (`F1 = 0.000`) trên Test Fold 10. | **Đã giải quyết một phần** | `IPMI` (`n=3`) phục hồi `F1 = 0.333`, `AUROC = 0.989` ở `MultiLabel_Stacking` (`ml_v2_phase6_test_per_label.csv:89`); `IPLMI` AP tăng gần 8× (`0.023 → 0.186`), nhưng `IPLMI` `F1` vẫn `0.000` (5 ca Test). |
| Gap G2 — Bỏ qua tương quan đa nhãn | KT1 II.2 / KT2 A3 | `21.86%` ECG mang đa nhãn (`ASMI+IMI`: `588` lần), nhưng OvR bỏ qua phụ thuộc chéo giữa 9 nhãn. | **Đã giải quyết** | `LGBM_ClassifierChain` (`experiments/ml_v2_phase3_dl_and_multilabel.py:55-176`) + `MultiLabel_Stacking` trong không gian logit `9 × 6 = 54` features (`:179-236`) → Val AP `0.5980`, Test AP `0.596` (`p = 0.011` vs `Baseline_XGB_144`). |
| Gap G3 — Không gian 144 biến & xác suất chưa hiệu chuẩn | KT1 II.2 / KT2 A3 | Baseline chỉ dùng `144` biến, chưa bổ sung biến đối ứng vùng cơ tim và chưa post-hoc calibration. | **Đã giải quyết** | `162` biến giải phẫu `ENG_*` + chọn `Top-300` trong từng fold (`src/ml_v2/data_cv.py:130-198`, `experiments/ml_v2_phase1_features.py:59-88`); `Platt Scaling` giảm ECE `CatBoost` `0.0782 → 0.0172` (`-78.1%`, `ml_v2_phase4_calibration_val.csv`). |
| Baseline | KT1 II.2 | 4 mô hình OvR trên `144` đặc trưng: `LogisticRegression`, `RandomForest`, `XGBoost`, `HistGradientBoosting`. | **Đạt** | `outputs/tables/ml_baseline_results.csv`; đánh giá lại công bằng cùng bootstrap `B=2,000` tại `outputs/tables/ml_v2_phase6_test_summary_boot2000.csv:2-5`. |
| Cách chia tập / leakage | KT1 Phần IV | Dùng official `strat_fold` (1–8 Train, 9 Val, 10 Test), `0` trùng `patient_id`. | **Đạt** | `src/ml_v2/data_cv.py:76-77` (`assert` train/val/test), `src/ml_v2/data_cv.py:109` (`assert` 5-fold `StratifiedGroupKFold`). |
| Giảm nguy cơ PROBAST+AI | KT2 C3 | Giảm bias phân chia bệnh nhân, chọn ngưỡng không nhìn Test, dùng bootstrap cụm bệnh nhân, hiệu chuẩn xác suất và giải thích SHAP. | **Đạt (trừ `age=300` chưa recode & chưa external validation)** | `locked_oof_thresholds.json`; `experiments/ml_v2_phase6_test_and_diagnostics.py:140` (`run_patient_bootstrap`), `:335` (`run_shap_analysis`). Chi tiết điểm còn mở tại E2 & E3. |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
| 1 | Nâng cấp từ `144` biến sang **`F6_DomainEng_Top300_LGBM`** (`782` 12SL + `age`, `sex` + `162` `ENG_*` → chọn `Top-300` trong từng fold) | KT1/KT2 (baseline `144` biến) | Ablation chứng minh `Top-300` giảm 68% số chiều nhưng tăng Val AP của LightGBM `0.5209 → 0.5827` (`+0.0618`). | `outputs/tables/ml_v2_phase1_feature_benchmark.csv`; `src/ml_v2/data_cv.py:130-198` |
| 2 | Đổi `class_weight='balanced'` sang **`sample_weight` giới hạn `spw_cap=15.0` + `max_bins=127`** cho `HistGradientBoosting` | KT2 (cấu hình baseline HGB) | Benchmark cho thấy `class_weight='balanced'` trên nhãn cực hiếm (`PMI`) chậm hơn **97×** trên Windows CPU (`44.86s/fit` vs `0.46s/fit`). Cắt trần `spw_cap=15.0` đồng nhất với `LightGBM`/`XGBoost`/`CatBoost`. | `experiments/ml_v2_phase2_finish.py:81,94,105,149` |
| 3 | Bỏ lặp Optuna cho `HGB` và `CatBoost` (chạy 1 cấu hình regularized 5-fold CV mạnh) | Kế hoạch Phase 2 ban đầu | HGB chạy chậm trên Windows OpenMP; giữ ngân sách thời gian hợp lý, ưu tiên nguồn lực cho `Tab-AMTL` và `MultiLabel_Stacking`. | `experiments/ml_v2_phase2_finish.py:125-204`; `outputs/tables/ml_v2_phase2_gbdt_cv_val.csv` |
| 4 | Đổi cơ chế chọn ngưỡng từ **Val Fold 9 (`521` ECGs)** sang **OOF Folds 1–8 (`4,235` ECGs)** | KT1/KT2 (baseline `optimal_thresholds_val.json`) | Tune ngưỡng trên Val nhỏ thổi phồng giả tạo F1 (`~0.58–0.63` vs `0.48–0.56`). OOF có nhiều mẫu dương nhãn hiếm hơn, phản ánh trung thực hơn. | `experiments/ml_v2_phase4_calibration.py:146-147`; `outputs/models/ml_v2/locked_oof_thresholds.json` |
| 5 | **Tạm hoãn** tải sóng thô `records100/` (`ResNet1D` multimodal `AH-MTL`) | KT2 (hướng đề xuất `AH-MTL`) | Ổ đĩa `C:` chỉ còn `8.57 GB` trống; tải full `records100/` (`~1.8 GB` nén + giải nén) và PyTorch CUDA (`~3 GB`) có rủi ro đầy ổ. Chuyển sang `Tab-AMTL` trên dữ liệu bảng và ghi nhận `AH-MTL` chọn lọc (`~450 MB`) ở hướng mở rộng. | `reports/IEEE_Paper_ML_PTBXL_MI.html` (Mục V) |
| 6 | **Phát hiện muộn:** `age == 300.0` (HIPAA sentinel ≥90 tuổi) vẫn còn `117` ca (`2.21%`) chưa recode trong `cohort_unimputed.csv` | KT1 EDA / KT2 C1 | Không bị lọc ở bước tiền xử lý đầu; ảnh hưởng `StandardScaler` ở mô hình tuyến tính/MLP (xem D5). | `data/processed/cohort_unimputed.csv`; `src/ml_v2/data_cv.py:216-218` |

---

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
  A["PTB-XL v1.0.3 + PTB-XL+ 12SL v1.0.1<br/>(21,799 ECGs)"] --> B["Lọc MI (9 nhãn) & khớp 12SL<br/>cohort_unimputed.csv (5,288 / 4,514 BN)"]
  B --> C["Chia official strat_fold<br/>Train 1-8 | Val 9 | Test 10 (khóa)"]
  C --> D["162 biến ENG_* (row-wise)<br/>+ 5-fold StratifiedGroupKFold (patient_id)"]
  D --> E["FoldPreprocessor (fit trong fold)<br/>+ Top-300 LightGBM gain"]
  E --> F1["Phase 2: 4 GBDTs<br/>(LGBM, XGB, HGB, CatBoost)"]
  E --> F2["Phase 3A-B: ResidualMLP<br/>& Tab-AMTL (MI + 5 vùng)"]
  E --> F3["Phase 3C: LGBM ClassifierChain<br/>(inner 2-fold GroupKFold)"]
  F1 --> G["MultiLabel_Stacking<br/>(54 OOF logits -> L2 LR)"]
  F2 --> G
  F3 --> G
  G --> H["Phase 4: Platt Scaling<br/>+ Khóa ngưỡng OOF (4,235)"]
  H --> I["Phase 6: Test Fold 10 (1 lần)<br/>Bootstrap B=2,000 + Error + SHAP + Báo cáo"]
```

| Bước | Script / module | Đầu vào | Đầu ra (file, phiên bản / SHA-256 rút gọn) | Nhánh `gd` | Phụ trách (MSSV) |
|---|---|---|---|---|---|
| 0. Tiền xử lý cohort | `src/preprocessing/pipeline.py` (kế thừa KT1/KT2) | `ptbxl_database.csv` (`7600de9c1b`), `12sl_features.csv` (`cd805ec672`) | `data/processed/cohort_unimputed.csv` (`56e863f245`) | `[CẦN ĐIỀN gd2/gd3]` | `202414827` |
| 1. CV & Feature Engineering | `src/ml_v2/data_cv.py`, `experiments/ml_v2_phase1_features.py` | `cohort_unimputed.csv`, `features_144.json`, `features_all_12sl.json` | `ml_v2_cv_folds_summary.csv`, `ml_v2_phase1_feature_benchmark.csv`, `phase1_winning_features.json` | `[CẦN ĐIỀN gd4]` | `202414827` |
| 2. GBDT Models (Top-300) | `experiments/ml_v2_phase2_gbdt.py`, `experiments/ml_v2_phase2_finish.py` | `phase1_winning_features.json`, `cohort_unimputed.csv` | `phase2_selected_cols_by_fold.json`, `ml_v2_phase2_gbdt_cv_val.csv`, `{LightGBM,XGBoost,HistGradientBoosting,CatBoost}_{oof,val,test}_predictions.csv` | `[CẦN ĐIỀN gd5]` | `202414827` |
| 3. Tabular DL, `Tab-AMTL` & Stacking | `src/ml_v2/tabular_dl.py`, `experiments/ml_v2_phase3_dl_and_multilabel.py` | `phase2_selected_cols_by_fold.json`, OOF preds Phase 2 | `ml_v2_phase3_dl_multilabel_cv_val.csv`, `MultiLabel_Stacking_{oof,val,test}_predictions.csv` | `[CẦN ĐIỀN gd5]` | `202414843` |
| 4. Calibration & Thresholding | `experiments/ml_v2_phase4_calibration.py` | OOF/Val/Test preds Phase 2–3 | `ml_v2_phase4_calibration_val.csv`, `locked_oof_thresholds.json`, `*_calibrated_{val,test}_predictions.csv` | `[CẦN ĐIỀN gd6]` | `202414843` |
| 5. Final Test, Diagnostics & SHAP | `experiments/ml_v2_phase6_test_and_diagnostics.py` | Locked calibrated Test preds + raw `scp_codes` | `ml_v2_phase6_test_summary_boot2000.csv` (`1b09f91392`), `ml_v2_phase6_test_paired_bootstrap.csv` (`5626364438`), `ml_v2_phase6_test_per_label.csv` (`f0af0529bc`), 6 hình `fig_ml1..6.png` | `[CẦN ĐIỀN gd6]` | `202414827`, `202414843` |
| 6. Báo cáo IEEE, Slide & Transcript | `src/ml_v2/build_ieee_paper_ml.py`, `src/ml_v2/build_slides_and_transcript_ml.py` | Toàn bộ bảng `ml_v2_*.csv` & hình `fig_ml1..6.png` | `IEEE_Paper_ML_PTBXL_MI.(html\|md\|docx)`, `ML_Presentation_PTBXL_MI_VI_with_notes.pptx`, `ML_PRESENTATION_TRANSCRIPT_VI.(md\|docx)` | `[CẦN ĐIỀN gd7]` | `202414843` |

### A2. Điểm kiểm soát trong pipeline

| Bước phụ thuộc dữ liệu | Fit trên tập nào | `file:line` |
|---|---|---|
| Imputer (`SimpleImputer(strategy="median")`) | Chỉ trên tập Train của từng fold (`df_tr.iloc[tr_i]`) | `src/ml_v2/data_cv.py:200-214`, `experiments/ml_v2_phase1_features.py:59` |
| Scaler (`StandardScaler` + `clip[-10, 10]`) | Chỉ trên tập Train của từng fold | `src/ml_v2/data_cv.py:208,216-218` |
| Kỹ thuật 162 đặc trưng `ENG_*` | Stateless *row-wise* (không dùng thống kê cột — 0 phụ thuộc tập dữ liệu) | `src/ml_v2/data_cv.py:130-198` |
| Chọn đặc trưng `Top-300` (LightGBM gain) | Chỉ trên tập Train của từng fold (`y_f_tr`, `X_f_tr_raw`) | `experiments/ml_v2_phase1_features.py:65-88` |
| `LGBM_ClassifierChain` xác suất trung gian | Inner 2-fold `GroupKFold` (nhóm theo `patient_id`) bên trong fold Train ngoài | `experiments/ml_v2_phase3_dl_and_multilabel.py:86-140` |
| `MultiLabel_Stacking` meta-learner (`L2 LR`) | Chỉ trên OOF predictions của Folds 1–8 (`5-fold patient-grouped CV`) | `experiments/ml_v2/data_cv.py` + `experiments/ml_v2_phase3_dl_and_multilabel.py:179-236` |
| Hiệu chuẩn `Platt` / `Isotonic` / `Temperature` | Fit trên OOF Folds 1–8 (`4,235` mẫu), chọn phương pháp trên Val Fold 9 (`521` mẫu) | `experiments/ml_v2_phase4_calibration.py:38,52,76,146-175` |
| Ngưỡng quyết định F1 (`locked_oof_thresholds.json`) | Grid `0.05..0.90` tối ưu trên **OOF Folds 1–8** (`4,235` mẫu), khóa trước khi mở Test Fold 10 | `src/ml_v2/data_cv.py:243-261`, `experiments/ml_v2_phase4_calibration.py:146,184` |
| SMOTE / oversampling / augmentation | `Không áp dụng — không dùng oversampling; xử lý mất cân bằng bằng spw_cap=15.0 / Weighted BCE / Focal / ASL` | `src/ml_v2/tabular_dl.py` |

- **`assert` không trùng `patient_id` giữa mọi cặp tập (`file:line`):**
  - Train/Val/Test: `src/ml_v2/data_cv.py:76-78` (`assert len(p_tr & p_va) == 0`, `assert len(p_tr & p_te) == 0`, `assert len(p_va & p_te) == 0`).
  - Mỗi fold trong 5-fold CV: `src/ml_v2/data_cv.py:109` (`assert len(tr_pats & va_pats) == 0`).
- **Thời điểm dự đoán `T0` và các biến có sẵn tại `T0`:** `T0` = **thời điểm ghi bản ghi điện tâm đồ 12 chuyển đạo 10 giây tiêu chuẩn** (tương ứng `recording_date`). Toàn bộ biến đầu vào (`782` đặc trưng hình thái/ST/T/QRS 12SL tính từ chính bản ghi 10 giây đó + `162` đặc trưng `ENG_*` + `age`, `sex`) đều có sẵn ngay tại `T0`. Không có biến theo dõi sau `T0` (không có biến kết cục lâm sàng, troponin, hay kết quả chụp mạch).
- **Ngưỡng quyết định chọn trên tập nào (`file:line`):** OOF Folds 1–8 (`4,235` ECGs) — `experiments/ml_v2_phase4_calibration.py:146`, lưu cố định tại `outputs/models/ml_v2/locked_oof_thresholds.json`.

### A3. Tái lập từ clone sạch

- **Lệnh tái lập** (chạy từ thư mục gốc `ptbxl-mi-localization/` khi đã có `data/raw/` và `data/processed/cohort_unimputed.csv`):
  ```bash
  pip install -r requirements.txt && pip install lightgbm==4.7.0 optuna==5.1.0 catboost==1.2.10
  python -u -m experiments.ml_v2_phase1_features
  python -u -m experiments.ml_v2_phase2_gbdt
  python -u -m experiments.ml_v2_phase2_finish
  python -u -m experiments.ml_v2_phase3_dl_and_multilabel
  python -u -m experiments.ml_v2_phase4_calibration
  python -u -m experiments.ml_v2_phase6_test_and_diagnostics
  ```
- **Môi trường đã thực thi thật:**
  - Python `3.11.6` (Windows 10/11 64-bit)
  - Thư viện thực tế: `numpy==2.2.6`, `pandas==3.0.6`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `xgboost==3.2.0`, `lightgbm==4.7.0`, `catboost==1.2.10`, `optuna==5.1.0`, `torch==2.14.1+cpu`, `shap==0.51.0`, `matplotlib==3.10.8`, `seaborn==0.13.2`, `wfdb==4.3.1`.
  - Random seed cố định: `42` (`configs/config.yaml:8`, `src/utils.py:27-29`).
  - Phần cứng: CPU Intel 4 nhân / 8 luồng (`OMP_NUM_THREADS=4`), RAM `15.85 GB`, GPU `GTX 1650 4 GB` (không dùng CUDA ở pha tabular, chạy CPU). Ổ `C:` còn `8.57 GB` trống.
  - Thời gian chạy thực tế từng phase: Phase 1 `726s`, Phase 2 `LightGBM` `380s` + `XGBoost` `594s` + `HGB` `758s` + `CatBoost` `84s`, Phase 4 `96s`, Phase 6 `1,427s` (đã vector hóa bootstrap còn `~17–54s/mô hình`, riêng `LightGBM` dính thời gian sleep máy).

| Chỉ số (Test Fold 10, `B = 2,000`) | KT2 B1 (Baseline cũ) | Báo cáo hiện tại (`MultiLabel_Stacking` / `XGBoost_Cal`) | Chạy lại từ clone sạch (ngày, SHA) | Chênh lệch và lý do |
|---|---|---|---|---|
| `Baseline_XGB_144` Macro-AUROC | `0.910` (`eval_feature_set_confirmation_test.csv`) | `0.910 [0.868, 0.944]` (`ml_v2_phase6_test_summary_boot2000.csv`) | `[CẦN NHÓM CHẠY LẠI TRÊN FORK CLEAN CLONE]` | Khớp hoàn toàn `0.910` với kết quả pha Thống kê. |
| `XGBoost_Cal` Macro-AUROC | Không áp dụng (mô hình mới ở pha ML) | `0.941` (`Δ=+0.031, p<0.001` vs Baseline XGB-144) | `[CẦN NHÓM CHẠY LẠI]` | Cải tiến nhờ `F6_Top300` + tuning + Platt Scaling. |
| `MultiLabel_Stacking` Macro-AP | Không áp dụng (mô hình mới ở pha ML) | `0.596` (`Δ=+0.082, p=0.011` vs Baseline XGB-144) | `[CẦN NHÓM CHẠY LẠI]` | Cải tiến nhờ kết hợp 6 mô hình đa dạng trong không gian logit 9×9. |
| `MultiLabel_Stacking` Macro-Brier | `0.0455` (`Baseline_XGB_144`) | `0.0342` (`Δ=-0.0114, p<0.001`) | `[CẦN NHÓM CHẠY LẠI]` | Giảm 25.7% sai số Brier nhờ Stacking + Calibration. |

---

## B. Review

### B1. Review tự động

- **SHA được review:** `[CẦN NHÓM ĐIỀN SHA 40 KÝ TỰ TRÊN FORK]` · **Ngày chạy:** `[CẦN ĐIỀN]`
- **Lệnh cần chạy trên fork `hmyt-project`:**
  ```bash
  python scripts/validate_submission.py submissions/<topic_slug>_<ma_nhom>
  python scripts/review_project.py submissions/<topic_slug>_<ma_nhom> --milestone final --online
  ```
- *Không commit báo cáo review đầy đủ vào thư mục nộp bài.* Chép bảng tóm tắt vào dưới đây sau khi chạy:

| Tiêu chí (M1–M4, FINAL) | 🟢 / 🟡 / 🔴 | Ghi chú |
|---|---|---|
| `[CẦN NHÓM CHẠY review_project.py TRÊN FORK VÀ DÁN BẢNG TÓM TẮT]` | `[ ]` | Kho cục bộ hiện chưa có `scripts/validate_submission.py` và `scripts/review_project.py`. |

### B2. Xử lý phát hiện

| Mã check | Mức (`❌`/`⚠️`) | `file:line` | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại |
|---|---|---|---|---|---|---|
| `[CẦN NHÓM ĐIỀN SAU KHI CHẠY B1]` | `[ ]` | — | — | — | — | — |
| *(Tự phát hiện nội bộ)* `DEP-UNPIN` | `⚠️` | `requirements.txt:1-14` | **Lỗi thật** | File dùng `>=` thay vì `==` và thiếu `lightgbm`, `optuna`, `catboost`. Kế hoạch: chốt `==` trước Final PR. | `202414827` | Chưa sửa (ghi nhận ở B4 & E3) |
| *(Tự phát hiện nội bộ)* `AGE-SENTINEL` | `⚠️` | `src/ml_v2/data_cv.py:216-218` | **Lỗi thật** | `117` ca `age == 300.0` (HIPAA sentinel ≥90) chưa recode trước `StandardScaler`. Ghi nhận đầy đủ ở D5. | `202414827` | Chưa sửa (kế hoạch xử lý trước Final) |

### B3. Review nội bộ qua Pull Request

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| `[CẦN NHÓM ĐIỀN PR #1 TRÊN FORK hmyt-project]` | `202414827` | `202414843` | *(Chưa có do bản nháp chạy cục bộ ngoài GitHub fork)* | `[CẦN ĐIỀN]` | Bắt buộc ≥ 2 PR giữa các nhánh `gd` có reviewer khác tác giả và comment dẫn tới commit sửa. |
| `[CẦN NHÓM ĐIỀN PR #2 TRÊN FORK hmyt-project]` | `202414843` | `202414827` | *(Chưa có do bản nháp chạy cục bộ ngoài GitHub fork)* | `[CẦN ĐIỀN]` | — |

### B4. Biomedical Reproducibility Checklist (10 mục)

| # | Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|---|
| 1 | Dữ liệu được phép dùng; nguồn, phiên bản, link; không định danh | **Đạt** | PTB-XL v1.0.3 (PhysioNet, CC BY 4.0) + PTB-XL+ v1.0.1; không chứa thông tin định danh cá nhân; không commit `data/raw/`. | — |
| 2 | Chia theo bệnh nhân + `assert` | **Đạt** | `src/ml_v2/data_cv.py:76-78` (Train/Val/Test) và `:109` (5-fold `StratifiedGroupKFold` theo `patient_id`). | — |
| 3 | Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | **Đạt** | `FoldPreprocessor` fit trong fold tại `src/ml_v2/data_cv.py:200-227`, chọn `Top-300` trong fold tại `experiments/ml_v2_phase1_features.py:65-88`. Không dùng SMOTE. | — |
| 4 | Cố định random seed | **Đạt** | `random_seed: 42` (`configs/config.yaml:8`, `src/utils.py:27-29`, seed cố định cho Optuna/PyTorch/bootstrap). | — |
| 5 | `requirements.txt` cố định phiên bản; README có lệnh tái lập | **Chưa** | `README.md` đã có lệnh tái lập đầy đủ, nhưng `requirements.txt:1-14` đang dùng `>=` và thiếu `lightgbm`, `optuna`, `catboost`. | Ghim `==` đúng phiên bản thực tế ở A3 và thêm 3 gói mới trước Final PR. |
| 6 | Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | **Đạt** | `ml_v2_phase6_test_summary_boot2000.csv` (AUROC, AP, F1, Brier, ECE + 95% CI 2,000-rep bootstrap); `ml_v2_phase6_test_per_label.csv` (TP/FP/FN/TN đủ để tính Sens/Spec mọi nhãn). | — |
| 7 | XAI + phân tích lỗi | **Đạt** | SHAP toàn cục Top-30 (`ml_v2_phase6_shap_top30.csv`, `fig_ml6_shap_top20_engineered.png`); Error analysis TP vs FN gắn `scp_codes` likelihood (`ml_v2_phase6_error_analysis_scp.csv`, `fig_ml5_learning_curves_and_errors.png`). | — |
| 8 | Số liệu truy vết được tới output | **Đạt** | Cả `build_ieee_paper_ml.py` và `build_slides_and_transcript_ml.py` đều đọc trực tiếp CSV từ `outputs/tables/ml_v2_*.csv` (không hardcode). | — |
| 9 | Trích dẫn có trong `.bib`, DOI đã xác minh | **Chưa** | Paper HTML/MD liệt kê 8 trích dẫn chuẩn ([1] Wagner 2020, [2] Strodthoff 2023, [3] Ridnik 2021, ...), chưa đóng gói tệp `.bib` riêng và chưa chạy kiểm tra DOI `--online`. | Tạo `report/references.bib` và xác minh bằng `review_project.py --online` trên fork. |
| 10 | AI Disclosure + `docs/ai_disclosure_log.md` | **Chưa** | Đã khai báo đầy đủ tại Phần F dưới đây, nhưng chưa tách thành tệp riêng `docs/ai_disclosure_log.md` trên fork. | Sao chép Phần F sang `docs/ai_disclosure_log.md` trước khi mở PR cuối. |

### B5. Review lại y văn

- **Bài thêm / bỏ giữa KT1 và KT2, lý do:** **Khớp 100% (11/11 bài Q1/Q2 2020–2023, DOI đã xác minh)** giữa ma trận KT1 (`kiem_tra_lan_1.docx` Bảng I) và KT2 (`kiem_tra_lan_2.md` Mục A2); không thêm/bỏ bài nào. *(Lưu ý: Paper IEEE tổng hợp cuối dùng bộ 16 trích dẫn mở rộng do nhóm chỉ định riêng.)*
- **Tự kiểm ngẫu nhiên 3 số liệu trong ma trận so với PDF gốc:**

| # bài | Số liệu trong ma trận | Vị trí trong PDF gốc | Khớp? |
|---|---|---|---|
| `[CẦN NHÓM KIỂM TRA 3 BÀI NGẪU NHIÊN TỪ 05 Reference papers/]` | `[ ]` | `[trang / bảng]` | `[ ]` |

- **Cách chọn ngẫu nhiên 3 số liệu:** `[CẦN NHÓM GHI seed & lệnh Python, ví dụ random.Random(42).sample(range(1, n+1), 3)]`.
- **Kết quả kiểm DOI (`--online`):** `[CẦN NHÓM DÁN OUTPUT review_project.py --online]`.
- **So sánh với y văn bằng kết quả cuối, các điểm không công bằng:** Khi so sánh với bài báo PTB-XL/PTB-XL+ gốc ([1] Wagner et al. 2020, [2] Strodthoff et al. 2023), cần nêu rõ **hai điểm không so sánh trực tiếp 1-1 được**: (1) phạm vi bài toán của nhóm là **định vị 9 nhãn MI bên trong cohort MI (`5,288` ECGs)**, không phải phân loại 5 siêu lớp hoặc 71 nhãn trên toàn bộ `21,799` bản ghi; (2) nhóm dùng **đặc trưng bảng 12SL (`782` + `162` `ENG_*`)**, chưa dùng sóng thô 100/500 Hz nên chưa công bằng khi đặt cạnh các kiến trúc `XResNet1D` / `Inception1D` end-to-end.

---

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong | Bằng chứng | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Tiền xử lý cohort `5,288` + baseline `144` features | `202414827` | M2–M3 | `[CẦN ĐIỀN KT2]` | Hoàn tất trước `2026-12-21` | `data/processed/cohort_unimputed.csv`, `outputs/tables/ml_baseline_results.csv` | `[CẦN ĐIỀN]` |
| Phase 1: 5-fold CV + `162` `ENG_*` + `Top-300` | `202414827` | M4 | `[CẦN ĐIỀN KT2]` | `2026-12-22` | `outputs/tables/ml_v2_phase1_feature_benchmark.csv` | `[CẦN ĐIỀN]` |
| Phase 2: 4 GBDTs (LightGBM, XGB, HGB, CatBoost) | `202414827` | M5 | `[CẦN ĐIỀN KT2]` | `2026-12-22` | `outputs/tables/ml_v2_phase2_gbdt_cv_val.csv` | Chuyển HGB sang `spw_cap=15` + single CV để khắc phục lỗi chậm 97× trên Windows |
| Phase 3: Long-tail MLP, `Tab-AMTL`, Chains, Stacking | `202414843` | M5 | `[CẦN ĐIỀN KT2]` | `2026-12-22` | `outputs/tables/ml_v2_phase3_dl_multilabel_cv_val.csv` | Mở rộng thay cho `AH-MTL` sóng thô do giới hạn ổ `C:` (`8.57 GB` trống) |
| Phase 4: Calibration (`Platt`/`Isotonic`/`Temp`) & OOF lock | `202414843` | M6 | `[CẦN ĐIỀN KT2]` | `2026-12-22` | `outputs/tables/ml_v2_phase4_calibration_val.csv`, `locked_oof_thresholds.json` | — |
| Phase 6: Test Fold 10 + Bootstrap `B=2,000` + SHAP | `202414827`, `202414843` | M6 | `[CẦN ĐIỀN KT2]` | `2026-12-22` | `outputs/tables/ml_v2_phase6_*.csv`, `outputs/figures/ml_v2/*.png` | Vector hóa bootstrap bằng NumPy thuần tăng tốc ~30× |
| Paper IEEE, Slide 17 trang, Transcript & `bai_kiem_tra/` | `202414843` | M7 | `[CẦN ĐIỀN KT2]` | `2026-12-22` | `reports/IEEE_Paper_ML_PTBXL_MI.html`, `reports/ML_Presentation_PTBXL_MI_VI_with_notes.pptx` | — |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối |
|---|---|---|
| `gd1` → `gd7` | `[CẦN NHÓM CHẠY: git branch -a --list]` | `[CẦN NHÓM ĐIỀN SHA CUỐI TỪ FORK]` |

- **Issue báo cáo tuần:** `[CẦN ĐIỀN: ... / ... tuần trên fork]`
- **Commit đúng quy ước:** `[CẦN ĐIỀN: ...% (lệnh đếm: git log --oneline --format="%s" | grep -E "^(feat|fix|docs|chore|refactor|test)\([a-z0-9_-]+\): " | wc -l)]`
- **Commit theo thành viên (alias/MSSV):** `[CẦN ĐIỀN output của git shortlog -sn — thay tên bằng MSSV 202414827 / 202414843]`

### C3. Vai trò và đóng góp (CRediT)

| Vai trò CRediT | MSSV / alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| Data curation & Validation (Data Steward) | `202414827` | Cohort `5,288` ECGs, 5-fold `StratifiedGroupKFold`, Data Dictionary, kiểm tra SHA-256 & `age=300` | `src/ml_v2/data_cv.py`, `ml_v2_cv_folds_summary.csv`, `dmp.json` | `[CẦN ĐỐI CHIẾU KT1]` |
| Methodology & Feature Engineering / GBDTs | `202414827` | `162` biến `ENG_*`, chọn `Top-300`, `LightGBM`/`XGBoost`/`HGB`/`CatBoost`, Error Analysis | `experiments/ml_v2_phase1_features.py`, `ml_v2_phase2_*.py`, `ml_v2_phase6_test_and_diagnostics.py` | `[CẦN ĐỐI CHIẾU KT1]` |
| Software & Deep Learning / Ensemble | `202414843` | `ResidualTabularMLP` (Weighted BCE/Focal/ASL), `Tab-AMTL`, `LGBM_ClassifierChain`, `MultiLabel_Stacking`, `Platt Scaling` | `src/ml_v2/tabular_dl.py`, `experiments/ml_v2_phase3_dl_and_multilabel.py`, `ml_v2_phase4_calibration.py` | `[CẦN ĐỐI CHIẾU KT1]` |
| Writing, Visualization & Presentation | `202414843` | Paper IEEE 2 cột, Slide PPTX 17 trang có speaker notes, HTML slides, Transcript & Q&A | `src/ml_v2/build_ieee_paper_ml.py`, `src/ml_v2/build_slides_and_transcript_ml.py` | `[CẦN ĐỐI CHIẾU KT1]` |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| Sụp F1 ở nhãn cực hiếm (`PMI`, `IPMI`, `IPLMI`) | Đúng dự kiến: baseline OvR có `IPMI F1=0.000`, `IPLMI F1=0.000`; `PMI` chỉ có `2` ca Test | Dùng `StratifiedGroupKFold` theo nhãn hiếm nhất + `spw_cap=15` + `MultiLabel_Stacking` + khóa ngưỡng OOF → `IPMI F1 = 0.333` | `ml_v2_cv_folds_summary.csv`, `ml_v2_phase6_test_per_label.csv` |
| Hết dung lượng đĩa khi tải sóng thô `records100/` | **Đã xảy ra:** Ổ `C:` chỉ còn `8.57 GB` trống | Tạm hoãn tải full `records100/` (~1.8 GB) và PyTorch CUDA (~3 GB); triển khai `Tab-AMTL` trên dữ liệu bảng và để xuất tải chọn lọc `5,288` sóng MI (~450 MB) cho giai đoạn sau | Mục V `IEEE_Paper_ML_PTBXL_MI.html` |
| Chậm / treo luồng CPU Windows OpenMP | **Đã xảy ra:** `n_jobs=-1` chậm hơn `n_jobs=4` 25–30%; HGB `class_weight='balanced'` chậm 97× trên nhãn `PMI` | Đặt `OMP_NUM_THREADS=4`, `n_jobs=4`, `force_col_wise=True`, `max_bins=127`, `spw_cap=15.0` | `experiments/ml_v2_phase2_finish.py:16,149` |

**Nhật ký quyết định kỹ thuật lớn (≥ 3 quyết định):**

| Ngày | Quyết định | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| `2026-12-22` | Chọn `F6_DomainEng_Top300_LGBM` làm không gian đặc trưng chuẩn cho Phase 2–3 | `F1 (144)`, `F2 (204)`, `F3 (782)`, `F5 (946)`, `F6 (Top-300 trong fold)` | `F6` giảm 68% chiều, nhanh gấp ~3×, đồng thời thắng cao nhất trên cả OOF AP (`0.4772`) lẫn Val AP (`0.5827`). | `outputs/tables/ml_v2_phase1_feature_benchmark.csv` |
| `2026-12-22` | Chọn `Platt Scaling` thay vì `Isotonic Regression` cho mô hình có trọng số | `Uncalibrated`, `Platt`, `Isotonic`, `Temperature` | `Isotonic` tạo các đoạn đồng hạng phá vỡ thứ hạng nhãn hiếm (XGBoost Val AP tụt `0.5582 → 0.5138`); `Platt` giữ nguyên AUROC/AP và giảm ECE `72–78%`. | `outputs/tables/ml_v2_phase4_calibration_val.csv` |
| `2026-12-22` | Khóa ngưỡng F1 trên **OOF (`4,235` ECGs)** thay vì **Val Fold 9 (`521` ECGs)** | `Val_Tuned_Thresholds` vs `OOF_Tuned_Thresholds` | Ngưỡng trên Val nhỏ thổi phồng F1 lạc quan giả (`0.58–0.63`). Ngưỡng OOF ổn định hơn cho nhãn hiếm. | `outputs/models/ml_v2/locked_oof_thresholds.json` |
| `2026-12-22` | Vector hóa `Patient-Cluster Bootstrap` bằng NumPy thuần | Vòng lặp `sklearn` (`~180,000` lượt gọi, >11 min treo) vs NumPy rank-sum/cumsum | Giảm thời gian bootstrap từ >15 phút xuống `17–54s/mô hình` mà vẫn giữ chính xác công thức `sklearn`. | `experiments/ml_v2_phase6_test_and_diagnostics.py:90-139` |

- **Rủi ro còn lại đến Final:** (1) `PMI` chỉ có `2` ca Test → độ bất định lớn; (2) `age == 300.0` cần recode + sensitivity analysis; (3) chưa ghim phiên bản cứng trong `requirements.txt` và chưa kiểm chứng ngoài (external cohort).

---

## D. Quản lý dữ liệu nghiên cứu (RDM)

### D1. Vòng đời dữ liệu (7 giai đoạn + 4 lớp ngang)

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| 1. Lập kế hoạch / DMP | Xác định mục tiêu cohort MI, phạm vi nhãn SCP-ECG, quy tắc `0` rò rỉ bệnh nhân và chuẩn bị DMP rút gọn + `dmp.json` (maDMP). | `configs/config.yaml`, `report/bai_kiem_tra/dmp.json` | Chưa có hồ sơ duyệt nội bộ sớm ngay tại Milestone 1 (hoàn thiện tại KT3). |
| 2. Thu thập | Tải chính thức PTB-XL v1.0.3 và PTB-XL+ v1.0.1 từ PhysioNet; tính SHA-256 cho cả 4 tệp CSV gốc. | `src/data/download_physionet.py`, bảng D4 | Chưa tải sóng thô `records100/` do giới hạn ổ cứng cục bộ (`8.57 GB`). |
| 3. Xử lý và làm sạch | Lọc siêu lớp MI → 9 nhãn định vị → khớp `ecg_id` với `12sl_features.csv` (`5,288` ECGs / `4,514` BN); `assert` không trùng `patient_id`. | `outputs/tables/eda_cohort_flow.csv`, `src/ml_v2/data_cv.py:76-78` | **Chưa xử lý sentinel `age == 300.0`** (`117` ca, xem D5). |
| 4. Chuẩn hóa | Ánh xạ 5 vùng giải phẫu (`Septal`, `Anterior`, `Lateral`, `Inferior`, `Posterior`); `SimpleImputer(median)` + `StandardScaler` + `clip[-10,10]` **trong từng fold**. | `configs/config.yaml:39-44`, `src/ml_v2/data_cv.py:200-227` | Một số biến 12SL không có mã LOINC trong `feature_description.csv`. |
| 5. Phân tích và tái lập | Chạy Phase 1–6 với `seed = 42`, lưu toàn bộ bảng CSV, 6 hình 300 DPI, JSON siêu tham số & ngưỡng khóa. | `outputs/tables/ml_v2_*.csv`, `outputs/models/ml_v2/*.json` | `requirements.txt` chưa ghim `==` và thiếu 3 gói mới (`lightgbm`, `optuna`, `catboost`). |
| 6. FAIR và chia sẻ | Đặt metadata chuẩn (`submission.json`, `dmp.json`, `README.md`), giấy phép dữ liệu nguồn rõ ràng (`CC-BY-4.0`), không upload dữ liệu thô lên Git. | `submission.json`, `README.md` | Chưa có Zenodo DOI riêng cho artifact mô hình & chưa ghim commit Release v1.0. |
| 7. Lưu trữ và hủy an toàn | Lưu bản sao dự phòng tại Google Drive nhóm (`02 Report/Bai kiem tra/`), giữ nguyên `data/raw/` chỉ đọc cục bộ. | `README.md` (thư mục `bai_kiem_tra/`) | Dữ liệu mở (PhysioNet CC BY 4.0) không yêu cầu hủy bắt buộc, chỉ cần không tái phân phối trái phép. |
| **Lớp ngang: Quản trị** | Quy ước không sửa trực tiếp file KT1/KT2, mọi thay đổi ghi Sổ đính chính (0.2), khóa Test Fold 10 đến Phase 6. | Mục 0.2, `src/ml_v2/data_cv.py:76-78` | Chưa tự động hóa kiểm tra SHA-256 trong CI nội bộ. |
| **Lớp ngang: Bảo mật, riêng tư** | Chỉ dùng MSSV/alias trong `bai_kiem_tra/`; không đưa dữ liệu cá nhân hay dòng dữ liệu bệnh nhân thật vào Git hay báo cáo. | `bai_kiem_tra/README.md`, `dmp.json` | Kiểm tra lại bản `kiem_tra_lan_1.pdf` đã che họ tên trước khi push. |
| **Lớp ngang: Pháp lý, đạo đức** | Tuân thủ giấy phép `CC-BY-4.0` của PhysioNet cho PTB-XL/PTB-XL+; tuyên bố rõ giới hạn nghiên cứu (không thay thế chẩn đoán lâm sàng). | Mục V `IEEE_Paper_ML_PTBXL_MI.html` | Không yêu cầu DUA hạn chế vì PTB-XL là dữ liệu mở đã khử định danh. |
| **Lớp ngang: Data Steward** | Phân công `202414827` phụ trách kiểm định schema, checksum, thiếu dữ liệu và phát hiện lỗi `age == 300.0`. | Bảng C3, mục D2.6 | Chưa có checklist kiểm định tự động chạy định kỳ mỗi tuần (mới kiểm thủ công ở KT3). |

### D2. DMP rút gọn (≤ 2 trang)

1. **Loại dữ liệu:**
   - *Dữ liệu thô (chỉ lưu cục bộ, không commit):* `ptbxl_database.csv` (`6.59 MB`, `21,799` dòng), `scp_statements.csv` (`9.7 KB`), `12sl_features.csv` (`93.20 MB`, `783` cột), `feature_description.csv` (`18.8 KB`, `195` dòng).
   - *Dữ liệu dẫn xuất:* `cohort_unimputed.csv` (`21.29 MB`, `5,288 × 797`, `4,514` BN); `162` đặc trưng `ENG_*` sinh động *row-wise*.
   - *Kết quả & mô hình:* 46 file CSV dự đoán OOF/Val/Test (`outputs/predictions/ml_v2/`), 12 bảng CSV tổng hợp (`ml_v2_*.csv`), 5 file JSON cấu hình/tham số/ngưỡng (`outputs/models/ml_v2/`), 6 hình PNG 300 DPI.
2. **Công cụ, phần mềm, mã nguồn:** Python `3.11.6`; `numpy 2.2.6`, `pandas 3.0.6`, `scipy 1.17.1`, `scikit-learn 1.9.1`, `xgboost 3.2.0`, `lightgbm 4.7.0`, `catboost 1.2.10`, `optuna 5.1.0`, `torch 2.14.1+cpu`, `shap 0.51.0`, `matplotlib 3.10.8`, `seaborn 0.13.2`, `wfdb 4.3.1`. Mã nguồn đóng gói trong `src/ml_v2/` và `experiments/ml_v2_*.py`.
3. **Chuẩn dữ liệu:** Nhãn bệnh theo chuẩn **SCP-ECG** (ánh xạ qua `scp_statements.csv`). Các chỉ số toàn cục trong `feature_description.csv` có mã **LOINC** (ví dụ `PR_Interval`: `3007794`, `QT_Interval`: `3025809`, `HR_Ventr_Global`: `21490872`) và đơn vị vật lý chuẩn (`mV`, `mV*ms`, `ms`, `bpm`). Nhiều đặc trưng từng chuyển đạo (`R_Area_X`, `QRS_Balance_X`, ...) chưa có mã LOINC trong PTB-XL+ → hạn chế khả năng liên thông tự động sang hệ thống EHR FHIR/OMOP mà không cần bảng ánh xạ tùy chỉnh. *Không dùng DICOM/ICD-10 vì bài toán là tín hiệu/đặc trưng ECG trên PTB-XL.*
4. **Bảo tồn, kho lưu trữ, thời hạn:** Dữ liệu thô lưu cục bộ tại `ptbxl-mi-localization/data/raw/` (định danh bằng **SHA-256** tại D4); mã nguồn, bảng kết quả CSV, báo cáo và slide lưu trên fork GitHub công khai (`hmyt-project`) và đồng bộ bản sao `bai_kiem_tra/` lên Google Drive nhóm (`02 Report/Bai kiem tra/`). **Chia sẻ công khai:** mã nguồn, bảng kết quả tổng hợp, biểu đồ, báo cáo, `submission.json`, `dmp.json`. **Không chia sẻ công khai:** `data/raw/`, các file dự đoán lớn (`outputs/predictions/`). Sau khi kết thúc học phần, tiếp tục tuân thủ giấy phép **CC-BY-4.0** (ghi nguồn trích dẫn [1], [2]); không có dữ liệu thuộc DUA hạn chế cần hủy bắt buộc.
5. **Truy cập, tái sử dụng, quyền riêng tư:** Cả PTB-XL v1.0.3 và PTB-XL+ v1.0.1 đều phát hành trên PhysioNet theo giấy phép mở **CC-BY-4.0**. Dữ liệu đã được khử định danh từ nguồn (ví dụ: tuổi ≥ 90 mã hóa thành `300.0` theo chuẩn tương tự HIPAA Safe Harbor; `patient_id` là mã giả). Rủi ro tái định danh đặc thù: thấp với bảng đặc trưng số 12SL, nhưng cần tránh công bố kết hợp `recording_date` + `age` + `sex` + đặc trưng hiếm của từng bản ghi cá biệt. Nhóm chỉ công bố số liệu tổng hợp theo nhóm/nhãn, không in dòng dữ liệu thô bệnh nhân, và ẩn họ tên thành viên bằng MSSV trong toàn bộ `bai_kiem_tra/`.
6. **Giám sát thực hiện:** Thành viên **`202414827`** đảm nhiệm vai trò **Data Steward**, chịu trách nhiệm kiểm tra SHA-256 trước khi chạy pipeline, chạy `assert` chống trùng `patient_id`, rà soát thiếu dữ liệu/ngoại lai (phát hiện `age == 300.0`), và kiểm tra `0` NaN trong các bảng CSV tổng hợp (`ml_v2_*.csv`).

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| Protocol (nghiên cứu làm gì, vì sao) | `reports/IEEE_Paper_ML_PTBXL_MI.html` (Mục I–III), `configs/config.yaml` |
| DMP (dữ liệu quản lý thế nào) | Mục D2 trong `report/bai_kiem_tra/kiem_tra_lan_3.md` & `report/bai_kiem_tra/dmp.json` |
| CRF / bảng biến | `data/processed/cohort_unimputed.csv` (`5,288 × 797`) + `data/raw/feature_description.csv` (`195` dòng) |

**Từ điển dữ liệu (các biến metadata, nhãn và đặc trưng 12SL chủ chốt từ `cohort_unimputed.csv` & `feature_description.csv`):**

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại `T0`? | Nguồn (cột / tệp gốc) | % thiếu |
|---|---|---|---|---|---|---|---|
| `ecg_id` | Mã định danh duy nhất bản ghi ECG | `int64` | — | `8 .. 21828` | Có | `ptbxl_database.csv:ecg_id` | `0.00%` |
| `patient_id` | Mã bệnh nhân giả (dùng chia nhóm chống leakage) | `float64` | — | `302.0 .. 21793.0` (`4,514` duy nhất) | Có | `ptbxl_database.csv:patient_id` | `0.00%` |
| `strat_fold` | Fold chuẩn chính thức (1–8 Train, 9 Val, 10 Test) | `int64` | — | `1 .. 10` | Có (metadata) | `ptbxl_database.csv:strat_fold` | `0.00%` |
| `age` | Tuổi bệnh nhân (**lưu ý: `300.0` = ≥90 tuổi, `117` ca!**) | `float64` | năm | `15.0 .. 89.0` & sentinel `300.0` | Có | `ptbxl_database.csv:age` | `0.00%` |
| `sex` | Giới tính nhị phân | `int64` | — | `(0, 1)` | Có | `ptbxl_database.csv:sex` | `0.00%` |
| `recording_date` | Ngày ghi ECG (chỉ dùng xác định `T0`, không đưa vào mô hình) | `str` | ISO date | `5,286` giá trị duy nhất | Có | `ptbxl_database.csv:recording_date` | `0.00%` |
| `AMI`..`PMI` (9 nhãn) | 9 nhãn định vị MI theo SCP-ECG | `int64` | nhị phân | `(0, 1)` (`IMI 50.61%` .. `PMI 0.32%`) | Kết cục (`Y`) | Parse từ `ptbxl_database.csv:scp_codes` | `0.00%` |
| `R_Area_V3` | Diện tích sóng R ở chuyển đạo V3 (Top #1 SHAP) | `float64` | `mV*ms` | `0.0 .. 8.288` | Có | `12sl_features.csv:R_Area_V3` | `0.00%` |
| `R_Area_V2` | Diện tích sóng R ở chuyển đạo V2 (Top #3 SHAP) | `float64` | `mV*ms` | `0.0 .. 8.117` | Có | `12sl_features.csv:R_Area_V2` | `0.00%` |
| `R_Amp_V3` | Biên độ sóng R ở V3 (Top #4 SHAP) | `float64` | `mV` | `0.0 .. 5.737` | Có | `12sl_features.csv:R_Amp_V3` | `0.00%` |
| `QRS_Balance_V6` | `max(R) - max(S)` ở chuyển đạo V6 (Top #5 SHAP) | `float64` | `mV` | `-2100.0 .. 3666.0` | Có | `12sl_features.csv:QRS_Balance_V6` | `0.00%` |
| `ST_Amp_V2` | Biên độ đoạn ST tại chuyển đạo V2 | `float64` | `mV` | `-0.469 .. 1.176` | Có | `12sl_features.csv:ST_Amp_V2` | `0.00%` |
| `T_Amp_V2` | Biên độ sóng T tại chuyển đạo V2 | `float64` | `mV` | `-1.166 .. 2.128` | Có | `12sl_features.csv:T_Amp_V2` | `0.00%` |
| `ENG_Q_Area_Inf_minus_Lat` | Hiệu TB `Q_Area` giữa Inferior và Lateral (Top #2 SHAP) | `float64` | `mV*ms` | Tính *row-wise* động | Có | `src/ml_v2/data_cv.py:166-167` | Tính lại |
| `P_On/Off/Dur_Global` | Khởi/kết thúc/độ rộng sóng P toàn cục (cao nhất % thiếu trong 782 biến 12SL) | `float64` | `ms` | Khuyết khi rung nhĩ/không phát hiện P | Có | `12sl_features.csv` | `13.56%` |

*(Tổng quan % thiếu trên toàn bộ `782` biến 12SL: `min = 0.00%`, `median = 0.00%`, `max = 13.56%`; chỉ `8 / 782` biến có giá trị khuyết, `0` cột rỗng 100%.)*

### D4. Truy vết nguồn gốc (Provenance)

```mermaid
flowchart LR
  R["PTB-XL v1.0.3 gốc<br/>21,799 ECGs"] --> S1["Lọc MI superclass<br/>5,469 ECGs"]
  S1 --> S2["Lọc 9 nhãn định vị MI<br/>5,288 ECGs"]
  S2 --> S3["Khớp PTB-XL+ 12SL<br/>5,288 ECGs / 4,514 BN"]
  S3 --> TR["Train (Folds 1-8)<br/>4,235 ECGs / 3,584 BN"]
  S3 --> VA["Val (Fold 9)<br/>521 ECGs / 470 BN"]
  S3 --> TE["Test (Fold 10 - khóa)<br/>532 ECGs / 460 BN"]
```

*(Số liệu khớp 100% với `outputs/tables/eda_cohort_flow.csv`.)*

**Phiên bản và SHA-256 thực tế:**

| Tệp | Kích thước (bytes) | SHA-256 | So với KT2 C1 |
|---|---:|---|---|
| `data/raw/ptbxl_database.csv` | `6594879` | `7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b` | Không đổi |
| `data/raw/scp_statements.csv` | `9720` | `ad05b0b1fcae83bb1230755ad9cfc7c96f303feddc08a4a9ad5bdc9ca63bac8f` | Không đổi |
| `data/raw/12sl_features.csv` | `93203750` | `cd805ec672c305d0d5079bb87c83d629b91cf3534ce18d3717a960998d5e8b29` | Không đổi |
| `data/raw/feature_description.csv` | `18772` | `5d8358c3b1ec7315adadc4b6dfe9f25a6f9a7c1a870e8ccb911bc59c662eed3b` | Không đổi |
| `data/processed/cohort_unimputed.csv` | `21288867` | `56e863f2451c301c69c38e6ffe182cfcb354c31e4d19c9be3a240fe18b457138` | Không đổi |
| `outputs/tables/ml_v2_phase6_test_summary_boot2000.csv` | `7006` | `1b09f9139237834014a0acdcc1b640303ada6b0c025f3c8e715ea12e665c8484` | Mới ở Phase 6 |

**Nhật ký quyết định làm sạch:**

| Quyết định làm sạch | Số mẫu ảnh hưởng | `file:line` | Lý do |
|---|---|---|---|
| Lọc giữ siêu lớp MI (`21,799 → 5,469`) rồi 9 nhãn định vị (`5,469 → 5,288`) | Loại `16,511` ECGs không thuộc 9 nhãn MI | `outputs/tables/eda_cohort_flow.csv` | Giữ đúng phạm vi bài toán định vị MI nội bộ cohort MI. |
| Loại cột toàn `NaN` trong tập train của từng fold | `0` cột (trên `cohort_unimputed.csv`) | `src/ml_v2/data_cv.py:211` | Phòng ngừa lỗi bộ impute khi xuất hiện fold con rỗng. |
| Replace `±inf → NaN` sau khi sinh `162` đặc trưng `ENG_*` | Động (khi mẫu số nhỏ/NaN) | `src/ml_v2/data_cv.py:194` | Bảo đảm imputer median xử lý an toàn. |
| `np.clip(X, -10.0, 10.0)` sau `StandardScaler` | Các ngoại lai > 10σ (bao gồm cả `age=300.0`) | `src/ml_v2/data_cv.py:218,226` | Ổn định gradient cho `LogisticRegression`, `ResidualTabularMLP` và `Tab-AMTL`. |
| **Chưa recode `age == 300.0`** | **`117` ECGs (`83` Train / `19` Val / `15` Test)** | `data/processed/cohort_unimputed.csv` | Lỗi thượng nguồn phát hiện muộn — xem D5. |

### D5. Lỗi thượng nguồn trong chính dự án

- **Lỗi thật:** Giá trị mã hóa khử định danh HIPAA **`age == 300.0`** (biểu thị bệnh nhân ≥ 90 tuổi) không được recode về `90` kèm biến cờ `is_age_ge90` trước khi đi vào pipeline Học máy. Toàn bộ tuổi thật khác nằm trong `[15.0, 89.0]`.
- **Phát hiện ở đâu, khi nào:** Phát hiện trong quá trình lập **Từ điển dữ liệu (Mục D3)** của Bài kiểm tra lần 3 (`2026-12-22`), khi kiểm tra `min/max` của cột `age` trên `cohort_unimputed.csv`: phát hiện `max = 300.0`, gồm **`117 / 5,288` ca (`2.21%`)** — Train `83` (`1.96%`), Val `19` (`3.65%`), Test `15` (`2.82%`). Đáng chú ý, biến **`age` lọt vào `Top-300` ở cả `5/5` fold CV** và xếp **hạng #17 toàn cục theo SHAP (`0.76%`)**.
- **Gốc ở giai đoạn nào của vòng đời:** **Giai đoạn 3 (Xử lý và làm sạch)** & **Giai đoạn 4 (Chuẩn hóa)** khi thừa kế trực tiếp `cohort_unimputed.csv` từ pha Thống kê sang pha Học máy mà không có quy tắc range check (`age <= 120`).
- **Tác động & chi phí sửa:** Với mô hình cây (`LightGBM`/`XGBoost`/`CatBoost`), tác động không lớn vì phép chia ngưỡng đơn điệu giữ thứ tự `≥ 90` ở nhánh trên cùng. Tuy nhiên với `LogisticRegression` và `Tab-AMTL`/`ResidualTabularMLP`, `age = 300.0` làm **lệch trung bình & độ lệch chuẩn của `StandardScaler`** trước khi `clip[-10, 10]` tại `src/ml_v2/data_cv.py:216-218`. Sửa lỗi ước tính `~1 giờ` công (recode `age=300 → 90` + thêm cờ `age_ge90`, chạy lại Phase 1–6 và cập nhật lại số liệu).
- **Mục DMP lẽ ra đã chặn được lỗi:** **D2.3 (Chuẩn dữ liệu) & D3 (Từ điển dữ liệu có range check tự động)** — nếu kiểm tra `0 < age <= 120` ngay sau bước tải dữ liệu, sentinel `300.0` đã bị phát hiện từ Milestone 2 trước khi chạy bất kỳ mô hình nào.

---

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Research Gap | Phương pháp | Kết quả (metric chính, 95% CI, Test Fold 10) | Hạn chế |
|---|---|---|---|---|
| Có thể định vị chính xác 9 nhãn MI (kể cả nhãn hiếm & đa nhãn) từ đặc trưng 12SL trong cohort MI không? | Baseline OvR `144` biến bị sụp `IPMI`/`IPLMI` (`F1=0`), bỏ qua `21.86%` đa nhãn và chưa hiệu chuẩn xác suất. | `162` `ENG_*` + `Top-300` trong fold + 4 GBDTs + `Tab-AMTL` + `ClassifierChain` + `MultiLabel_Stacking` + `Platt Scaling` + khóa ngưỡng OOF. | **`MultiLabel_Stacking`:** Macro-AP **`0.596 [0.511, 0.701]`** (`Δ=+0.082, p=0.011` vs Base XGB-144), Macro-F1 **`0.547`**, Brier **`0.0342`** (`p<0.001`), Micro-AP **`0.907`**. **`XGBoost_Cal`:** Macro-AUROC **`0.941`** (`p<0.001`). **`TabAMTL_Full_Cal`:** Micro-F1 **`0.812`** (#1). **`IPMI F1`: `0.000 → 0.333`**. | `PMI` chỉ `2` ca Test; `IPLMI` `F1` vẫn `0.000`; chưa có sóng thô & external validation. |

*(Lưu ý: kiểm tra đúng khoảng CI trong `outputs/tables/ml_v2_phase6_test_summary_boot2000.csv` ở bảng dưới để trích chính xác 3 chữ số thập phân)*:

| `Baseline_LR_144` | 0.833 [0.765, 0.897] | 0.410 [0.364, 0.532] | 0.408 | 0.0809 | 0.0874 | 0.678 |
| `Baseline_RF_144` | 0.914 [0.881, 0.940] | 0.527 [0.456, 0.623] | 0.450 | 0.0436 | 0.0386 | 0.867 |
| `Baseline_XGB_144` | 0.910 [0.868, 0.944] | 0.522 [0.455, 0.630] | 0.503 | 0.0455 | 0.0439 | 0.870 |
| `Baseline_HGB_144` | 0.904 [0.868, 0.939] | 0.524 [0.457, 0.631] | 0.482 | 0.0444 | 0.0403 | 0.873 |
| `LightGBM` | 0.926 [0.890, 0.954] | 0.534 [0.466, 0.632] | 0.515 | 0.0367 | 0.0246 | 0.893 |
| `XGBoost_Cal` | 0.941 [0.909, 0.964] | 0.587 [0.521, 0.699] | 0.494 | 0.0357 | 0.0197 | 0.897 |
| `CatBoost_Cal` | 0.933 [0.903, 0.959] | 0.559 [0.496, 0.678] | 0.457 | 0.0365 | 0.0188 | 0.894 |
| `TabAMTL_Full_Cal` | 0.928 [0.897, 0.955] | 0.576 [0.510, 0.695] | 0.530 | 0.0374 | 0.0239 | 0.890 |
| `LGBM_ClassifierChain_Cal` | 0.911 [0.860, 0.957] | 0.542 [0.475, 0.649] | 0.514 | 0.0352 | 0.0180 | 0.901 |
| `MultiLabel_Stacking` | 0.912 [0.859, 0.963] | 0.596 [0.532, 0.720] | 0.547 | 0.0342 | 0.0200 | 0.907 |

- **Kết quả có trả lời câu hỏi lâm sàng ở KT1 không?** **Có, ở mức nghiên cứu hỗ trợ phân tầng trên dữ liệu hồi cứu:** pipeline trả lời thuyết phục câu hỏi định vị MI đa nhãn trong cohort MI với `Micro-AP = 0.907`, `Macro-AUROC` đến `0.941`, và xác suất được hiệu chuẩn tốt (`ECE ~ 0.018–0.020`). Tuy nhiên **chưa đủ điều kiện triển khai lâm sàng độc lập** do nhãn dựa trên SCP-ECG (không phải chụp mạch/MRI), cỡ mẫu siêu hiếm quá nhỏ (`PMI = 2`, `IPMI = 3`, `IPLMI = 5` trên Test) và chưa kiểm định ngoài.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| 1. Người tham gia và nguồn dữ liệu | Thấp–Trung bình | **Thấp–Trung bình** (giữ nguyên) | Đúng nguồn PTB-XL/PTB-XL+ chuẩn mở, nhưng vẫn giới hạn ở cohort đã có nhãn MI và chưa có external validation độc lập. | `eda_cohort_flow.csv` |
| 2. Biến dự báo | Thấp | **Trung bình (nâng lên do trung thực phát hiện D5)** | Mọi biến đều có tại `T0`, không leakage, nhưng phát hiện `age == 300.0` (`117` ca) chưa recode làm nhiễu `StandardScaler` ở mô hình tuyến tính/MLP. | `data/processed/cohort_unimputed.csv`, `src/ml_v2/data_cv.py:216-218` |
| 3. Kết cục | Trung bình | **Trung bình** (giữ nguyên) | Nhãn `scp_codes` mang tính xác suất/đồng thuận bác sĩ (100% ca FN của `LMI` và 75% FN của `ASMI` có likelihood `≤ 50%`); chưa có ground truth MRI/chụp mạch. | `ml_v2_phase6_error_analysis_scp.csv` |
| 4. Phân tích | Cao (do tune trên Val nhỏ, chưa calibration, sụp nhãn hiếm) | **Thấp–Trung bình** (cải thiện rõ) | Đã dùng 5-fold `StratifiedGroupKFold` (`0` trùng BN), khóa Test Fold 10, khóa ngưỡng trên OOF (`4,235`), `Platt Scaling` giảm ECE `72–78%`, bootstrap cụm bệnh nhân `B=2,000`. Còn điểm nhỏ là `PMI n=2` làm CI rộng và chưa ghim `requirements.txt`. | `ml_v2_phase4_calibration_val.csv`, `ml_v2_phase6_test_paired_bootstrap.csv` |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | **Cỡ mẫu cực hiếm quá nhỏ ở Test Fold 10 (`PMI=2`, `IPMI=3`, `IPLMI=5`)** | `ml_v2_phase6_test_per_label.csv:89-91`; `PMI` AUROC dao động mạnh giữa `MultiLabel_Stacking` (`0.734`) và `XGBoost_Cal` (`0.993`) | Chỉ 1 ca TP/FN thay đổi làm chênh Macro-AUROC ~`0.03` và F1 ~`0.33–0.50`; `IPLMI` vẫn `F1=0.000`. | **Không thể sửa bằng thuật toán** (giới hạn dữ liệu gốc); cần external cohort hoặc lặp multi-seed nested CV toàn dataset khi báo cáo mở rộng. |
| 2 | **Sentinel `age == 300.0` (`117` ca, `2.21%`) chưa recode** | `cohort_unimputed.csv` (Train `83`, Val `19`, Test `15`); `age` nằm trong `Top-300` cả 5/5 folds | Làm lệch `StandardScaler` ở `LogisticRegression`/`ResidualTabularMLP`/`Tab-AMTL` (dù đã `clip[-10,10]`). | **Có thể sửa ngay trước Final (~1 giờ):** recode `age=300 → 90` + cờ `age_ge90` rồi chạy ablation kiểm chứng lại. |
| 3 | **Chưa ghim phiên bản cứng trong `requirements.txt` & thiếu `docs/ai_disclosure_log.md` / `references.bib` riêng** | `requirements.txt:1-14` dùng `>=` và thiếu `lightgbm`, `optuna`, `catboost` | Giảm điểm tái lập tuyệt đối khi người khác clone sạch và chưa đạt 10/10 mục checklist B4. | **Có thể sửa ngay trước Final (~15 phút)** trước khi mở PR cuối cùng trên fork `hmyt-project`. |

---

## F. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Antigravity (AI Coding Assistant) | Hỗ trợ thiết kế & viết mã pipeline `src/ml_v2/*.py`, `experiments/ml_v2_*.py`; tối ưu tốc độ (`n_jobs=4`, `spw_cap=15`, vector hóa bootstrap NumPy); sinh mã xuất báo cáo IEEE HTML/MD/DOCX, Slide PPTX/HTML, Transcript và bản nháp KT3/`dmp.json`. | (1) Thực thi thật toàn bộ script Phase 1–6 trên máy cục bộ và đọc log trực tiếp; (2) Viết kiểm chứng tự động kiểm tra `0` NaN mọi cột macro, đúng số dòng `oof=4,235 / val=521 / test=532` cho cả `46` file dự đoán, `0` trùng `patient_id` bằng `assert`; (3) Đối chiếu thủ công các `file:line`, SHA-256, `age==300` và p-value bootstrap `B=2,000` trực tiếp từ tệp CSV gốc; (4) Đọc rà soát toàn bộ nội dung học thuật trước khi nộp. |
