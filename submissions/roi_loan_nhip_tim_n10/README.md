# Định vị Nhồi máu Cơ tim Đa nhãn Đuôi dài trên PTB-XL (Machine Learning Submission)

- **Mã đề tài (`topic_slug`):** `roi_loan_nhip_tim` (Topic ID `1.2` — trọng tâm định vị MI 9 nhãn PTB-XL)
- **Nhóm (`group_code`):** `n10` (`N10`)
- **Thành viên (MSSV):** `202414827`, `202414843` — Đại học Bách khoa Hà Nội (HUST)
- **Kho Google Drive đầy đủ:** https://drive.google.com/drive/folders/1gUlWfWQ-kTITgCRg2RwljfJMTkGcMhNJ *(chứa toàn bộ 22 PDF tài liệu tham khảo, bản PPTX cuối `14.2 MB`, `Poster.pdf`, dữ liệu raw/processed `12sl_features.csv` `88.9 MB`, `cohort_unimputed.csv` `20.3 MB`, code và 3 bài kiểm tra)*
- **Pull Request:** https://github.com/fossbk-spec/hmyt-project/pull/26
- **Bộ dữ liệu:** PTB-XL v1.0.3 + PTB-XL+ 12SL v1.0.1 (`5,288` ECGs / `4,514` bệnh nhân MI, `0` trùng `patient_id` giữa các split; các file `> 10 MB` như PPTX `14.2 MB` và CSV thô/đã xử lý được lưu trữ trên Google Drive để tuân thủ giới hạn `10 MB`/file của CI GitHub).

## 1. Tóm tắt Phương pháp
- **Kiểm chứng chống rò rỉ:** 5-fold `StratifiedGroupKFold` trên Folds 1–8 (phân tầng theo nhãn hiếm nhất: `PMI` `3/3/2/3/2`, `IPMI` `5/5/5/6/5`, `IPLMI` `9/8/8/8/8`). Test Fold 10 (`532` ECGs / `460` bệnh nhân) được khóa hoàn toàn đến Phase 6.
- **Phase 1 — Đặc trưng:** Bổ sung `162` đặc trưng ECG giải phẫu *row-wise* (`ENG_*`) + chọn lọc `Top-300` trong từng fold (`F6_DomainEng_Top300_LGBM`).
- **Phase 2 — GBDTs:** `LightGBM`, `XGBoost`, `HistGradientBoosting`, `CatBoost` (với `spw_cap` chống bất ổn trọng số nhãn cực hiếm).
- **Phase 3 — Tabular DL & Multi-Label:** So sánh `Weighted BCE` / `Focal` / `ASL` trên `ResidualTabularMLP`; mạng đa nhiệm nhận thức giải phẫu **`Tab-AMTL`** (9 nhãn MI + 5 vùng giải phẫu + consistency MSE); `LGBM_ClassifierChain` (inner 2-fold `GroupKFold`); và **`MultiLabel_Stacking`** (không gian logit `9 × 6 = 54` features).
- **Phase 4 — Hiệu chuẩn & Ngưỡng:** `Platt Scaling` (giảm ECE `72–78%` cho `CatBoost`/`TabAMTL_Full`), đối chứng `Isotonic Regression` & `Temperature Scaling`; khóa ngưỡng F1 trên OOF (`4,235` ECGs).

## 2. Kết quả Cuối cùng trên Test Fold 10 (`B = 2,000` Patient-Cluster Bootstrap)

| Model | Macro-AUROC [95% CI] | Macro-AP [95% CI] | Macro-F1 | Brier | ECE | Micro-AP | Micro-F1 |
|---|---|---|---:|---:|---:|---:|---:|
| Baseline_LR_144 | 0.833 [0.765, 0.897] | 0.410 [0.364, 0.532] | 0.408 | 0.0809 | 0.0874 | 0.678 | 0.703 |
| Baseline_RF_144 | 0.914 [0.881, 0.940] | 0.527 [0.456, 0.623] | 0.450 | 0.0436 | 0.0386 | 0.867 | 0.762 |
| Baseline_XGB_144 | 0.910 [0.868, 0.944] | 0.522 [0.455, 0.630] | 0.503 | 0.0455 | 0.0439 | 0.870 | 0.793 |
| Baseline_HGB_144 | 0.904 [0.868, 0.939] | 0.524 [0.457, 0.631] | 0.482 | 0.0444 | 0.0403 | 0.873 | 0.785 |
| LightGBM | 0.926 [0.890, 0.954] | 0.534 [0.466, 0.632] | 0.515 | 0.0367 | 0.0246 | 0.893 | 0.798 |
| XGBoost_Cal | 0.941 [0.909, 0.964] | 0.587 [0.521, 0.699] | 0.494 | 0.0357 | 0.0197 | 0.897 | 0.804 |
| CatBoost_Cal | 0.933 [0.903, 0.959] | 0.559 [0.496, 0.678] | 0.457 | 0.0365 | 0.0188 | 0.894 | 0.801 |
| TabAMTL_Full_Cal | 0.928 [0.897, 0.955] | 0.576 [0.510, 0.695] | 0.530 | 0.0374 | 0.0239 | 0.890 | 0.812 |
| LGBM_ClassifierChain_Cal | 0.911 [0.860, 0.957] | 0.542 [0.475, 0.649] | 0.514 | 0.0352 | 0.0180 | 0.901 | 0.807 |
| MultiLabel_Stacking | 0.912 [0.859, 0.963] | 0.596 [0.532, 0.720] | 0.547 | 0.0342 | 0.0200 | 0.907 | 0.809 |

- **Khôi phục nhãn cực hiếm:** `IPMI` (`n = 3`) phục hồi từ `F1 = 0.000` → **`0.333`** (`MultiLabel_Stacking`, AUROC `0.989`).
- **SHAP toàn cục:** `78` biến `ENG_*` (`26.0%` số biến Top-300) đóng góp **`28.01%`** tổng `|SHAP|`.

## 3. Cấu trúc Thư mục Nộp bài (đồng bộ từ Google Drive)
```text
roi_loan_nhip_tim_n10/
├── submission.json              # Metadata nhóm N10 + link Drive/Repo + checklist + metrics
├── README.md / README.docx      # Tóm tắt bài làm & hướng dẫn chạy lại
├── docs/
│   └── ai_disclosure_log.md     # Nhật ký khai báo công cụ AI
├── outputs/tables/              # 13 file CSV kết quả thực nghiệm (đối chiếu I.RESULT_TRACE)
├── report/
│   ├── 176060_N10_Version2_Myocardial_Infarction_Localization_on_PTB-XL.(pdf|docx)
│   ├── IEEE_Paper_ML_PTBXL_MI.(html|md|docx)
│   ├── ECG_MI_Literature_Review_15_Studies.docx
│   ├── TRIPOD_FAIR_PROBAST_PTBXL_MI.docx
│   ├── TONG_HOP_4_FILE_PTBXL_MI.docx
│   ├── references.bib           # 16 mục BibTeX [1]-[16]
│   ├── bai_kiem_tra/            # Bai_Kiem_Tra_1_2_3.pdf, kiem_tra_lan_1..3, TRIPOD/FAIR/PROBAST, dmp.json, README
│   ├── figures/                 # 6 hình ML (fig_ml1..6) + 2 hình EDA (fig02, fig03)
│   └── tables/                  # Toàn bộ bảng CSV ml_v2_*.csv
├── src/
│   ├── configs/config.yaml
│   ├── requirements.txt         # 19/19 gói ghim phiên bản ==
│   ├── tests/test_pipeline.py
│   ├── utils.py / build_docx_pure.py
│   ├── ml_v2/                   # data_cv, tabular_dl, builders
│   └── experiments/             # Phase 1 -> Phase 6 scripts
└── slides/
    ├── 176060_N10_FINAL_Myocardial_Infarction_Localization_on_PTB-XL.pdf
    ├── Poster.pdf
    ├── ML_Presentation_PTBXL_MI_VI_with_notes.pptx
    ├── ML_Presentation_PTBXL_MI_VI.html
    └── ML_PRESENTATION_TRANSCRIPT_VI.(md|docx)
```
> *Ghi chú dung lượng CI (`≤ 10 MB`/file):* Các tệp lớn trên Google Drive gồm `176060_N10_FINAL_...pptx` (`14.2 MB`), `12sl_features.csv` (`88.9 MB`), `cohort_unimputed.csv` (`20.3 MB`), `train_144_scaled.csv` (`11.7 MB`) và PDF tham khảo `10.4 MB` được lưu trữ đầy đủ trên Google Drive (link phía trên).

## 4. Hướng dẫn Tái lập (Reproducibility)
Lưu ý: các script trong `src/experiments/` sử dụng đường dẫn gốc repository `ptbxl-mi-localization/` (tải `data/raw/` từ PhysioNet bên ngoài Git để tránh vượt dung lượng PR).

```bash
pip install -r src/requirements.txt
pip install lightgbm optuna catboost

# Chạy từ thư mục gốc repository đầy đủ (có data/processed/cohort_unimputed.csv):
python -u -m experiments.ml_v2_phase1_features
python -u -m experiments.ml_v2_phase2_gbdt
python -u -m experiments.ml_v2_phase2_finish
python -u -m experiments.ml_v2_phase3_dl_and_multilabel
python -u -m experiments.ml_v2_phase4_calibration
python -u -m experiments.ml_v2_phase6_test_and_diagnostics
python -m src.ml_v2.build_ieee_paper_ml
python -m src.ml_v2.build_slides_and_transcript_ml
```
