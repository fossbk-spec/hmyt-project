# Bài kiểm tra lần 3 — N02 — roi_loan_nhip_tim

- Fork nộp bài: https://github.com/jater522005-ops/hmyt-project · Nhánh hiện tại: `submissions/roi_loan_nhip_tim-n02` (kho phát triển chính: https://github.com/jater522005-ops/ecg-arrhythmia-multilabel, nhánh `main`, SHA `dfb98bf`)
- Thành viên (MSSV) và vai trò:
  - `20233789`: Developer — Tiền xử lý, kiến trúc mô hình, huấn luyện, Ablation Study, XAI & kiểm thử tự động
  - `20233778`: Project Manager & Data Steward — Khảo sát y văn, quản lý dữ liệu/FAIR/DMP, báo cáo IEEE & điều phối tiến độ
- SHA nộp KT2: `aece6cf39e9e7cd2aa30d9a64c4e0da4290efc12` (nhánh `gd5-proposed-model`, ngày `2026-11-09`) · Link KT1 trên Drive: `https://drive.google.com/file/d/1kPEJuZViTtO-enjaAlvVFB6yU8D9MqCc/view?usp=drive_link`

---

## 0. Nối Bài kiểm tra 1 và 2

### 0.1. Truy vết cam kết

| Cam kết | Nguồn (KT1 / KT2) | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
|---|---|---|---|---|
| **Bài toán (quần thể, X, Y, loại bài toán)** | KT1 Phần I; KT2 C1, C2 | Phân loại đa nhãn 5 siêu lớp bất thường ECG (`NORM, MI, STTC, CD, HYP`) từ tín hiệu ECG 12 chuyển đạo 10 giây 500 Hz ($\mathbf{X}_{\text{ECG}} \in \mathbb{R}^{12 \times 5000}$) kết hợp `[age_z, sex]` trên quần thể PTB-XL (`21.837` ECG / `18.885` BN). | **Giữ nguyên & đã hoàn thiện** trên tập sạch `21.305` ECG (`18.561` BN) sau cách ly `324` BN `form/rhythm-only`. | `notebooks/1_eda.ipynb` (Cell 2–22), `notebooks/2_preprocessing.ipynb` (Cell 2–17), `src/data.py:13-15`, `report/15.12_N02_Final_Report.pdf` (Mục III.A–C). |
| **Metric chính + lý do chi phí FP/FN** | KT1 Phần I; KT2 A3, B1 | Chọn `Macro AUPRC` làm tiêu chí chọn checkpoint và ưu tiên nâng `Macro Sensitivity (Recall)` / `Macro-F1` qua tinh chỉnh ngưỡng vì lớp bệnh lý mất cân bằng (`HYP` `12,2%` vs `NORM` `44,6%`) và bỏ sót bệnh nguy hiểm (`FN` ở `MI`, `STTC`) có chi phí lâm sàng cao hơn báo động giả (`FP`). | **Đã thực hiện đầy đủ:** chọn checkpoint Epoch 12 theo `Val Macro AUPRC = 0,7634`; tinh chỉnh ngưỡng trên Val Fold 9 nâng `Test Macro Recall` từ `0,6506` → `0,7271` và `Macro-F1` từ `0,6768` → `0,7014`. | `notebooks/3_model_training_and_evaluation.ipynb` (Cell 12 L18–58, Cell 14 L24), `src/engine.py:65-140`, `notebooks/4_xai_and_results_visualization.ipynb` (Cell 4). |
| **Gap G1 (Mất đặc trưng đa tỷ lệ & ngữ cảnh dài)** | KT1 II.2 / KT2 A3 | Khai thác trực tiếp sóng 1D 12 chuyển đạo 500 Hz bằng `InceptionTime` (kernels `15, 31, 63`) + `BiGRU` + `Attention Pooling` (`905.158` tham số). | **Đã giải quyết & định lượng bằng Ablation:** bỏ `BiGRU` giảm `ΔMacro-F1 = -0,0168` (`Holm p = 0,0060`); bỏ `Attention` giảm `-0,0254` (`p < 0,0001`); bỏ cả hai giảm `-0,0331` (`p < 0,0001`). | `src/models.py:11-221`, `notebooks/3_model_training_and_evaluation.ipynb` (Cell 19–31), `models/checkpoints/ablation_results_cache.json`. |
| **Gap G2 (Mất cân bằng lớp & ngưỡng cứng 0,5)** | KT1 II.2 / KT2 A3 | Dùng `Macro AUPRC` chọn mô hình + `find_optimal_thresholds` theo từng nhãn trên Val Fold 9 (`NORM 0,645; MI 0,145; STTC 0,495; CD 0,500; HYP 0,270`). | **Đã giải quyết phần lớn** (riêng `MI Recall` tăng `0,5064 → 0,7614`, `HYP F1` tăng `0,4090 → 0,4500`); tuy nhiên `HYP` vẫn còn thấp (`AUPRC = 0,4536`) và chưa thử nghiệm hàm mất mát `Asymmetric Loss`. | `src/engine.py:65-140`, `notebooks/3_model_training_and_evaluation.ipynb` (Cell 14, 16), `report/final.md:69`. |
| **Gap G3 (Kết hợp lâm sàng chống rò rỉ & XAI)** | KT1 II.2 / KT2 A3 | Late Fusion `[age_z, sex]` (`age_z` fit chỉ trên Train) + cách ly `324` BN `form/rhythm-only` + XAI định lượng. | **Đã hoàn thiện kỹ thuật:** đóng góp nhánh lâm sàng nhỏ (`ΔMacro-F1 = -0,0037`, `Holm p = 1,0`, không có ý nghĩa thống kê); XAI hoàn chỉnh (`1D Grad-CAM`, `Lead Occlusion 12×5`, `Deletion AUC = 0,3122` vs ngẫu nhiên `0,4772`). | `notebooks/2_preprocessing.ipynb` (Cell 6, 8, 10), `notebooks/4_xai_and_results_visualization.ipynb` (Cell 12–24), `src/data.py:30-48`. |
| **Baseline (2 mô hình đối chứng thuần ECG)** | KT1 II.2; KT2 B1 | Chạy `Baseline 1`: `OneVsRest(LogisticRegression)` (84 đặc trưng ECG) và `Baseline 2`: `ResNet1DClassifier` (`198.213` tham số, ECG-only). | **Đã chạy xong & vượt cả 2 Baseline:** B1 `Macro AUPRC = 0,6164 / AUROC = 0,8207 / F1 = 0,4901`; B2 `0,7554 / 0,8988 / 0,6397`; Proposed `0,7620 / 0,9011 / 0,6768 (@0,5) & 0,7014 (@tuned)`. | `notebooks/3_model_training_and_evaluation.ipynb` (Cell 8 L46–87), `src/models.py:223-299`, `models/checkpoints/baselines_eval_cache.json`. |
| **Cách chia tập & kiểm soát leakage** | KT1 Phần IV; KT2 C3 | Chia theo `strat_fold` gốc (`Fold 1–8` train, `Fold 9` val, `Fold 10` test), `assert` không trùng `patient_id`, mọi scaler/imputer fit chỉ trên Train. | **Đạt 100% (Zero Data Leakage):** kiểm chứng bằng `assert_patient_disjoint`, 3 dòng `assert` tường minh ở Cell 19 và unit test `test_patient_split_audit_rejects_overlap` (`8/8 passed`). | `src/data.py:30-48, 134-140`, `notebooks/2_preprocessing.ipynb` (Cell 2, 8, 10), `notebooks/3_model_training_and_evaluation.ipynb` (Cell 4 L41, Cell 19 L20–22), `src/test_training_components.py:13-17`. |
| **Giảm nguy cơ PROBAST+AI: Miền 1 (Nguồn dữ liệu)** | KT2 C3 | Nêu rõ giới hạn quần thể châu Âu và tác động của việc cách ly `324` BN `form/rhythm-only` trong phần Thảo luận. | **Đã làm** trong báo cáo cuối và Phụ lục bổ sung; chưa có dữ liệu kiểm định ngoài. | `report/15.12_N02_Final_Report.pdf` (Mục IV.G), `report/final.md:107-115`, `reports/N02_phu_luc_bo_sung.md` (Mục 5). |
| **Giảm nguy cơ PROBAST+AI: Miền 2 & 3 (Biến dự báo & Kết cục)** | KT2 C3 | Duy trì kiểm tra `np.isfinite` và nhãn nhị phân `0/1` trong `PTBXLMultiModalDataset` + unit tests. | **Đã làm** & bổ sung thêm unit test cho 6 cấu hình Ablation (`8/8 passed`). | `src/data.py:23, 90, 170-173`, `src/test_training_components.py:20-56, 185-201`. |
| **Giảm nguy cơ PROBAST+AI: Miền 4 (Phân tích: 95% CI, Calibration, Brier, `HYP`)** | KT2 C3 | Ở Mốc 4 bổ sung: (1) `95% Bootstrap CI`; (2) `Calibration Curve` + `Brier Score`; (3) phân tích ma trận nhầm lẫn và thử `pos_weight`/Asymmetric Loss cho `HYP`. | **Đạt 2/3 & bổ sung vượt mức cho Calibration/DCA:** đã có `95% CI` (cả cấp ECG `B=2.000` lẫn cụm `1.871` BN), `Calibration Curve`, `ECE`, `Brier`, `CITL/Slope` từng nhãn và `Net Benefit (DCA)`. **Chưa làm:** thử nghiệm `pos_weight`/Asymmetric Loss cho `HYP` (chỉ mới giảm ngưỡng `HYP` xuống `0,270`). | `notebooks/4_xai_and_results_visualization.ipynb` (Cell 4, 8, 18, 20), `reports/N02_phu_luc_bo_sung.md` (Mục 6.1–6.3), `models/checkpoints/notebook4_m4_cache.json`. |

### 0.2. Sổ thay đổi và đính chính

| # | Thay đổi / đính chính | So với (KT1/KT2, mục) | Lý do | Bằng chứng (SHA, file) |
|---|---|---|---|---|
| 1 | Sửa trích dẫn sai bài `k-Labelsets`: từ `zhang2021klabelsets` (`Zhang, H.`, trang `5751`, DOI `10.3390/app11125751` — bài địa vật lý sai) sang đúng **Yoo, Jin, Ko, Kim (2021)**, *Applied Sciences* 11(16), tr. `7758`, DOI `10.3390/app11167758`. | KT2 A2 (#11) & `report/references.bib` bản đầu (`ad9f264`) | Phát hiện qua review PR #32 của giảng viên; đối chiếu lại PDF gốc trong `references/` và Crossref. | Commit `c45dd69` (`hmyt-project`), `report/final.md:36`, `references/2021_k-Labelsets Method...pdf`. |
| 2 | Gỡ bài **Zeng et al., 2026** (`zeng2026interpretable`) khỏi `.bib` và ma trận A2; bổ sung **WHO factsheet** (`who2025cvd`, mục `[1]` trong PDF báo cáo); đổi **Strodthoff** trong PDF từ bản arXiv (`10.48550/arXiv.2004.13701`) sang bản tạp chí **IEEE JBHI 2021** (`10.1109/JBHI.2020.3022989`). | KT2 A1/A2 (#4 Zeng), `report/references.bib`, `N02_report.pdf` (`3ea29f5`) | Thống nhất 1–1 giữa 10 PDF trong `references/`, 11 mục `[1]–[11]` trong báo cáo cuối và `references.bib` (đã đồng bộ đầy đủ `who2025cvd` & `yoo2021klabelsets` tại commit `36d5f88`). | Commit `4d0f041`, `c45dd69`, `90c56fb`, `36d5f88` (`report/references.bib`), `report/final.md:16-36`. |
| 3 | Đính chính số liệu hàng **Full Proposed Model** trong bảng Ablation B2: từ `Macro-F1 = 0,7006 / Micro-F1 = 0,7460 / Recall = 0,7281 / Exact Match = 0,5572` sang đúng **`0,7014 / 0,7468 / 0,7271 / 0,5591`** và **tính lại toàn bộ cột $\Delta$ Macro-F1** theo `0,7014` (`w/o Clinical: -0,0037`; `w/o Attention: -0,0254`; `w/o BiGRU: -0,0168`; `w/o BiGRU+Att: -0,0331`; `CNN-only: -0,0116`). | KT2 B2 (bản cũ `ad9f264`) & slide bảng Ablation | Số `0,7006` là giá trị trung gian trước khi đồng bộ đánh giá cuối từ `ablation_results_cache.json` (`test_at_tuned.macro_f1 = 0,701436`). | `models/checkpoints/ablation_results_cache.json:1519-1529`, commit `09c6200` / `c63e6eb` (`report/final.md:77-84`). |
| 4 | Đính chính phiên bản bộ dữ liệu PTB-XL thực tế đang dùng: từ **`v1.0.3`** (DOI `10.13026/6sec-a640` ghi ở KT2 C1) sang đúng **`PTB-XL v1.0.1`** (`21.837` ECG / `18.885` BN; DOI PhysioNet `10.13026/x4td-x982`, vì v1.0.3 chỉ có `21.799` ECG). Đồng thời đính chính bài #5 **Al-Shaheen (2025)** dùng PTB-XL v1.0.3 (`21.799` ECG) & 5-fold GroupKFold, và bài #2 **Strodthoff (2021)** trên `super-diag.` có `xresnet1d101 = 0,928(05)`, `inception1d = 0,921(06)`. | KT2 C1, KT2 A2 (#2, #6) | Tự kiểm tra đối chiếu `data/SHA256SUMS.txt` (`87.353` dòng), `data/RECORDS` (`43.673` dòng) và đọc trực tiếp PDF gốc ở B5. | `reports/N02_phu_luc_bo_sung.md` (Mục 1, 2.1), `references/2021_Deep Learning...pdf` (tr. 1523 Table I), `references/2025_A Hybrid...pdf` (tr. 7 Table 2). |
| 5 | Di chuyển unit tests `tests/test_training_components.py` vào `src/test_training_components.py` (gọn theo cấu trúc `_TEMPLATE`), đổi tên báo cáo tổng hợp `report/kiem_tra_lan_2.md` → `report/final.md`, đồng thời khôi phục nguyên bản từng byte KT2 tại SHA `aece6cf` vào `report/bai_kiem_tra/kiem_tra_lan_2.md`. | KT2 (`aece6cf`), cấu trúc `ad9f264` | Chuẩn hóa thư mục nộp bài cuối kỳ và tuân thủ §3.2 KT3 (`git diff` rỗng 100% cho KT2 gốc). | Commit `064e7c2`, `0495189`, `09c6200` (`hmyt-project`) & thư mục `report/bai_kiem_tra/`. |
| 6 | Ghi nhận bổ sung lý do chuyên môn không lọc tín hiệu ECG (`T.ECG_FILTER`) vào văn bản báo cáo (`III.D.2` & `final.md` B5) thay vì chỉ ghi trong thân PR #32. | KT2 C1 (chưa giải thích rõ cơ sở sinh lý ST–T) | Theo góp ý #5 của giảng viên trên PR #32; đối chiếu thêm với Strodthoff et al. (2021, tr. 1522). | `report/15.12_N02_Final_Report.pdf`, `report/final.md:109-112`. |
| 7 | Bổ sung các chỉ số bị đánh dấu "Chưa" ở KT2: `95% CI Bootstrap` (cấp ECG & cụm `1.871` BN), `Calibration Curve`, `ECE/Brier`, `CITL/Calibration Slope` từng nhãn, `Decision Curve Analysis (Net Benefit)`, `Fairness Subgroup`, `XAI` định lượng. | KT2 B4, C2, C3, C4 | Hoàn thành Milestone 4 và bổ sung đầy đủ yêu cầu của phụ lục FAIR/TRIPOD+AI/PROBAST+AI. | `notebooks/4_xai_and_results_visualization.ipynb`, `reports/N02_phu_luc_bo_sung.md` (Mục 6), commit `dfb98bf`. |

---

## A. Pipeline end-to-end và tái lập

### A1. Bản đồ pipeline

```mermaid
flowchart LR
    A["PTB-XL v1.0.1 gốc (WFDB 500 Hz + ptbxl_database.csv + scp_statements.csv)"] --> B["EDA & Ánh xạ 5 nhãn (1_eda.ipynb)"]
    B --> C["Chia strat_fold theo patient_id + Cách ly 324 BN / 532 ECG (2_preprocessing.ipynb)"]
    C --> D["Tiền xử lý: age_z fit Train + ECG record-wise z-score 500 Hz (data/processed/)"]
    D --> E["Baseline 1 LogReg + Baseline 2 ResNet1D ECG-only (3_model_training.ipynb)"]
    D --> F["Proposed InceptionBiGRU + Clinical Late Fusion & 5 Ablations (3_model_training.ipynb)"]
    F --> G["Chọn checkpoint Val Macro AUPRC + Tối ưu ngưỡng trên Val Fold 9 (src/engine.py)"]
    E --> H["Đánh giá độc lập Test Fold 10 + 95% CI + Calibration + CITL/Slope + DCA (4_xai.ipynb)"]
    G --> H
    H --> I["XAI: 1D Grad-CAM + Lead Occlusion + Deletion Test + Fairness (4_xai.ipynb)"]
    I --> J["Báo cáo IEEE (15.12_N02_Final_Report.pdf) + Phụ lục + Slide"]
```

| Bước | Script / notebook (đường dẫn) | Đầu vào | Đầu ra (file, phiên bản hoặc checksum SHA-256) | Nhánh `gd` | Phụ trách (MSSV) |
|---|---|---|---|---|---|
| 1. Khám phá dữ liệu (EDA) | `notebooks/1_eda.ipynb` (Cell 1–22) | `data/ptbxl_database.csv` (SHA gốc PhysioNet `cd9bf4e6...`; bản cục bộ CRLF `65ce0994...`), `data/scp_statements.csv` (`ad05b0b1fcae83bb...`) | Bảng thống kê thiếu, phân bố nhân khẩu học, ma trận đồng xuất hiện 5 nhãn (lưu output trong notebook) | `main` (`88529ed`, `dfb98bf`) | `20233789`, `20233778` |
| 2. Chia tập, cách ly & tiền xử lý | `notebooks/2_preprocessing.ipynb` (Cell 2–17), `src/data.py` | `data/ptbxl_database.csv`, `data/scp_statements.csv`, `data/records500/*.dat,.hea` | `ptbxl_recordwise_leadwise_zscore_500hz_index.csv` (`2b41266147d9f028...`), `ptbxl_clinical_features_age_zscore_sex_binary.csv` (`5991354f906b4fc8...`), `ptbxl_clinical_normalization_stats.json` (`4cede34b02368013...`), mảng 500 Hz `.npy` (`5,24 GB`, gitignored) | `main` (`88529ed`, `dfb98bf`) | `20233789` |
| 3. Huấn luyện Baseline 1 & 2 | `notebooks/3_model_training_and_evaluation.ipynb` (Cell 8), `src/models.py:223-299` | Tập `Train (17.005)`, `Val (2.150)`, `Test (2.150)` từ `data/processed/` | `models/checkpoints/resnet1d_ecg_baseline_best.pt` (`8bac058dfe80e329...`), `models/checkpoints/baselines_eval_cache.json` (`7.252 B`) | `main` (`746ceb4`, `dfb98bf`) | `20233789` |
| 4. Huấn luyện Mô hình đề xuất & Threshold Tuning | `notebooks/3_model_training_and_evaluation.ipynb` (Cell 10–16), `src/models.py:112-221`, `src/engine.py:65-297` | Tập `Train`, `Val`, `Test` đa phương thức (`ECG 12×5000` + `[age_z, sex]`) | `models/checkpoints/inception_bigru_best.pt` (`a690be1e7013bf23...`, Epoch 12, `905.158` params), TensorBoard `runs/ptbxl_m3` | `main` (`0ddcaff`, `dfb98bf`), `gd5-proposed-model` (`aece6cf`) | `20233789` |
| 5. Exact-Parent Ablation (6 cấu hình) | `notebooks/3_model_training_and_evaluation.ipynb` (Cell 19–35) | 5 cấu hình cắt nhánh của `InceptionBiGRUClassifier` + Paired Bootstrap `1.000` resamples | `models/checkpoints/ablation_*_best.pt` (5 file), `models/checkpoints/ablation_results_cache.json` (`49.767 B`), `figures/training_learning_curves.png`, `figures/ablation_architecture_comparison.png` | `main` (`dfb98bf`) | `20233789` |
| 6. Đánh giá M4, Calibration, Fairness & XAI | `notebooks/4_xai_and_results_visualization.ipynb` (Cell 2–24) | `inception_bigru_best.pt`, `data/processed/` | `models/checkpoints/notebook4_predictions_cache.npz` (`ddb03f3d432a4641...`), `notebook4_m4_cache.json`, các hình ROC/PR, Calibration, Grad-CAM TP & FP/FN, Lead Occlusion, Deletion Test | `main` (`dfb98bf`), `submissions/roi_loan_nhip_tim-n02` (`ad9f264`) | `20233789`, `20233778` |
| 7. Kiểm thử tự động & Đóng gói báo cáo | `src/test_training_components.py`, `report/15.12_N02_Final_Report.pdf`, `report/final.md`, `report/references.bib` | Toàn bộ output các bước 1–6 | `8/8 passed` unit tests; `report/15.12_N02_Final_Report.pdf` (`3,37 MB`), `slides/roi_loan_nhip_tim_n02_slides.pdf` (`4,80 MB`), `reports/N02_phu_luc_bo_sung.pdf` (`0,76 MB`) | `submissions/roi_loan_nhip_tim-n02` (`064e7c2`..`faa9ad3`) | `20233778`, `20233789` |

### A2. Điểm kiểm soát

| Bước phụ thuộc dữ liệu | Fit trên tập nào | `file:dòng` |
|---|---|---|
| Điền khuyết & chuẩn hóa tuổi (`age` → `age_z`, `mean = 59,5167`, `std = 16,8712`, `ddof = 0`) | **Chỉ fit trên Train (`Fold 1–8`, `n = 17.005`)**, rồi biến đổi sang Val/Test | `notebooks/2_preprocessing.ipynb` [Cell 10, dòng 13–22]; lưu thống kê tại `data/processed/ptbxl_clinical_normalization_stats.json` |
| Chuẩn hóa tín hiệu ECG (`record_leadwise_zscore`) | **Độc lập từng bản ghi & từng chuyển đạo** (không học tham số thống kê cross-record giữa các bệnh nhân) | `notebooks/2_preprocessing.ipynb` [Cell 13, dòng 1–32; Cell 17, dòng 71] |
| Chuẩn hóa 84 đặc trưng thống kê ECG cho Baseline 1 (`StandardScaler`) | **Chỉ fit trên Train (`Fold 1–8`)** (`ecg_scaler.fit_transform(X_train_ecg)`), chỉ `.transform()` trên Val/Test | `notebooks/3_model_training_and_evaluation.ipynb` [Cell 8, dòng 46–49] |
| Chọn mô hình / Best Checkpoint (`Val Macro AUPRC`) & CosineAnnealingLR | **Chỉ dùng Validation (`Fold 9`, `n = 2.150`)** | `notebooks/3_model_training_and_evaluation.ipynb` [Cell 12, dòng 18–58; Cell 19, dòng 79–95] |
| Tối ưu ngưỡng quyết định theo từng nhãn (`find_optimal_thresholds`, tìm lưới trên 5 lớp) | **Chỉ fit trên Validation (`Fold 9`, `n = 2.150`)**, khóa cứng để đánh giá 1 lần trên Test Fold 10 | `src/engine.py:65-140`; gọi tại `notebooks/3_model_training_and_evaluation.ipynb` [Cell 14, dòng 24] |
| SMOTE / Oversampling / Data Augmentation | **Không áp dụng** — dữ liệu ECG 12 chuyển đạo đa nhãn có cấu trúc đồng mắc phức tạp; nhóm dùng `Macro AUPRC` + per-label threshold tuning thay vì sinh mẫu nhân tạo để tránh méo tương quan sinh lý giữa 12 chuyển đạo | Không áp dụng (`notebooks/3_model_training_and_evaluation.ipynb` — xác nhận bởi `review_project.py` mục `M2.LEAK_RESAMPLE`) |

- **`assert` không trùng ID (`file:dòng`):**
  - Hàm kiểm toán tổng quát `assert_patient_disjoint(*partitions)` nâng lỗi `ValueError("Patient leakage...")` nếu tồn tại giao khác rỗng giữa bất kỳ cặp tập nào: `src/data.py:30-48` (gọi tại `notebooks/3_model_training_and_evaluation.ipynb` [Cell 4, dòng 41]).
  - Ba câu lệnh `assert` tường minh giữa 3 tập Train / Val / Test trong `notebooks/3_model_training_and_evaluation.ipynb` [Cell 19, dòng 20–22]:
    ```python
    assert set(train_records["patient_id"]).isdisjoint(set(validation_records["patient_id"]))
    assert set(train_records["patient_id"]).isdisjoint(set(test_records["patient_id"]))
    assert set(validation_records["patient_id"]).isdisjoint(set(test_records["patient_id"]))
    ```
  - Kiểm tra đúng `expected_folds` khi khởi tạo `Dataset`: `src/data.py:134-140`; unit test tự động chứng minh hàm từ chối overlap: `src/test_training_components.py:13-17`.
- **Thời điểm dự đoán $T_0$ và danh sách biến có sẵn tại $T_0$:**
  - **$T_0$:** Thời điểm ngay sau khi hoàn tất thu nhận một bản ghi ECG nghỉ 12 chuyển đạo dài 10 giây (500 Hz) kèm thông tin hành chính cơ bản (tuổi, giới tính) của bệnh nhân.
  - **Biến có sẵn tại $T_0$ đưa vào $X$:** Tín hiệu 12 chuyển đạo (`I, II, III, aVR, aVL, aVF, V1–V6`, tensor `(12, 5000)` chuẩn hóa z-score), `age_z` (tuổi lúc đo), `sex` (`0/1`).
  - **Biến chỉ có sau $T_0$ và cách xử lý:** Toàn bộ cột kết luận/chẩn đoán (`scp_codes`, `report`, `heart_axis`, `infarction_stadium1/2`, `validated_by`, `second_opinion`, `validated_by_human`, `initial_autogenerated_report`) được tách riêng hoàn toàn khỏi $X$ (`PTBXLMultiModalDataset` chỉ nạp mảng tín hiệu và 2 cột `[age_z, sex]` tại `src/data.py:145-188`); chỉ `scp_codes` kết hợp `scp_statements.csv` dùng xây vector đích $Y \in \{0,1\}^5$.
- **Ngưỡng quyết định chọn trên tập nào (`file:dòng`):** Chọn trên **Validation Fold 9 (`n = 2.150`)** bằng `find_optimal_thresholds` (`src/engine.py:65-140`, gọi tại `notebooks/3_model_training_and_evaluation.ipynb` [Cell 14, dòng 24]), thu được `NORM: 0,645; MI: 0,145; STTC: 0,495; CD: 0,500; HYP: 0,270` rồi áp dụng cố định lên Test Fold 10.

### A3. Tái lập từ clone sạch

- **Lệnh tái lập:**
  1. Kiểm thử logic toàn bộ pipeline & chống rò rỉ (1 lệnh, không cần bộ 5 GB):
     ```powershell
     python -m pytest src -q
     ```
     *(Kết quả thực chạy: `8 passed` trong `~35s`).*
  2. Tái lập đánh giá Test Fold 10 trực tiếp từ tệp WFDB gốc (`data/records500/`) + `models/checkpoints/inception_bigru_best.pt` (không cần sinh mảng `.npy` 5 GB) bằng `notebooks/4_xai_and_results_visualization.ipynb` (khi đặt `FORCE_RETRAIN = False` ở Notebook 3 để nạp checkpoint) hoặc script tái lập inference `src/models.py` + `src/engine.py` trên Test Fold 10.
- **Môi trường:**
  - `Python 3.12.14`, `PyTorch 2.5.1+cu121`, `NumPy 2.5.3`, `Pandas 3.0.6`, `SciPy 1.18.1`, `scikit-learn 1.9.1`, `wfdb 4.3.1`, `pytest`. Đã ghim phiên bản `==` trong `requirements.txt` và `requirements-train.txt` tại commit `36d5f88` (`F.REQUIREMENTS: 9/9 ✅`).
  - **Random seed:** `SEED = 42` (`torch.manual_seed(42)`, `np.random.seed(42)` tại `notebooks/3_model_training_and_evaluation.ipynb` [Cell 2, dòng 10–12]); Bootstrap M4 dùng `np.random.default_rng(20260722)` (`notebooks/4_xai_and_results_visualization.ipynb` [Cell 4, dòng 53]); Deletion test dùng `seed = 42`.
  - **Phần cứng & thời gian chạy:** Laptop GPU `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM, CUDA 12.1). Tái lập suy luận + đánh giá toàn bộ `2.150` ECG Test Fold 10 trực tiếp từ raw WFDB mất **`61,36 giây`** (huấn luyện lại toàn bộ 15 epoch từ đầu trên 500 Hz mất `~8,6 phút/epoch ≈ 2,1 giờ`, nên mặc định nạp checkpoint đã lưu).

| Chỉ số (Mô hình đề xuất, Test Fold 10 `n = 2.150`) | KT2 B1 (`aece6cf`) | Báo cáo hiện tại (`15.12_N02_Final_Report.pdf`, `final.md`) | Chạy lại từ WFDB gốc (`2026-12-21`, SHA `dfb98bf` / `faa9ad3`) | Chênh lệch và lý do |
|---|---|---|---|---|
| **Macro AUROC** | `0,9011` | `0,9011` | `0,9011` | **`0,0000`** — Khớp tuyệt đối. |
| **Macro AUPRC** | `0,7620` | `0,7620` | `0,7622` | **`+0,0002`** — Chênh lệch dấu phẩy động rất nhỏ do bản chạy lại tính trực tiếp `float32` từ WFDB thay vì đọc cache xác suất `float16` (`notebook4_predictions_cache.npz`). |
| **Macro-F1 (`@ 0,5`)** | `0,6768` | `0,6768` | `0,6768` | **`0,0000`** — Khớp tuyệt đối. |
| **Macro Recall (`@ 0,5`)** | `0,6506` | `0,6506` | `0,6506` | **`0,0000`** — Khớp tuyệt đối. |
| **Exact Match (`@ 0,5`)** | `0,5879` | `0,5879` | `0,5879` | **`0,0000`** — Khớp tuyệt đối. |
| **Macro-F1 (`@ tuned`)** | `0,7014` *(B2 cũ ghi nhầm `0,7006`)* | `0,7014` | `0,7013` | **`-0,0001`** — Do sai số lượng tử hóa `~1e-4` giữa `float16` cache và `float32` inference trên vài mẫu nằm đúng biên ngưỡng (`0,645 / 0,145 / 0,270`). |
| **Macro Recall (`@ tuned`)** | `0,7271` | `0,7271` | `0,7269` | **`-0,0002`** — Cùng nguyên nhân `float16` vs `float32` ở biên ngưỡng. |
| **Exact Match (`@ tuned`)** | `0,5591` | `0,5591` | `0,5586` | **`-0,0005`** — Tương ứng 1 bản ghi (`1/2150 = 0,000465`) đổi nhãn ở biên ngưỡng do làm tròn `float16`. |

---

## B. Review

### B1. Review tự động

- **Vòng 1 (trước sửa lỗi):** SHA `faa9ad337dfa9e4a1d6b4a3fae4a170bf0d71615` · Ngày chạy `2026-12-21` → `validate_submission.py` `[PASSED]`; `review_project.py --milestone final --online` đạt **`✅ 34 đạt · ⚠️ 7 cần cải thiện · ❌ 4 chưa đạt · 👤 5 cần GV đánh giá · ➖ 4 không áp dụng`**.
- **Vòng 2 (sau sửa lỗi):** SHA `36d5f88cb25d30195fac135f8efa740a1ef8e8eb` (nhánh `submissions/roi_loan_nhip_tim-n02` trên fork `jater522005-ops/hmyt-project`) · **Ngày chạy:** `2026-12-23`
- **Lệnh:**
  - `python scripts/validate_submission.py submissions/roi_loan_nhip_tim_n02` → **`[PASSED] Nộp bài hợp lệ.`**
  - `python scripts/review_project.py submissions/roi_loan_nhip_tim_n02 --milestone final --online` → Tổng hợp sau sửa: **`✅ 37 đạt · ⚠️ 6 cần cải thiện · ❌ 2 chưa đạt · 👤 5 cần GV đánh giá · ➖ 4 không áp dụng`** *(0 vấn đề nghiêm trọng; không commit file báo cáo review đầy đủ vào thư mục nộp bài theo `CONTRIBUTING.md §5`)*.

| Tiêu chí (M0, M1–M4, FINAL) | 🟢/🟡/🔴 (sau sửa `36d5f88`) | Ghi chú |
|---|---|---|
| **M0 — Cấu trúc & thông tin bài nộp** | 🟢 Xuất sắc (`4✅, 0⚠️, 0❌`) | Tăng từ 🟡 lên 🟢 sau khi sửa `group_code = "n02"` trong `submission.json` (`S.MANIFEST` ✅). |
| **M1 — Tính cấp thiết & phát biểu bài toán** | 🟢 Xuất sắc (`1✅`) | Đủ Input/Output, bối cảnh lâm sàng và chi phí FP vs FN (`M1.PROBLEM`). |
| **M1 — Khảo sát y văn (Related Works)** | 🟢 Xuất sắc (`2✅`) | Đủ 11 mục `.bib` (10 bài báo có DOI + WHO) và ma trận đối chiếu (`M1.LIT_COUNT`, `M1.LIT_MATRIX`). |
| **M1 — Thẩm định & khám phá dữ liệu (EDA)** | 🟢 Xuất sắc (`2✅`) | Đủ phân bố nhãn, khuyết thiếu, nhân khẩu học, tương quan, `scp_codes` (`M1.EDA`, `T.SCP_LABELS`). |
| **M1 — Kỷ luật Git & báo cáo tuần** | 🟡 Đạt (`1⚠️`) | ⚠️ `M1.GIT`: tỷ lệ commit chuẩn còn thấp do các commit web trước đó và thiếu nhánh `gd1–gd4, gd6–gd7`. |
| **M2 — Quy tắc thép chống rò rỉ (Zero-Leakage)** | 🟢 Xuất sắc (`6✅`) | Đạt tuyệt đối cả 6/6 kiểm tra (`strat_fold`, `assert` patient-level, scaler chỉ fit Train). |
| **M2 — Kỹ thuật tiền xử lý đặc thù y sinh** | 🔴 Nguy cơ (`1❌, 1⚠️`) | ❌ `M2.PREPROCESS` & ⚠️ `T.ECG_FILTER`: không dùng lọc high-pass/notch/wavelet (quyết định kỹ thuật có chủ đích đã thống nhất với GV). |
| **M2 — Mô hình Baseline đối chứng** | 🟢 Xuất sắc (`1✅`) | Đạt với 2 Baseline thuần ECG (`LogisticRegression` & `ResNet1DClassifier`). |
| **M3 — Nghiên cứu loại bỏ (Ablation Study)** | 🟢 Xuất sắc (`1✅`) | Đạt Exact-Parent Ablation 6 biến thể kèm Paired Bootstrap + Holm. |
| **M3 — Kỹ thuật huấn luyện & chống quá khớp** | 🟢 Xuất sắc (`1✅`) | Đạt: `AdamW`, `weight_decay`, `CosineAnnealingLR`, `BatchNorm1d`, `LayerNorm`, `Dropout`, Learning Curves. |
| **M3 — Theo dõi huấn luyện (MLOps Tracking)** | 🟢 Xuất sắc (`1✅`) | Đạt: `TensorBoard SummaryWriter` (`runs/ptbxl_m3`). |
| **M4 — Hệ thống đa độ đo y tế & khoảng tin cậy** | 🟢 Xuất sắc (`4✅`) | Đạt đủ đa độ đo, `95% CI Bootstrap`, `Calibration/Brier` và đối chiếu `strodthoff2021deep`. |
| **M4 — Khả năng giải thích y khoa (XAI)** | 🟢 Xuất sắc (`1✅, 1👤`) | Đạt `1D Grad-CAM`, `Lead Saliency`, `Attention`; GV thẩm định đối chiếu giải phẫu 6 ca FP/FN. |
| **M4 — Phân tích lỗi sai (Error Analysis)** | 🟢 Xuất sắc (`1✅`) | Đạt 5 ma trận nhầm lẫn đa nhãn + phân tích lỗi FP/FN và Fairness. |
| **FINAL — Chất lượng bài báo IEEE** | 🔴 Nguy cơ (`1✅, 3⚠️, 1❌`) | `F.AI_DISCLOSURE` đã cải thiện từ ❌ → ⚠️ nhờ bổ sung `docs/ai_disclosure_log.md`; ❌ `F.PAPER_STRUCTURE` & ⚠️ `F.IEEE_FORMAT` là dương tính giả do Windows thiếu `pdftotext`. |
| **FINAL — Tính tái lập của mã nguồn** | 🟢 Xuất sắc (`6✅, 0⚠️, 0❌`) | Tăng từ 🟡 lên 🟢 sau khi ghim `==` ở `requirements*.txt` (`9/9 ✅`) và chạy tuần tự `1_eda.ipynb` (`4/4 ✅`). |
| **FINAL — Slide & kỹ năng thuyết trình** | 🟢 Xuất sắc (`1✅`) | Có `slides/roi_loan_nhip_tim_n02_slides.pdf`. |
| **Liêm chính (`I.CITATION_INTEGRITY`)** | ⚠️ Cải thiện (từ ❌ → ⚠️) | `0` orphan citekey, **`10/10 DOI` tạp chí xác minh qua Crossref**; cảnh báo nhẹ duy nhất là `1/11` mục trang web WHO không có DOI (bổ sung theo đúng yêu cầu GV). `I.PHI`, `I.DATA_LICENSE`, `I.RESULT_TRACE` (`158/183`), `I.SIMILARITY` (`0%`) đều ✅. |

### B2. Xử lý phát hiện

| Mã check | Mức ban đầu (`faa9ad3`) | `file:dòng` | Lỗi thật / dương tính giả | Hành động (SHA sửa / giải trình) | Người xử lý | Kết quả review lại (`36d5f88`, `2026-12-23`) |
|---|---|---|---|---|---|---|
| `I.CITATION_INTEGRITY` | ❌ | `report/final.md:16, 36` vs `report/references.bib:1-110` | **Lỗi thật** (tại `faa9ad3`, `.bib` chưa đồng bộ `who2025cvd` và đổi `app11167758 → yoo2021klabelsets`). | Đã chuẩn hóa và commit `report/references.bib` đủ 11 mục (`who2025cvd` + 10 bài báo có DOI) tại SHA **`36d5f88cb25d30195fac135f8efa740a1ef8e8eb`**. | `20233778` | **❌ → ⚠️** (`0` orphan citekey, `10/10` DOI tạp chí PASS Crossref; chỉ còn lưu ý `1/11` mục web WHO không có DOI theo đúng yêu cầu GV). |
| `M2.PREPROCESS` | ❌ | `notebooks/2_preprocessing.ipynb` [Cell 13, dòng 1–32] | **Dương tính giả / Quyết định kỹ thuật có chủ đích** — công cụ tìm từ khóa `butter`/`iirnotch`/`pywt` nên báo `0` dấu hiệu lọc tín hiệu. | **Giải trình có căn cứ:** nhóm giữ nguyên ECG 500 Hz không lọc đường nền/Notch/Wavelet (đã thống nhất với GV và trùng thực hành của Strodthoff et al., 2021, tr. 1522) nhằm bảo toàn thành phần tần số thấp (`< 0,5 Hz`) của đoạn ST cho `MI` và `STTC`; chỉ áp dụng `record-wise, lead-wise z-score`. Đã lưu giải trình vào `report/final.md:109-112` và `report/15.12_N02_Final_Report.pdf` (Mục III.D.2). | `20233789` | Giữ giải trình (không thêm bộ lọc trái thống nhất chuyên môn). |
| `T.ECG_FILTER` | ⚠️ | `notebooks/2_preprocessing.ipynb` [Cell 13] | **Dương tính giả / Quyết định kỹ thuật có chủ đích** (cùng nguyên nhân với `M2.PREPROCESS`). | Giải trình đồng nhất với `M2.PREPROCESS` ở trên; đối chiếu xác nhận với giảng viên trong PR #32. | `20233789` | Giữ giải trình chuyên môn. |
| `F.PAPER_STRUCTURE` | ❌ | `report/15.12_N02_Final_Report.pdf` (dòng cuối log review) | **Dương tính giả** — công cụ ghi rõ *"Không đọc được nội dung PDF `15.12_N02_Final_Report.pdf` (máy thiếu `pdftotext`/poppler-utils)"*, nên chỉ quét `report/final.md` (cấu trúc A–D) và kết luận sai thiếu 6/8 mục IMRAD. | **Giải trình:** file bài báo IEEE thực tế là `report/15.12_N02_Final_Report.pdf` đã có đầy đủ cấu trúc IMRAD (`Tóm tắt`, `I. Giới thiệu`, `II. Các nghiên cứu liên quan`, `III. Dữ liệu và phương pháp`, `IV. Kết quả và thảo luận`, `V. Kết luận`, `Tài liệu tham khảo`). Trên GitHub Actions Linux (có sẵn `poppler-utils`) công cụ sẽ đọc được nội dung PDF. | `20233778` | Dương tính giả do môi trường Windows cục bộ thiếu `pdftotext`. |
| `F.IEEE_FORMAT` | ⚠️ | `report/15.12_N02_Final_Report.pdf` | **Dương tính giả** — cùng nguyên nhân công cụ không trích xuất được văn bản từ PDF bài báo IEEE hai cột. | Bài báo đã trình bày theo định dạng hai cột IEEE trong `report/15.12_N02_Final_Report.pdf`. | `20233778` | Xác nhận định dạng trực quan bằng PDF gốc. |
| `F.AI_DISCLOSURE` | ❌ | `report/final.md:160-166`, thiếu `docs/ai_disclosure_log.md` | **Lỗi thật (một phần)** — đã có bảng khai báo AI trong `final.md` Mục D, nhưng chưa có `docs/ai_disclosure_log.md` và mục tiêu đề tiếng Anh trong PDF bài báo. | Đã tạo và commit **`docs/ai_disclosure_log.md`** (nhật ký công cụ, prompt/phạm vi và cách kiểm chứng + cam kết chịu trách nhiệm 100%) tại SHA **`36d5f88cb25d30195fac135f8efa740a1ef8e8eb`**; sẽ thêm mục tiêu đề chuẩn vào PDF bản in cuối. | `20233778`, `20233789` | **❌ → ⚠️** (`docs/ai_disclosure_log.md` đã được công cụ ghi nhận; cảnh báo còn lại do chưa đọc được PDF). |
| `S.MANIFEST` | ⚠️ | `submission.json:4` (`"group_code": "nhom02"`) | **Lỗi thật** — commit `32bb9cd` đổi `"n02"` → `"nhom02"` làm lệch với tên thư mục `submissions/roi_loan_nhip_tim_n02`. | Sửa lại `"group_code": "n02"` trong `submission.json` tại SHA **`36d5f88cb25d30195fac135f8efa740a1ef8e8eb`**. | `20233778` | **⚠️ → ✅** (M0 đạt `4/4 ✅` 🟢 Xuất sắc). |
| `M1.GIT` | ⚠️ | Lịch sử commit `19b9324..36d5f88` (`hmyt-project`) & `main` (`ecg-arrhythmia-multilabel`) | **Lỗi thật** — nhóm upload nhiều file qua GitHub Web (`Add files via upload`, `Update references.bib`) và chưa tách đủ nhánh `gd1–gd4, gd6–gd7`. | Thừa nhận trung thực là điểm yếu quản trị Git; các commit mới (`36d5f88` và commit đóng gói KT3) đều tuân thủ chặt chuẩn `<type>(<scope>): <subject>` (không force-push sửa lịch sử cũ). | `20233789`, `20233778` | Còn ⚠️ do lịch sử commit cũ (giữ nguyên tính trung thực lịch sử Git). |
| `F.CREDIT` | ⚠️ | `report/15.12_N02_Final_Report.pdf` | **Lỗi thật** — chưa chèn bảng đóng góp tác giả CRediT vào bài báo PDF. | Đã hoàn thiện bảng CRediT chuẩn 4 vai trò tại KT3 Mục C3 và sẽ chèn vào cuối bài báo PDF bản in cuối. | `20233778` | Đã có trong KT3 C3; giữ kế hoạch bổ sung vào PDF. |
| `F.REQUIREMENTS` | ⚠️ | `requirements.txt:1-7`, `requirements-train.txt:1-3` | **Lỗi thật** — trước `36d5f88`, `0/9` gói ghim cứng phiên bản `==` (dùng `>=`). | Đã ghim cứng `==` cho toàn bộ `9/9` gói trong `requirements.txt` & `requirements-train.txt` tại SHA **`36d5f88cb25d30195fac135f8efa740a1ef8e8eb`**. | `20233789` | **⚠️ → ✅ (`9/9` gói cố định phiên bản)**. |
| `F.NOTEBOOK_EXEC` | ⚠️ | `notebooks/1_eda.ipynb` | **Lỗi thật (nhẹ)** — các cell trong `1_eda.ipynb` có `execution_count` không tuần tự. | Đã chạy lại tuần tự từ đầu bằng `jupyter nbconvert --execute --inplace` (`execution_count = 1..11`) và commit tại SHA **`36d5f88cb25d30195fac135f8efa740a1ef8e8eb`**. | `20233789` | **⚠️ → ✅ (`4/4` notebook tuần tự; FINAL Reproducibility đạt `6/6 ✅` 🟢 Xuất sắc)**. |

### B3. Review nội bộ qua PR

*Ghi nhận trung thực:* Trong quá trình làm việc, nhóm chủ yếu trao đổi trực tiếp và đẩy code tập trung qua 1 tài khoản đại diện (`jater522005-ops`), dẫn tới **chưa có đủ 2 PR nội bộ giữa các nhánh `gd` trên fork cá nhân có reviewer khác tác giả** — đây là điểm yếu về quy trình quản lý Git mà nhóm tự nhìn nhận. Nhóm đã có lịch sử review thực tế trên PR nộp bài lớp dẫn tới chuỗi commit sửa lỗi thật, được ghi nhận đầy đủ dưới đây cùng kế hoạch khắc phục:

| PR (link) | Tác giả | Reviewer | Nội dung review chính | Commit sửa | Bài học |
|---|---|---|---|---|---|
| `https://github.com/fossbk-spec/hmyt-project/pull/13` *(PR nháp M2 ban đầu)* | `nguyenlyhust` (`20233778`) | `jater522005-ops` (`20233789`) & kiểm tra CI | Sai `topic_slug` (`phan_loai_da_nhan_roi_loan_nhip_tim_ecg_12_chuyen_dao` thay vì `roi_loan_nhip_tim`) và mới chỉ có 1 file `submission.json`. | Chuyển sang nộp đầy đủ trên fork `jater522005-ops/hmyt-project` từ commit `ad9f264` (`submissions/roi_loan_nhip_tim_n02/`). | Luôn chạy `validate_submission.py` cục bộ và đối chiếu `topic_slug` với ngân hàng đề tài trước khi mở PR. |
| `https://github.com/fossbk-spec/hmyt-project/pull/32` *(PR review M4/Final)* | `jater522005-ops` (`20233789`) | Giảng viên môn học (`fossbk-spec`) | Chỉ ra 4 lỗi thật: (1) sai mục `zhang2021klabelsets` trong `.bib`; (2) lệch tài liệu tham khảo WHO / Zeng / Strodthoff giữa PDF và `.bib`; (3) `kiem_tra_lan_2.md` cũ lệch số `0,7006` vs `0,7014` & sai cột $\Delta$; (4) lý do `T.ECG_FILTER` chưa ghi vào bài báo. | Chuỗi commit sửa `4d0f041`, `c45dd69`, `0495189`, `09c6200`, `c63e6eb`, `90c56fb`, `faa9ad3`. | Mọi số liệu, bảng trích dẫn `.bib`, PDF và slide phải kiểm tra chéo tự động bằng `review_project.py --online` trước khi đẩy; không mở PR khi file tổng hợp còn số liệu cũ. |
| *Kế hoạch bổ sung trước Final:* 2 PR nội bộ trên fork (`gd6-evaluation-xai → submissions/...` và `gd7-ieee-paper → submissions/...`) | `20233789` (PR 1), `20233778` (PR 2) | `20233778` (PR 1), `20233789` (PR 2) | Rà soát chéo `references.bib`, `submission.json`, `requirements.txt` ghim `==`, `docs/ai_disclosure_log.md` và `1_eda.ipynb` Restart & Run All. | Chưa thực hiện — triển khai ngay sau khi hoàn tất KT3. | Tách rõ tác giả và reviewer trên 2 tài khoản GitHub khác nhau thay vì dùng chung 1 tài khoản upload web. |

### B4. Biomedical Reproducibility Checklist

| Mục (theo `.github/PULL_REQUEST_TEMPLATE.md`) | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
|---|---|---|---|
| Dữ liệu công khai/được cấp phép; nguồn, phiên bản, link; không định danh | **Đạt** | PTB-XL v1.0.1 (`https://physionet.org/content/ptb-xl/1.0.1/`, giấy phép CC BY 4.0 trong `data/LICENSE.txt`); `I.PHI` & `I.DATA_LICENSE` ✅; `.gitignore:192-196` chặn `data/`, `models/`; hồ sơ chỉ dùng MSSV (`submission.json:5-8`). | Không áp dụng — đã đạt. |
| Chia theo bệnh nhân + `assert` | **Đạt** | Chia theo `strat_fold` (`notebooks/2_preprocessing.ipynb` Cell 2 L57–68); `assert_patient_disjoint` (`src/data.py:30-48`), 3 `assert` tường minh (`notebooks/3_model_training_and_evaluation.ipynb` Cell 19 L20–22), unit test `src/test_training_components.py:13-17`; `M2.SPLIT_PATIENT` & `M2.SPLIT_ASSERT` ✅. | Không áp dụng — đã đạt. |
| Scaler/Imputer/chọn đặc trưng/SMOTE chỉ fit trên Train | **Đạt** | `age_train_mean/std` fit trên Train (`notebooks/2_preprocessing.ipynb` Cell 10 L13–22); `StandardScaler` fit trên Train (`notebooks/3_model_training_and_evaluation.ipynb` Cell 8 L46–49); không dùng SMOTE; `M2.LEAK_FIT` & `M2.LEAK_FILLNA` ✅. | Không áp dụng — đã đạt. |
| Cố định random seed | **Đạt** | `SEED = 42` (`notebooks/3_model_training_and_evaluation.ipynb` Cell 2 L10–12, Cell 19 L72–73); `default_rng(20260722)` & `default_rng(42)` (`notebooks/4_xai_and_results_visualization.ipynb` Cell 4 L53, Cell 24 L28); `F.SEED` ✅. | Không áp dụng — đã đạt. |
| `requirements.txt` cố định phiên bản; README có lệnh tái lập | **Đạt** | `README.md:49-115` có hướng dẫn cài đặt, chạy 4 notebook và `python -m pytest src -q` (`F.README_RUN` ✅); `requirements.txt` & `requirements-train.txt` đã ghim `==` `9/9` gói tại SHA `36d5f88` (`F.REQUIREMENTS` ✅). | Không áp dụng — đã đạt. |
| Sens, Spec, F1, ROC-AUC, PR-AUC + 95% CI | **Đạt** | Đầy đủ trên Test Fold 10 kèm `95% CI` Bootstrap `B=2.000` (cả cấp ECG trong `notebooks/4_xai_and_results_visualization.ipynb` Cell 4 & `15.12_N02_Final_Report.pdf` Mục IV.A–B, lẫn cụm `1.871` BN trong `reports/N02_phu_luc_bo_sung.md` Mục 6.1); `M4.METRICS` & `M4.CI` ✅. | Không áp dụng — đã đạt. |
| XAI + phân tích lỗi | **Đạt** | `1D Grad-CAM` ca đúng + 6 ca FP/FN, `Lead Saliency`, `Lead Occlusion 12×5`, `Temporal Attention`, `Deletion Test` (`0,3122` vs `0,4772`), 5 ma trận nhầm lẫn & Fairness (`notebooks/4_xai_and_results_visualization.ipynb` Cell 8–24); `M4.XAI` & `M4.ERROR_ANALYSIS` ✅. | Không áp dụng — đã đạt (ghi nhận hạn chế chưa có bác sĩ tim mạch đánh giá mù). |
| Số liệu truy vết được tới output | **Đạt** | `I.RESULT_TRACE` ✅ (`158/183` số liệu trong bảng báo cáo khớp trực tiếp output Notebooks 1–3; mọi số M4 khớp `notebook4_m4_cache.json` & `ablation_results_cache.json`). | Không áp dụng — đã đạt. |
| Trích dẫn có trong `.bib`, DOI đã xác minh | **Đạt** | Commit `36d5f88` đồng bộ đầy đủ 11 mục trong `report/references.bib` (`0` orphan citekey, **`10/10` DOI tạp chí xác minh qua Crossref** + `1` mục web WHO không có DOI theo đúng yêu cầu GV). | Không áp dụng — đã đạt. |
| AI Disclosure + `docs/ai_disclosure_log.md` | **Đạt (cần bổ sung tiêu đề PDF)** | Đã tạo `docs/ai_disclosure_log.md` tại SHA `36d5f88`, bảng khai báo AI trong `report/final.md:160-166` và KT3 Phần F (`F.AI_DISCLOSURE` nâng từ ❌ → ⚠️). | Thêm mục tiêu đề `"AI and AI-Assisted Technologies Disclosure"` vào bản PDF in cuối trước buổi bảo vệ. |

### B5. Review lại y văn

- **Bài thêm / bỏ giữa KT1 và KT2 (và cập nhật Final), lý do:**
  - *Từ KT1 sang KT2:* Mở rộng từ 5 bài y văn khởi động lên ma trận 11 bài (giai đoạn 2020–2026) để bao phủ thêm các hướng `1D vs 2D` (`narotamo2024deep`), `patient-level validation` (`hong2026ecg`), `hybrid ECG + demographics` (`alshaheen2025hybrid`), `multimodal Grad-CAM` (`duranay2026mmgradcam`), `stacked InceptionTime–BiGRU + external validation` (`diagnostics16172781`), `entropy 1D CNN` (`e23091121`) và `k-Labelsets SE-ResNet` (`yoo2021klabelsets`).
  - *Từ KT2 sang Final (sau review PR #32):* **Bỏ** bài `Zeng et al., 2026` (`zeng2026interpretable`) khỏi cả ma trận A2 và `.bib` vì không trích dẫn trong bài báo PDF và không có file PDF gốc trong `references/`; **thêm** mục `[1]` `WHO Cardiovascular Diseases Fact Sheet` (`who2025cvd`) vào `.bib` cho khớp báo cáo PDF; **sửa** `zhang2021klabelsets` → `yoo2021klabelsets` (`10.3390/app11167758`) và thống nhất `strodthoff2021deep` theo bản tạp chí **IEEE JBHI 2021**.
- **Cách chọn ngẫu nhiên 3 số liệu kiểm tra:** Chạy lệnh Python chuẩn cố định seed trên danh sách 10 bài A2:
  ```powershell
  python -c "import random; random.seed(42); print(sorted(random.sample(range(1, 11), 3)))"
  ```
  Kết quả trả về 3 bài: **`[1, 2, 5]`** (`#1 Wagner et al., 2020`; `#2 Strodthoff et al., 2021`; `#5 Al-Shaheen, 2025`).

| # bài (A2) | Số liệu trong ma trận | Vị trí trong PDF gốc (`references/`) | Khớp? |
|---|---|---|---|
| **#1** Wagner et al., 2020 (`wagner2020ptbxl`) | PTB-XL gồm `n = 21.837` bản ghi ECG 12 chuyển đạo dài `10 s` từ `18.885` bệnh nhân, `71` mã SCP-ECG. | `2020_PTB-XL...pdf`, **Trang 1 (Abstract & Background)** và **Trang 6 (Table 1, dòng cuối `PTB-XL (this work)`)**: `# ECG = 21837`, `# Leads = 12`, `# Patients = 18885`, `10 s`, `# Classes = 71`. | **Khớp 100%.** |
| **#2** Strodthoff et al., 2021 (`strodthoff2021deep`) | `xresnet1d101` và `InceptionTime` đạt `Macro AUROC > 0,925` (`~0,93`) trên bài toán 5 superclasses. | `2021_Deep Learning...pdf`, **Trang 5 (`tr. 1523`), Table I**, cột `super-diag.`: `xresnet1d101 = 0,928(05)`, `resnet1d_wang = 0,930(05)`, `ensemble = 0,934(05)`, nhưng **`inception1d = 0,921(06)`** *(cột `all` mới là `0,925(08)` và `sub-diag.` là `0,930(10)`)*. | **Khớp một phần (phát hiện sai lệch nhẹ ở `inception1d`):** đã ghi nhận đính chính — chỉ `xresnet1d101` (`0,928`) và `resnet1d_wang` (`0,930`) vượt `0,925` trên `super-diag.`, còn `inception1d` đạt `0,921`. |
| **#5** Al-Shaheen, 2025 (`alshaheen2025hybrid`) | `Accuracy = 98,8%`, `F1-score = 88,0%`, `AUC-ROC = 94,4%`, `Precision = 89,4%`, `Recall = 86,63%`; cột Dataset ghi `PTB-XL (n = 21.837)`. | `2025_A Hybrid...pdf`, **Trang 1 (Abstract)** & **Trang 14 (Table 3, dòng `The proposed model.`)**: `AUC-ROC 94,40`, `Precision 89,40`, `F1-Score 88,00`, `Recall 86,63`, `Accuracy 98,80`. Tuy nhiên **Trang 7 (Mục 5-2 & Table 2)** ghi dùng **PTB-XL v1.0.3 (`21.799` ECG / `18.869` BN)** với 5-fold GroupKFold. | **Hiệu năng khớp 100%, phát hiện sai cỡ mẫu trong cột Dataset:** đã đính chính `21.837 → 21.799` (v1.0.3) tại Mục 0.2. |

- **Kết quả kiểm DOI (`--online`):** `review_project.py --milestone final --online` ngày `2026-12-23` tại SHA `36d5f88` xác nhận **`10/10` DOI tạp chí** trong `references.bib` đều tồn tại và khớp tiêu đề trên Crossref (`0` DOI ma, `0` orphan citekey; mục duy nhất không có DOI là trang web WHO bổ sung theo yêu cầu GV).
- **So sánh với y văn bằng kết quả cuối & các điểm không công bằng:**
  - *So với Tassaddiq et al. (2026, #7 — `InceptionTime–CNN–BiGRU–Transformer`, `1,33M` params):* Trên PTB-XL Fold 10, nhóm đạt `Macro AUROC = 0,9011` (`95% CI cụm: 0,8924–0,9092`), `Micro-F1 = 0,7468`, `Macro Accuracy = 0,8638 (@tuned) / 0,8706 (@0,5)`, bám rất sát bài #7 (`AUROC 0,9083`, `Micro-F1 0,7517`, `Acc 0,8610`) trong khi giảm `32%` tham số (`905.158` vs `1,33M`). **Điểm không công bằng:** nhóm đã cách ly `532` ECG của `324` BN không ánh xạ (`n_test = 2.150`), và bài #7 có kiểm định ngoại viện `15.931` ECG (Ningbo) còn nhóm chưa có.
  - *So với Strodthoff et al. (2021, #2 — `xresnet1d101`, `super-diag. Macro AUROC = 0,928 ± 0,005`):* Mô hình nhóm (`0,9011`) vẫn thấp hơn mức sàn `~0,928` khoảng `0,027`. **Điểm không công bằng:** bài #2 dùng 100 Hz với cửa sổ trượt `2,5 s` và **Test-Time Augmentation (TTA)** lấy max trên nhiều cửa sổ chồng lấn (tr. 1521 Mục II.B), còn nhóm suy luận 1 lần duy nhất toàn chuỗi `5.000` mẫu 500 Hz không TTA và không dùng ensemble.
  - *So với Al-Shaheen (2025, #5 — `AUC-ROC 0,944`, `Acc 98,8%`):* **Không công bằng** do bài #5 dùng `5-fold GroupKFold` (không dùng holdout chuẩn Fold 10), dùng `MixUp/CutMix + oversample_multilabel` và chạy trên PTB-XL v1.0.3 (`21.799` ECG).

---

## C. Quản lý dự án

### C1. Kế hoạch so với thực tế

| Việc | Phụ trách | Mốc | Ngày dự kiến (KT2) | Ngày xong thực tế | Bằng chứng (commit/PR/issue) | Lệch (ngày) + lý do |
|---|---|---|---|---|---|---|
| Hoàn thiện `InceptionBiGRUClassifier` + tối ưu ngưỡng trên Val Fold 9 | `20233789` | M3 tuần 10 | `09/11/2026` | `09/11/2026` | `ecg-arrhythmia-multilabel@0ddcaff`, `746ceb4`; `hmyt-project@aece6cf` | **0 ngày** — Đúng hạn KT2. |
| Nghiên cứu loại bỏ (Exact-Parent Ablation 6 cấu hình + Paired Bootstrap + TensorBoard) | `20233789` | M3 tuần 10 | `12/11/2026` | `18/11/2026` | `ecg-arrhythmia-multilabel@dfb98bf`, `models/checkpoints/ablation_results_cache.json` | **Trễ +6 ngày** — Giới hạn GPU RTX 3050 4 GB VRAM (`~8,6 phút/epoch`), phải giảm ngân sách Ablation xuống 8 epoch và thiết kế cơ chế cache JSON. |
| Đánh giá đa độ đo M4 (`95% CI Bootstrap`, `Calibration`, `ECE/Brier`, Confusion Matrix, Fairness) | `20233789`, `20233778` | M4 tuần 12 | `20/11/2026` | `18/11/2026` (code) / `30/11/2026` (nộp fork) | `ecg-arrhythmia-multilabel@dfb98bf`, `hmyt-project@ad9f264` | **Code sớm -2 ngày; nộp fork trễ +10 ngày** — Do gặp lỗi xung đột tài khoản xác thực Git Credential Manager (`403`) khi đẩy lên fork. |
| Tích hợp XAI (`1D Grad-CAM` TP + 6 ca FP/FN, `Lead Occlusion`, `Deletion Test`) | `20233789` | M4 tuần 12 | `23/11/2026` | `18/11/2026` (code) / `30/11/2026` (nộp fork) | `notebooks/4_xai_and_results_visualization.ipynb`, `hmyt-project@ad9f264` | **Code sớm -5 ngày; nộp fork trễ +7 ngày** — Gộp đẩy chung gói M4 sau khi xử lý lỗi credential. |
| Viết báo cáo chuẩn IEEE (`N02_report.docx` / `15.12_N02_Final_Report.pdf`) & kiểm tra tái lập | `20233778`, `20233789` | Final tuần 15 | `07/12/2026` | `06/12/2026` (bản 1) / `15/12/2026` (bản sửa sau review) | `hmyt-project@3ea29f5`, `90c56fb`, `faa9ad3` | **Bản 1 sớm -1 ngày; bản sửa trễ +8 ngày** — Phát sinh vòng chỉnh sửa toàn diện theo góp ý PR #32 của giảng viên. |
| Hoàn thiện slide thuyết trình & chuẩn bị bảo vệ chung kết | `20233778`, `20233789` | Final tuần 15 | `14/12/2026` | `30/11/2026` (bản M4/Final) *(đang chỉnh lại cột $\Delta$)* | `hmyt-project@ad9f264` (`slides/roi_loan_nhip_tim_n02_slides.pdf`) | **Bản đầu sớm -14 ngày** — Cần cập nhật đồng bộ 5 giá trị cột $\Delta$ trên slide theo `0,7014`. |
| *Phát sinh 1:* Bổ sung `references/` (10 PDF) & chuyển unit test vào `src/` | `20233789` | M4/Final | Không có ở KT2 | `30/11/2026` | `hmyt-project@064e7c2` | Phát sinh nhằm chuẩn hóa cấu trúc `_TEMPLATE` và đối chiếu y văn. |
| *Phát sinh 2:* Viết Phụ lục bổ sung FAIR/TRIPOD+AI/PROBAST+AI, tính `CITL/Calibration Slope`, `Cluster Bootstrap` & `DCA` | `20233789`, `20233778` | Final | Không có ở KT2 | `07/12/2026` | `reports/N02_phu_luc_bo_sung.md`, `reports/N02_phu_luc_bo_sung.pdf` | Phát sinh để bù các chỉ số hiệu chuẩn & lợi ích lâm sàng còn thiếu trên mảng xác suất Test đã lưu. |
| *Phát sinh 3:* Xử lý góp ý PR #32 & làm Bài kiểm tra tổng hợp lần 3 | `20233789`, `20233778` | Final | Không có ở KT2 | `13–21/12/2026` | `hmyt-project@4d0f041..faa9ad3`, `reports/kiem_tra_lan_3.md` | Phát sinh theo review giảng viên và yêu cầu kiểm tra tổng hợp KT3. |

### C2. Kỷ luật Git

| Nhánh | Có? | SHA cuối (repo `hmyt-project` fork) |
|---|---|---|
| `gd1-proposal` | **Chưa có** | Không áp dụng — nhóm chưa tách nhánh riêng trên Git (KT1 nộp qua MS Teams & Drive) |
| `gd2-eda` | **Chưa có** | Không áp dụng — code EDA commit trực tiếp trên `main` (`ecg-arrhythmia-multilabel@88529ed`) |
| `gd3-preprocessing` | **Chưa có** | Không áp dụng — commit trên `main` (`ecg-arrhythmia-multilabel@88529ed`, `dfb98bf`) |
| `gd4-baseline` | **Chưa có** | Không áp dụng — commit trên `main` (`ecg-arrhythmia-multilabel@746ceb4`) |
| `gd5-proposed-model` | **Có** | `aece6cf39e9e7cd2aa30d9a64c4e0da4290efc12` (fork `jater522005-ops/hmyt-project`, nộp KT2 ngày `2026-11-09`) |
| `gd6-evaluation-xai` | **Chưa có** | Không áp dụng — code M4 commit trên `main` (`dfb98bf`) và đẩy vào nhánh nộp `submissions/roi_loan_nhip_tim-n02` (`ad9f264`) |
| `gd7-ieee-paper` | **Chưa có** | Không áp dụng — báo cáo IEEE nộp trên nhánh `submissions/roi_loan_nhip_tim-n02` (`faa9ad337dfa9e4a1d6b4a3fae4a170bf0d71615`) |

- **Issue báo cáo tuần:** `0 / 15` tuần trên GitHub Issues của fork *(nhóm trao đổi tiến độ nội bộ qua tin nhắn/Google Drive thay vì tạo GitHub Issue hàng tuần — đây là điểm yếu về kỷ luật Git mà nhóm ghi nhận trung thực)*.
- **Commit đúng quy ước `<type>(<scope>): <subject>`:**
  - Trên kho mã nguồn chính `ecg-arrhythmia-multilabel`: **`2 / 6` (`33,3%`)** (`746ceb4`, `dfb98bf`).
  - Trên nhánh nộp `submissions/roi_loan_nhip_tim-n02` của `hmyt-project` (`19b9324..faa9ad3`): **`2 / 14` (`14,3%`)** (`ad9f264`, `064e7c2`; 12 commit còn lại thao tác trên GitHub Web nên dùng thông điệp mặc định `Add files via upload`, `Update ...`).
  - Lệnh PowerShell đã dùng để đếm:
    ```powershell
    $msgs = git log --format='%s' 19b9324..faa9ad3 -- submissions/roi_loan_nhip_tim_n02
    ($msgs | Where-Object { $_ -match '^[a-z]+(\([^)]+\))?:\s.+' }).Count
    ```
- **Commit theo thành viên (alias, từ `git shortlog -sn`):**
  - `ecg-arrhythmia-multilabel` (`main`): `6` commit — `20233789` (alias tài khoản GitHub `jater522005-ops`).
  - `hmyt-project` (`19b9324..faa9ad3` trên `submissions/roi_loan_nhip_tim_n02/`): `14` commit — `20233789` (`jater522005-ops`); ngoài ra `20233778` (alias `nguyenlyhust`) tạo PR #13 ban đầu trên fork riêng. *(Giải trình: `20233778` biên tập phần báo cáo Word/PDF, khảo sát y văn, slide và gửi sang để `20233789` đóng gói & push tập trung lên 1 fork — nên lịch sử commit không phản ánh hết đóng góp viết báo cáo của `20233778`; nhóm sẽ sử dụng cả 2 tài khoản ở PR nội bộ cuối kỳ).*

### C3. Vai trò và đóng góp

| Vai trò CRediT (Khung Quản Lý & Rubric) | MSSV / alias | Sản phẩm chính | Bằng chứng | Khác KT1? |
|---|---|---|---|---|
| **Conceptualization & Methodology** (Định hình bài toán, thiết kế mô hình & Ablation) | `20233789`, `20233778` | Bài toán lâm sàng, ma trận y văn 10 bài, kiến trúc `InceptionTime–BiGRU–Attention + Clinical`, thiết kế Exact-Parent Ablation & giải trình không lọc ECG | `report/15.12_N02_Final_Report.pdf` (Mục I–III), `report/final.md` (A1–A4), `src/models.py:11-299` | Không đổi — đồng xây dựng từ KT1. |
| **Data Curation & Software** (Tiền xử lý, quản lý dữ liệu, lập trình pipeline & unit tests) | `20233789` (chính), `20233778` (Data Steward) | Toàn bộ `src/{data,models,engine,test_training_components}.py`, 4 notebook, quản lý checksum/DMP/từ điển dữ liệu | `ecg-arrhythmia-multilabel@dfb98bf`, `hmyt-project@064e7c2`, `reports/N02_phu_luc_bo_sung.md` | Rõ thêm vai trò Data Steward cho `20233778` từ KT3. |
| **Validation, Formal Analysis & Visualization** (Huấn luyện, thống kê 95% CI, Calibration, DCA, XAI) | `20233789` | Kết quả Baselines, Ablation + Paired Bootstrap/Holm, Calibration/CITL/Slope, Cluster Bootstrap, DCA, 1D Grad-CAM, Lead Occlusion & Deletion Test | `notebooks/3_model_training_and_evaluation.ipynb`, `notebooks/4_xai_and_results_visualization.ipynb`, `models/checkpoints/*.json,*.npz` | Mở rộng thêm M4 & XAI so với KT1. |
| **Writing & Project Administration** (Viết báo cáo IEEE, slide, trích dẫn `.bib`, điều phối) | `20233778` (chính), `20233789` (hiệu đính số liệu) | `report/15.12_N02_Final_Report.pdf`, `report/final.md`, `report/references.bib`, `slides/roi_loan_nhip_tim_n02_slides.pdf`, `reports/kiem_tra_lan_3.md` | `hmyt-project@3ea29f5`, `c45dd69`, `90c56fb`, `faa9ad3` | Không đổi — giữ vai trò PM & biên tập báo cáo từ KT1. |

### C4. Rủi ro và nhật ký quyết định

| Rủi ro (KT2 B5) | Điều đã xảy ra | Cách xử lý | Bằng chứng |
|---|---|---|---|
| *(Lưu ý trung thực: Mục B5 trong KT2 bản `aece6cf` bị bỏ trống — không liệt kê rủi ro)* | Phát sinh 3 rủi ro kỹ thuật lớn sau KT2: (1) GPU 4 GB VRAM chạy chậm (`~8,6 phút/epoch`) không thể huấn luyện lại 6 mô hình 15 epoch; (2) Sai lệch trích dẫn `.bib` (`zhang2021klabelsets`) và số liệu cũ (`0,7006`) khi nộp PR #32; (3) Lỗi xác thực Git Credential (`403`) và file `.tmp.npy` bị ngắt giữa chừng. | (1) Chạy 5 nhánh Ablation ở 8 epoch có cache JSON & `FORCE_RETRAIN=False`; (2) Rà soát lại 100% DOI qua Crossref và tính lại toàn bộ cột $\Delta$ theo `0,7014`; (3) Cấu hình `credential.https://github.com.username` cục bộ & kiểm chứng tái lập trực tiếp từ raw WFDB. | `models/checkpoints/ablation_results_cache.json`, `hmyt-project@064e7c2..faa9ad3`, `notebooks/2_preprocessing.ipynb` (Cell 17 guard). |

| Ngày | Quyết định kỹ thuật lớn | Phương án đã cân nhắc | Lý do chọn | Bằng chứng |
|---|---|---|---|---|
| `26/10/2026` | **Giữ nguyên tín hiệu ECG 500 Hz không lọc đường nền/Notch/Wavelet; chỉ chuẩn hóa `record-wise, lead-wise z-score`.** | (A) Lọc thông dải `0,5–40 Hz` + Notch `50 Hz`; (B) Lọc Wavelet; (C) Không lọc, chỉ chuẩn hóa Z-score. | Bảo toàn nguyên vẹn thành phần tần số thấp (`< 0,5 Hz`) của đoạn ST và sóng T phục vụ phân loại `MI` & `STTC`; đã thống nhất với giảng viên và phù hợp thực hành benchmark Strodthoff et al. (2021, tr. 1522). | `notebooks/2_preprocessing.ipynb` (Cell 11–13), `report/final.md:109-112`, `references/2021_Deep Learning...pdf` (tr. 1522). |
| `26/10/2026` | **Cách ly toàn bộ `532` ECG của `324` bệnh nhân có bản ghi `form/rhythm-only` (không ánh xạ vào 5 superclass).** | (A) Giữ lại như vector toàn `0`; (B) Chỉ xóa `407` bản ghi không ánh xạ; (C) Cách ly toàn bộ bệnh nhân có bản ghi không ánh xạ (`324` BN / `532` ECG). | Loại bỏ nhãn rỗng gây nhiễu BCE loss nhưng vẫn bảo toàn nguyên tắc tách biệt tuyệt đối ở cấp bệnh nhân (không để bệnh nhân xuất hiện rải rác giữa phần bị loại và phần giữ lại). | `notebooks/2_preprocessing.ipynb` (Cell 6 L12–25, Cell 8), `notebooks/3_model_training_and_evaluation.ipynb` (Cell 4 L12–41). |
| `04/11/2026` | **Kế thừa khung `InceptionTime–BiGRU–Attention` (bỏ khối Transformer nặng của Tassaddiq 2026) + thêm Late Fusion `[age_z, sex]` + tối ưu ngưỡng trên Val Fold 9.** | (A) Dùng nguyên Stacked Transformer (`1,33M` params); (B) ResNet1D thuần ECG; (C) `InceptionTime–CNN–BiGRU–Attention + Clinical` (`905.158` params) + per-label threshold tuning. | Phù hợp GPU 4 GB VRAM (nhẹ hơn `32%` tham số) nhưng vẫn đạt `Macro AUROC = 0,9011`, `Macro-F1 = 0,7014`, nâng `Macro Recall` từ `0,6506 → 0,7271`. | `src/models.py:112-221`, `src/engine.py:65-140`, `ecg-arrhythmia-multilabel@0ddcaff`. |
| `18/11/2026` | **Thiết kế Exact-Parent Ablation bằng cờ công tắc ngay trong `InceptionBiGRUClassifier` + cơ chế lưu cache JSON/NPZ.** | (A) Viết 5 class mạng rời nhau; (B) Thêm 4 cờ (`use_inception, use_bigru, use_attention_pool, use_clinical`) giữ 100% tương thích checkpoint `inception_bigru_best.pt`. | Đảm bảo so sánh công bằng chuẩn *exact-parent* (chỉ bật/tắt đúng 1 khối, không đổi kiến trúc nền) và có thể tái tạo toàn bộ bảng/hình nhanh mà không cần train lại 10 giờ. | `src/models.py:120-195`, `src/test_training_components.py:185-201`, `ecg-arrhythmia-multilabel@dfb98bf`. |

- **Rủi ro còn lại đến Final:**
  1. Đã khắc phục 5 lỗi đóng gói kỹ thuật ở commit `36d5f88` (`references.bib`, `submission.json`, `requirements*.txt`, `docs/ai_disclosure_log.md`, `1_eda.ipynb`); còn lại cần cập nhật lại 5 con số cột $\Delta$ Macro-F1 trên slide Ablation (`slides/roi_loan_nhip_tim_n02_slides.pdf`) theo mốc `0,7014` và chèn bảng CRediT/AI Disclosure vào PDF bài báo bản in cuối.
  2. Độ lệch hiệu chuẩn `Calibration Slope = 0,8019 < 1` và `CITL(MI) = +1,0131` (overconfidence nhẹ / under-prediction `MI`) chưa được hậu hiệu chuẩn (Platt/Temperature Scaling) trên tập Validation trước khi bảo vệ.
  3. Cần thực hiện thêm 2 PR review chéo nội bộ giữa 2 tài khoản thành viên trước khi đóng PR cuối kỳ.

---

## D. Quản lý dữ liệu nghiên cứu (RDM)

### D1. Vòng đời dữ liệu

| Giai đoạn / lớp ngang | Nhóm đã làm gì | Bằng chứng | Khoảng trống |
|---|---|---|---|
| **1. Lập kế hoạch / DMP** | Xác định bộ dữ liệu PTB-XL, tiêu chí chọn/loại 5 siêu lớp, quy tắc tách biệt thư mục `data/`, `models/`, `src/`, `reports/` trong `.gitignore` và viết Phụ lục quản lý dữ liệu theo FAIR. | `.gitignore:192-196`, `README.md:7-38`, `reports/N02_phu_luc_bo_sung.md` (Mục 1–2) | Trước KT3 chưa có tài liệu DMP độc lập 6 thành tố ngay từ đầu dự án (bổ sung hoàn chỉnh tại Mục D2). |
| **2. Thu thập** | Tải bản phát hành công khai **PTB-XL v1.0.1** từ PhysioNet (`21.837` ECG 500 Hz + `100 Hz` định dạng WFDB, `ptbxl_database.csv`, `scp_statements.csv`, `SHA256SUMS.txt`, `LICENSE.txt`). | `data/SHA256SUMS.txt` (`87.353` dòng), `data/RECORDS` (`43.673` dòng), `data/LICENSE.txt` (CC BY 4.0) | Không ghi lại nhật ký ngày giờ tải chính xác; tệp `ptbxl_database.csv` cục bộ sau đó bị mở/lưu bằng Excel đổi sang CRLF/`latin1` (xem D5). |
| **3. Xử lý và làm sạch** | Ánh xạ `scp_codes` → 5 nhãn nhị phân; phát hiện `407` bản ghi không ánh xạ → cách ly triệt để `324` BN (`532` ECG); loại `height` (`68,02%` thiếu) và `weight` (`56,82%` thiếu); điền khuyết `89` giá trị `age` bằng Train mean. | `notebooks/2_preprocessing.ipynb` (Cell 4–10), `data/processed/ptbxl_clinical_normalization_stats.json` | Mảng tiền xử lý 5,24 GB từng bị ngắt tạo file dở dang `.tmp.npy` (hàng `10.000+` bằng `0,0`), sau đó đã thêm cơ chế kiểm tra kích thước/guard ở Cell 17. |
| **4. Chuẩn hóa** | Chuẩn hóa ECG theo `record-wise, lead-wise z-score` (không lọc tín hiệu để bảo toàn đoạn ST), thay giá trị không hữu hạn bằng `0`; chuẩn hóa `age_z` theo thống kê Train (`mean = 59,5167`, `std = 16,8712`); giữ chuẩn WFDB & SCP-ECG. | `notebooks/2_preprocessing.ipynb` (Cell 10, 13, 15, 17), `src/data.py:170-175` | Chuẩn hóa Z-score theo bản ghi làm mất biên độ điện thế tuyệt đối (mV); chưa ánh xạ SCP-ECG sang SNOMED CT / ICD-10. |
| **5. Phân tích và tái lập** | Cố định `SEED = 42`, chia `strat_fold` kèm `assert_patient_disjoint`, lưu cache dự đoán (`notebook4_predictions_cache.npz`), cache Ablation (`ablation_results_cache.json`), TensorBoard logs (`runs/ptbxl_m3`) và 8 unit tests. | `src/test_training_components.py` (`8/8 passed`), `models/checkpoints/*.pt,*.json,*.npz`, kết quả tái lập A3 (`61,36s`, lệch `≤ 0,0005`) | `requirements.txt` chưa ghim `==`; chưa có Dockerfile/lockfile và chưa có script 1 dòng tự động tải + chạy toàn bộ từ đầu đến cuối. |
| **6. FAIR và chia sẻ** | Công khai mã nguồn, 4 notebook đã chạy, unit tests, báo cáo & slide trên GitHub (MIT License); giữ nguyên link PhysioNet & DOI cho dữ liệu gốc (CC BY 4.0); cung cấp bảng SHA-256 cho 9 artifact. | `https://github.com/jater522005-ops/ecg-arrhythmia-multilabel`, `README.md`, `reports/N02_phu_luc_bo_sung.md` (Mục 2.1) | Chưa xuất bản metadata machine-actionable (JSON-LD/RDF); checkpoint `.pt` (`10,9 MB`) vượt giới hạn `10 MB` của repo lớp nên chưa chia sẻ trực tiếp qua GitHub Release/Zenodo. |
| **7. Lưu trữ và hủy an toàn** | Lưu bản sao cục bộ dữ liệu/checkpoint (không đưa vào Git nhờ `.gitignore`), đồng bộ tài liệu báo cáo lên Google Drive nhóm (`02 Report/`) và mã nguồn trên GitHub. | `.gitignore:192-196`, `hmyt-project` fork | Chưa lập lịch rà soát/dọn dẹp định kỳ file tạm lớn (như `.tmp.npy` 5,24 GB) sau khi kết thúc học phần. |
| **Lớp ngang: quản trị** | Phân quyền thư mục rõ ràng (`data/processed/`, `models/checkpoints/`, `notebooks/`, `src/`, `reports/`); kiểm tra tự động trước commit bằng `validate_submission.py`. | `README.md:7-38`, `validate_submission.py` (`[PASSED]`) | Thiếu quy trình review PR 2 người nội bộ và thiếu GitHub Issues theo dõi tuần. |
| **Lớp ngang: bảo mật, riêng tư** | Chỉ sử dụng dữ liệu mở đã khử định danh HIPAA; không commit dữ liệu bệnh nhân; không ghi họ tên sinh viên trên repo công khai (chỉ dùng MSSV `20233789`, `20233778`); kiểm tra secret tự động (`validate_submission.py`). | `I.PHI` ✅, `S.MEMBERS` ✅, `.gitignore:151-152, 192-196` | Cần kiểm tra kỹ slide/PDF xuất ra để bảo đảm không sót siêu dữ liệu (Author property) chứa tên thật. |
| **Lớp ngang: pháp lý, đạo đức** | Tuân thủ đầy đủ giấy phép **CC BY 4.0** của PTB-XL (`data/LICENSE.txt`, trích dẫn `wagner2020ptbxl`) và **MIT License** cho mã nguồn; không thu thập dữ liệu bệnh nhân mới; nêu rõ "chỉ phục vụ nghiên cứu, không chẩn đoán lâm sàng". | `LICENSE`, `data/LICENSE.txt`, `I.DATA_LICENSE` ✅, `reports/N02_phu_luc_bo_sung.md` (Mục 4.1) | Cần ghi rõ lưu ý bản quyền khi chia sẻ PDF bài báo tham khảo trong `references/` (không commit file PDF bản quyền vào `bai_kiem_tra/` theo §3.2). |
| **Lớp ngang: Data Steward** | Phân công `20233778` làm đầu mối quản lý metadata, đối chiếu `SHA256SUMS.txt`, trích dẫn `.bib` và tuân thủ quy định quyền riêng tư trên repo nộp bài. | `submission.json`, `reports/N02_phu_luc_bo_sung.md`, bảng C3 | Chưa có lịch kiểm tra checksum tự động định kỳ trước mỗi cột mốc (đến KT3 mới phát hiện `ptbxl_database.csv` bị đổi CRLF và `.tmp.npy` bị ngắt). |

### D2. DMP rút gọn (≤ 2 trang)

1. **Loại dữ liệu:**
   - **Dữ liệu thô (Raw data, không chỉnh sửa, không commit lên Git):** Bộ dữ liệu **PTB-XL v1.0.1** gồm `21.837` bản ghi ECG nghỉ 12 chuyển đạo (10 giây, `500 Hz` và `100 Hz`) từ `18.885` bệnh nhân ở định dạng **WFDB** (`.dat`/`.hea`, `~3,1 GB` cho `records500/` + `records100/`), kèm metadata `ptbxl_database.csv` (`6,28 MB`, 28 cột), từ điển mã `scp_statements.csv` (`9,72 KB`, 71 mã) và tệp kiểm chứng `SHA256SUMS.txt` (`8,30 MB`, `87.353` dòng).
   - **Dữ liệu dẫn xuất (Derived data, gitignored trừ báo cáo/code):**
     - Mảng tín hiệu ECG 500 Hz chuẩn hóa Z-score (`ptbxl_recordwise_leadwise_zscore_500hz.npy`, `float32`, hình dạng `(21837, 5000, 12)`, `5,24 GB`); bảng chỉ mục & 5 nhãn nhị phân (`ptbxl_recordwise_leadwise_zscore_500hz_index.csv`, `1,21 MB`, `21.837` dòng); bảng đặc trưng lâm sàng (`ptbxl_clinical_features_age_zscore_sex_binary.csv`, `464,9 KB`); thống kê chuẩn hóa Train (`ptbxl_clinical_normalization_stats.json`, `259 B`).
     - Trọng số mô hình PyTorch (`.pt`): `inception_bigru_best.pt` (`10,94 MB`, `905.158` params), `resnet1d_ecg_baseline_best.pt` (`818 KB`, `198.213` params) và 5 checkpoint Ablation (`0,98–3,65 MB`).
     - Tệp kết quả định lượng: `baselines_eval_cache.json` (`7,25 KB`), `ablation_results_cache.json` (`49,77 KB`), `notebook4_predictions_cache.npz` (`44,12 KB`, xác suất & nhãn Val/Test `2.150 × 5`), `notebook4_m4_cache.json` (`4,07 KB`), log TensorBoard (`runs/ptbxl_m3`) và hình minh họa (`figures/*.png`).
2. **Công cụ, phần mềm, mã nguồn:**
   - Môi trường chạy thực nghiệm: `Python 3.12.14` (venv `.venv`), `PyTorch 2.5.1+cu121` (CUDA 12.1 trên RTX 3050 Laptop 4 GB VRAM), `wfdb 4.3.1` (đọc tín hiệu WFDB), `NumPy 2.5.3`, `Pandas 3.0.6`, `SciPy 1.18.1`, `scikit-learn 1.9.1`, `matplotlib`, `pytest`, `tensorboard`.
   - Mã nguồn tái lập: `src/data.py`, `src/models.py`, `src/engine.py`, `src/test_training_components.py` và 4 Jupyter Notebooks (`notebooks/1_eda.ipynb` → `4_xai_and_results_visualization.ipynb`), quản lý phiên bản bằng Git (`ecg-arrhythmia-multilabel@dfb98bf`).
3. **Chuẩn dữ liệu:**
   - **Chuẩn cấu trúc tín hiệu:** **WFDB (WaveForm DataBase)** của PhysioNet (`.dat` nhị phân 16-bit độ phân giải `1 μV/LSB`, đơn vị vật lý `mV` + `.hea` header chứa tần số lấy mẫu `500 Hz` và thứ tự chuẩn 12 chuyển đạo `I, II, III, aVR, aVL, aVF, V1–V6`).
   - **Chuẩn từ vựng chẩn đoán:** **SCP-ECG** (ISO 11073-91064:2009) gồm 71 mã mô tả trong `scp_statements.csv`, ánh xạ qua cột `diagnostic_class` thành 5 siêu lớp (`NORM, MI, STTC, CD, HYP`).
   - **Các chuẩn không sử dụng:** *Không áp dụng — HL7 FHIR, DICOM-ECG, LOINC, ICD-10, SNOMED CT* vì PTB-XL không phân phối dưới định dạng FHIR/DICOM và nhóm chỉ xây dựng mô hình phân loại 5 siêu lớp SCP-ECG (dù `scp_statements.csv` có cung cấp mã tham chiếu AHA/CDISC/DICOM). *Hệ quả đối với khả năng liên thông:* muốn tích hợp đầu ra mô hình vào hệ thống bệnh án điện tử (EHR/HIS) thực tế cần một lớp chuyển đổi (mapping) từ 5 siêu lớp SCP-ECG sang mã chẩn đoán **ICD-10** / **SNOMED CT** và đóng gói kết quả theo tài nguyên `Observation` / `DiagnosticReport` của **HL7 FHIR**.
4. **Bảo tồn, kho lưu trữ, thời hạn:**
   - **Dữ liệu thô:** Lưu trữ vĩnh viễn trên kho công khai PhysioNet có định danh DOI cố định (`https://doi.org/10.13026/x4td-x982`, phiên bản `1.0.1`); bản sao làm việc lưu cục bộ tại `data/` trên máy phát triển của `20233789`.
   - **Mã nguồn, notebook, báo cáo, slide:** Lưu trên GitHub (`jater522005-ops/ecg-arrhythmia-multilabel` và fork `jater522005-ops/hmyt-project`) có lịch sử commit SHA đầy đủ; bản sao báo cáo & `bai_kiem_tra/` đồng bộ trên Google Drive nhóm (`02 Report/Bai kiem tra/`).
   - **Dữ liệu dẫn xuất & trọng số mô hình:** Lưu cục bộ tại `data/processed/` và `models/checkpoints/` (kèm SHA-256 ghi trong `reports/N02_phu_luc_bo_sung.md` Mục 2.1); **không chia sẻ công khai** qua Git repo lớp do giới hạn dung lượng `< 10 MB/file` (checkpoint `inception_bigru_best.pt` nặng `10,94 MB`, mảng `.npy` nặng `5,24 GB`). Khi cần chia sẻ công khai dài hạn, sẽ đính kèm trọng số lên GitHub Releases hoặc Zenodo có DOI.
   - **Xử lý sau khi kết thúc học phần:** PTB-XL thuộc giấy phép mở **CC BY 4.0** (không yêu cầu hủy theo DUA hạn chế như MIMIC/ADNI); tuy nhiên nhóm sẽ xóa các tệp tạm/dẫn xuất nặng (`*.tmp.npy` 5,24 GB) trên máy cá nhân sau khi bảo vệ và giữ nguyên mã nguồn + báo cáo + checksum trên GitHub/Drive tối thiểu 2 năm phục vụ kiểm chứng học thuật.
5. **Truy cập, tái sử dụng, quyền riêng tư:**
   - **Giấy phép & căn cứ pháp lý:** Dữ liệu PTB-XL v1.0.1 phát hành theo **CC BY 4.0** (`data/LICENSE.txt`, đã được Hội đồng Đạo đức PTB phê duyệt công bố mở `PTB-2020-1` theo Wagner et al. 2020, tr. 3); mã nguồn phát hành theo **MIT License**.
   - **Trạng thái khử định danh:** Đã khử định danh tuân thủ HIPAA ngay từ nguồn (mã giả danh `patient_id`, `ecg_id`, `nurse`, `site`; tuổi `≥ 90` gom nhóm; `recording_date` dịch chuyển ngẫu nhiên theo bệnh nhân nhưng bảo toàn khoảng cách thời gian giữa các lần đo cùng bệnh nhân).
   - **Rủi ro tái định danh đặc thù với dữ liệu ECG / PTB-XL:** (a) **Văn bản tự do trong cột `report`** (tiếng Đức/Anh/Thụy Điển) có thể tiềm ẩn chi tiết lâm sàng hiếm hoặc ngày tháng tương đối; (b) **Chuỗi ngày đo `recording_date` kết hợp tuổi/giới/cơ sở (`site`)** trên các bệnh nhân có nhiều bản ghi (`2–10` ECG) tạo tổ hợp hiếm; (c) **Đặc tính sinh trắc học của sóng ECG 12 chuyển đạo 500 Hz** (hình thái QRS/P–T đặc thù từng cá thể) có nguy cơ liên kết chéo (linkage attack) nếu so khớp với hồ sơ ECG ngoài bệnh viện.
   - **Biện pháp nhóm đã áp dụng:** Không đưa cột `report`, `nurse`, `site`, `recording_date`, `height`, `weight` vào mô hình; không commit bất kỳ tệp dữ liệu nào lên GitHub (`.gitignore:192-196`); không gửi bản ghi bệnh nhân vào dịch vụ AI trực tuyến; ẩn danh toàn bộ tên sinh viên thành MSSV trên repo công khai.
6. **Giám sát thực hiện:**
   - **Data Steward:** Thành viên `20233778` (phối hợp kỹ thuật cùng `20233789`).
   - **Cơ chế kiểm tra định kỳ:** Trước mỗi cột mốc nộp bài, chạy tổ hợp 3 kiểm tra tự động: (1) `python -m pytest src -q` (kiểm tra `assert_patient_disjoint`, tính hữu hạn dữ liệu và hợp lệ nhãn); (2) `python scripts/validate_submission.py submissions/roi_loan_nhip_tim_n02` (kiểm tra dung lượng `< 10 MB`, không `.env`/secret, đúng schema `submission.json`); (3) đối chiếu SHA-256 tệp dữ liệu gốc với `data/SHA256SUMS.txt` và `review_project.py --online`. Bằng chứng: kết quả `[PASSED]`, `8/8 passed` và bảng SHA-256 tại Mục A1 & D4.

> **Bổ sung điểm thưởng (+0,5 điểm) — maDMP (`report/bai_kiem_tra/dmp.json`):** Toàn bộ 6 thành tố DMP trên đã được chuyển đổi thành tệp `bai_kiem_tra/dmp.json` theo chuẩn **RDA DMP Common Standard v1.2** (`maDMP-schema-1.2.json`, phủ đủ 4 thực thể dữ liệu: PTB-XL v1.0.1 thô, mảng 500 Hz & lâm sàng dẫn xuất, checkpoints & evaluation caches, và mã nguồn/tài liệu tái lập).
> - **Lệnh kiểm chứng hợp lệ JSON Schema đã chạy (`2026-12-23`, kết quả `ERROR COUNT: 0`):**
>   ```powershell
>   python -c "import json, urllib.request, jsonschema; s = json.loads(urllib.request.urlopen('https://raw.githubusercontent.com/RDA-DMP-Common/RDA-DMP-Common-Standard/master/examples/JSON/JSON-schema/1.2/maDMP-schema-1.2.json').read()); d = json.load(open('submissions/roi_loan_nhip_tim_n02/report/bai_kiem_tra/dmp.json', encoding='utf-8')); errs = list(jsonschema.Draft202012Validator(s, format_checker=jsonschema.FormatChecker()).iter_errors(d)); print('ERROR COUNT:', len(errs))"
>   ```

### D3. Protocol – DMP – CRF và từ điển dữ liệu

| Vai trò | Tài liệu của nhóm (đường dẫn) |
|---|---|
| **Protocol** *(nghiên cứu làm gì, vì sao, thiết kế thực nghiệm)* | `report/15.12_N02_Final_Report.pdf` (Mục I–III), `report/final.md` (Phần A & B), đề cương KT1 (`kiem_tra_lan_1.pdf`) |
| **DMP** *(dữ liệu được thu thập, lưu trữ, kiểm soát & chia sẻ thế nào)* | Mục D2 của `kiem_tra_lan_3.md` này và `reports/N02_phu_luc_bo_sung.md` (Mục 1–2) |
| **CRF / bảng biến** *(cấu trúc các trường giá trị thu nhận cho mỗi mẫu tại $T_0$)* | Schema bảng `data/ptbxl_database.csv` (28 cột, mô tả tại Wagner et al. 2020 Table 2), từ điển mã `data/scp_statements.csv`, kết hợp bảng dẫn xuất `data/processed/ptbxl_recordwise_leadwise_zscore_500hz_index.csv` và `ptbxl_clinical_features_age_zscore_sex_binary.csv` |

**Từ điển dữ liệu (bao phủ toàn bộ biến đầu vào mô hình và mọi trường metadata dùng chia tập, gán nhãn, lọc & kiểm định trên `n = 21.837` bản ghi gốc):**

| Tên biến | Định nghĩa | Kiểu | Đơn vị | Miền giá trị / mã hóa | Có tại $T_0$? | Nguồn (cột/thẻ gốc) | % thiếu (`n=21.837`) |
|---|---|---|---|---|---|---|---|
| `ecg` (12 chuyển đạo) | Sóng điện tâm đồ nghỉ 12 chuyển đạo dài 10 s tại 500 Hz | `float32`, `(12, 5000)` | Gốc `mV` (`1 μV/LSB`) → z-score (không thứ nguyên) | Chuỗi liên tục; thứ tự `I, II, III, aVR, aVL, aVF, V1–V6`; không hữu hạn → `0` | **Có** | `records500/<filename_hr>.dat,.hea` (WFDB) | `0,00%` |
| `age` → `age_z` | Tuổi bệnh nhân tại thời điểm đo ECG; chuẩn hóa Z-score theo Train | `float32` | Năm → độ lệch chuẩn (so với Train) | Gốc `2–95` tuổi (`204` bản ghi `≥ 90`); thiếu điền `59,5167`, chia `16,8712` | **Có** | `ptbxl_database.csv:age` | `0,41%` (`89` ca) |
| `sex` | Giới tính sinh học của bệnh nhân | `float32` / nhị phân | Mã phân loại | `0` = Nam (`11.379`), `1` = Nữ (`10.458`) | **Có** | `ptbxl_database.csv:sex` | `0,00%` |
| `ecg_id` | Mã định danh duy nhất cho mỗi bản ghi ECG | `int64` | Định danh (khóa chính) | `1..21837` (không đưa vào mô hình) | **Có** | `ptbxl_database.csv:ecg_id` | `0,00%` |
| `patient_id` | Mã giả danh bệnh nhân (phục vụ chia tập & bootstrap cụm) | `int64` | Định danh giả danh | `18.885` giá trị duy nhất (không đưa vào mô hình) | **Có** | `ptbxl_database.csv:patient_id` | `0,00%` |
| `filename_hr` | Đường dẫn tương đối tới cặp tệp WFDB 500 Hz | `string` | Đường dẫn tệp | `records500/00000/..._hr` | **Có** | `ptbxl_database.csv:filename_hr` | `0,00%` |
| `height` | Chiều cao bệnh nhân *(bị loại khỏi mô hình)* | `float64` | `cm` | Dữ liệu dương; PTB-XL đã xóa ca có BMI `> 40` | **Có** (nhưng thiếu nhiều) | `ptbxl_database.csv:height` | `68,02%` (`14.854`) |
| `weight` | Cân nặng bệnh nhân *(bị loại khỏi mô hình)* | `float64` | `kg` | Dữ liệu dương | **Có** (nhưng thiếu nhiều) | `ptbxl_database.csv:weight` | `56,82%` (`12.408`) |
| `strat_fold` | Chỉ số fold phân tầng 10 phần cấp bệnh nhân do PTB-XL cấp | `int64` | Nhãn fold | `1–8` (Train), `9` (Val), `10` (Test); bệnh nhân cùng 1 fold | **Không** (metadata chia tập) | `ptbxl_database.csv:strat_fold` | `0,00%` |
| `scp_codes` | Từ điển mã SCP-ECG và độ tin cậy (`0–100`) do bác sĩ gán | `dict[str, float]` | Mã SCP-ECG / `%` | 71 mã chuẩn ISO 11073-91064; chỉ dùng tạo nhãn đích $Y$ | **Không** (sau $T_0$) | `ptbxl_database.csv:scp_codes` | `0,00%` |
| `NORM, MI, STTC, CD, HYP` | Vector nhãn đích đa nhãn 5 siêu lớp chẩn đoán | `float32`, `{0,1}^5` | Nhị phân | `0` = không có, `1` = có; bản ghi tổng `= 0` (`407` ca) dẫn tới cách ly bệnh nhân | **Không** (biến kết cục $Y$) | Ánh xạ `scp_codes` qua `scp_statements.csv:diagnostic_class` | `0,00%` (sau cách ly) |
| `validated_by_human` | Cờ xác nhận bản ghi đã được bác sĩ tim mạch thẩm định | `bool` | Nhị phân | `True` (`16.094` / `73,7%`), `False` (`5.743` / `26,3%`); Fold 9–10 ưu tiên `True` | **Không** (sau $T_0$) | `ptbxl_database.csv:validated_by_human` | `0,00%` |
| `site`, `device` | Mã cơ sở thu thập (giả danh) và đời máy đo ECG Schiller AG | `float/string` | Mã phân loại | `51` cơ sở (`site`), `11` dòng thiết bị (`CS100 3`, `CS-12`, …) | **Có** (chỉ dùng kiểm toán, không đưa vào $X$) | `ptbxl_database.csv:site, device` | `site`: `0,08%` (`18`); `device`: `0,00%` |
| `recording_date` | Ngày giờ đo ECG đã dịch chuyển ngẫu nhiên theo bệnh nhân | `datetime` | Thời gian (ẩn danh) | Gốc thực `10/1989–06/1996`; sau dịch chuyển `1984–2001` | **Có** (chỉ kiểm toán, không đưa vào $X$) | `ptbxl_database.csv:recording_date` | `0,00%` |

### D4. Truy vết nguồn gốc (Provenance)

- **Sơ đồ luồng số lượng (`n bệnh nhân / n mẫu`):**

```mermaid
flowchart TD
    R["PTB-XL v1.0.1 gốc: 21.837 ECG / 18.885 bệnh nhân (KT1 EDA)"] --> M["Ánh xạ 5 siêu lớp SCP-ECG (2_preprocessing.ipynb Cell 4)"]
    M --> Q["Cách ly Quarantine: 532 ECG / 324 bệnh nhân (gồm 407 ECG không ánh xạ + 125 ECG cùng BN)"]
    M --> C["Tập mô hình hóa sạch: 21.305 ECG / 18.561 bệnh nhân"]
    C --> TR["Train (Fold 1–8): 17.005 ECG / 14.772 BN (1.613 BN có 2–10 ECG)"]
    C --> VA["Validation (Fold 9): 2.150 ECG / 1.918 BN (186 BN có 2–5 ECG)"]
    C --> TE["Test (Fold 10): 2.150 ECG / 1.871 BN (216 BN có 2–6 ECG)"]
```

*(Khớp 100% giữa EDA ở KT1 `21.837 / 18.885`, quy trình cách ly ở Notebook 2 `532 / 324` và cỡ mẫu Train/Val/Test `17.005 / 2.150 / 2.150` ở KT2 B1 và báo cáo cuối).*

- **Phiên bản + checksum (so với KT2 C1):**
  - **Có 2 điểm khác/đính chính so với KT2 C1:** (1) Phiên bản thực tế được xác minh là **PTB-XL v1.0.1** (`21.837` ECG, DOI `10.13026/x4td-x982`), không phải `v1.0.3` (`21.799` ECG) như KT2 C1 ghi nhầm; (2) Khi đối chiếu với `data/SHA256SUMS.txt` gốc của PhysioNet, `data/scp_statements.csv` (`ad05b0b1...`) **khớp 100%**, nhưng `data/ptbxl_database.csv` cục bộ (`65ce0994...`, trùng số đã ghi ở KT2 C1) **khác hash gốc PhysioNet (`cd9bf4e6...`)** do từng bị lưu lại CRLF/`latin1` trên Windows. Các checksum artifact dẫn xuất (`index.csv: 2b412661...`, `clinical.csv: 5991354f...`, `stats.json: 4cede34b...`) **giữ nguyên không đổi** so với KT2 C1; bổ sung mới checksum của `inception_bigru_best.pt` (`a690be1e...`) và `notebook4_predictions_cache.npz` (`ddb03f3d...`).

| Quyết định làm sạch | Số mẫu bị ảnh hưởng | `file:dòng` | Lý do |
|---|---|---|---|
| Cách ly bệnh nhân có bản ghi `form/rhythm-only` (không có nhãn trong 5 siêu lớp) | **`532` ECG của `324` bệnh nhân** (`407` bản ghi tổng nhãn `= 0` + `125` bản ghi khác của cùng `324` BN) | `notebooks/2_preprocessing.ipynb` [Cell 6, dòng 12–25]; `notebooks/3_model_training_and_evaluation.ipynb` [Cell 4, dòng 12–34] | Loại mẫu không có nhãn đích nhưng vẫn giữ 100% phân tách cấp bệnh nhân giữa tập sạch và tập cách ly. |
| Loại bỏ biến `height`, `weight` (và BMI) khỏi nhánh lâm sàng | Toàn bộ `21.837` bản ghi (`height` thiếu `14.854` / `68,02%`; `weight` thiếu `12.408` / `56,82%`) | `notebooks/1_eda.ipynb` [Cell 6]; `notebooks/2_preprocessing.ipynb` [Cell 10] | Tỷ lệ khuyết thiếu quá lớn (`> 56%`); điền khuyết đơn giản sẽ tạo nhiễu mạnh và làm sai lệch phân bố lâm sàng. |
| Điền khuyết tuổi (`age`) bằng trung bình Train (`59,5167`) trước khi chuẩn hóa Z-score (`std = 16,8712`) | **`89` bản ghi (`0,41%`)** thiếu `age` trên toàn bộ dữ liệu | `notebooks/2_preprocessing.ipynb` [Cell 10, dòng 13–22] | Tỷ lệ thiếu rất nhỏ (`< 0,5%`); chỉ fit `mean/std` trên Train Fold 1–8 để đảm bảo Zero Data Leakage. |
| Thay thế giá trị không hữu hạn (`NaN`/`Inf`) hoặc kênh hằng số (`std < 1e-8`) bằng `0,0` sau chuẩn hóa Z-score | Áp dụng kiểm tra phòng ngừa trên toàn bộ `21.837 × 12` kênh (`0` giá trị bất thường lọt vào tensor huấn luyện) | `notebooks/2_preprocessing.ipynb` [Cell 13, dòng 1–32]; `src/data.py:170-175` | Chống chia cho `0` và ngăn `NaN` lan truyền làm hỏng gradient trong quá trình huấn luyện GPU. |

### D5. Lỗi thượng nguồn

- **Lỗi thật nhóm gặp phải:** Hai lỗi thượng nguồn liên quan trực tiếp đến quản trị toàn vẹn dữ liệu nguồn và dữ liệu dẫn xuất:
  1. **Biến đổi tệp metadata gốc (`data/ptbxl_database.csv`) & ghi nhầm phiên bản dữ liệu:** Tệp `ptbxl_database.csv` từng được mở/lưu trên Windows (Excel) làm thay đổi ký tự xuống dòng LF → CRLF và mã hóa UTF-8 → `latin1` (gây lỗi `UnicodeDecodeError: byte 0xb7` khi đọc mặc định UTF-8 ở script kiểm toán và lệch SHA-256 cục bộ `65ce0994...` so với `SHA256SUMS.txt` gốc `cd9bf4e6...`), đồng thời KT2 C1 ghi nhầm phiên bản `v1.0.3` thay vì `v1.0.1`.
  2. **Tệp mảng tiền xử lý ghi dở dang (`ptbxl_recordwise_leadwise_zscore_500hz.tmp.npy`):** Do chạy lại Cell 17 của `2_preprocessing.ipynb` rồi ngắt giữa chừng (trước khi có cờ `FORCE_REMATERIALIZE = False`), tệp `.tmp.npy` (`5,24 GB`) chỉ ghi tới khoảng dòng `10.000`, các hàng còn lại (gồm toàn bộ Test Fold 10) bằng `0,0` — khiến lần chạy kiểm chứng tái lập đầu tiên dùng nhầm `.tmp.npy` bị tụt `Macro AUROC` từ `0,9011` xuống **`0,7023`**.
- **Phát hiện ở đâu, khi nào:** Phát hiện lần lượt vào ngày `07/12/2026` (khi đối chiếu `SHA256SUMS.txt` cho Phụ lục FAIR) và ngày `21/12/2026` (khi chạy tái lập A3 bằng script kiểm chứng trên máy cục bộ).
- **Gốc ở giai đoạn:** Giai đoạn **2 (Thu thập)** đối với `ptbxl_database.csv` và Giai đoạn **3–4 (Xử lý & chuẩn hóa)** đối với tệp `.tmp.npy`.
- **Chi phí sửa:** `~2 giờ công` kiểm toán đối chiếu `SHA256SUMS.txt`, viết cơ chế bảo vệ `FORCE_REMATERIALIZE = False` (commit `dfb98bf` ở `2_preprocessing.ipynb` Cell 17), đính chính phiên bản `v1.0.1` trong `final.md` & `N02_phu_luc_bo_sung.md`, và chạy tái lập lại trực tiếp từ raw WFDB (`61,36s`) xác nhận kết quả thật `Macro AUROC = 0,9011` không bị ảnh hưởng (vì mô hình gốc đã được huấn luyện từ tệp `.npy` đầy đủ trước khi xảy ra sự cố ngắt cell).
- **Mục DMP lẽ ra đã chặn được lỗi:** **DMP Thành tố 4 (Bảo tồn & kiểm chứng phiên bản/checksum)** — nếu đặt quyền chỉ đọc (`read-only`) cho thư mục `data/` thô ngay sau khi tải, chạy kiểm tra tự động khớp `SHA256SUMS.txt` ngay bước đầu pipeline, và dùng cơ chế ghi nguyên tử (*atomic write* chỉ đổi tên `.tmp.npy → .npy` sau khi đủ `21.837` bản ghi + kiểm tra checksum) thì cả hai lỗi thượng nguồn trên đã bị chặn ngay lập tức.

---

## E. Tổng hợp và tự thẩm định

### E1. Chuỗi lập luận

| Câu hỏi (KT1) | Gap | Phương pháp | Kết quả (metric chính, 95% CI trên Test Fold 10 `n = 2.150`) | Hạn chế |
|---|---|---|---|---|
| Có thể phân loại đa nhãn 5 nhóm bệnh ECG (`NORM, MI, STTC, CD, HYP`) từ ECG 12 chuyển đạo 500 Hz + `[age_z, sex]` đạt hiệu năng & độ nhạy cao hơn các baseline thuần ECG trong khi bảo đảm Zero Data Leakage không? | **G1** (mất đặc trưng đa tỷ lệ & chuỗi dài), **G2** (mất cân bằng lớp & ngưỡng cứng 0,5), **G3** (thiếu fusion lâm sàng chống rò rỉ & XAI định lượng) | Chia `strat_fold` + cách ly `324` BN `form/rhythm-only` + `assert_patient_disjoint`; giữ 500 Hz không lọc + `record-wise z-score`; `InceptionTime–CNN–BiGRU–Attention + Clinical Late Fusion` (`905.158` params); chọn checkpoint theo `Val Macro AUPRC`; tối ưu ngưỡng trên Val Fold 9; Exact-Parent Ablation & 1D Grad-CAM / Occlusion / Deletion Test | **Vượt cả 2 Baseline thuần ECG:** `Macro AUPRC = 0,7620` (95% CI cụm `1.871` BN: `0,7437–0,7809`, vs B1 `0,6164`, B2 `0,7554`); `Macro AUROC = 0,9011` (`0,8924–0,9092`); `Macro-F1 = 0,7014` (`0,6850–0,7168`); `Macro Sensitivity = 0,7271` (`0,7079–0,7462`); `Macro Specificity = 0,8908` (`0,8836–0,8976`); `Macro ECE = 0,0499`; `Macro Brier = 0,0976`; `Net Benefit > max(0, All)` trên dải ngưỡng rộng; `Grad-CAM Deletion AUC = 0,3122` vs ngẫu nhiên `0,4772`. | Chưa kiểm định ngoài; `HYP` còn yếu (`AUPRC 0,4536`, `F1 0,4500`); nhánh lâm sàng chưa đạt ý nghĩa thống kê (`ΔF1 = -0,0037`, `p = 1,0`); lệch hiệu chuẩn (`Macro Slope = 0,8019`, `CITL(MI) = +1,0131`); chưa thẩm định mù bởi bác sĩ tim mạch. |

- **Kết quả có trả lời được câu hỏi lâm sàng ở KT1 không, ở mức nào:** **Có, ở mức thẩm định nội bộ (internal validation) trong nghiên cứu học thuật.** Mô hình đề xuất vượt rõ rệt cả 2 mô hình Baseline thuần ECG (`+0,1456` AUPRC / `+0,2113` F1 so với `LogisticRegression`; `+0,0066` AUPRC / `+0,0617` F1 so với `ResNet1D` sau tối ưu ngưỡng), duy trì Zero Data Leakage tuyệt đối và cung cấp bằng chứng XAI định lượng có độ trung thực cao. Tuy nhiên, **chưa đủ điều kiện kết luận sẵn sàng triển khai lâm sàng** do chưa có kiểm định ngoại viện, đóng góp của `[age_z, sex]` nhỏ, `HYP` còn hạn chế và xác suất đầu ra cần hậu hiệu chuẩn trước khi dùng hỗ trợ quyết định thực tế.

### E2. PROBAST+AI lần 2

| Miền | Nguy cơ ở KT2 (C3) | Nguy cơ hiện nay | Lý do thay đổi | Bằng chứng |
|---|---|---|---|---|
| **Người tham gia và nguồn dữ liệu** | Thấp (nội viện) / Không rõ (ngoại viện) | **Thấp (nội viện) / Cao–Không rõ (tính áp dụng ngoại viện)** | Giữ vững Zero Leakage trên Fold 10 (`1.871` BN), nhưng đánh giá chặt chẽ hơn tác động của việc cách ly `532` ECG (`324` BN) làm thu hẹp phổ ca bệnh và sự vắng mặt của tập kiểm định ngoài (khác thiết bị Schiller AG / khác quốc gia). | `notebooks/2_preprocessing.ipynb` (Cell 6, 8), `reports/N02_phu_luc_bo_sung.md` (Mục 5). |
| **Biến dự báo** | Thấp | **Thấp (chống rò rỉ) / Trung bình (mất biên độ mV)** | Xác nhận `age_z` fit đúng Train (`src/data.py` + `8/8` unit tests), nhưng nhận diện rõ hạn chế sinh lý: chuẩn hóa Z-score từng bản ghi làm mất biên độ điện thế tuyệt đối (mV) — yếu tố trực tiếp liên quan đến tiêu chuẩn điện thế phì đại thất (`HYP`, vd. Sokolow–Lyon). | `notebooks/2_preprocessing.ipynb` (Cell 10, 13), `reports/N02_phu_luc_bo_sung.md` (Mục 5). |
| **Kết cục** | Thấp | **Thấp (không incorporation bias) / Không rõ (chuẩn vàng lâm sàng)** | Nhãn tách biệt hoàn toàn với đầu vào, nhưng kiểm toán dữ liệu gốc phát hiện `26,3%` bản ghi PTB-XL không có cờ `validated_by_human = True` và `31,2%` xuất phát từ báo cáo tự động; chưa đối chiếu chuẩn vàng độc lập (troponin/siêu âm tim). | `data/ptbxl_database.csv` audit (`16.094 True / 5.743 False`), Wagner et al. (2020, tr. 12). |
| **Phân tích** | Thấp (leakage) / **Cao** (thiếu 95% CI, Calibration, Brier, `HYP`) | **Trung bình (đã cải thiện mạnh so với KT2)** | Đã khắc phục toàn bộ khoảng trống ở KT2 về `95% CI` (kể cả Bootstrap cụm `1.871` BN), `Calibration Curve`, `ECE/Brier`, `CITL/Slope` từng nhãn và `DCA`. Tuy nhiên vẫn còn mức nguy cơ Trung bình vì: (1) phát hiện lệch hiệu chuẩn thật (`Macro Slope = 0,8019 < 1`, `CITL(MI) = +1,0131`); (2) chênh lệch epoch Ablation (`8` vs `15` epoch); (3) chưa thử hàm loss cân bằng riêng cho `HYP`. | `notebooks/4_xai_and_results_visualization.ipynb`, `reports/N02_phu_luc_bo_sung.md` (Mục 6.1–6.3), `ablation_results_cache.json`. |

### E3. Ba điểm yếu lớn nhất

| # | Điểm yếu | Bằng chứng | Ảnh hưởng tới kết luận | Sửa trước Final? |
|---|---|---|---|---|
| 1 | **Chưa có kiểm định ngoại viện (External Validation) và hiệu năng nhãn hiếm `HYP` còn thấp** (cộng thêm chuẩn hóa Z-score làm mất biên độ điện thế mV và cách ly `532` ECG `form/rhythm-only`). | `notebooks/4_xai_and_results_visualization.ipynb` Cell 4 (`HYP AUPRC = 0,4536`, `F1 = 0,4500`, `Recall = 0,4791`); `report/15.12_N02_Final_Report.pdf` Mục IV.G. | Giới hạn kết luận chỉ ở mức thẩm định nội bộ trên quần thể Đức (PTB-XL); chưa chứng minh được khả năng khái quát hóa khi chuyển sang bệnh viện/thiết bị khác (như bài #7 đã sụt `~10%` Micro-F1 trên Ningbo). | **Không sửa hoàn toàn được trước Final** (giới hạn thời gian & quyền dữ liệu ngoại viện); đã trình bày minh bạch trong phần Hạn chế & hướng phát triển. |
| 2 | **Lệch hiệu chuẩn xác suất hệ thống (`Calibration Slope < 1`, `MI` bị under-prediction) và bất đồng nhất ngân sách epoch giữa Full Model (`15` epoch) với 5 nhánh Ablation (`8` epoch).** | `reports/N02_phu_luc_bo_sung.md` Mục 6.2 (`Macro Slope = 0,8019`, `CITL(MI) = +1,0131`, `O/E = 1,400`); `ablation_results_cache.json` (`best_epoch = 8` cho các nhánh Ablation vs `12/15` cho Full Model). | Xác suất thô chưa đủ tin cậy để diễn giải trực tiếp thành nguy cơ lâm sàng nếu chưa hậu hiệu chuẩn; một phần chênh lệch Ablation có thể chịu ảnh hưởng nhẹ từ số epoch ngắn hơn trên GPU 4 GB VRAM. | **Sửa được một phần trước Final:** có thể bổ sung ngay bước hậu hiệu chuẩn **Platt/Temperature Scaling** trên Val Fold 9 (chạy `< 5s` từ mảng logits/xác suất đã lưu) mà không cần train lại mô hình. |
| 3 | **Kỷ luật Git/PR nội bộ và một số chi tiết trình bày cuối kỳ** (chưa đủ nhánh `gd1–gd4, gd6–gd7`, `0` GitHub Issues tuần, chưa đủ 2 PR review chéo giữa 2 tài khoản, slide Ablation cần sửa 5 số $\Delta$ theo `0,7014`). | `review_project.py` tại `36d5f88` (`M1.GIT` ⚠️, `F.CREDIT` ⚠️; đã xử lý xong 5 lỗi kỹ thuật `S.MANIFEST` ✅, `F.REQUIREMENTS` ✅, `F.NOTEBOOK_EXEC` ✅, `I.CITATION_INTEGRITY` ⚠️ 10/10 DOI, `F.AI_DISCLOSURE` ⚠️ có `docs/ai_disclosure_log.md`). | Ảnh hưởng tới điểm quy trình Git & hình thức trình bày dù lõi kỹ thuật/tái lập đã đạt 🟢 Xuất sắc (`6/6 ✅`). | **Sửa được phần còn lại trước bảo vệ Final** (trừ lịch sử nhánh `gd1–gd4` quá khứ): cập nhật cột $\Delta$ trên slide, thêm bảng CRediT/AI Disclosure vào PDF bài báo và thực hiện 2 PR review chéo nội bộ. |

---

## F. Khai báo dùng AI

Nhóm cam kết chịu trách nhiệm **100%** về tính chính xác khoa học, số liệu, trích dẫn và mã nguồn trong toàn bộ dự án và bài kiểm tra này.

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| **Google Gemini** | Tra cứu giải thích lý thuyết y sinh (ECG 12 chuyển đạo, mã SCP-ECG, sinh lý đoạn ST), khung FAIR, TRIPOD+AI, PROBAST+AI và RDM/DMP. | Đối chiếu trực tiếp với giáo trình ET4248, sách RDM Chương 1, bài gốc PTB-XL (`wagner2020ptbxl`) và xác minh toàn bộ DOI bằng Crossref API. |
| **GitHub Copilot** | Gợi ý cấu trúc mã nguồn giai đoạn đầu cho EDA, tiền xử lý và module hóa `src/`. | Chạy trực tiếp trên dữ liệu PTB-XL thật trong Notebooks 1–2 và kiểm chứng tự động bằng bộ `pytest src -q` (`8/8 passed`). |
| **Google Antigravity** | Hỗ trợ lập trình Baselines, Exact-Parent Ablation, XAI định lượng (`1D Grad-CAM`, `Lead Occlusion`, `Deletion Test`), tính bổ sung `CITL/Calibration Slope/Cluster Bootstrap/DCA`, chạy công cụ `review_project.py --online`, kiểm tra 3 PDF gốc ngẫu nhiên, chuyển đổi `dmp.json` chuẩn RDA maDMP v1.2 và rà soát soạn thảo `final.md` / `kiem_tra_lan_3.md`. | Nhóm tự kiểm tra lại từng lệnh Git (`git log`, `git shortlog`, `git diff` rỗng cho KT2), chạy lại suy luận trực tiếp từ WFDB gốc ngày `21/12/2026` (`61,36s`, xác nhận `AUROC = 0,9011`), mở trực tiếp 3 PDF gốc (`Wagner 2020`, `Strodthoff 2021`, `Al-Shaheen 2025`) đối chiếu từng bảng/trang, kiểm chứng `dmp.json` bằng `Draft202012Validator` (`0` lỗi) và chạy `validate_submission.py` (`[PASSED]`) + `review_project.py --milestone final --online` tại commit `faa9ad3` và `36d5f88` (`37 ✅`). |
