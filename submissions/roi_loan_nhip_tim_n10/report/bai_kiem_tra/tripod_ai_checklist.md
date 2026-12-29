# BÁO CÁO TRIPOD+AI (27 MỤC + 13 MỤC ABSTRACTS), HIỆU CHUẨN (CITL/SLOPE) & PROBAST+AI

> **Mã nhóm:** `[CẦN ĐIỀN <ma_nhom>]` · **Thành viên (chỉ MSSV):** `202414827`, `202414843`
> **Bài báo được đánh giá:** `report/IEEE_Paper_ML_PTBXL_MI.html` (`IEEE_Paper_ML_PTBXL_MI.md`)
> **Lưu ý phương pháp:** Không tự quy đổi thành "% tuân thủ TRIPOD+AI" vì số mục áp dụng phụ thuộc thiết kế nghiên cứu và chưa có quy tắc chấm điểm cho mục "Partly reported" (Phụ lục §9.1).

---

## 1. Lý do chọn TRIPOD+AI (§3.2 của Phụ lục)

| Hướng dẫn | Câu hỏi nghiên cứu | Áp dụng cho dự án? | Lý do |
|---|---|---|---|
| **TRIPOD+AI** (Collins et al., 2024) | Phát triển hoặc kiểm định mô hình dự đoán chẩn đoán/tiên lượng (hồi quy hoặc ML) | **CÓ — Được chọn** | Dự án phát triển và kiểm định nội bộ mô hình phân loại đa nhãn định vị MI trên bảng đặc trưng ECG. |
| STARD-AI (Sounderajah et al., 2025) | Độ chính xác của một xét nghiệm AI đối chiếu chuẩn vàng độc lập | Không | Chưa có chuẩn vàng độc lập (MRI tim/chụp mạch vành) và trọng tâm là phát triển/so sánh đa mô hình dự đoán. |
| DECIDE-AI (Vasey et al., 2022) | Đánh giá lâm sàng giai đoạn đầu khi triển khai hệ hỗ trợ quyết định | Không | Nghiên cứu hoàn toàn hồi cứu trên PhysioNet, chưa triển khai trên quy trình bác sĩ. |

---

## 2. Bảng TRIPOD+AI 27 mục (`Collins et al., 2024`)

| Mục | Chủ đề (tóm tắt) | Mức báo cáo | Vị trí bằng chứng (`IEEE_Paper` / `file:line`) | Ghi chú / Khoảng trống |
|---:|---|---|---|---|
| 1 | Title (nêu rõ thiết kế, mục tiêu, quần thể) | Partly reported | Tiêu đề `IEEE_Paper_ML_PTBXL_MI.html` | Có nêu PTB-XL & long-tailed MI localization; chưa ghi rõ "internal validation within MI-labeled cohort" ngay trên tiêu đề. |
| 2 | Abstract (tách theo TRIPOD+AI for Abstracts) | Partly reported | Abstract `IEEE_Paper_ML_PTBXL_MI.html` | Xem chi tiết 13 mục tại Mục 3 dưới đây. |
| 3a | Background & clinical context | Reported | Mục I (Introduction) | Nêu rõ tầm quan trọng lâm sàng định vị MI và 3 nút thắt từ pha Thống kê. |
| 3b | Health inequalities / equity context | Not reported | — | Chưa phân tích bất bình đẳng theo tuổi/giới tính/chủng tộc. |
| 3c | Objectives | Reported | Mục I (cuối Introduction) | Liệt kê 4 đóng góp rõ ràng. |
| 4 | Study design & data source | Reported | Mục II.A; `configs/config.yaml` | PTB-XL v1.0.3 + PTB-XL+ v1.0.1, nghiên cứu hồi cứu. |
| 5a | Recruitment / setting / dates | Partly reported | `phu_luc_fair_datasheet.md` §3.3 | Có ghi thời kỳ gốc `1989–1996`, Đức ở Datasheet; chưa ghi chi tiết trong bài IEEE rút gọn. |
| 5b | Inclusion / exclusion criteria | Reported | Mục II.A; `eda_cohort_flow.csv` | `21,799 → 5,469 MI → 5,288 (9 nhãn MI)`. |
| 6a | Data preprocessing & quality | Partly reported | Mục III.A; `src/ml_v2/data_cv.py:130-227` | Đã mô tả Imputer/Scaler/clip/`ENG_*`; **chưa recode `age == 300.0`** (đã khai báo tại D5). |
| 6b | Outcome / reference standard definition | Reported | Mục II.A; `configs/config.yaml:29-44` | 9 nhãn SCP-ECG & 5 vùng giải phẫu; nêu rõ **không phải MRI/chụp mạch**. |
| 6c | Predictors & timing (`T0`) | Reported | Mục II.A & III.A; `kiem_tra_lan_3.md` A2 | `782` đặc trưng 12SL + `162` `ENG_*` + `age`, `sex`; tất cả có ngay tại `T0` (bản ghi ECG 10s). |
| 7 | Blinding of outcome/predictor assessment | Partly reported | Mục II.A & V | Không có blinding chủ động vì nhãn SCP-ECG và đặc trưng 12SL đều trích từ cùng nguồn ECG gốc (rủi ro xem Mục 5). |
| 8 | Sample size rationale | Partly reported | Mục V (Limitations) | Ghi rõ hạn chế `PMI=2`, `IPMI=3`, `IPLMI=5` ở Test; chưa tính theo công thức `Riley et al. (2020)` trước khi phát triển. |
| 9 | Missing data handling | Reported | `src/ml_v2/data_cv.py:200-214`; `phu_luc_fair_datasheet.md` §3.2 | `SimpleImputer(strategy="median")` fit trong fold; đã báo cáo % thiếu trên 782 biến (`max 13.56%`). |
| 10a | Data splitting / validation scheme | Reported | Mục II.B; `src/ml_v2/data_cv.py:76-78,109` | Official `strat_fold` (1–8 Train, 9 Val, 10 Test khóa) + 5-fold `StratifiedGroupKFold` (`patient_id`). |
| 10b | Model building & hyperparameters | Reported | Mục III.B–D; `phase2_best_params.json` | 4 GBDTs, `ResidualTabularMLP`, `Tab-AMTL` (phương trình 1), `ClassifierChain`, `MultiLabel_Stacking`. |
| 10c | Class imbalance & thresholding | Reported | Mục III.C & III.E; `locked_oof_thresholds.json` | `spw_cap=15`, Weighted BCE/Focal/ASL, khóa ngưỡng trên OOF (`4,235`). |
| 10d | Performance measures (incl. calibration) | Reported | Mục III.E & IV; `ml_v2_phase6_calibration_slope_citl.csv` | Macro/Micro AUROC, AP, F1, Brier, ECE, đường cong hiệu chuẩn, **CITL & Calibration Slope** (bổ sung ở Mục 4). |
| 11 | Model updating / recalibration | Reported | Mục III.E & IV.C; `experiments/ml_v2_phase4_calibration.py` | So sánh `Platt`, `Isotonic`, `Temperature` fit trên OOF. |
| 12 | Fairness / subgroup evaluation | Not reported | — | Chưa báo cáo hiệu năng tách riêng theo giới tính hoặc nhóm tuổi (`<60` vs `≥60`). |
| 13 | Output & threshold specification | Reported | `locked_oof_thresholds.json`; `ml_v2_phase6_test_per_label.csv` | Công khai đầy đủ ngưỡng khóa từng nhãn cho từng mô hình. |
| 14 | Code, data, protocol availability | Reported | `submission.json`, `README.md`, `dmp.json` | Công khai mã nguồn & bảng tổng hợp; dữ liệu gốc dẫn link PhysioNet `CC-BY-4.0`. |
| 15 | Patient flow & baseline characteristics | Partly reported | `eda_cohort_flow.csv`, `eda_split_comparison.csv` | Có sơ đồ luồng `21,799 → 5,288`; bài IEEE ML v2 rút gọn chưa in bảng đặc điểm tuổi/giới tính theo split. |
| 16 | Model performance with 95% CIs | Reported | Bảng III & Hình 2 (`IEEE_Paper`); `ml_v2_phase6_test_summary_boot2000.csv` | 2,000-rep patient-cluster bootstrap 95% CI cho mọi chỉ số macro/micro. |
| 17 | Interpretability / explainability & error analysis | Reported | Mục IV.E, Hình 5–6; `ml_v2_phase6_shap_top30.csv`, `ml_v2_phase6_error_analysis_scp.csv` | SHAP toàn cục Top-30 (`28.01%` từ `ENG_*`) + phân tích lỗi TP vs FN theo `scp_codes`. |
| 18 | Key findings & comparison with literature | Reported | Mục IV.D–E & V | So sánh trung thực với Baseline `144` biến; nêu rõ khác biệt phạm vi so với bài PTB-XL gốc. |
| 19 | Limitations & generalizability | Reported | Mục V (`IEEE_Paper`); `kiem_tra_lan_3.md` E3 | Nêu rõ `PMI n=2`, nhãn SCP-ECG vs MRI, chưa external validation, tạm hoãn sóng thô. |
| 20–27 | Interpretation, clinical implications, usability, ethics, registration, funding, COI | Partly reported | Mục V–VI & `dmp.json` | Nêu rõ chưa sẵn sàng lâm sàng độc lập; không có tài trợ ngoài; **chưa có số đăng ký nghiên cứu (registration number)** và chưa có hướng dẫn tích hợp UI bác sĩ. |

---

## 3. TRIPOD+AI for Abstracts (13 mục — áp dụng cho Abstract `IEEE_Paper_ML_PTBXL_MI.html`)

| Mục | Yêu cầu | Mức báo cáo | Bằng chứng / Ghi chú |
|---:|---|---|---|
| 1 | Title nêu rõ đối tượng & mục tiêu | Partly reported | Có PTB-XL & long-tailed MI localization; nên thêm "internal validation". |
| 2 | Background | Reported | Nêu rõ extreme imbalance & anatomical co-occurrence. |
| 3 | Objectives | Reported | Khắc phục 3 nút thắt của OvR baseline. |
| 4 | Data source & timeframe | Partly reported | Có `PTB-XL v1.0.3` & `PTB-XL+ v1.0.1`; thiếu năm thu thập gốc `1989–1996`. |
| 5 | Eligibility criteria & setting | Partly reported | Nêu "strictly within an MI-labeled cohort"; thiếu tiêu chí loại trừ số lượng. |
| 6 | Outcome / reference standard | Reported | `9 SCP-ECG MI labels`. |
| 7 | Model development methods | Reported | Nêu đủ `StratifiedGroupKFold`, `162` features, `Top-300`, GBDTs, `Tab-AMTL`, Stacking, Platt, OOF thresholds. |
| 8 | Performance measures listed | Reported | Macro-AUROC, Macro-AP, Macro-F1, Macro-Brier, Micro-AP, Micro-F1. |
| 9 | Sample size & outcomes | Reported | `5,288 ECGs / 4,514 patients`; Test `532 ECGs / 460 patients`. |
| 10 | Key predictors / attribution | Reported | Nêu `78` engineered features (`28.01%` global `|SHAP|`). |
| 11 | Results with uncertainty | Partly reported | Có p-value bootstrap (`p < 0.001`, `p = 0.011`) nhưng **chưa ghi trực tiếp 95% CI trong Abstract** (chỉ ghi trong Bảng III). |
| 12 | Conclusions / implications | Reported | Kết luận thận trọng ở mức hiệu năng hồi cứu & khôi phục `IPMI`. |
| 13 | Registration / trial number | Not found | Không có số đăng ký đề tài (nghiên cứu đồ án môn học, không phải thử nghiệm lâm sàng). |

---

## 4. Đánh giá vượt ra ngoài AUC: Calibration-in-the-Large (CITL), Slope & Cỡ mẫu (§5 của Phụ lục)

> **Nguyên tắc Van Calster et al. (2019):** Brier score là chỉ số *tổng hợp* (phụ thuộc cả phân tách, hiệu chuẩn và tỷ lệ hiện mắc) — **không được dùng mỗi Brier để kết luận mô hình hiệu chuẩn tốt**. Dưới đây là **CITL** (intercept khi cố định slope = 1; lý tưởng `0.000`) và **Calibration Slope** (lý tưởng `1.000`) tính trực tiếp từ dự đoán Test Fold 10 (`ml_v2_phase6_calibration_slope_citl.csv`):

### 4.1. Micro-pooled Test Fold 10 (`532 ECGs × 9 nhãn = 4,788` dự đoán, `obs_prev = 0.1339`)

| Mô hình | CITL (lý tưởng `0.000`) | Calibration Slope (lý tưởng `1.000`) | Brier | Mean Pred | Obs Prev |
|---|---:|---:|---:|---:|---:|
| `Baseline_LR_144` | `-1.336` | `0.633` | `0.0809` | `0.2137` | `0.1339` |
| `Baseline_XGB_144` | `-0.772` | `0.966` | `0.0455` | `0.1674` | `0.1339` |
| `XGBoost_Cal` | `-0.053` | `1.030` | `0.0357` | `0.1358` | `0.1339` |
| `CatBoost_Cal` | `-0.026` | `0.992` | `0.0365` | `0.1348` | `0.1339` |
| `TabAMTL_Full_Cal` | `+0.042` | `1.183` | `0.0374` | `0.1320` | `0.1339` |
| `LGBM_ClassifierChain_Cal` | `-0.055` | `1.048` | `0.0352` | `0.1359` | `0.1339` |
| `MultiLabel_Stacking` | `-0.021` | `1.089` | `0.0342` | `0.1347` | `0.1339` |

- **Diễn giải trung thực:**
  - `Baseline_LR_144` dự đoán **thổi phồng xác suất rất nặng** (`CITL = -1.336`, `mean_pred = 0.2137` vs thực tế `0.1339`) và **overfit mạnh** (`slope = 0.633 < 1`).
  - `Baseline_XGB_144` vẫn dự đoán cao (`CITL = -0.772`).
  - Sau `Platt Scaling` / `Stacking`, **mọi mô hình ML v2 đưa CITL về sát `0`** (`-0.021` đến `+0.042`) và **slope về sát `1`** (`0.992` – `1.089` cho `CatBoost_Cal`, `XGBoost_Cal`, `LGBM_ClassifierChain_Cal`, `MultiLabel_Stacking`). Riêng `TabAMTL_Full_Cal` hơi under-confident nhẹ (`slope = 1.183`).

### 4.2. Per-label CITL & Slope cho `MultiLabel_Stacking` (nhãn `n_pos ≥ 5` ở Test Fold 10)

| Nhãn | `n_pos` | CITL | Calibration Slope | Brier | Mean Pred | Obs Prev |
|---|---:|---:|---:|---:|---:|---:|
| `AMI` | `35` | `-0.321` | `1.441` | `0.0384` | `0.0825` | `0.0658` |
| `ASMI` | `234` | `-0.149` | `1.302` | `0.0649` | `0.4523` | `0.4398` |
| `ALMI` | `27` | `+0.376` | `1.341` | `0.0263` | `0.0404` | `0.0508` |
| `IMI` | `267` | `-0.056` | `1.102` | `0.0850` | `0.5069` | `0.5019` |
| `ILMI` | `48` | `+0.344` | `1.029` | `0.0487` | `0.0740` | `0.0902` |
| `LMI` | `20` | `-0.088` | `1.088` | `0.0268` | `0.0400` | `0.0376` |
| `IPLMI` | `5` | `+0.298` | `0.619` | `0.0092` | `0.0075` | `0.0094` |

*(Các nhãn `IPMI` n=3 và `PMI` n=2 được loại khỏi ước lượng logistic slope vì mẫu quá nhỏ sẽ không ổn định.)*

### 4.3. Độ đủ cỡ mẫu (`Riley et al., 2020 & 2024`) & Clinical Utility
- **Phát triển mô hình (`Riley et al., 2020`):** Với `300` đặc trưng đầu vào, ngay cả với regularizer mạnh, các nhãn phổ biến (`IMI`: `2,143` ca Train, `ASMI`: `1,887` ca Train) có tỷ lệ biến cố trên tham số tốt; nhưng **`PMI` (`13`), `IPMI` (`26`), `IPLMI` (`41`)** trong Train là **THIẾU CỠ MẪU NGHIÊM TRỌNG** — lý giải trực tiếp đường cong học Variance cao (`Train AP 1.000 vs Val AP 0.561`) và CI rộng.
- **Kiểm định ngoài (`Riley et al., 2024`):** Chưa thực hiện; cần tính riêng cỡ mẫu dựa trên độ chính xác mong muốn của Calibration Slope và AUROC khi triển khai trên cohort độc lập.
- **Clinical Utility (Decision Curve Analysis / Net Benefit):** **Chưa thực hiện** — ghi nhận là khoảng trống minh bạch cần bổ sung trước triển khai thực tế.

---

## 5. Thẩm định PROBAST+AI chi tiết (`Moons et al., 2025`)

Mã trả lời chuẩn: `Y` (Có), `PY` (Có khả năng), `PN` (Không có khả năng), `N` (Không), `NI` (Không đủ thông tin), `NA` (Không áp dụng).

| Miền | Câu hỏi tín hiệu chính | Development | Evaluation | Bằng chứng & Lý do |
|---|---|---|---|---|
| **1. Participants & Data Sources** | Nguồn dữ liệu & tiêu chí chọn/loại phù hợp câu hỏi? | `PY` | `PY` | PhysioNet PTB-XL v1.0.3 / PTB-XL+ v1.0.1; luồng lọc rõ ràng (`eda_cohort_flow.csv`). Tuy nhiên chỉ trong cohort MI và thu thập tại Đức `1989–1996` (khả năng áp dụng cho Việt Nam: **chưa rõ / hạn chế**). |
| **2. Predictors** | Biến đo lường giống nhau, có tại `T0`, không dùng thông tin tương lai? | `PN` *(do `age=300`)* | `PY` | Tất cả đặc trưng 12SL & `ENG_*` có ngay tại `T0` (ECG 10s), không chứa biến sau `T0`. Tuy nhiên `117` ca **`age == 300.0`** chưa recode làm lệch `StandardScaler` ở mô hình tuyến tính/MLP (`data_cv.py:216-218`). |
| **3. Outcome** | Định nghĩa nhãn độc lập, blinding với biến đầu vào, không incorporation bias? | `PN` | `PN` | **Rủi ro incorporation/circularity cấu trúc:** Cả nhãn `scp_codes` lẫn đặc trưng `12SL` đều bắt nguồn từ **cùng một bản ghi ECG 12 chuyển đạo**, không có chuẩn vàng giải phẫu độc lập (MRI/chụp mạch vành). Ngoài ra nhãn `scp_codes` có độ bất định (`100%` FN của `LMI` có likelihood `≤50%`). |
| **4. Analysis** | Chia bệnh nhân, không leakage, kiểm tra calibration, bootstrap CI, xử lý overfitting? | `PY` | `PY` | `assert` `0` trùng `patient_id` (`data_cv.py:76-78,109`), tiền xử lý + `Top-300` trong fold, khóa Test Fold 10, `Platt Scaling` + CITL/Slope, `B=2,000` cluster bootstrap. Trừ điểm nhỏ: thiếu DCA/Net Benefit và mẫu siêu hiếm `PMI n=2`. |

**Kết luận tổng thể PROBAST+AI:**
- **Risk of Bias (Nguy cơ thiên lệch):** **Trung bình (Some concerns)** — kiểm soát leakage & hiệu chuẩn rất chặt, nhưng tồn tại rủi ro cấu trúc từ nhãn `scp_codes` (miền 3), lỗi `age == 300.0` chưa recode (miền 2), và thiếu cỡ mẫu nhãn cực hiếm `PMI`/`IPMI`/`IPLMI` (miền 4).
- **Applicability (Khả năng áp dụng):** **Chưa rõ / Hạn chế** — chỉ áp dụng cho định vị MI *trong nội bộ cohort MI* trên dữ liệu Đức thập niên 1990; **chưa được kiểm định ngoài** trên bệnh nhân Việt Nam hay dân số sàng lọc chung.
