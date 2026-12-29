# PHỤ LỤC FAIR & DATASHEET — `ptbxl-mi-localization`

> **Mã nhóm:** `[CẦN ĐIỀN <ma_nhom>]` · **Thành viên (chỉ dùng MSSV):** `202414827` (Data Steward), `202414843`
> **Căn cứ học thuật:** Phụ lục *FAIR, TRIPOD+AI and PROBAST+AI* (Wilkinson et al., 2016; Jacobsen et al., 2020; Gebru et al., 2021; Collins et al., 2024; Moons et al., 2025).
> **Lưu ý phương pháp:** Tài liệu này **không tự quy đổi điểm tổng "đạt/không đạt FAIR (%)"** theo đúng khuyến cáo §9.2 của Phụ lục môn học.

---

## 1. Ba trục bằng chứng độc lập trong dự án

| Câu hỏi | Khung chuẩn | Áp dụng cho `ptbxl-mi-localization` | Hiểu nhầm cần tránh |
|---|---|---|---|
| Dữ liệu có được quản trị để tìm thấy, truy cập kiểm soát, liên thông và tái sử dụng? | **FAIR** (Wilkinson 2016; Jacobsen 2020) | Tự đánh giá chi tiết **F1–R1.3** + **Datasheet** tại Mục 2–3 dưới đây | "PTB-XL công khai trên PhysioNet nên tự động đạt FAIR hoàn hảo" → **Sai.** Dữ liệu dẫn xuất nội bộ vẫn cần checksum, từ điển, provenance và phạm vi tái sử dụng. |
| Nghiên cứu có được báo cáo đủ minh bạch để người khác hiểu và tái lập? | **TRIPOD+AI** (Collins 2024) | Bảng **27 mục** + **13 mục Abstracts** tại `tripod_ai_checklist.md` | "Có bảng AUC đẹp là báo cáo đầy đủ" → **Sai.** Cần CITL, calibration slope, định nghĩa `T0`, xử lý thiếu dữ liệu, cỡ mẫu và mã nguồn. |
| Phương pháp có đáng tin cậy (nguy cơ thiên lệch & khả năng áp dụng)? | **PROBAST+AI** (Moons 2025) | Thẩm định **4 miền** (mã `Y/PY/PN/N/NI/NA`) tại `tripod_ai_checklist.md` Mục 5 | "Báo cáo đầy đủ là thiết kế không sai sót" → **Sai.** Nhóm vẫn chủ động nêu lỗi `age == 300.0` và rủi ro incorporation/circularity. |

---

## 2. Tự đánh giá FAIR Data Stewardship (`F1`–`R1.3`)

| Nguyên tắc con | Hiện có trong kho dự án (bằng chứng thực tế) | Cần bổ sung / Khoảng trống |
|---|---|---|
| **F1** — Định danh bền vững | Dữ liệu nguồn có phiên bản chính thức PhysioNet (**PTB-XL v1.0.3**, **PTB-XL+ v1.0.1**). Dữ liệu nội bộ định danh bằng **SHA-256** (`cohort_unimputed.csv`: `56e863f2451c301c...`). | **Khoảng trống:** Chưa có DOI Zenodo riêng cho artifact mô hình & bảng kết quả (`ml_v2_*.csv`). |
| **F2** — Metadata phong phú | Có `submission.json`, `dmp.json` (RDA DMP Common Standard v1.1), `configs/config.yaml`, `feature_description.csv` (`195` dòng). | Cần bổ sung đầy đủ metadata cấp biến cho `162` đặc trưng dẫn xuất `ENG_*` vào `dmp.json`. |
| **F3** — Metadata chứa ID dữ liệu | `dmp.json` ghi rõ `dataset_id = sha256:...` khớp từng tệp thô và dẫn xuất. | Đạt trong phạm vi nội bộ dự án. |
| **F4** — Được lập chỉ mục | Dữ liệu nguồn được lập chỉ mục trên PhysioNet; cấu trúc nộp bài theo `hmyt-project/submissions/`. | Chưa đăng tải artifact lên kho chỉ mục công khai (Zenodo/OSF). |
| **A1** — Truy cập qua giao thức chuẩn | Tải qua PhysioNet HTTPS (`wfdb 4.3.1` / `src/data/download_physionet.py`). | Đạt cho dữ liệu nguồn. |
| **A1.1 / A1.2** — Giao thức mở & xác thực | Dữ liệu mở không đòi hỏi xác thực cá nhân; không tái phân phối `data/raw/` trong Git. | Đạt. |
| **A2** — Metadata tồn tại ngay cả khi dữ liệu bị hạn chế | `submission.json`, `dmp.json`, Datasheet và bảng CSV tổng hợp luôn công khai trong repo ngay cả khi `data/raw/` không được commit. | Đạt. |
| **I1** — Ngôn ngữ biểu diễn chuẩn | Dữ liệu dạng CSV/JSON/YAML máy đọc được, UTF-8; sơ đồ Mermaid và chuẩn RDA `dmp.json`. | Đạt. |
| **I2** — Từ vựng dùng chung | Nhãn bệnh theo chuẩn **SCP-ECG** (`scp_statements.csv`); một số đặc trưng toàn cục có mã **LOINC** trong `feature_description.csv` (`PR_Interval`: `3007794`, `QT_Interval`: `3025809`, `HR_Ventr_Global`: `21490872`). | **Khoảng trống lớn:** Đa số đặc trưng từng chuyển đạo (`R_Area_X`, `QRS_Balance_X`, `ST_Amp_X`...) **chưa có mã LOINC** trong PTB-XL+; chưa dùng HL7 FHIR. |
| **I3** — Tham chiếu đủ nghĩa | Đã ánh xạ `ecg_id` ↔ `patient_id` ↔ `strat_fold` ↔ 9 nhãn MI ↔ 5 vùng giải phẫu (`configs/config.yaml:39-44`). | Đạt cho nội bộ cohort; chưa có bảng ánh xạ SCP-ECG → ICD-10. |
| **R1 / R1.1** — Giấy phép rõ ràng | Giấy phép nguồn **CC-BY-4.0** ghi rõ trong `dmp.json` (`license_ref`). | Cần thêm tệp `LICENSE` cấp repository cho mã nguồn của nhóm khi mở PR cuối. |
| **R1.2** — Provenance chi tiết | Đã có sơ đồ luồng `21,799 → 5,469 → 5,288 → 4,235/521/532` (`eda_cohort_flow.csv`), mã nguồn tái lập Phase 1–6, `SHA-256` và nhật ký làm sạch (`kiem_tra_lan_3.md` D4). | **Khoảng trống:** `requirements.txt:1-14` chưa ghim `==` cứng và thiếu `lightgbm`, `optuna`, `catboost`. |
| **R1.3** — Chuẩn cộng đồng | Tuân thủ định dạng bảng `PTB-XL+`, chuẩn `SCP-ECG`, chia `strat_fold` chính thức của PTB-XL, `Datasheets` (Gebru 2021) và `maDMP` RDA v1.1. | Chưa bao gồm kiểm định ngoài (external validation) và chưa xuất dạng `WFDB` cho sóng thô. |

### Ba hiểu nhầm về FAIR đã kiểm soát
1. **FAIR ≠ Dữ liệu mở (Open Data):** Dù PTB-XL là dữ liệu mở, nhóm vẫn kiểm soát chặt không đẩy dữ liệu gốc cá thể (`data/raw/`, `outputs/predictions/`) lên repo công khai và chỉ giữ bản tổng hợp.
2. **FAIR ≠ Tuân thủ pháp lý / đạo đức:** Theo *Luật Bảo vệ Dữ liệu Cá nhân 2025* và *Nghị định 356/2025/NĐ-CP* tại Việt Nam, dữ liệu sức khỏe là **dữ liệu cá nhân nhạy cảm**. Dự án chỉ sử dụng dữ liệu công khai đã khử định danh từ PhysioNet (`CC-BY-4.0`) phục vụ nghiên cứu học thuật; nếu chuyển sang dữ liệu bệnh viện Việt Nam bắt buộc phải có **IRB/Hội đồng Đạo đức và DUA**.
3. **FAIR ≠ Công bằng thuật toán (Algorithmic Fairness):** FAIR mô tả quản trị dữ liệu. Nhóm chưa đánh giá phân tầng hiệu năng theo nhóm tuổi/giới tính (fairness audit) — ghi nhận là khoảng trống minh bạch cho hướng phát triển sau.

---

## 3. Datasheet cho Bộ dữ liệu Dẫn xuất (`Gebru et al., 2021`)

### 3.1. Motivation (Động cơ)
- **Tạo lập để làm gì?** Đánh giá có kiểm soát các mô hình Học máy đa nhãn đuôi dài (GBDTs, `Tab-AMTL`, `Classifier Chain`, `MultiLabel_Stacking`, `Platt Scaling`) cho bài toán **định vị 9 vùng nhồi máu cơ tim (MI)** trong nội bộ cohort MI trên đặc trưng 12SL.
- **Nhóm phụ trách:** MSSV `202414827` (Data Steward) & `202414843` — HUST (`ET4248`).

### 3.2. Composition (Thành phần)
- **Đơn vị mỗi dòng:** Một bản ghi điện tâm đồ 12 chuyển đạo 10 giây (`ecg_id`), nhóm theo bệnh nhân (`patient_id`).
- **Quy mô:** `5,288` ECGs / `4,514` bệnh nhân duy nhất × `797` cột (`6` metadata + `9` nhãn MI + `782` đặc trưng 12SL), cộng `162` đặc trưng `ENG_*` sinh động *row-wise* trong pipeline.
- **Phân bố 9 nhãn (đuôi dài `157.4:1`, đa nhãn `21.86%`):**
  - `IMI`: `2,676` (`50.61%`) · `ASMI`: `2,357` (`44.57%`) · `ILMI`: `478` (`9.04%`)
  - `AMI`: `353` (`6.68%`) · `ALMI`: `288` (`5.45%`) · `LMI`: `201` (`3.80%`)
  - `IPLMI`: `51` (`0.96%`, Test `5`) · `IPMI`: `33` (`0.62%`, Test `3`) · `PMI`: `17` (`0.32%`, Test `2`)
- **Dữ liệu khuyết:** Trên `782` biến 12SL: `min = 0.00%`, `median = 0.00%`, `max = 13.56%` (`P_On/Off/Dur_Global` khuyết khi rung nhĩ/không phát hiện sóng P); chỉ `8 / 782` biến có `NaN`.
- **Giá trị đặc biệt / Khử định danh:** **`age == 300.0`** là mã hóa HIPAA Safe Harbor biểu thị tuổi ≥ 90 (`117 / 5,288` ca = `2.21%`: Train `83`, Val `19`, Test `15`). *Chưa được recode trong bản chạy hiện tại (đã ghi nhận tại D5 của `kiem_tra_lan_3.md`).*
- **Thông tin chưa có:** Không có dân tộc, nơi điều trị, tiền sử bệnh đầy đủ, kết quả troponin, hay ground truth MRI/chụp mạch vành.

### 3.3. Collection & Preprocessing (Thu thập & Tiền xử lý)
- **Nguồn gốc:** PTB-XL v1.0.3 (`10/1989–06/1996`, Đức, PhysioNet) + đặc trưng GE Marquette 12SL v1.0.1 (`PTB-XL+`).
- **Luồng lọc (`eda_cohort_flow.csv`):** `21,799` ECGs → `5,469` siêu lớp MI → `5,288` thuộc 9 nhãn định vị MI → khớp 100% `12SL` (`4,514` BN) → chia official `strat_fold`: Train `1–8` (`4,235` ECGs, `3,584` BN) | Val `9` (`521`, `470` BN) | Test `10` (`532`, `460` BN).
- **Checksums (SHA-256):**
  - `ptbxl_database.csv`: `7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b`
  - `scp_statements.csv`: `ad05b0b1fcae83bb1230755ad9cfc7c96f303feddc08a4a9ad5bdc9ca63bac8f`
  - `12sl_features.csv`: `cd805ec672c305d0d5079bb87c83d629b91cf3534ce18d3717a960998d5e8b29`
  - `feature_description.csv`: `5d8358c3b1ec7315adadc4b6dfe9f25a6f9a7c1a870e8ccb911bc59c662eed3b`
  - `cohort_unimputed.csv`: `56e863f2451c301c69c38e6ffe182cfcb354c31e4d19c9be3a240fe18b457138`

### 3.4. Uses & Out-of-Scope Uses (Mục đích sử dụng)
- **Nên dùng cho:** Nghiên cứu học thuật về học máy đa nhãn đuôi dài, học đa nhiệm, hiệu chuẩn xác suất và giải thích mô hình (XAI) trên ECG dạng bảng.
- **KHÔNG nên dùng cho:** (1) Sàng lọc MI trong dân số chung (vì cohort 100% đã có nhãn MI); (2) Chẩn đoán xác định thay thế chụp mạch vành/MRI tim; (3) Triển khai lâm sàng thực tế tại Việt Nam khi chưa kiểm định ngoài (external validation) và chưa xin duyệt Hội đồng Đạo đức.

### 3.5. Distribution & Maintenance
- **Phân phối:** Bản gốc theo **CC-BY-4.0** trên PhysioNet; repository nộp bài chỉ chia sẻ mã nguồn, bảng CSV tổng hợp, biểu đồ, `submission.json`, `dmp.json` và tài liệu báo cáo.
- **Bảo trì:** **Data Steward — MSSV `202414827`**. Các bản cập nhật tương lai (ví dụ recode `age == 300.0`, thêm `records100/` chọn lọc `~450 MB` cho `AH-MTL`) sẽ được đánh số phiên bản mới kèm checksum mới.

---

## 4. Quick Checklist Học phần (§7 của Phụ lục)

### Data (FAIR)
- [x] **Datasheet:** Đã lập đầy đủ ở Mục 3 trên (nguồn, thời kỳ, quần thể, tiêu chí chọn/loại, biến, đơn vị, giới hạn).
- [x] **Phiên bản & checksum:** Đã ghi đầy đủ `v1.0.3`, `v1.0.1` và SHA-256 cho cả 5 tệp CSV gốc/dẫn xuất.
- [x] **Không định danh & căn cứ pháp lý:** Đã khử định danh từ nguồn, không có họ tên thành viên trong `bai_kiem_tra/`, ghi rõ `CC-BY-4.0`.

### Reporting (TRIPOD+AI)
- [x] **Chọn hướng dẫn theo câu hỏi nghiên cứu:** Chọn **TRIPOD+AI** (không phải STARD-AI/DECIDE-AI) và đính kèm đủ **27 mục + 13 mục Abstracts** tại `tripod_ai_checklist.md`.
- [x] **Định nghĩa rõ kết cục, nhãn, `T0`, và biến tại `T0`:** Đã ghi rõ tại `kiem_tra_lan_3.md` A2 & `tripod_ai_checklist.md` mục 6–7.

### Methods (PROBAST+AI)
- [x] **Chia theo bệnh nhân + mọi tiền xử lý fit trên Train:** `assert` tại `src/ml_v2/data_cv.py:76-78,109`; `FoldPreprocessor` tại `:200-227`.
- [x] **Có baseline Logistic Regression:** `Baseline_LR_144` (Macro-AUROC `0.833`, AP `0.410`, Brier `0.0809`).
- [x] **Báo cáo AUC, đường cong calibration, CITL, slope, Brier + 95% CI:** Đã bổ sung bảng **CITL & Calibration Slope thực tế** tại `ml_v2_phase6_calibration_slope_citl.csv` và `tripod_ai_checklist.md` Mục 4 *(lưu ý: chưa có CI riêng cho CITL/slope và chưa có Decision Curve Analysis)*.
- [ ] **Đánh giá cỡ mẫu đầy đủ & giới hạn áp dụng:** Đã nêu trung thực tại `tripod_ai_checklist.md` Mục 4 rằng **cỡ mẫu KHÔNG đủ cho 3 nhãn siêu hiếm (`PMI`, `IPMI`, `IPLMI`)**; chưa tính công thức đầy đủ theo `Riley et al. (2020, 2024)` cho external validation.
