# BÁO CÁO THẨM ĐỊNH ĐỘC LẬP KIỂM ĐỊNH DỮ LIỆU (DATA AUDIT VERIFICATION)

**Mã tài liệu:** `REP-RULE-AUDIT-VER-01`  
**Dự án:** Thyroid-CDSS — Module `rule_based`  
**Vai trò thực hiện:** Data Auditor (`@auditor`)  
**Ngày thực hiện:** 2026-11-25  
**Tài liệu đối chiếu:** `AGENTS.md`, `rule_based/AGENTS.md`, `references/SOURCES.md`

---

## 1. Tóm tắt kết quả thẩm định

Quá trình kiểm định độc lập đã rà soát toàn bộ mã nguồn, tệp dữ liệu gốc, dữ liệu tham chiếu, các tệp CSV trung gian và báo cáo do Agent 01 tạo ra trong `rule_based/audit/`. Mọi số liệu trọng yếu đều được tính toán lại trực tiếp bằng Python trên dữ liệu gốc.

- **Kết luận về tính khả thi của dữ liệu:** **ĐẠT CÓ ĐIỀU KIỆN (PASS WITH WARNINGS)**. Dữ liệu `allhypo.data` (2.800 dòng) và `allhypo.test` (972 dòng) hoàn toàn tương thích về schema, đơn vị đo lường và ánh xạ nhãn 3 lớp với bộ 9 quy tắc C5.0, nhưng **bắt buộc** triển khai `DataAdapter` xử lý FTI (`TT4 / T4U` kèm cơ chế fallback) và ghi nhận các sai sót số liệu trong báo cáo cũ của Agent 01 trước khi trình Người nghiên cứu phê duyệt sang Giai đoạn 2.
- **Các điểm khớp xác minh (PASS):** Số lượng bản ghi, phân bố nhãn, SHA-256 của tệp tham chiếu UCI, MAE và 3 ca đổi bên ngưỡng `FTI = 65.0`, 11 fingerprint trùng train-test (0 mâu thuẫn nhãn), 108 ứng viên loại trừ (còn lại 864 ca sạch), và toàn bộ bảng `ruleset_metrics.csv` / `individual_rule_metrics.csv`.
- **Các sai lệch & thiếu sót phát hiện được (Cần hiệu đính trước khi nghiệm thu):**
  1. **Nhầm lẫn chỉ số Precision/Recall trong `compatibility_report.md` (Mục 2.3):** Báo cáo ghi nhận Recall lớp `primary` tăng từ `93.94%` lên `100%` khi dùng `FTI = TT4/T4U`; thực tế Recall `primary` đã là **100.00% (31/31)** ở cả hai chế độ, còn giá trị `93.94% -> 100.00%` là **Precision** của lớp `primary` (do 2 ca `compensated` bị Rule 2 dự đoán nhầm thành `primary` ở chế độ `recorded_FTI`).
  2. **Số liệu không tái lập được trong `independent_validation_report.md` (Mục 2 — tập 864 ca sạch):** Báo cáo nêu `Accuracy = 99.65%`, `Balanced Accuracy = 98.92%`, `Macro F1 = 98.54%`. Tính toán lại trực tiếp trên đúng 864 bản ghi còn lại sau khi loại trừ `exclusion_candidates.csv` (với cả hai chế độ FTI) cho kết quả: **Accuracy = 99.77% (862/864)**, **Balanced Accuracy = 98.81%**, **Macro F1 = 98.81%**. Ngoài ra, mã nguồn `evaluate_c5_rules.py` không có đoạn code tính cho tập 864 ca này.
  3. **Sai số thống kê mô tả trong `compatibility_report.md`:**
     - Trung vị (median) trên Allhypo bị ghi lệch ở Mục 2.2 (báo cáo ghi `negative` TSH=1.40, TT4=104.0; `primary` TSH=54.0, TT4=27.0 — thực tế toàn tập N=3.772 là `negative` TSH=1.20, TT4=105.0; `primary` TSH=47.0, TT4=33.0).
     - Tỷ lệ dữ liệu hợp lệ (Mục 2.5): báo cáo ghi `TT4 = 93.58%`, `T3 = 79.80%`; thực tế trên N=3.772 là `TT4 = 93.88% (3.541/3.772)`, `T3 = 79.61% (3.003/3.772)`, `TSH = 90.22% (3.403/3.772)`.
     - Độ bao phủ `TSH > 6.0` trên 2 lớp bệnh (Mục 2.6): báo cáo ghi `98.9%`; thực tế trên Allhypo là **100.00% (289/289)**.
     - Định dạng `FTI` ghi sẵn (Mục 2.3): báo cáo khẳng định ghi sẵn dưới dạng số nguyên, nhưng thực tế có **7 bản ghi** `primary hypothyroid` lưu dạng số thập phân 1 chữ số (`2.8` đến `9.1`).
  4. **Thiếu mã SHA-256 trong `source_manifest.csv`:** 3 tệp dữ liệu chính (`DATA-001`, `DATA-002`, `DATA-003`) đang để chữ `"calc_on_audit"` thay vì giá trị băm thực tế.
  5. **Thiếu sót logic trong script thực nghiệm `evaluate_c5_rules.py`:** Chưa cài đặt cơ chế **fallback** về `FTI` ghi sẵn khi thiếu `TT4` hoặc `T4U` (ảnh hưởng 4 bản ghi), và chưa cài đặt **tie-breaking** theo quy tắc đơn lẻ có confidence cao nhất (tuy chưa có ca hòa phiếu nào trên Allhypo hiện tại).

---

## 2. Xác minh nguồn dữ liệu, SHA-256, cấu trúc thuộc tính và nhãn bệnh

### 2.1 Kiểm tra tính toàn vẹn tệp (SHA-256 & Kích thước)

| Mã nguồn | Đường dẫn tệp | Kích thước (bytes) | SHA-256 kiểm chứng trực tiếp | Đối chiếu `source_manifest.csv` |
|:---|:---|---:|:---|:---|
| `DATA-001` | `data/allhypo.data` | 243.239 | `273bfa43c6ad226204cb42d17365143723786db447b074abb71a23a632c1ff53` | **FAIL (thiếu hash)** — Đang ghi `calc_on_audit` |
| `DATA-002` | `data/allhypo.test` | 84.461 | `4dc8a3964d76944ad84e7c242c7155684a3d603576245f2ed64e2c6d072d9422` | **FAIL (thiếu hash)** — Đang ghi `calc_on_audit` |
| `DATA-003` | `data/allhypo.names` | 894 | `b06f841e7bc9d5e48ec7300c5772ef91d46af08457212bc95627d5564e067089` | **FAIL (thiếu hash)** — Đang ghi `calc_on_audit` |
| `RAW-001` | `rule_based/audit/raw/hypothyroid.data` | 219.022 | `ffba466e9844cf7d6d8fde1f89209c6ab1d583c865abb449bb6ab8c70875f4c4` | **PASS** — Khớp 100% |
| `RAW-002` | `rule_based/audit/raw/hypothyroid.names` | 574 | `686ba47a937f812e70240eab449cbe571bbd060ce49424dc7bd7d325ed8cd690` | **PASS** — Khớp 100% |
| `SPEC-001` | `rule_based/audit/sources/c5_rules_spec.json` | 4.350 | `28dc7b0da3b2a0cdf96539babeba55d91fd2653f36a7221c33c8606267e37cda` | **PASS** (bổ sung lưu vết) |

*Lưu ý về nguồn tham khảo trực tuyến (`REF-001`..`REF-005` trong `references/SOURCES.md`):* Nội dung quy tắc gốc (`TSH > 6`, cấu trúc cây/tập luật `hypothyroid`) khớp với tài liệu See5 Tutorial (`REF-001`), tuy nhiên tệp dữ liệu huấn luyện trong tutorial của Quinlan không hoàn toàn trùng khít với `data/allhypo.data` (xem Mục 5.2). Do chưa có phần mềm See5/C5.0 nhị phân thực thi cục bộ, sự tương đương với See5 chỉ được kiểm chứng ở mức đặc tả thuật toán, chưa kiểm chứng chéo theo từng bản ghi với phần mềm gốc (`rule_based/AGENTS.md` Mục 4).

### 2.2 Số lượng bản ghi, `patient_id` và hệ thống nhãn bệnh

Kiểm chứng bằng `parse_allhypo.py` và đối chiếu trực tiếp từ tệp thô:
- **`data/allhypo.data` (Train):** **2.800 bản ghi**, 30 cột (29 thuộc tính + cột cuối `<class>.|<id>`), 0 `patient_id` bị thiếu, 2.800 `patient_id` duy nhất.
  - `negative`: **2.580** (92,14%)
  - `compensated hypothyroid`: **154** (5,50%)
  - `primary hypothyroid`: **64** (2,29%)
  - `secondary hypothyroid`: **2** (0,07%, `patient_id=2586` và `3577`) — ngoài phạm vi phân loại 3 lớp theo `AGENTS.md` Mục 1.
- **`data/allhypo.test` (Test):** **972 bản ghi**, 30 cột, 0 `patient_id` bị thiếu, 972 `patient_id` duy nhất, không trùng `patient_id` nào với tập train (0/972).
  - `negative`: **901** (92,70%)
  - `compensated hypothyroid`: **40** (4,12%)
  - `primary hypothyroid`: **31** (3,19%)
  - `secondary hypothyroid`: **0**
- **Tổng Allhypo:** **3.772 bản ghi** (`negative`: 3.481, `compensated`: 194, `primary`: 95, `secondary`: 2).
- **`rule_based/audit/raw/hypothyroid.data` (UCI 1986):** **3.163 bản ghi**, 26 cột (`hypothyroid`: 151, `negative`: 3.012). Có cảnh báo chất lượng dữ liệu từ UCI ("integrity is questionable") và thực tế kiểm tra dòng 3 cho thấy giá trị bị cắt cụt số nguyên (`TSH=0, T4U=1, FTI=0` trong khi `TT4=4`). Không dùng thay thế Allhypo.
- **Ánh xạ nhãn bệnh (`LABEL_MAP`):**
  - `primary hypothyroid` $\rightarrow$ `primary` (**PASS**)
  - `compensated hypothyroid` $\rightarrow$ `compensated` (**PASS**)
  - `negative` $\rightarrow$ `negative` (**PASS**)
  - `secondary hypothyroid` $\rightarrow$ `out_of_scope` (cô lập khỏi mẫu số đánh giá 3 lớp theo `DEC-003`, **PASS**)

### 2.3 Ánh xạ thuộc tính, đơn vị lâm sàng và thống kê mô tả

- **Ánh xạ 29 thuộc tính (`feature_mapping.csv`):** 6 thuộc tính tham gia 9 quy tắc (`thyroid_surgery`, `on_thyroxine`, `TSH`, `TT4`, `T3`, `FTI`) cùng `T4U` (để tính `FTI = TT4 / T4U`) đều hiện diện đầy đủ và đúng tên sau khi chuẩn hóa dấu cách/gạch dưới (`on_thyroxine` $\rightarrow$ `on thyroxine`, `thyroid_surgery` $\rightarrow$ `thyroid surgery`) và giá trị boolean (`t`/`f`). Cờ `*_measured` nhất quán 100% với trạng thái thiếu (`?`) của cả 6 xét nghiệm (`TSH, T3, TT4, T4U, FTI, TBG`): 0 ca `measured='t'` mà giá trị NaN, 0 ca `measured='f'` mà có giá trị.
- **Đơn vị đo lường & thang đo lâm sàng (kiểm chứng trên N=3.772):**
  - `TSH` (mU/L hoặc $\mu$IU/mL, khoảng `[0.005, 530.0]`, ngưỡng quy tắc `6.0`, `22.0`): Trung vị `negative` = **1,20**, `compensated` = **9,75**, `primary` = **47,00**. (Trên tập Test: `negative` = 1,20; `compensated` = 9,20; `primary` = 55,00).
  - `TT4` (nmol/L, khoảng `[2.0, 430.0]`, ngưỡng `37.0`, `61.0`, `153.0`): Trung vị `negative` = **105,0**, `compensated` = **88,0**, `primary` = **33,0**. (Trên tập Test: `primary` = 28,0).
  - `T3` (nmol/L, khoảng `[0.05, 10.6]`, ngưỡng `2.3`): Trung vị `negative` = **2,00**, `compensated` = **1,70**, `primary` = **0,80**.
  - `T4U` (tỷ lệ chuẩn hóa, khoảng `[0.25, 2.32]`): Không có giá trị $\le 0$.
  - `FTI` (chỉ số, khoảng `[2.0, 395.0]`, ngưỡng `65.0`): Trung vị `negative` = **108,0**, `compensated` = **93,0**, `primary` = **36,5**.
- **Tỷ lệ dữ liệu thiếu trên Allhypo (N=3.772):** `age`: 1 (0,03%); `sex`: 150 (3,98%); `TSH`: 369 (9,78%, hợp lệ **90,22%**); `T3`: 769 (20,39%, hợp lệ **79,61%**); `TT4`: 231 (6,12%, hợp lệ **93,88%**); `T4U`: 387 (10,26%, hợp lệ **89,74%**); `FTI`: 385 (10,21%, hợp lệ **89,79%**); `TBG`: 3.772 (**100,00% thiếu**). `on_thyroxine` và `thyroid_surgery`: 0% thiếu.
- **Mật độ tại các ngưỡng biên (khớp 100% với `audit_comparison.py`):** `TSH=6.0` (6 đúng ngưỡng, 65 trong `[5.5, 6.5]`), `TSH=22.0` (5 đúng ngưỡng, 12 trong `[21, 23]`), `TT4=37.0` (2 đúng ngưỡng, 16 trong `[34, 40]`), `TT4=61.0` (15 đúng ngưỡng, 71 trong `[58, 64]`), `TT4=153.0` (8 đúng ngưỡng, 103 trong `[148, 158]`), `FTI=65.0` (6 đúng ngưỡng, 58 trong `[62, 68]`), `T3=2.3` (183 đúng ngưỡng, **830/3.003 = 27,64%** trong `[2.1, 2.5]`).

---

## 3. Xác minh sai lệch FTI (`FTI := TT4 / T4U` vs FTI ghi sẵn) và tác động tại ngưỡng `FTI = 65.0`

### 3.1 Kết quả kiểm chứng thống kê FTI trên toàn tập Allhypo (N=3.772)

- Số bản ghi có đủ cả `TT4`, `T4U` ($>0$) và `FTI`: **3.383 / 3.772 (89,69%)**.
- Số bản ghi có `FTI` nhưng thiếu `TT4` hoặc `T4U`: **4 bản ghi** (`patient_id=2289, 3304, 705` ở Train; `patient_id=3167` ở Test).
- Số bản ghi có `TT4` và `T4U` nhưng thiếu `FTI`: **0 bản ghi**.
- Sai số tuyệt đối giữa `FTI_rec` và `FTI_calc = TT4 / T4U` trên 3.383 bản ghi:
  - **MAE = 0,4375** | **Median Diff = 0,3495** | **Max Diff = 5,0000** (`patient_id=2259` test: `TT4=50, T4U=0.25 -> FTI_calc=200.0`, `FTI_rec=205.0`).
  - Sai lệch $\le 1.0$: **3.153 / 3.383 (93,20%)**; sai lệch $\le 2.0$: **3.376 / 3.383 (99,79%)**; có **7 ca** sai lệch $> 2.0$ (đều thuộc lớp `negative`, giá trị `FTI > 105`).
  - **Lưu ý tính chất kiểu dữ liệu:** `FTI` ghi sẵn KHÔNG phải lúc nào cũng là số nguyên — có **7 bản ghi** `primary hypothyroid` có `FTI_rec` là số thập phân (`8.9, 5.4, 7.6` ở train; `8.4, 8.5, 2.8, 9.1` ở test).

### 3.2 Tác động tại ngưỡng quyết định `FTI = 65.0`

Có chính xác **3 / 3.383 bản ghi (0,09%)** bị đổi bên ngưỡng `FTI = 65.0`, toàn bộ đều thuộc chiều `FTI_rec <= 65.0` (chính xác bằng `65.0`) nhưng `FTI_calc > 65.0` (và đều là `compensated hypothyroid`, `on_thyroxine=f`, `thyroid_surgery=f`):

| Tập dữ liệu | `patient_id` | Nhãn thật | `TSH` | `TT4` | `T4U` | `FTI_rec` | `FTI_calc = TT4/T4U` | Ảnh hưởng quy tắc |
|:---|:---|:---|---:|---:|---:|---:|---:|:---|
| `allhypo.data` | `1804` | `compensated` | 6,4 | 64,0 | 0,98 | 65,0 | 65,3061 | Chuyển từ Rule 2 (`primary`) sang Rule 3 (`compensated`) |
| `allhypo.test` | `595` | `compensated` | 17,0 | 66,0 | 1,00 | 65,0 | 66,0000 | Chuyển từ Rule 2 (`primary`) sang Rule 3 (`compensated`) |
| `allhypo.test` | `140` | `compensated` | 6,3 | 56,0 | 0,86 | 65,0 | 65,1163 | Chuyển từ Rule 2 (`primary`) sang Rule 3 (`compensated`) |

- **Hệ quả trên hiệu năng tập Test (972 ca):**
  - Chế độ `recorded_FTI`: Accuracy = **99,49%** (967/972), Balanced Acc = **97,43%**, Macro F1 = **96,79%**. Ma trận nhầm lẫn có 2 ca `compensated` (`595`, `140`) bị dự đoán nhầm thành `primary`, khiến **Precision(`primary`) = 93,94% (31/33)** và **Recall(`compensated`) = 92,50% (37/40)**, trong khi **Recall(`primary`) vẫn là 100,00% (31/31)**.
  - Chế độ `calculated_FTI`: Accuracy = **99,69%** (969/972), Balanced Acc = **99,09%**, Macro F1 = **98,71%**. Hai ca `595` và `140` được phân loại đúng thành `compensated`, nâng **Precision(`primary`) lên 100,00% (31/31)** và **Recall(`compensated`) lên 97,50% (39/40)**.
  - Toàn bộ các giá trị trong `ruleset_metrics.csv` và `individual_rule_metrics.csv` (lưu ý `individual_rule_metrics.csv` chỉ chạy với `recorded_FTI`) đã được xác minh khớp 100%.

---

## 4. Xác minh kiểm định Data Leakage và trùng lặp

### 4.1 Đối chiếu số liệu trùng lặp

Kiểm tra độc lập bằng SHA-256 trên 18 thuộc tính lâm sàng chung (`COMMON_FEATURES`) và đối chiếu chéo trên toàn bộ 29 thuộc tính (`FEAT_29`) cho kết quả khớp tuyệt đối với `overlap_matrix.csv`, `exact_matches.csv`, `ambiguous_matches.csv`, và `exclusion_candidates.csv`:

- **Allhypo Train vs Test:**
  - **11 fingerprint trùng khớp** (giữ nguyên **11** ngay cả khi hash trên đủ cả 29 thuộc tính của Allhypo).
  - Ảnh hưởng **20 dòng Train** (0,71% tập train) và **13 dòng Test** (1,34% tập test), tạo ra **22 cặp Exact Matches** (100% cùng nhãn `negative`) và **0 cặp Ambiguous Matches** (khác nhãn).
- **Trùng lặp với Hypothyroid UCI (1986):**
  - Train vs UCI: **269 fingerprint** (307 dòng Train, 344 dòng UCI).
  - Test vs UCI: **103 fingerprint** (105 dòng Test, 138 dòng UCI).
- **Danh sách đề xuất loại trừ (`exclusion_candidates.csv`):** Tổng cộng **108 bản ghi** trong `allhypo.test` (chiếm 11,11%):
  - Trùng cả Train và UCI: **10 bản ghi**
  - Chỉ trùng Train: **3 bản ghi**
  - Chỉ trùng UCI: **95 bản ghi**
  - Số bản ghi Test sạch còn lại: **864 bản ghi** (`negative`: 818, `compensated`: 29, `primary`: 17).
- **Trùng lặp nội bộ trong từng tệp:**
  - `allhypo.data`: 2.753 fingerprint duy nhất / 2.800 dòng (**47 dòng trùng nội bộ**, 0 mâu thuẫn nhãn).
  - `allhypo.test`: 969 fingerprint duy nhất / 972 dòng (**3 dòng trùng nội bộ**, 0 mâu thuẫn nhãn).
  - `hypothyroid.data`: 3.010 fingerprint duy nhất / 3.163 dòng (**153 dòng trùng nội bộ**, có **1 cặp mâu thuẫn nhãn** với cùng hồ sơ lâm sàng `age=?, sex=F, TSH=35.0, T3=1.4, TT4=78.0, T4U=0.98, FTI=80.0` được gán cả `hypothyroid` lẫn `negative`).

### 4.2 Phát hiện quan trọng về bản chất 11 ca Overlap Train–Test

Theo `rule_based/AGENTS.md` Mục 7 (*"Không xem fingerprint giống nhau là bằng chứng tuyệt đối về danh tính bệnh nhân"*), kiểm tra chi tiết 11 fingerprint trùng Train–Test cho thấy:
- **10 / 11 fingerprint** (ứng với 19 dòng Train và 12 dòng Test) là các ca **khuyết toàn bộ 5 xét nghiệm sinh hóa** (`TSH=NaN, T3=NaN, TT4=NaN, T4U=NaN, FTI=NaN`), toàn bộ cờ bệnh lý đều là `f`, `referral_source = 'other'`, chỉ giống nhau về `age` và `sex`, tất cả mang nhãn `negative` và có `patient_id` khác nhau. Việc trùng vector đặc trưng trong trường hợp này rất có thể phản ánh cấu hình hồ sơ trống trùng ngẫu nhiên theo tuổi/giới hơn là chắc chắn cùng một bệnh nhân.
- Chỉ có **1 / 11 fingerprint** (`bf0d85d2...`: Train `patient_id=3501` vs Test `patient_id=2973`, `age=21.0, sex=F, TSH=1.5, TT4=76.0, FTI=73.0`) có đầy đủ chỉ số xét nghiệm thực trùng khớp.

### 4.3 Kết quả kiểm định trên tập Holdout sạch (864 bản ghi)

Khi loại trừ toàn bộ 108 ca trong `exclusion_candidates.csv`, 3 ca lỗi trên tập Test (972 ca) dưới chế độ `calculated_FTI` gồm: `patient_id=1851` (`compensated` bị fallback mặc định thành `negative` do thiếu `T4U`/`FTI` và `TSH=24.0 > 22.0`), `patient_id=3197` (`negative` bị Rule 3 gán `compensated`), và `patient_id=1483` (`negative` bị Rule 3 gán `compensated`). Do `patient_id=1483` nằm trong nhóm 108 ca loại trừ (`Historical Overlap`), tập 864 ca sạch chỉ còn đúng **2 ca lỗi** (`1851` và `3197`) ở **cả hai chế độ FTI**:
- **Accuracy:** **99,77%** (862 / 864) — *(sai khác so với con số 99,65% trong `independent_validation_report.md`)*
- **Balanced Accuracy:** **98,81%** — *(báo cáo cũ ghi 98,92%)*
- **Macro F1-score:** **98,81%** — *(báo cáo cũ ghi 98,54%)*

---

## 5. Giả định ẩn, vấn đề chất lượng dữ liệu và câu hỏi cần quyết định

### 5.1 Giả định ẩn và lỗ hổng kỹ thuật phát hiện được

1. **Thiếu cơ chế FTI Fallback trong `evaluate_c5_rules.py`:** Script hiện tại gán `FTI = np.nan` khi `use_calculated_fti=True` mà thiếu `TT4` hoặc `T4U`, thay vì fallback về `FTI` ghi sẵn như khuyến nghị của `compatibility_report.md`. Tuy trên Allhypo hiện tại cả 4 ca bị ảnh hưởng (`2289, 3304, 705, 3167`) đều có `TSH <= 6.0` (Rule 5 kích hoạt nên nhãn không đổi), nhưng trong `DataAdapter` Giai đoạn 2, nếu không có fallback, bệnh nhân thiếu `T4U` có `TSH > 6.0` và có sẵn `FTI` sẽ bị mất điều kiện kiểm tra Rule 2, 3, 6.
2. **Chưa cài đặt Tie-breaking tường minh trong `evaluate_c5_rules.py`:** Hàm `predict_single_row` chỉ sort theo tổng confidence của lớp mà chưa sort phụ theo confidence đơn lẻ cao nhất khi hòa phiếu. Trên toàn bộ 3.772 bản ghi Allhypo có **0 trường hợp hòa phiếu** (ở cả hai chế độ FTI), nhưng `RuleEngine` Giai đoạn 2 bắt buộc phải cài đặt tường minh để đảm bảo tính tất định trên dữ liệu mới.
3. **Điểm mù lâm sàng với `secondary hypothyroid`:** Cả 2 ca `secondary hypothyroid` trong `allhypo.data` đều có `TSH <= 6.0` (`patient_id=2586`: `TSH=0.015, TT4=22.0`; `patient_id=3577`: `TSH=4.6, TT4=48.0, FTI=54.0`), do đó đều kích hoạt **Rule 5 (`TSH <= 6.0 -> negative`)**. Đây chính là nguyên nhân khiến Rule 5 trong `c5_rules_spec.json` của Quinlan có `errors = 2` (nếu 2 ca này có mặt khi huấn luyện). Trong vận hành CDSS, Rule Base không thể phát hiện suy giáp thứ phát và sẽ gán nhầm `negative` nếu không có cảnh báo kết hợp (`low TSH` + `low TT4`).
4. **Dữ liệu ngoại lai (Outlier) trong Allhypo:** `patient_id=861` ở `allhypo.data` có `age = 455.0` (lỗi nhập liệu). Dù 9 quy tắc C5.0 không dùng `age`, vấn đề này cần được cảnh báo cho `DataAdapter` và module ML.
5. **Khác biệt giữa `allhypo.data` và tập huấn luyện trong Tutorial của Quinlan:** Trên `allhypo.data` (2.798 ca 3 lớp), số lượng bao phủ/lỗi từng quy tắc (`Rule 1`: 32/0, `Rule 2`: 63/5 hoặc 64/6, `Rule 5`: 2243/0) lệch nhẹ so với bảng công bố trong `c5_rules_spec.json` (`Rule 1`: 31/0, `Rule 5`: 2225/2, `Rule 7`: 240/0). Điều này chứng tỏ tập huấn luyện gốc sinh ra 9 quy tắc trong tutorial là một phiên bản gần tương đồng nhưng không đồng nhất 100% từng dòng với `data/allhypo.data`.

### 5.2 Các câu hỏi chưa giải quyết cần Người nghiên cứu quyết định

1. **Chính sách FTI cho `DataAdapter` (Giai đoạn 2):** Có phê duyệt chính thức chế độ mặc định là `calculated_FTI` (`TT4 / T4U` khi `T4U > 0`) **kèm fallback về `FTI` ghi sẵn** khi thiếu `TT4` hoặc `T4U` không?
2. **Xử lý hiệu đính các báo cáo và manifest Giai đoạn 1:** Có cho phép cập nhật bổ sung 3 mã SHA-256 còn thiếu trong `source_manifest.csv` và hiệu đính các sai số số liệu đã chỉ ra trong `compatibility_report.md` và `independent_validation_report.md` không?
3. **Chính sách đánh giá trên tập Holdout:** Khi đánh giá Rule Base và ML về sau, nên loại trừ toàn bộ 108 ca (`exclusion_candidates.csv`), hay chỉ loại trừ 1 ca trùng đầy đủ xét nghiệm + 95 ca trùng lịch sử UCI (giữ lại 10 ca chỉ trùng hồ sơ khuyết xét nghiệm)?
4. **Cảnh báo ngoài phạm vi (`secondary hypothyroid`):** Có cần bổ sung cờ cảnh báo dữ liệu bất thường ở tầng diễn giải (ngoài 9 quy tắc C5.0 gốc) khi `TSH <= 6.0` đi kèm `TT4 <= 61.0` hoặc `FTI <= 65.0` hay giữ nguyên chỉ báo ngoài phạm vi theo `AGENTS.md`?
