# Datasheet — UCI Thyroid Disease (`allhypo`)

Theo chuẩn *Datasheets for Datasets* (Gebru et al., *Commun. ACM* 2021) dành cho bài toán phân loại suy giáp 3 lớp của nhóm `n24` (`202414878`, `202414880`).

---

## 1. Động cơ xây dựng (Motivation)

- **Mục đích gốc:** Bộ dữ liệu được thu thập tại Viện Nghiên cứu Y khoa Garvan (Sydney, Úc) và đóng góp lên UCI Machine Learning Repository bởi J. Ross Quinlan năm 1987 nhằm đánh giá hệ thống học quy nạp luật quyết định trong sàng lọc bệnh tuyến giáp.
- **Mục đích trong dự án `Thyroid-CDSS`:** Xây dựng và kiểm chứng mô hình phân loại 3 lớp (`negative`, `compensated hypothyroid`, `primary hypothyroid`), đánh giá cơ chế khuyết dữ liệu lâm sàng (MNAR) và rò rỉ cờ chỉ định xét nghiệm (`*_measured`), kết hợp giải thích TreeSHAP và đối chiếu quy tắc C5.0.

---

## 2. Thành phần dữ liệu (Composition)

- **Quy mô thô (`N = 3,772` bản ghi):**
  - `allhypo.data` (tập phát triển/huấn luyện gốc): `2,800` dòng (`243,239` bytes).
  - `allhypo.test` (tập kiểm thử độc lập gốc của Quinlan 1987): `972` dòng (`84,461` bytes).
  - `allhypo.names` (mô tả thuộc tính): `894` bytes.
- **Phân bố nhãn thô và sau làm sạch (`StatelessCleaner`):**
  - **Tập train thô (`2,800`):** `2,580` `negative`, `154` `compensated hypothyroid`, `64` `primary hypothyroid`, `2` `secondary hypothyroid`.
  - **Tập train sạch (`2,751`):** loại `2` bản ghi `secondary hypothyroid` (ngoài phạm vi 3 lớp) và loại `47` bản ghi trùng lặp nội bộ (qua `_row_hash`, toàn bộ thuộc lớp `negative`) → còn **`2,533` `negative` (`92.08%`)**, **`154` `compensated hypothyroid` (`5.60%`)**, **`64` `primary hypothyroid` (`2.33%`)**.
  - **Tập test (`972`):** giữ nguyên **`901` `negative` (`92.70%`)**, **`40` `compensated hypothyroid` (`4.12%`)**, **`31` `primary hypothyroid` (`3.19%`)**, `0` `secondary hypothyroid`.
- **Không gian biến (`29` thuộc tính dự báo + `1` nhãn + `1` `record_id`):**
  - Nhân khẩu học (`2`): `age`, `sex` (khuyết `3.98%`).
  - Bệnh sử / thuốc / lâm sàng nhị phân (`14`): `on_thyroxine`, `query_on_thyroxine`, `on_antithyroid_medication`, `sick`, `pregnant`, `thyroid_surgery`, `I131_treatment`, `query_hypothyroid`, `query_hyperthyroid`, `lithium`, `goitre`, `tumor`, `hypopituitary`, `psych`.
  - Sinh hóa tuyến giáp (`6` chỉ số liên tục + `6` cờ đo `*_measured`): `TSH` (khuyết `9.78%`), `T3` (khuyết `20.39%`), `TT4` (khuyết `6.12%`), `T4U` (khuyết `10.21%`), `FTI` (khuyết `10.21%`), `TBG` (**khuyết `100%`**, bị loại bỏ hoàn toàn).
  - Hành chính (`1`): `referral_source` (`WEST`, `STMW`, `SVHC`, `SVI`, `SVHD`, `other`) — bị loại khỏi mô hình triển khai `TH1`/`TH2` để tránh thiên lệch cơ sở gửi mẫu.
- **Định danh & Bảo mật (PII/PHI):** Tập dữ liệu đã khử định danh hoàn toàn; cột `record_id` (`1..3772`) chỉ là số thứ tự dòng, **không phải mã hồ sơ bệnh án (MRN)** và không thể truy ngược danh tính bệnh nhân.

---

## 3. Quy trình thu thập (Collection Process)

- **Nguồn dữ liệu:** Bệnh nhân ngoại trú được chỉ định xét nghiệm tuyến giáp tại Viện Garvan (1987). Dữ liệu chứa nhiều cặp xét nghiệm bị thiếu không ngẫu nhiên (**MNAR** — các xét nghiệm tuyến 2 như `T3`, `FTI` thường chỉ được đo khi `TSH` hoặc lâm sàng có dấu hiệu nghi ngờ).
- **Giới hạn cố hữu:** Không có dấu thời gian chính xác giữa việc hỏi bệnh sử (`query_hypothyroid`, `on_thyroxine`) và kết quả sinh hóa tại mốc $T_0$; không có mã `patient_id` thật để kiểm soát hoàn toàn trường hợp một người tái khám nhiều lần (phát hiện `11` dòng trùng vector đặc trưng giữa train và test).

---

## 4. Tiền xử lý, làm sạch và gán nhãn (Preprocessing / Cleaning / Labeling)

- Toàn bộ quy trình làm sạch không học tham số được đóng gói trong `StatelessCleaner` (`src/machine_learning/preprocessing.py`):
  1. Chuẩn hóa ký tự `'?'` thành `NaN`, tách `record_id` và nhãn chẩn đoán gốc (bỏ phần hậu tố sau dấu `.`).
  2. Loại `2` ca `secondary hypothyroid` khỏi tập train (nhưng giữ tầng cảnh báo xác định `DEC-004` trong `src/rule_based/rule_engine.py` cho ca nghi ngờ suy giáp trung ương).
  3. Gán `age > 110` hoặc `age < 0` thành `NaN` (`1` giá trị bất thường `455.0` ở tập train).
  4. Loại bỏ 3 cột dư/rỗng hoàn toàn (`TBG`, `TBG_measured`, `FTI_measured`).
  5. Khử `47` bản ghi trùng lặp nội bộ trên tập train.
- Các bước học tham số (`KNNImputerWrapper(k=5, weights="distance")`, `SkewTransform` $\ln(\max(\text{TSH}, 10^{-3}))$, `StandardScaler`) được đóng gói trong `ThyroidPreprocessor` và chỉ gọi `.fit()` trên tập train hoặc từng fold huấn luyện (`15-fold RepeatedStratifiedKFold`, `random_state=42`).
- Cấu hình triển khai chính **`TH2`** (`21` biến) chủ động loại bỏ cả 4 cờ `TSH_measured`, `T3_measured`, `TT4_measured`, `T4U_measured` để triệt tiêu rò rỉ chỉ định quy trình (*procedural proxy leakage*: `TSH_measured = 'f'` dự báo `100%` âm tính, $OR = 69.2$).

---

## 5. Mục đích sử dụng khuyến nghị (Uses)

- **Phù hợp cho:** Nghiên cứu học thuật về phân loại đa lớp mất cân bằng trên dữ liệu bảng y tế, kiểm chứng chống rò rỉ dữ liệu, XAI cục bộ/toàn cục (`TreeSHAP`), và tích hợp CDSS giải thích được.
- **Không phù hợp cho:** Chẩn đoán, kê đơn hoặc ra quyết định lâm sàng trực tiếp trên bệnh nhân thực tế hiện đại (dải tham chiếu xét nghiệm năm 1987, tỷ lệ bệnh Garvan không phản ánh quần thể chung, thiếu hiệu chuẩn xác suất ngoại suy, thiếu `patient_id` thật).

---

## 6. Phân phối và Tái tạo (Distribution)

- **Giấy phép gốc:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) tại UCI Machine Learning Repository.
- **Liên kết nguồn chính thức:** https://archive.ics.uci.edu/dataset/102/thyroid+disease (UCI Dataset ID: `102`, DataCite ID: `C5D010`).
- **Tệp dữ liệu & trọng số không lưu trực tiếp trên GitHub:** Thay bằng script tái tạo `src/download_data.py` tải trực tiếp từ UCI và kiểm chứng checksum SHA-256:
  - `allhypo.data`: `273bfa43c6ad226204cb42d17365143723786db447b074abb71a23a632c1ff53`
  - `allhypo.test`: `4dc8a3964d76944ad84e7c242c7155684a3d603576245f2ed64e2c6d072d9422`
  - `allhypo.names`: `b06f841e7bc9d5e48ec7300c5772ef91d46af08457212bc95627d5564e067089`

---

## 7. Bảo trì (Maintenance)

- **Đơn vị bảo trì trong khuôn khổ đồ án:** Nhóm `n24` (`202414878`, `202414880`), học phần ET4248 — Học máy trong Y tế.
- **Cập nhật phiên bản:** Bộ dữ liệu gốc cố định theo bản UCI 1987 (`N = 3,772`); mọi thay đổi mã tiền xử lý và đánh giá đều được kiểm chứng qua `src/tests/test_machine_learning.py` và `src/machine_learning/train.py` (`random_state=42`).
