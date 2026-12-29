# Bước 2: Kiểm toán Dữ liệu (Data Audit)

**Dự án:** Đánh giá hệ thống các thiết kế pipeline đầu vào cho bài toán phân loại nhân giáp đa bộ dữ liệu (ThyroidXL → TN5000)  
**Đơn vị:** Đại học Bách khoa Hà Nội (HUST) — Nhóm 18 (MSSV `202414875` – 202414875, MSSV `202414879` – 202414879)  
**Chế độ kiểm toán:** Chỉ đọc (Read-only) — không sửa đổi, xóa, hay di chuyển tệp dữ liệu nguồn; thực hiện hoàn toàn trước khi huấn luyện mô hình.  
**Tài liệu đối chiếu nội bộ:** [DATASET_AUDIT.md](../reports/DATASET_AUDIT.md), [tn5000_data_audit.md](../reports/tn5000_data_audit.md), [tn5000_image_quality_audit.md](../reports/tn5000_image_quality_audit.md)

---

## 1. Danh mục dữ liệu (Dataset Inventory)

Dự án sử dụng hai bộ dữ liệu siêu âm tuyến giáp độc lập (**ThyroidXL** cho huấn luyện/thẩm định/kiểm tra nội miền và **TN5000** cho kiểm tra zero-shot ngoài miền) cùng các bảng manifest chuẩn hóa và tệp siêu dữ liệu kiểm toán được trích xuất cục bộ.

### 1.1. Tổng quan các gói dữ liệu nguồn và tệp dẫn xuất

| Tên tệp / Thư mục | Vai trò | Định dạng | Dung lượng | Số bản ghi ($N$) | Số biến / trường ($p$) | Ghi chú cấu trúc |
|---|---|---|---:|---:|---:|---|
| `data/train/`, `data/test/` *(ThyroidXL payload, không tính `.cache`)* | Dữ liệu ảnh, mask & nhãn nội miền | `.png`, `.txt` (YOLO), `.json` (gốc & COCO) | **6,87 GB** (`6.867.064.029` byte; `46.567` tệp) | **11.635** ảnh (`9.541` train + `2.094` test) từ **4.093** bệnh nhân | 1 ảnh RGB + 1 mask nhị phân + 1 YOLO box (5 trường) + 1 JSON polygon + 1 COCO annotation | Khớp 100% basename giữa 4 thành phần; 0 lỗi giải mã |
| `data/stats/id2info_eng.json` | Siêu dữ liệu lâm sàng bệnh nhân ThyroidXL | `.json` | **2,40 MB** (`2.398.102` byte) | **4.093** bệnh nhân | **6** trường cấp cao (`age`, `gender`, `conclusion`, `nodule_1`, `nodule_2`, `images`) + **8** trường lồng trong `nodule_1` | Khớp tổng 4.093 bệnh nhân của train + test |
| `data/stats/new_id2info.json` | Bảng ánh xạ ID bổ sung (chưa xác minh quan hệ) | `.json` | **2,27 MB** (`2.268.732` byte) | **5.085** bản ghi | Không chứa danh sách ảnh trong bản ghi mẫu | Ghi nhận mâu thuẫn với số 4.093; không dùng trong pipeline |
| `data/stats/train_patients.txt`, `test_patients.txt` | Danh sách ID bệnh nhân theo split | `.txt` | **40,9 KB** (`33.540` + `7.390` byte) | **3.354** train / **739** test | 1 cột (`patient_id`) | Giao tập giữa train và test = `0` |
| `data/TN5000_forReview.zip` | Gói dữ liệu nén kiểm tra ngoài miền TN5000 | `.zip` (chứa `.jpg`, `.xml` VOC, `.txt`) | **206,18 MB** (`206.183.840` byte) | **5.000** ảnh (`3.500` train / `500` val / `1.000` test) | 1 ảnh JPEG + 1 XML VOC (1 object/ảnh) + 4 danh sách split | CRC `PASS`; MD5 khớp bản phát hành Figshare chính thức |
| `outputs/extracted/thyroidxl_canonical_manifest.csv` | Manifest chuẩn hóa ThyroidXL cho pipeline | `.csv` | **2,98 MB** (`2.975.050` byte) | **11.635** dòng | **24** cột | Gồm `sample_id`, `patient_id`, `label`, `derived_partition`, kích thước ảnh, SHA-256, tọa độ bbox/pad, cờ `is_exact_duplicate` |
| `outputs/extracted/thyroidxl_manifest_split.csv` | Bảng phân chia tập Train/Val/Test ThyroidXL | `.csv` | **609,2 KB** (`609.184` byte) | **11.635** dòng | **6** cột | Chia theo bệnh nhân: `7.635` train / `1.906` val / `2.094` test |
| `outputs/extracted/tn5000_canonical_manifest.csv` | Manifest chuẩn hóa TN5000 cho đánh giá ngoài | `.csv` | **1,08 MB** (`1.081.000` byte) | **5.000** dòng (Primary test: `999`) | **30** cột | Gồm `sample_id`, `label`, `partition`, kích thước JPEG & XML, `dim_mismatch`, `primary_eval`, `exclusion_reason` |
| `outputs/extracted/tn5000_image_audit.csv` | Bảng kiểm toán chi tiết từng ảnh TN5000 | `.csv` | **951,7 KB** (`951.722` byte) | **5.000** dòng | **27** cột | Ghi nhận giải mã JPEG/XML, tràn biên bbox, trùng tên tệp |

### 1.2. Phân bố lớp và phân vùng dữ liệu đã xác minh

| Bộ dữ liệu & Phân vùng | Vai trò trong nghiên cứu | Số bệnh nhân | Số ảnh ($N$) | Lành tính (`0`) | Ác tính (`1`) | Tỷ lệ Ác tính |
|---|---|---:|---:|---:|---:|---:|
| **ThyroidXL — Train** | Huấn luyện & fit Nyúl landmarks | 2.683 | 7.635 | 5.643 | 1.992 | 26,1% |
| **ThyroidXL — Validation** | Chọn checkpoint & khóa ngưỡng Youden's J | 671 | 1.906 | 1.409 | 497 | 26,1% |
| *(Tổng ThyroidXL gốc Train)* | *(Phân vùng train công bố)* | *(3.354)* | *(9.541)* | *(7.052)* | *(2.489)* | *(26,1%)* |
| **ThyroidXL — Internal Test** | Đánh giá nội miền sau khi khóa mô hình | 739 | 2.094 | 1.120 | 974 | 46,5% |
| **TN5000 — Official Test (Primary)** | Đánh giá zero-shot ngoài miền (loại `004092`) | Không có ID | **999** | 269 | 730 | **73,1%** |
| **TN5000 — Toàn bộ Archive** | Tham chiếu kiểm toán *(không dùng train/val)* | Không có ID | 5.000 | 1.426 | 3.574 | 71,5% |

---

## 2. Nguồn gốc & Cấp phép (Provenance & Licensing)

| Thuộc tính | Bộ dữ liệu 1: ThyroidXL | Bộ dữ liệu 2: TN5000 |
|---|---|---|
| **Nguồn thu thập** | Bệnh viện Nội tiết Trung ương Việt Nam (*Vietnam National Hospital of Endocrinology*), thu nhận trên hệ thống siêu âm **Hitachi Aloka Arietta V70** | Trung tâm lâm sàng được công bố bởi Zhang et al. trên tạp chí *Scientific Data* (Nature Portfolio, 2025) |
| **Công bố & Định danh (DOI / URL)** | Duong Viet et al., *MICCAI 2025*, Springer-Verlag. DOI: [`10.1007/978-3-032-05182-0_60`](https://doi.org/10.1007/978-3-032-05182-0_60) · Kho phân phối: Hugging Face (`VNPT-AI/ThyroidXL`) | Zhang et al., *Scientific Data* (2025). DOI bài báo: [`10.1038/s41597-025-05757-4`](https://www.nature.com/articles/s41597-025-05757-4) · Figshare v1 DOI: [`10.6084/m9.figshare.28455641.v1`](https://doi.org/10.6084/m9.figshare.28455641.v1) |
| **Chuẩn tham chiếu nhãn (Ground Truth)** | Nhãn nhị phân Lành tính (`0`) / Ác tính (`1`) xác nhận qua **tế bào học (FNAC) và mô bệnh học (pathology)**; vùng ROI được chuyên gia chú giải | Nhãn nhị phân Lành tính (`0`) / Ác tính (`1`) xác nhận qua **sinh thiết FNA và giải phẫu bệnh (pathology)**; hộp giới hạn VOC XML |
| **Phê duyệt đạo đức & Đồng thuận** | Có phê duyệt hội đồng đạo đức và văn bản đồng thuận của bệnh nhân (theo bài báo gốc MICCAI 2025) | Có phê duyệt hội đồng đạo đức mã số **`24/243-4523`** |
| **Giấy phép sử dụng (Licensing)** | Bộ dữ liệu công khai phục vụ nghiên cứu khoa học trên Hugging Face (yêu cầu trích dẫn bài báo MICCAI 2025) | Giấy phép mở **CC BY** (Creative Commons Attribution) trên Figshare |
| **Tình trạng ẩn danh hóa (De-identification)** | **Đã ẩn danh hóa:** Mã bệnh nhân được ánh xạ lại thành mã số ẩn danh (`00000058`, ...); các vùng ngoài khu vực siêu âm (chứa thông tin định danh cá nhân PHI trên màn hình máy) đã được cắt bỏ | **Đã ẩn danh hóa:** Ảnh chỉ chứa khung siêu âm B-mode không có thông tin nhận dạng bệnh nhân; tên tệp đánh số tuần tự (`000001`–`005000`), không cung cấp bảng mã bệnh nhân |
| **Tính toàn vẹn tệp nguồn** | Đã kiểm tra SHA-256 trên 11.635 ảnh; chưa đối chiếu commit/checksum trực tuyến với Hugging Face | Đã xác minh toàn vẹn ZIP: MD5 cục bộ `0ec07ce543f45bce651f7266da9f3a13` **khớp 100%** với MD5 chính thức của Figshare; SHA-256: `f513017e2a2c43c1c04e28d1f45e9f89ba6121c18edbedbb2482da7a57f58f88` |

---

## 3. Đánh giá tuân thủ chuẩn FAIR

| Tiêu chí FAIR | Đánh giá ThyroidXL | Đánh giá TN5000 | Mức độ tuân thủ & Hành động khắc phục |
|---|---|---|---|
| **F — Findable** *(Có thể tìm thấy)* | Có DOI bài báo (`10.1007/978-3-032-05182-0_60`) và lưu trữ trên Hugging Face; có mã hóa bệnh nhân (`patient_id`) và `sample_id` nhất quán. Tuy nhiên, snapshot cục bộ chưa gắn mã commit/revision cụ thể. | Có DOI bài báo (*Scientific Data*) và DOI phiên bản dữ liệu cố định trên Figshare (`10.6084/m9.figshare.28455641.v1`), kèm mã băm MD5 chính thức. | **Đạt khá (Tốt hơn ở TN5000).** Dự án đã tự sinh SHA-256 cho từng ảnh trong manifest chuẩn hóa để đảm bảo truy xuất phiên bản bất biến. |
| **A — Accessible** *(Có thể truy cập)* | Truy cập mở qua giao thức chuẩn HTTP/HTTPS (Hugging Face Hub / Git LFS) không cần thỏa thuận DUA phức tạp. | Truy cập mở hoàn toàn qua HTTPS trên Figshare với tệp nén `.zip` đơn nhất, kiểm tra CRC hợp lệ. | **Đạt tốt.** Cả hai nguồn đều tải được tự động và kiểm chứng được tính toàn vẹn. |
| **I — Interoperable** *(Khả năng tương tác)* | Sử dụng toàn bộ định dạng mở, chuẩn cộng đồng: ảnh `.png` (RGB), mask `.png` (8-bit `L`), nhãn YOLO `.txt`, chú giải COCO `.json`, siêu dữ liệu `.json`. | Sử dụng định dạng mở tiêu chuẩn: ảnh `.jpg`, chú giải Pascal VOC `.xml`, danh sách phân vùng `.txt`. *(Không cung cấp ảnh gốc DICOM).* | **Đạt tốt.** Nhóm đã hợp nhất cả hai bộ về cùng schema bảng `.csv` chuẩn hóa (`*_canonical_manifest.csv`) để dùng chung bộ nạp dữ liệu. |
| **R — Reusable** *(Khả năng tái sử dụng)* | Có siêu dữ liệu lâm sàng phong phú (`age`, `gender`, `TIRADS`, `FNAC`, `Histopathology`, vị trí nhân) và hướng dẫn chia tập. **Hạn chế:** `README.md` gốc có nhiều con số mâu thuẫn với đĩa (xem Mục 4.3) và có 35 cặp ảnh trùng byte. | Có giấy phép **CC BY** rõ ràng, mô tả bài báo chuẩn *Scientific Data*. **Hạn chế:** Không có `patient_id` (không thể kiểm chứng rò rỉ mức bệnh nhân giữa các split của TN5000 nếu dùng để train), có 3 ảnh bất nhất hình học annotation, và thiếu siêu dữ liệu thiết bị/lâm sàng chi tiết. | **Đạt mức trung bình–khá.** Để tái sử dụng an toàn: chỉ dùng toàn bộ TN5000 official test làm tập đánh giá ngoài độc lập; dùng số đếm kiểm kê thực tế thay cho `README.md` của ThyroidXL. |

---

## 4. Đánh giá chất lượng & Dữ liệu khuyết (Quality & Missingness)

### 4.1. Thống kê giá trị khuyết (`NA / NaN`) và phân loại cơ chế khuyết

Kiểm tra tự động trên các bảng manifest chuẩn hóa và siêu dữ liệu lâm sàng cho thấy **0% dữ liệu khuyết** đối với các trường cốt lõi phục vụ huấn luyện mô hình phân loại ROI (`image`, `label`, `bbox`, `mask`, `patient_id` của ThyroidXL). Tuy nhiên, ở tầng siêu dữ liệu lâm sàng và trường kiểm toán, tỷ lệ khuyết phân bố như sau:

| Nguồn & Tên biến | Số lượng khuyết / Tổng ($N$) | Tỷ lệ khuyết (%) | Cơ chế khuyết (Mechanism) | Giải thích & Chiến lược xử lý |
|---|---:|---:|---|---|
| **ThyroidXL Manifest** (tất cả 24 biến: `sample_id`, `patient_id`, `label`, `box_*`, `image_sha256`, ...) | `0 / 11.635` | **0,00%** | Không khuyết | Đầy đủ 100%, sẵn sàng cho pipeline huấn luyện |
| **ThyroidXL `id2info_eng.json`** — `age`, `gender`, `conclusion`, `nodule_1.Position`, `Width`, `Height`, `TIRADS` | `0 / 4.093` | **0,00%** | Không khuyết | Đầy đủ ở mức hiện diện giá trị *(lưu ý ngoại lai biến `age` ở Mục 4.2)* |
| **ThyroidXL `id2info_eng.json`** — `nodule_1.FNAC` | `146 / 4.093` | **3,57%** | **MAR** *(Missing At Random)* | Phụ thuộc lộ trình lâm sàng (ví dụ ca đi thẳng phẫu thuật hoặc không ghi nhận mã Bethesda); không dùng làm đầu vào mô hình ảnh |
| **ThyroidXL `id2info_eng.json`** — `nodule_1.Histopathology` | `3.295 / 4.093` | **80,50%** | **MNAR / MAR** *(Missing Not At Random)* | **Khuyết có hệ thống lâm sàng:** Mô bệnh học chỉ có ở bệnh nhân được phẫu thuật (chủ yếu nhân ác tính hoặc FNAC nghi ngờ), còn nhân lành tính xác nhận bằng FNAC không mổ. Không được nội suy; chỉ dùng nhãn nhị phân hợp nhất đã xác thực |
| **ThyroidXL `id2info_eng.json`** — `nodule_1.Depth` | `3.948 / 4.093` | **96,46%** | **MAR** | Siêu âm B-mode 2D thường chỉ đo 2 chiều `Width × Height`; chiều sâu chỉ có khi bác sĩ đo thêm mặt cắt trực giao |
| **ThyroidXL `id2info_eng.json`** — `nodule_2` | `4.093 / 4.093` | **100,00%** | **Structural Missing** | Trường giữ chỗ cấu trúc (schema placeholder) không sử dụng trong bản phát hành 1 nhân/bệnh nhân |
| **TN5000 Manifest** — `patient_id` thực tế (mức bệnh nhân) | `5.000 / 5.000` *(không có trong archive)* | **100,00%** | **Structural Missing** | Archive TN5000 chỉ có split mức ảnh, không công bố ID bệnh nhân. **Xử lý:** Không dùng TN5000 để huấn luyện/validation; mọi khoảng tin cậy trên TN5000 được báo cáo tường minh là *image-level bootstrap CI* |
| **TN5000 Manifest** — `exclusion_reason` | `4.999 / 5.000` trống | **99,98%** *(hợp lệ)* | **Structural** | Chỉ điền lý do cho 1 ca bị loại (`004092`); 4.999 ca còn lại không có lỗi cấu trúc loại trừ |

### 4.2. Phát hiện giá trị ngoại lai (Outliers), bất nhất annotation và trùng lặp

1. **Ngoại lai dữ liệu lâm sàng (ThyroidXL `id2info_eng.json`):**
   - Biến `age` có miền giá trị `[12, 2005]`, trong đó có **39 bệnh nhân có `age > 100`** (nhiều khả năng do nhập nhầm năm sinh vào trường tuổi). Do pipeline hiện tại chỉ sử dụng hình ảnh siêu âm (không đưa biến `age` vào mô hình), lỗi này không ảnh hưởng đến mô hình phân loại nhưng phải được làm sạch trước bất kỳ phân tích dưới nhóm theo tuổi nào.
2. **Trùng lặp ảnh nguyên byte (Exact Byte Duplicates — ThyroidXL):**
   - Kiểm tra SHA-256 phát hiện **35 cặp ảnh trùng nguyên byte** trong cùng phân vùng (**24 cặp trong train**, **11 cặp trong test**; **0 cặp** trùng giữa train và test).
   - Cả 35 cặp đều thống nhất nhãn lớp (lành/ác), nhưng có **tọa độ bbox, polygon và mask ROI khác nhau** giữa hai bản ghi. Theo chính sách kiểm toán, không tự động xóa hay gộp mà gắn cờ `is_exact_duplicate` để duy trì minh bạch.
3. **Bất nhất kích thước XML/JPEG và tràn biên hộp giới hạn (TN5000):**
   - **`004092` (Test, nhãn Ác tính = `1`):** XML khai báo kích thước `677 × 432` nhưng ảnh JPEG thực tế là `718 × 500`. **Quyết định:** Loại khỏi tập đánh giá chính (`Primary External Test n = 999`: 269 lành tính / 730 ác tính) và theo dõi độ nhạy riêng trên đủ `n = 1.000`.
   - **`002589` (Train, nhãn Lành tính = `0`):** XML khai báo `818 × 628` nhưng JPEG thực tế là `718 × 500`.
   - **`003813` (Train, nhãn Ác tính = `1`):** Bbox vượt quá biên phải ảnh JPEG và biên XML khai báo `1 pixel`. *(Hai ca `002589`, `003813` thuộc tập train TN5000 nên không ảnh hưởng tập test ngoài miền).*
4. **Ngoại lai hình học kích thước ảnh và tỷ lệ khung hình ROI:**
   - **Độ phân giải không đồng nhất:** ThyroidXL có chiều rộng `[193, 1024]`, chiều cao `[259, 577]` (phổ biến nhất `727 × 532`: 10.753/11.635 ảnh); TN5000 có 9 độ phân giải khác nhau từ `439 × 368` đến `919 × 646` (phổ biến nhất `718 × 500`: 3.975/5.000 ảnh).
   - **Tỷ lệ khung hình ROI (`box_width / box_height`) cực đoan (`< 0,4` hoặc `> 2,5`):** Ghi nhận **159 mẫu** trong ThyroidXL (miền `[0,47; 3,63]`) và **19 mẫu** trong TN5000 (miền `[0,44; 3,32]`). Các ROI quá dẹt/hẹp này tạo ra dải đệm đen rất lớn trong pipeline `P_base` (letterbox), trực tiếp thúc đẩy đề xuất pipeline `P_square` (crop vuông từ pixel thực).

### 4.3. Phân tích nhiễu thiết bị, chất lượng ảnh và dịch chuyển phân bố giữa hai bộ dữ liệu

So sánh phân bố chất lượng ảnh toàn khung (8-bit grayscale `0–255`) cho thấy sự khác biệt hệ thống rõ rệt giữa hai thiết bị/trung tâm siêu âm (nguồn gốc trực tiếp của domain shift):

| Chỉ số chất lượng ảnh | ThyroidXL *(EDA toàn bộ split)* | TN5000 Train (`n = 3.500`, Trung vị & IQR) | TN5000 Test (`n = 1.000`, Trung vị & IQR) | Ý nghĩa kỹ thuật & Nhiễu thiết bị |
|---|---|---|---|---|
| **Cường độ trung bình (`mean`)** | Đỉnh tập trung quanh **`~100`** (miền ~`25–170`) | **`58,85`** (`47,49–69,76`) | **`58,80`** (`46,31–68,88`) | **Chênh lệch độ sáng nền lớn (~40 mức xám):** Ảnh TN5000 tối hơn đáng kể so với ThyroidXL |
| **Độ tương phản (`std`)** | Đỉnh tập trung quanh **`38–40`** | **`45,74`** (`40,61–51,28`) | **`45,73`** (`41,03–51,49`) | TN5000 có độ trải mức xám (contrast) cao hơn một phần do tỷ lệ vùng nền đen lớn |
| **Độ sắc nét (`blur_var`, Laplacian variance)** | Tập trung quanh **`~150`** | **`114,99`** (`94,67–140,55`) | **`115,56`** (`97,58–145,16`) | Phân bố đuôi dài (nhiễu speckle mạnh làm tăng variance ở một số ca, trong khi một số ca mờ hơn) |
| **Tỷ lệ pixel gần đen (`black_frac`, $\le 5$)** | Rất thấp (gần **`0,00`**) | **`0,1208`** (`0,0293–0,2262`) | **`0,1254`** (`0,0258–0,2428`) | TN5000 chứa viền/khung đen xung quanh hình quạt siêu âm lớn hơn nhiều so với ThyroidXL |
| **Tỷ lệ pixel gần trắng (`white_frac`, $\ge 250$)** | Thấp (`< 0,03` ở đa số ảnh) | **`0,000134`** | **`0,000138`** | Xuất hiện cục bộ tại dấu đo caliper (`+`), chữ chú thích và điểm phản xạ gương (specular reflection) |
| **Tỷ lệ pixel màu (`color_frac`, $\max-\min > 10$)** | Gần bằng **`0,0000`** | **`0,0000`** (`0,0000–0,0000`) | **`0,0000`** (`0,0000–0,0000`) | Hầu hết là ảnh xám thuần túy; số ít ảnh có ký hiệu/overlay màu nhỏ nên bước chuyển grayscale BT.601 là bắt buộc |

### 4.4. Mâu thuẫn tài liệu nguồn đã ghi nhận và chính sách đóng băng dữ liệu

Trong quá trình kiểm toán độc lập, nhóm phát hiện và ghi nhận các mâu thuẫn giữa tài liệu mô tả đi kèm với dữ liệu thực tế trên đĩa:
- **ThyroidXL `README.md` vs. Thực tế kiểm kê:** README ghi tổng `11.545` ảnh (thực tế `9.541 + 2.094 = 11.635`, chênh 90 ảnh), số bệnh nhân train ghi `3.275` (thực tế `3.354`), số đếm lớp bệnh nhân test `386 + 453 = 839` (không khớp `739` bệnh nhân), và tỷ lệ lớp `64,6/35,4%` (train) khác với đếm nhãn ảnh thực tế `73,9/26,1%`.
- **TN5000 bài báo vs. XML cục bộ:** XML cục bộ có `1.426` lành tính / `3.574` ác tính (bài báo ghi `1.428 / 3.572`, chênh 2 ca); phân bố độ phân giải `718 × 500` lệch `+1` và `498 × 429` lệch `-1` dù mã băm MD5 của tệp ZIP khớp 100% với bản phát hành Figshare v1.

**Quyết định cổng kiểm toán (Data Gate Decision):**  
Toàn bộ thí nghiệm sử dụng **duy nhất số đếm đã kiểm kê ở cấp tệp** thông qua hai manifest chuẩn hóa đã đóng băng (`thyroidxl_canonical_manifest.csv` và `tn5000_canonical_manifest.csv`), tuân thủ nghiêm ngặt tách bệnh nhân trên ThyroidXL và tường lửa đánh giá một lần (zero-shot) trên TN5000 Primary (`n = 999`).
