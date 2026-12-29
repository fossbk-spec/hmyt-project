# Bước 1: Xây dựng Câu hỏi Lâm sàng (Clinical Question)

**Dự án:** Đánh giá hệ thống các thiết kế pipeline đầu vào cho bài toán phân loại nhân giáp đa bộ dữ liệu: Trích xuất ROI, Tiền xử lý và Tăng cường dữ liệu  
*(A Systematic Evaluation of Input Pipelines for Cross-Dataset Thyroid Nodule Classification: ROI Extraction, Preprocessing, and Augmentation)*  
**Đơn vị:** Đại học Bách khoa Hà Nội (HUST) — Nhóm 18  
**Thành viên:** MSSV `202414875`, MSSV `202414879`  
**Giảng viên hướng dẫn:** TS. Hoàng Quang Huy, TS. Trần Anh Vũ  
**Ngày cập nhật:** 14/12/2026

---

## 1. Bối cảnh (Background)

### Thực trạng y tế và kỹ thuật y sinh
Nhân tuyến giáp (thyroid nodules) là tổn thương phổ biến trong thực hành lâm sàng nội tiết và chẩn đoán hình ảnh. Phần lớn các nhân giáp là lành tính (benign), nhưng một tỷ lệ đáng kể là ác tính (malignant) cần được phát hiện sớm để can thiệp kịp thời. Siêu âm B-mode là phương tiện sàng lọc đầu tay nhờ tính không xâm lấn, chi phí thấp và khả năng quan sát tốt hình thái nhân (độ hồi âm, bờ viền, tỷ lệ cao/rộng, vi vôi hóa).

Tuy nhiên, việc phân loại nhân giáp lành tính và ác tính trên ảnh siêu âm vẫn đối mặt với nhiều thách thức lớn:
- **Chồng lấn đặc trưng hình ảnh:** Nhân lành tính và ác tính thường có biểu hiện siêu âm tương đồng, dễ gây sai lệch giữa các bác sĩ đọc phim (inter-observer variability) và dẫn đến sinh thiết chọc hút kim nhỏ (FNA) không cần thiết hoặc bỏ sót tổn thương ác tính.
- **Dịch chuyển miền dữ liệu (Domain Shift) giữa các bệnh viện và thiết bị siêu âm:** Các hệ thống học sâu (Deep Learning) thường đạt hiệu năng rất cao trên tập kiểm tra nội bộ (cùng bệnh viện, cùng máy siêu âm — ví dụ: Hitachi Aloka Arietta V70 tại Bệnh viện Nội tiết Trung ương trong bộ ThyroidXL), nhưng suy giảm đáng kể khi triển khai **zero-shot** sang nguồn dữ liệu bên ngoài (ví dụ: bộ TN5000 từ trung tâm khác) do khác biệt về đầu dò, thông số gain/tương phản, độ phân giải, viền đen, tỷ lệ hiện mắc (prevalence shift: 26,1% ác tính ở ThyroidXL train so với 71,5–73,1% ở TN5000) và quy trình thu nhận ảnh.

### Khoảng trống tri thức cần giải quyết (Research Gap)
Các nghiên cứu gần đây (Duong Viet et al., *MICCAI 2025*; Saleem et al., *J Imaging Inform Med 2026*; Sherif et al., *Sci Rep 2026*) đã chứng minh rằng đánh giá chéo giữa ThyroidXL và TN5000 là cần thiết và hiệu năng ngoài miền phụ thuộc mạnh vào kiến trúc mô hình cũng như quy trình thích nghi miền (domain adaptation / TTA). Tuy nhiên, các nghiên cứu hiện có sử dụng protocol, tập con đánh giá và quy trình tiền xử lý khác nhau nên không thể so sánh trực tiếp.

**Khoảng trống cụ thể:** Chưa có một nghiên cứu hệ thống nào, dưới **một giao thức thực nghiệm cố định và chống rò rỉ dữ liệu** (huấn luyện và khóa checkpoint/ngưỡng hoàn toàn trên ThyroidXL, đánh giá zero-shot một lần trên TN5000), nhằm định lượng riêng biệt và tổ hợp tác động của các lựa chọn thiết kế **pipeline đầu vào** — bao gồm:
1. Hình học trích xuất ROI và co giãn (crop chữ nhật đệm đen vs. crop vuông pixel thực không padding),
2. Tiền xử lý cường độ và miền tần số (Baseline, Percentile clipping 1–99%, Chuẩn hóa biểu đồ Nyúl, Lọc thông cao Gaussian $\sigma = 20$),
3. Tăng cường dữ liệu đặc thù siêu âm (hình học, quang độ, nhiễu speckle nhân)

đến cả **hiệu năng nội miền (ThyroidXL)** lẫn **khả năng khái quát hóa zero-shot ngoài miền (TN5000)** và **độ hiệu chỉnh xác suất (calibration)**.

---

## 2. Các bên liên quan (Stakeholders)

| Nhóm bên liên quan | Vai trò trong hệ sinh thái y tế | Nhu cầu & Mối quan tâm chính | Lợi ích / Tác động từ kết quả nghiên cứu |
|---|---|---|---|
| **Bác sĩ lâm sàng** *(Bác sĩ Chẩn đoán hình ảnh, Bác sĩ Nội tiết)* | Người trực tiếp siêu âm, đánh giá phân độ TI-RADS và chỉ định FNA/phẫu thuật | Cần công cụ hỗ trợ (CADx) có độ tin cậy ổn định giữa các ca chụp, giảm bỏ sót ung thư (Sensitivity cao) nhưng hạn chế dương tính giả gây FNA thừa (Specificity hợp lý), có bản đồ giải thích (Grad-CAM) tập trung đúng vào nhân giáp | Hiểu rõ giới hạn tin cậy của mô hình AI khi đổi máy/đổi viện; giảm rủi ro phụ thuộc vào các đặc trưng giả (shortcut learning từ viền đen/padding); có cơ sở đánh giá mức độ lệch xác suất (calibration drift) trước khi áp dụng lâm sàng |
| **Bệnh nhân** | Đối tượng được sàng lọc và chẩn đoán nhân giáp | Được chẩn đoán chính xác, kịp thời, giảm lo âu và hạn chế các thủ thuật xâm lấn (FNA/sinh thiết) không cần thiết | Hưởng lợi gián tiếp từ các hệ thống hỗ trợ chẩn đoán chính xác và công bằng hơn giữa các cơ sở y tế có thiết bị siêu âm khác nhau |
| **Kỹ sư Y sinh & Kỹ sư AI/Vận hành thiết bị** | Thiết kế, tiền xử lý, huấn luyện, kiểm định và tích hợp mô hình AI vào hệ thống PACS/máy siêu âm | Cần bằng chứng thực nghiệm rõ ràng về cách thiết kế pipeline đầu vào (crop ROI, chuẩn hóa cường độ, augmentation) thay vì phỏng đoán hoặc dùng các bộ lọc làm hỏng thông tin độ hồi âm siêu âm | Nắm được thực hành tốt nhất đã được kiểm chứng: ưu tiên crop vuông pixel thực không padding và tăng cường dữ liệu siêu âm; tránh lạm dụng chuẩn hóa cường độ toàn cục (như Nyúl) gây sụt giảm hiệu năng ngoài miền và lệch ngưỡng hoạt động |
| **Nhà quản lý bệnh viện & Hội đồng Đạo đức/Thẩm định** | Phê duyệt triển khai phần mềm y tế (SaMD), quản lý chất lượng và an toàn người bệnh | Cần minh chứng khoa học minh bạch về đánh giá ngoài miền (external validation), chống rò rỉ dữ liệu, ước lượng khoảng tin cậy (95% CI) và kiểm toán chất lượng dữ liệu trước khi cấp phép thử nghiệm lâm sàng | Có bộ tiêu chí đánh giá và báo cáo bằng chứng (bao gồm giới hạn khoảng trống AUC ~0,10 và lệch hiệu chỉnh do prevalence shift) để quyết định lộ trình hiệu chuẩn nội bộ trước khi triển khai thực tế |

---

## 3. Khung cấu trúc câu hỏi (PICO / PECO)

### Câu hỏi nghiên cứu trung tâm (Research Question)
> *"Các lựa chọn thiết kế pipeline đầu vào đầu-cuối — bao gồm trích xuất & co giãn ROI, tiền xử lý cường độ/tần số, và tăng cường dữ liệu đặc thù siêu âm — ảnh hưởng như thế nào đến hiệu năng phân loại nội miền (ThyroidXL) và khả năng khái quát hóa zero-shot ngoài miền (TN5000) trong bài toán phân loại nhân giáp lành tính/ác tính trên ảnh siêu âm?"*

### Bảng phân rã theo khung PICO

| Thành phần PICO | Định nghĩa chi tiết trong dự án |
|---|---|
| **P — Population / Patient** *(Quần thể / Dữ liệu mục tiêu)* | Các hình ảnh siêu âm B-mode tuyến giáp chứa vùng quan tâm nhân giáp (*oracle bounding-box ROI*) có nhãn chuẩn vàng mô bệnh học/tế bào học (lành tính = `0`, ác tính = `1`):<br>• **Nội miền (ThyroidXL):** 11.635 ảnh từ 4.093 bệnh nhân (chia theo bệnh nhân không chồng lấp: Train `7.635` ảnh / `2.683` BN; Validation `1.906` ảnh / `671` BN; Internal Test `2.094` ảnh / `739` BN).<br>• **Ngoài miền zero-shot (TN5000):** Tập kiểm tra chính thức `n = 999` ảnh (`269` lành tính / `730` ác tính, sau khi loại 1 ca lỗi bất nhất kích thước `004092`; kèm phân tích độ nhạy đủ `n = 1.000`). |
| **I / E — Intervention / Exposure** *(Biến phơi nhiễm / Can thiệp pipeline đầu vào)* | Ba nhóm yếu tố thiết kế pipeline đầu vào trên cùng kiến trúc xương sống **ResNet-18** (khởi tạo ImageNet, `BCEWithLogitsLoss` với `pos_weight = 2.832831`, AdamW `lr = 1e-4`):<br>1. **Trích xuất & hình học ROI:** Crop chữ nhật kèm 15% ngữ cảnh + resize giữ tỷ lệ + đệm đen (`P_base`) so với crop vuông pixel thực kèm 15% ngữ cảnh không đệm đen (`P_square`).<br>2. **Tiền xử lý cường độ & miền tần số:** Chuẩn hóa Percentile clipping `p1–p99` theo từng crop (`P_percentile`), Chuẩn hóa biểu đồ Nyúl học một lần trên ThyroidXL-train (`P_nyul`), và Lọc thông cao Gaussian residual $\sigma = 20$ (`P_square + HP20`, đầu vào 3 kênh `[gray, gray, HP]`).<br>3. **Tăng cường dữ liệu đặc thù siêu âm (chỉ áp dụng khi huấn luyện, $p = 0,5$/phép):** Hình học (lật ngang, xoay $\mathcal{U}(-8^\circ, +8^\circ)$; loại bỏ lật dọc do hướng suy giảm sóng âm), Quang độ (tương phản $c \sim \mathcal{U}(0,9925; 1,0075)$, độ sáng $b \sim \mathcal{U}(-2, +2)$), Nhiễu speckle nhân $I \cdot (1 + \eta)$ với $\eta \sim \mathcal{N}(0, 0,005^2)$. |
| **C — Comparator** *(Nhóm đối chứng)* | • **Đối chứng chính (Pipeline Baseline):** `P_base` (crop chữ nhật mở rộng 15%, chuyển xám BT.601 nhân bản 3 kênh, resize giữ tỷ lệ cạnh dài 224 + đệm đen đối xứng `224 × 224`, ImageNet normalization) **không** sử dụng tăng cường dữ liệu (`C0_none`).<br>• **Đối chứng mô hình đơn giản:** Hồi quy Logistic (Logistic Regression baseline) để định lượng mức lợi thế thực sự của mạng học sâu (ResNet-18) khi chuyển miền. |
| **O — Outcomes** *(Biến kết cục lâm sàng & kỹ thuật)* | • **Kết cục chính (Primary Outcome):** **ROC-AUC** (trung bình ± độ lệch chuẩn qua 5 seed độc lập; kèm khoảng tin cậy 95% bootstrap theo cụm bệnh nhân trên ThyroidXL và theo ảnh trên TN5000) trên tập ThyroidXL Internal Test và tập TN5000 External Zero-Shot Test.<br>• **Kết cục phụ tại ngưỡng khóa (Youden's J trên ThyroidXL Validation):** Accuracy, F1-score, Sensitivity (độ nhạy phát hiện ác tính), Specificity (độ đặc hiệu loại trừ lành tính).<br>• **Chất lượng xác suất & Khả năng giải thích:** Sai số hiệu chỉnh kỳ vọng (10-bin **ECE**), điểm **Brier**, biểu đồ độ tin cậy (Reliability diagrams), và kiểm tra định tính vùng tập trung bằng **Grad-CAM**. |

---

## 4. Giả thuyết nghiên cứu (Hypotheses)

Nghiên cứu kiểm định các cặp giả thuyết khoa học (Giả thuyết không $H_0$ và Giả thuyết đối $H_a$) dưới cùng quy trình khóa checkpoint và khóa ngưỡng trên tập ThyroidXL validation:

### Giả thuyết 1 — Tác động của tăng cường dữ liệu đặc thù siêu âm (Ultrasound Augmentation)
- **$H_{0,1}$ (Giả thuyết không):** Việc áp dụng tổ hợp tăng cường dữ liệu đặc thù siêu âm (hình học + quang độ + nhiễu speckle nhân) trong quá trình huấn luyện không tạo ra sự cải thiện có ý nghĩa về ROC-AUC nội miền (ThyroidXL) và ROC-AUC zero-shot ngoài miền (TN5000) so với huấn luyện không tăng cường dữ liệu.
- **$H_{a,1}$ (Giả thuyết đối):** Tăng cường dữ liệu đặc thù siêu âm cải thiện ROC-AUC trên cả tập kiểm tra nội miền ThyroidXL và tập đánh giá ngoài miền TN5000.

### Giả thuyết 2 — Tác động của chuẩn hóa cường độ (Percentile Clipping & Nyúl Standardization)
- **$H_{0,2}$ (Giả thuyết không):** Chuẩn hóa cường độ theo crop (`P_percentile`) hoặc chuẩn hóa biểu đồ theo tập huấn luyện (`P_nyul`) không cải thiện khả năng phân biệt ngoài miền (TN5000 ROC-AUC) và độ ổn định ngưỡng hoạt động so với đường cơ sở chuẩn hóa tiêu chuẩn (`P_base`).
- **$H_{a,2}$ (Giả thuyết đối):** Chuẩn hóa cường độ giúp đồng nhất phân bố mức xám giữa các máy siêu âm khác nhau, từ đó cải thiện đồng thời ROC-AUC và độ ổn định ngưỡng phân loại trên cả ThyroidXL và TN5000.

### Giả thuyết 3 — Tác động của hình học ROI không padding (`P_square`) và kênh lọc thông cao (`HP20`)
- **$H_{0,3}$ (Giả thuyết không):** Loại bỏ dải đệm đen (padding) bằng phương pháp crop vuông từ pixel thực (`P_square`) và bổ sung kênh residual lọc thông cao Gaussian (`σ = 20`) không làm thay đổi hiệu năng phân loại ngoài miền (TN5000 ROC-AUC) so với crop chữ nhật có đệm đen (`P_base`).
- **$H_{a,3}$ (Giả thuyết đối):** Crop vuông từ pixel thực kết hợp lọc thông cao Gaussian làm giảm sự phụ thuộc vào biên/padding giả (shortcut learning) và tăng cường đặc trưng kết cấu/bờ viền nhân, từ đó cải thiện ROC-AUC trên tập ngoài miền TN5000.

*(Ghi chú định hướng kết quả thực nghiệm qua 50 lượt chạy đa seed: Dữ liệu ủng hộ bác bỏ $H_{0,1}$ ở nội miền với mức tăng `+0,011` đến `+0,013` AUC, nhưng chưa đủ bằng chứng cho thấy tăng cường dữ liệu một mình xóa bỏ được domain shift; không bác bỏ $H_{0,2}$ trên miền ngoài khi Nyúl và Percentile+Aug đều làm giảm TN5000 AUC và gây lệch ngưỡng nghiêm trọng; ủng hộ $H_{a,3}$ trên miền ngoài khi `P_square + Aug` đạt `0,831` và `P_square + HP20 + Aug` đạt `0,832` TN5000 AUC so với `0,812` của `P_base + Aug`, dù khoảng cách miền ~`0,10` AUC vẫn còn tồn tại.)*

---

## 5. Tác động kỳ vọng (Expected Impact)

1. **Cải thiện quy trình thiết kế mô hình chẩn đoán hỗ trợ (CADx) siêu âm tuyến giáp:**
   - Cung cấp hướng dẫn thực nghiệm rõ ràng về kiến trúc tiền xử lý đầu vào: chứng minh rằng sử dụng **crop vuông pixel thực không padding** giúp mô hình tập trung vào đặc trưng giải phẫu của nhân giáp (thay vì chú ý vào dải đệm đen như quan sát trên Grad-CAM của `P_base`), đồng thời ResNet-18 + ROI vượt trội so với các mô hình phân loại toàn ảnh trong bài báo gốc ThyroidXL (F1 `0,846–0,849` so với `0,824` của VGG-13 BN).
2. **Nâng cao nhận thức an toàn khi triển khai đa trung tâm (Cross-Hospital Deployment):**
   - Chỉ ra rủi ro thực tế của **lệch hiệu chỉnh xác suất ngược chiều (opposite miscalibration)** và **dịch chuyển ngưỡng hoạt động** khi chuyển từ quần thể có tỷ lệ ác tính thấp (26,1%) sang quần thể có tỷ lệ ác tính cao (73,1%). Điều này khẳng định mọi mô hình AI siêu âm đều bắt buộc phải được **hiệu chỉnh xác suất (recalibration)** và thẩm định tại chỗ trước khi hỗ trợ bác sĩ ra quyết định lâm sàng.
3. **Chuẩn hóa phương pháp luận nghiên cứu không rò rỉ dữ liệu:**
   - Thiết lập một khung đánh giá tái lập (reproducible protocol) với tường lửa dữ liệu nghiêm ngặt (khóa checkpoint và ngưỡng trên validation, tách bệnh nhân, kiểm toán dữ liệu tiền mô hình), tạo nền tảng vững chắc cho các bước tiếp theo: mở rộng thử nghiệm trên nhiều bộ dữ liệu ngoài hơn, tích hợp mô hình phát hiện nhân tự động (thay cho oracle ROI), và thử nghiệm các kiến trúc backbone hiện đại khác ngoài ResNet-18.

---

### Phạm vi và giới hạn tuyên bố
Kết quả từ nghiên cứu này phục vụ mục tiêu đánh giá khoa học và kỹ thuật y sinh trên bài toán phân loại ROI đã chú giải (*oracle ROI*), **không** phải là tư vấn y khoa và **chưa** đủ điều kiện khẳng định độ an toàn hay hiệu quả triển khai lâm sàng độc lập.
