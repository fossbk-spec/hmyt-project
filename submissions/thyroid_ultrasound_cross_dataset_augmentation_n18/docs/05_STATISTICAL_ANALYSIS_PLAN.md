# 05. Kế hoạch phân tích thống kê (SAP)

> Dự án: **A Systematic Evaluation of Input Pipelines for Cross-Dataset Thyroid Nodule Classification**  
> Nhóm 18 — ET4248 Machine Learning in Healthcare (Lớp 176060) · ĐHBK Hà Nội (HUST)  
> Thành viên: MSSV `202414875`, MSSV `202414879` · GVHD: TS. Hoàng Quang Huy

| Mục đích | Định trước phân tích để tránh p-hacking và rò rỉ dữ liệu |
|---|---|
| Chuẩn đầu ra | CLO3, CLO4, CLO5 |
| Hạn | M2 (tuần 8), **trước** phân tích chính thức; thay đổi ghi ở M3 & M4 |

---

## Biến và phương pháp

**Biến kết cục** (tên cột, kiểu, đơn vị)

- **Biến đích nhị phân (`label`):** Kiểu số nguyên nhị phân `{0, 1}`, không thứ nguyên (`0 = benign / lành tính`, `1 = malignant / ác tính`), được xác nhận theo chuẩn vàng tế bào học/mô bệnh học (ThyroidXL) và sinh thiết FNA + giải phẫu bệnh (TN5000).
- **Xác suất dự báo liên tục (`y_prob`):** Kiểu số thực liên tục trong `[0, 1]`, thu từ hàm sigmoid áp lên logit đầu ra của ResNet-18 (hoặc Logistic Regression baseline).
- **Nhãn dự báo nhị phân (`y_pred`):** Kiểu nhị phân `{0, 1}` tại ngưỡng hoạt động $t^*$ được xác định và khóa duy nhất trên tập ThyroidXL validation bằng tiêu chí **Youden's $J$** ($\arg\max_t [\text{Sensitivity}(t) + \text{Specificity}(t) - 1]$).
- **Chỉ số kết cục chính (Primary Endpoint):** **ROC-AUC** (miền `[0, 1]`) trên tập kiểm tra nội miền ThyroidXL ($N = 2.094$) và tập kiểm tra zero-shot ngoài miền TN5000 Primary ($N = 999$).
- **Chỉ số kết cục phụ (Secondary Endpoints):**
  - Tại ngưỡng khóa $t^*$: Accuracy, Sensitivity (Recall), Specificity, Precision, F1-score.
  - Chất lượng hiệu chỉnh xác suất (Calibration): **Brier score**, **Expected Calibration Error (ECE)** chia 10 khoảng đều (10 equal-width bins trên `[0, 1]`), Log loss, xác suất dự báo trung bình (`Mean P`), và biểu đồ độ tin cậy (Reliability diagram).
  - Giải thích mô hình định lượng: Tỷ trọng khối lượng hoạt hóa **Grad-CAM** dương rơi vào bên trong hộp ROI chú giải (*ROI attention share*, miền `[0, 1]`) và hệ số tương quan Pearson $r$ với `y_prob`.

**Biến giải thích và gây nhiễu** (lý do chọn)

- **Các yếu tố can thiệp chính (Exposures / Experimental Factors):**
  1. *Hình học trích xuất ROI:* Crop chữ nhật +15% ngữ cảnh đệm đen (`P_base`) vs. Crop vuông từ pixel thực +15% ngữ cảnh không đệm đen (`P_square`).
  2. *Tiền xử lý cường độ & miền tần số:* Baseline (`P_base`), Percentile clipping `p1–p99` theo từng crop (`P_percentile`), Chuẩn hóa biểu đồ Nyúl đóng băng trên ThyroidXL-train (`P_nyul`), và kênh residual lọc thông cao Gaussian $\sigma = 20$ (`P_square + HP20`).
  3. *Tăng cường dữ liệu đặc thù siêu âm:* Không augmentation (`C0_none`) vs. Tổ hợp 5 phép biến đổi thuộc 3 họ Hình học (lật ngang, xoay $\pm 8^\circ$), Quang độ (tương phản, độ sáng) và Nhiễu speckle nhân (`C7_all`, $p = 0,5$, chỉ áp dụng lúc train).
- **Các biến gây nhiễu (Confounders) và cách kiểm soát:**
  - *Cụm bệnh nhân (Patient clustering):* Nhiều ảnh siêu âm cùng một bệnh nhân trong ThyroidXL có tính tương quan nội bộ → kiểm soát bằng cách **chia tập chặt theo `patient_id`** (giao tập bằng 0 giữa `2.683` train / `671` val / `739` test) và dùng **patient-clustered bootstrap** khi ước lượng 95% CI trên ThyroidXL test.
  - *Dịch chuyển tỷ lệ hiện mắc (Prevalence shift):* Tỷ lệ ác tính 26,1% (ThyroidXL train/val) vs. 46,5% (ThyroidXL test) vs. 73,1% (TN5000 test) → giữ cố định `pos_weight = 2.832831` theo tỷ lệ lớp tập train và báo cáo tường minh tác động lên calibration và ngưỡng Youden-J.
  - *Khác biệt thiết bị & độ sáng nền (Scanner shift):* ThyroidXL (Hitachi Aloka Arietta V70, độ sáng trung bình ~100) vs. TN5000 (máy khác, độ sáng trung bình ~58,8, tỷ lệ viền đen ~12,5%) → đây chính là nguồn shift được đánh giá zero-shot, tuyệt đối không fit thống kê tiền xử lý trên TN5000.
  - *Khác biệt batch size giữa Hướng 1 và Hướng 2:* Ghi nhận minh bạch là biến gây nhiễu kỹ thuật (batch-size confound) giữa `P_base` và `P_square`; không quy kết hoàn toàn chênh lệch giữa hai hướng chỉ do hình học crop.

**Phương pháp chính** (kiểm định hoặc mô hình, cỡ hiệu ứng, khoảng tin cậy)

- **Kiến trúc & công thức huấn luyện cố định:** ResNet-18 (ImageNet pretrained), hàm mất mát `BCEWithLogitsLoss(pos_weight=2.832831)`, tối ưu AdamW (`lr = 1e-4`, `weight_decay = 1e-2`), cosine scheduler, tối đa 50 epoch. Chọn checkpoint có **ThyroidXL Validation ROC-AUC** cao nhất và khóa ngưỡng Youden-J trên validation trước khi chấm test.
- **Mô hình đối chứng tuyến tính:** Hồi quy Logistic (Logistic Regression baseline) để định lượng lợi thế thực sự ($\Delta\text{AUC}$) của mạng học sâu nội miền và ngoài miền.
- **Định lượng bất định & Cỡ hiệu ứng:**
  - *Biến thiên theo hạt giống huấn luyện:* Báo cáo `Mean ± SD` qua **5 seed** cho toàn bộ 10 cấu hình (50 lượt chạy), cùng chênh lệch ghép cặp theo seed $\Delta = \text{Có Aug} - \text{Không Aug}$ trong từng pipeline.
  - *Bất định chọn mẫu (95% Confidence Intervals):*
    - Trên **ThyroidXL Internal Test** ($N = 2.094$, `739` bệnh nhân): **Patient-clustered bootstrap 10.000 lần lặp** (lấy mẫu có hoàn lại theo `739` bệnh nhân, giữ nguyên toàn bộ ảnh của mỗi bệnh nhân được chọn; không chọn lại ngưỡng $t^*$ bên trong vòng lặp bootstrap) cho ROC-AUC, Sensitivity và Specificity.
    - Trên **TN5000 External Test** ($N = 999$, không có `patient_id`): **Stratified image-level bootstrap 2.000 lần lặp** (cho Logistic Regression và ensemble 5-seed `P_base + C7_all`, cũng như per-seed CIs cho 20 lượt chạy Hướng 2).

**Giả định và cách kiểm tra** (độc lập, phân phối, phương sai, tỷ lệ nguy cơ)

- **Tính độc lập của quan sát:**
  - *ThyroidXL:* Các ảnh từ cùng một bệnh nhân **không độc lập** → kiểm tra qua mã `patient_id` (xác nhận giao tập train/val/test = `0`) và dùng bootstrap phân cụm theo bệnh nhân thay vì bootstrap theo ảnh đơn lẻ.
  - *TN5000:* Không có bảng `patient_id` nên không thể xác minh độc lập tuyệt đối ở mức bệnh nhân → mọi khoảng tin cậy trên TN5000 được gắn nhãn tường minh là *image-level bootstrap CI* và nêu rõ là một giới hạn diễn giải.
- **Không giả định phân phối chuẩn cho xác suất dự báo hay AUC:** Sử dụng ước lượng phi tham số (bootstrap phân vị 2,5%–97,5%) và chỉ số xếp hạng ROC-AUC.
- **Kiểm tra rò rỉ dữ liệu & trùng lặp:** Kiểm tra SHA-256 xuyên phân vùng (0 ảnh trùng giữa train và test; 35 cặp trùng nội bộ có ROI khác nhau được gắn cờ); kiểm tra tường lửa TN5000 (không fit Nyúl, không chọn checkpoint hay ngưỡng từ TN5000).
- **Tỷ lệ nguy cơ (Proportional hazards):** *Không áp dụng* — bài toán là phân loại chẩn đoán nhị phân cắt ngang, không phải phân tích sống còn theo thời gian (time-to-event).

---

## Cỡ mẫu và dự phòng

**Cỡ mẫu và lực kiểm định** (alpha, lực, cỡ hiệu ứng và nguồn; hoặc độ rộng khoảng tin cậy mục tiêu)

- Nghiên cứu sử dụng toàn bộ cỡ mẫu cố định của hai bộ dữ liệu công khai sau kiểm toán:
  - ThyroidXL: `7.635` train (`2.683` BN) / `1.906` validation (`671` BN) / `2.094` internal test (`739` BN; `974` ác tính, `1.120` lành tính).
  - TN5000 External Primary: `999` ảnh (`730` ác tính, `269` lành tính).
- **Độ chính xác ước lượng mục tiêu (độ rộng nửa khoảng tin cậy 95% — CI half-width):** Với $N = 2.094$ (`739` cụm bệnh nhân) trên ThyroidXL test và AUC kỳ vọng ~`0,91–0,93`, độ rộng nửa khoảng tin cậy 95% của ROC-AUC ước lượng đạt khoảng **$\pm 0,014$ đến $\pm 0,017$** (tổng độ rộng `0,027–0,034`). Với $N = 999$ trên TN5000 và AUC ~`0,80–0,83`, nửa khoảng tin cậy 95% vào khoảng **$\pm 0,028$ đến $\pm 0,033$**.
- Không tính lực kiểm định hậu nghiệm (post-hoc power) từ chính kết quả thu được; các chênh lệch AUC nhỏ hơn nửa khoảng tin cậy được diễn giải thận trọng là **mô tả (descriptive)** thay vì tách biệt có ý nghĩa thống kê.

**Phân tích thay thế và độ nhạy** (phương án khi vi phạm giả định)

- **Phân tích độ nhạy ca lỗi `004092` (TN5000):** Tập đánh giá chính loại `004092` ($n = 999$) do bất nhất kích thước XML (`677×432`) và JPEG (`718×500`); đồng thời chạy song song báo cáo độ nhạy trên đủ $n = 1.000$ ảnh (so sánh crop tọa độ thô vs. tọa độ co giãn) mà không dùng kết quả này để chọn mô hình.
- **Phân tích độ nhạy theo nhóm augmentation (Component Ablation):** Chạy thí nghiệm 1-seed (`seed = 42`, 5 epoch) tách riêng từng họ biến đổi (`C0_none`, `C1_geom`, `C2_photo`, `C3_noise`, `C7_all`) trên `P_base` để kiểm tra xem họ biến đổi nào đóng góp hay gây hại khi chuyển miền.
- **Dự phòng khi ngưỡng Youden-J không chuyển giao được:** Báo cáo song song các chỉ số độc lập với ngưỡng (ROC-AUC, Brier, ECE, Log loss) để tách biệt rõ *khả năng xếp hạng (discrimination)* khỏi *lệch ngưỡng do prevalence shift*.

**Đa so sánh** (cách kiểm soát)

- So sánh 10 cấu hình pipeline (5 chiến lược tiền xử lý × 2 chế độ augmentation) tạo ra nhiều cặp so sánh tiềm năng.
- Để tránh diễn giải quá mức (*p-hacking* / lỗi loại I do đa so sánh):
  - Trong nghiên cứu hiện tại, bảng xếp hạng giữa các pipeline dựa trên `Mean ± SD` qua 5 seed và khoảng tin cậy 95% được định vị là **đánh giá so sánh mô tả (descriptive comparison)**; không tiến hành sàng lọc nhiều kiểm định giả thuyết để công bố $p < 0,05$ tùy tiện.
  - Các kiểm định so sánh ghép cặp chính thức ($\Delta\text{AUC}$ kiểu DeLong hoặc paired bootstrap kèm hiệu chỉnh đa so sánh Holm–Bonferroni cho họ phép so sánh đã đăng ký trước) được ghi nhận rõ trong mục giới hạn là công việc tiếp theo cần thực hiện trên cùng một khối seed đồng nhất.

---

## Thay đổi so với kế hoạch

**Thay đổi và lý do** (ngày, nội dung, lý do; không sửa đè kế hoạch cũ)

| Thời điểm | Nội dung thay đổi so với kế hoạch ban đầu (v1.6 / v2.0) | Lý do khoa học & Minh bạch |
|---|---|---|
| **26–29/11/2026** | Bổ sung **Hướng 2 (`P_square` — crop vuông pixel thực không padding)** song song với Hướng 1 (`P_base` chữ nhật đệm đen) | Phân tích Grad-CAM sơ bộ trên Hướng 1 cho thấy các ca dự báo sai và ca lành tính thường đặt vùng chú ý lên dải đệm đen/biên ảnh; cần kiểm chứng giả thuyết loại bỏ padding |
| **05–10/12/2026** | Mở rộng kiểm thử lọc thông cao Gaussian ($\sigma = 20$) thành nhánh **`P_square + HP20`** (`[gray, gray, HP]`) và loại `P_robust_z` khỏi ma trận 50 lượt chạy chính | Kết quả QC trực quan cho thấy $\sigma = 20$ làm nổi bật tốt bờ viền và kết cấu nhân mà không khuếch đại speckle quá mức; tập trung nguồn lực chạy đủ 5 seed cho 10 cấu hình chính (`50` runs) |
| **12–13/12/2026** | Bổ sung **Logistic Regression baseline**, **Patient-clustered bootstrap 95% CI (10.000 lần lặp)**, **Calibration (ECE 10-bin, Brier, Reliability diagram)** và **Grad-CAM định lượng toàn tập test** (chọn checkpoint theo trung vị Validation AUC) | Đáp ứng đầy đủ tiêu chuẩn báo cáo mô hình dự báo lâm sàng **PROBAST-AI**; đánh giá rủi ro hiệu chuẩn xác suất và độ tin cậy của bản đồ chú ý mà không gây rò rỉ tập test |

---

## Tiêu chí đạt

- [x] Phương pháp thống kê (ROC-AUC, patient-clustered bootstrap, calibration 10-bin ECE/Brier) khớp thiết kế phân loại nhị phân phân cụm theo bệnh nhân và chuyển miền zero-shot.
- [x] Mọi thay đổi và bổ sung sau giai đoạn M2 đều được ghi nhận tách biệt kèm lý do rõ ràng, không sửa đè giao thức cũ.

## Lỗi thường gặp (đã phòng tránh)

- Không chọn kiểm định thống kê hay chỉnh sửa ngưỡng/checkpoint sau khi nhìn kết quả TN5000.
- Không tính lực kiểm định hậu nghiệm (post-hoc power) từ chính số liệu thực nghiệm.
