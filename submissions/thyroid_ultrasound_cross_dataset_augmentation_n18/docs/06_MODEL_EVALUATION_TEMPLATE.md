# 06. Đánh giá kết quả và mô hình

> Dự án: **A Systematic Evaluation of Input Pipelines for Cross-Dataset Thyroid Nodule Classification**  
> Nhóm 18 — ET4248 Machine Learning in Healthcare (Lớp 176060) · ĐHBK Hà Nội (HUST)  
> Thành viên: MSSV `202414875`, MSSV `202414879` · GVHD: TS. Hoàng Quang Huy

| Mục đích | Đánh giá hiệu năng, bất định, hiệu chuẩn và rủi ro lâm sàng (bao gồm mô hình đối chứng Logistic Regression và hệ thống phân loại ResNet-18 trên 10 cấu hình pipeline đầu vào) |
|---|---|
| Chuẩn đầu ra | CLO4, CLO5 |
| Hạn | Nháp M3 (tuần 12); hoàn thiện M4 |

---

## Hiệu năng

**Chỉ số phù hợp** (Se, Sp, Acc, F1, AUC trên tập kiểm tra nội miền ThyroidXL và tập kiểm tra ngoài miền zero-shot TN5000)

Toàn bộ 10 cấu hình pipeline (5 phương pháp xử lý đầu vào × 2 chế độ tăng cường dữ liệu) được huấn luyện qua **5 hạt giống (50 lượt chạy)** trên ThyroidXL, khóa checkpoint theo Validation ROC-AUC và khóa ngưỡng **Youden's $J$** trên ThyroidXL validation trước khi đánh giá một lần trên ThyroidXL internal test ($N = 2.094$) và TN5000 primary external test ($N = 999$, loại `004092`):

| Pipeline đầu vào | Aug | ThyroidXL Test AUC | ThyroidXL Acc. | ThyroidXL Sens / Spec (%) | TN5000 Ext. AUC | TN5000 Acc. | TN5000 Sens / Spec (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Baseline tuyến tính)** | — | `0,73` *(Val: 0,72)* | — | — | `0,76` | — | — |
| `P_base` (Crop chữ nhật + Pad) | Không | `0,920 ± 0,007` | `0,839` | `84,8 / 83,1` | `0,811 ± 0,019` | `0,723` | `71,5 / 74,2` |
| `P_base` (Crop chữ nhật + Pad) | Có | `0,931 ± 0,003` | `0,854` | `87,0 / 84,0` | `0,812 ± 0,020` | **`0,749`** | **`76,9 / 69,5`** |
| `P_percentile` (Clip `p1–p99`) | Không | `0,925 ± 0,002` | `0,850` | `86,5 / 83,7` | `0,809 ± 0,009` | `0,713` | `69,7 / 75,5` |
| `P_percentile` (Clip `p1–p99`) | Có | **`0,935 ± 0,002`** | **`0,860`** | `84,3 / 87,6` | `0,793 ± 0,026` | `0,623` | `53,8 / 85,4` |
| `P_nyul` (Chuẩn hóa Nyúl) | Không | `0,913 ± 0,006` | `0,832` | `82,0 / 84,2` | `0,769 ± 0,016` | `0,646` | `58,1 / 82,3` |
| `P_nyul` (Chuẩn hóa Nyúl) | Có | `0,926 ± 0,002` | `0,852` | `83,7 / 86,5` | `0,788 ± 0,012` | `0,628` | `54,3 / 86,0` |
| `P_square` (Crop vuông pixel thực) | Không | `0,917 ± 0,007` | `0,834` | `85,2 / 81,8` | `0,804 ± 0,049` | `0,705` | `67,9 / 77,6` |
| `P_square` (Crop vuông pixel thực) | Có | `0,933 ± 0,003` | `0,855` | `85,3 / 85,7` | `0,831 ± 0,017` | `0,744` | `73,5 / 76,7` |
| `P_square + HP20` (Vuông + High-pass $\sigma=20$) | Không | `0,910 ± 0,007` | `0,828` | `80,0 / 85,3` | `0,821 ± 0,029` | `0,685` | `62,7 / 84,2` |
| `P_square + HP20` (Vuông + High-pass $\sigma=20$) | Có | `0,930 ± 0,002` | `0,850` | **`87,2 / 83,1`** | **`0,832 ± 0,027`** | `0,743` | `74,0 / 75,3` |

- **Nhận xét chính:**
  - *Khoảng trống chuyển miền ~0,10 AUC:* Nội miền đạt `0,910–0,935` AUC nhưng ngoại miền zero-shot chỉ đạt `0,769–0,832` AUC.
  - *Lợi thế của mô hình sâu thu hẹp mạnh ngoài miền:* So với Logistic Regression (`0,73` nội miền, `0,76` ngoại miền), khoảng cách lợi thế của ResNet-18 giảm từ ~`0,20` AUC nội miền xuống còn ~`0,05–0,07` AUC trên TN5000.
  - *Vai trò của các yếu tố pipeline:* Tiền xử lý cường độ không cải thiện đồng thời cả hai miền (`P_nyul` làm giảm AUC ngoại miền; `P_percentile + Aug` cao nhất nội miền `0,935` nhưng giảm xuống `0,793` ngoại miền). Ngược lại, **hình học crop vuông pixel thực (`P_square`)** và **tăng cường dữ liệu siêu âm** mang lại mức tăng thực chất nhất ngoài miền (`0,831–0,832` AUC).
  - *Đối chiếu bài báo gốc ThyroidXL (MICCAI 2025):* Các cấu hình ResNet-18 + oracle ROI đạt Accuracy `0,854–0,860` và F1 `0,846–0,849`, cao hơn các baseline toàn ảnh (EfficientNet-B7 Acc `0,831`, VGG-13 BN F1 `0,824`).

**Bất định** (khoảng tin cậy 95% cho mỗi chỉ số, cách tính)

- **Biến thiên giữa các hạt giống huấn luyện (`SD` qua 5 seed):** Tăng cường dữ liệu làm giảm độ lệch chuẩn giữa các seed trên ThyroidXL ở cả 5 họ pipeline (ví dụ `P_base`: `0,0069 → 0,0034`; `P_square`: `0,0069 → 0,0034`; `P_square + HP20`: `0,0072 → 0,0015`). Trên TN5000, `SD` rộng hơn (`0,009–0,049`), cho thấy chênh lệch giữa `P_square + Aug` (`0,831 ± 0,017`) và `P_square + HP20 + Aug` (`0,832 ± 0,027`) nằm hoàn toàn trong biên nhiễu.
- **Khoảng tin cậy 95% theo cụm bệnh nhân trên ThyroidXL Internal Test (`10.000` lần lặp patient-clustered bootstrap trên `739` bệnh nhân test):**
  - Nửa độ rộng 95% CI của ROC-AUC là **$\pm 0,014$ đến $\pm 0,017$** cho mọi lượt chạy (tổng độ rộng `0,027–0,034`).
  - Các khoảng tin cậy 95% theo từng seed của 5 pipeline có augmentation **chồng lấn mạnh**: `P_percentile` `[0,919; 0,950]`, `P_square` `[0,913; 0,952]`, `P_base` `[0,910; 0,947]`, `P_square + HP20` `[0,912; 0,945]`, `P_nyul` `[0,908; 0,943]`. Vì toàn bộ khoảng trải giữa 5 pipeline (`+0,010` AUC) nhỏ hơn nửa độ rộng CI của một lượt chạy đơn lẻ, xếp hạng nội miền mang tính mô tả chứ chưa chứng minh tách biệt thống kê.
  - Sensitivity và Specificity có độ bất định lớn hơn AUC, với nửa độ rộng 95% CI khoảng **$\pm 0,025$ đến $\pm 0,035$**.
- **Khoảng tin cậy 95% trên TN5000 (`2.000` lần lặp stratified image-level bootstrap):**
  - Logistic Regression: **`[0,731; 0,797]`** vs. Ensemble 5-seed `P_base + C7_all`: **`[0,806; 0,862]`**. Hai khoảng tách rời nhưng khá gần nhau; kiểm định ghép cặp $\Delta\text{AUC}$ chính thức vẫn cần bổ sung trước khi đưa ra kết luận thống kê mạnh.

**Chẩn đoán giả định** (đồ thị, kiểm tra và kết luận)

- **Kiểm tra khả năng giải thích và học đường tắt bằng Grad-CAM (trên toàn bộ `2.094` ảnh ThyroidXL test và `999` ảnh TN5000, dùng 1 checkpoint đại diện có Validation AUC gần trung vị cho mỗi cấu hình):**
  - Tỷ trọng chú ý trong hộp ROI (*ROI attention share*) tương quan mạnh với xác suất dự báo ($r = 0,80$ trên ThyroidXL; $r = 0,70$ trên TN5000).
  - Các ca dự báo ác tính (cả TP và FP) tập trung chú ý cao bên trong nhân (trung bình `0,60–0,76`), trong khi ca ác tính bị bỏ sót (FN) có tỷ trọng chú ý trong nhân thấp rõ rệt (`0,44` trên ThyroidXL và `0,40` trên TN5000 so với `0,76` và `0,68` ở ca TP) — xác nhận việc chú ý lệch ra ngoài nhân/biên ảnh góp phần gây âm tính giả.
  - Tuy nhiên, chú ý đúng vào nhân **không đảm bảo dự báo đúng**: các ca dương tính giả tự tin ($p \ge 0,99$) vẫn tập trung mạnh vào trung tâm nhân, và các ca âm tính giả sát ngưỡng nằm cách ngưỡng khóa chỉ `0,001–0,004`.
- **Kiểm tra chống rò rỉ dữ liệu (PROBAST-AI Self-Audit):** Đạt 8/8 hạng mục (dữ liệu công khai đã ẩn danh, chia tách 0% trùng bệnh nhân trên ThyroidXL, mọi phép fit tiền xử lý/Nyúl/pos_weight/checkpoint/ngưỡng đều chỉ thực hiện trên ThyroidXL train/val, báo cáo đầy đủ CI, calibration và giới hạn cỡ mẫu).

---

## Rủi ro

**Hiệu chuẩn** (với mô hình dự báo xác suất)

Hiệu chuẩn xác suất được đánh giá bằng **10-bin equal-width ECE**, **Brier score**, **Log loss** và **Reliability diagrams** (không thực hiện tái hiệu chuẩn hậu nghiệm trên TN5000):

| Cấu hình (5 seeds, TN5000 $N = 999$, tỷ lệ ác tính thực tế = `0,731`) | Aug | TN5000 ECE | TN5000 Brier | TN5000 Log loss | Mean Pred. Prob (`Mean P`) |
|---|---|---:|---:|---:|---:|
| **Logistic Regression (Baseline)** | — | — | **`0,420`** *(rất kém)* | — | — |
| `P_square` | Không | `0,302 ± 0,145` | `0,296 ± 0,120` | `1,362 ± 0,769` | `0,432` |
| **`P_square`** *(tốt nhất về calibration)* | **Có** | **`0,211 ± 0,036`** | **`0,209 ± 0,025`** | **`0,708 ± 0,119`** | **`0,524`** |
| `P_square + HP20` | Không | `0,293 ± 0,085` | `0,280 ± 0,084` | `1,231 ± 0,649` | `0,444` |
| `P_square + HP20` | Có | `0,283 ± 0,057` | `0,254 ± 0,049` | `0,901 ± 0,248` | `0,453` |
| `P_percentile` / `P_nyul` *(kém nhất ngoại miền)* | Có | **`0,374 – 0,376`** | — | — | — |

- **Lệch hiệu chuẩn ngược chiều giữa hai miền (Opposite Miscalibration):**
  - Trên **ThyroidXL validation** (tỷ lệ ác tính `26,1%`), đường cong độ tin cậy nằm **dưới đường chéo** (dự báo quá cao nguy cơ ác tính, nhất quán với việc huấn luyện có trọng số lớp `pos_weight = 2,83`). Trên ThyroidXL test, `P_square + C7_all` đạt ECE tốt nhất là `0,061 ± 0,022`.
  - Trên **TN5000** (tỷ lệ ác tính `73,1%`), toàn bộ các mô hình đều nằm **xa phía trên đường chéo** — đánh giá thấp có hệ thống xác suất ác tính (`Mean P = 0,432–0,524` so với `0,731`; `ECE = 0,211–0,376`; `MCE = 0,438–0,548`), do tác động kép của **prevalence shift** và **domain shift**.
  - **Kết luận hiệu chuẩn:** Xác suất đầu ra thô của mô hình **không an toàn để diễn giải trực tiếp như xác suất nguy cơ lâm sàng** ở bệnh viện mới nếu chưa qua bước tái hiệu chuẩn (recalibration, ví dụ Platt scaling / temperature scaling / điều chỉnh tiên nghiệm) tại cơ sở triển khai.

**Hệ quả của sai lầm** (âm tính giả, dương tính giả trong bối cảnh lâm sàng)

- **Âm tính giả (False Negative — Bỏ sót nhân ác tính):** Là rủi ro nghiêm trọng nhất về an toàn người bệnh vì có thể làm chậm trễ chỉ định FNA và điều trị ung thư tuyến giáp. Đáng chú ý, khi chuyển ngưỡng khóa từ ThyroidXL sang TN5000, hai pipeline chuẩn hóa cường độ `P_percentile + Aug` và `P_nyul + Aug` bị sụt độ nhạy (Sensitivity) xuống chỉ còn **`53,8%` và `54,3%`** (bỏ sót gần một nửa số ca ác tính) dù Specificity đạt `85–86%`. Ngược lại, `P_base + Aug` (`76,9%`) và `P_square + Aug` / `P_square + HP20 + Aug` (`73,5–74,0%`) giữ độ nhạy cân bằng hơn nhưng vẫn chưa đủ cao cho sàng lọc độc lập.
- **Dương tính giả (False Positive — Gọi nhầm nhân lành là ác tính):** Dẫn đến chỉ định chọc hút tế bào kim nhỏ (FNA) hoặc theo dõi dày đặc không cần thiết, gây lo âu và chi phí y tế cho bệnh nhân. Phân tích Grad-CAM cho thấy ngay cả khi mô hình tập trung đúng vào nhân, các ca lành tính có hình thái giống ác tính vẫn có thể bị gán xác suất $p \ge 0,99$.

**Giới hạn** (phạm vi không được suy rộng)

1. **Oracle ROI (hộp giới hạn chuẩn vàng):** Nghiên cứu đánh giá phân loại dựa trên vùng ROI đã được chuyên gia khoanh sẵn; không được suy rộng thành hiệu năng của một hệ thống phát hiện + phân loại đầu-cuối tự động (end-to-end CADx).
2. **Phạm vi dữ liệu và thiết bị hạn chế:** Chỉ mới đánh giá chuyển miền trên cặp hai trung tâm đơn lẻ (`ThyroidXL → TN5000`) với hai tỷ lệ hiện mắc khác biệt lớn (`26,1%` vs. `73,1%`); TN5000 không có mã bệnh nhân (`patient_id`) nên không loại trừ hoàn toàn tương quan mức bệnh nhân trong tập test ngoài.
3. **Biến gây nhiễu kỹ thuật và cỡ mẫu seed:** Có sự khác biệt về `batch size` giữa Hướng 1 (`P_base`) và Hướng 2 (`P_square`); 5 seed vẫn cho độ lệch chuẩn tương đối rộng trên TN5000 và chưa thực hiện kiểm định ghép cặp $\Delta\text{AUC}$ có hiệu chỉnh đa so sánh.
4. **Không phải xác nhận lâm sàng:** Kết quả mang tính nghiên cứu phương pháp luận trên một backbone cố định (`ResNet-18`), chưa bao gồm thử nghiệm lâm sàng tiến cứu (prospective clinical trial) hay tích hợp đa kiến trúc.

---

## Tiêu chí đạt

- [x] Mọi chỉ số chính (ROC-AUC nội miền, ngoại miền, Sensitivity/Specificity, ECE/Brier) đều đi kèm `Mean ± SD` qua 5 seed và khoảng tin cậy 95% (hoặc nêu rõ phạm vi áp dụng của từng loại bootstrap CI).
- [x] Đánh giá đầy đủ cả khả năng phân biệt (discrimination), hiệu chuẩn xác suất (calibration) và phân tích lỗi định lượng (Grad-CAM).

## Lỗi thường gặp (đã phòng tránh)

- Không chỉ báo cáo p-value đơn lẻ mà luôn đi kèm cỡ hiệu ứng, độ bất định (SD, 95% CI) và phân tích rủi ro lâm sàng.
- Không đánh giá mô hình trên dữ liệu đã dùng để huấn luyện hay chọn ngưỡng; tách biệt hoàn toàn ThyroidXL validation (chọn checkpoint/ngưỡng) với ThyroidXL test và TN5000 zero-shot test.
