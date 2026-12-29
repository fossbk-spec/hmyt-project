# 08. Tổng kết và bài học

> Dự án: **A Systematic Evaluation of Input Pipelines for Cross-Dataset Thyroid Nodule Classification**  
> Nhóm 18 — ET4248 Machine Learning in Healthcare (Lớp 176060) · ĐHBK Hà Nội (HUST)  
> Thành viên: MSSV `202414875`, MSSV `202414879` · GVHD: TS. Hoàng Quang Huy

| Mục đích | Nhìn lại quá trình thực hiện, sai lầm thực tế đã sửa và hướng phát triển |
|---|---|
| Chuẩn đầu ra | CLO6, CLO7 |
| Hạn | M4 (tuần 15) |

---

## Phản tư

**Khó khăn và cách vượt qua** (ví dụ cụ thể)

1. **Bất nhất và lỗi ẩn trong dữ liệu nguồn trước khi huấn luyện:**
   - *Khó khăn:* Khi kiểm toán độc lập dữ liệu thô, nhóm phát hiện `README.md` của ThyroidXL ghi sai tổng số ảnh (`11.545` thay vì `11.635`), lệch số bệnh nhân train (`3.275` vs. `3.354`), có **35 cặp ảnh trùng nguyên byte** nhưng khác ROI annotation trong cùng split, và `id2info_eng.json` có 39 ca `age > 100`. Trên TN5000, ca test `004092` bị lệch kích thước giữa XML (`677×432`) và JPEG (`718×500`), còn ca train `003813` có bbox vượt biên ảnh 1 pixel.
   - *Cách vượt qua:* Nhóm viết các script kiểm toán chỉ đọc (`audit_tn5000_archive.py`, `build_canonical_manifests.py`), đóng băng toàn bộ dữ liệu vào hai tệp `*_canonical_manifest.csv` kèm mã băm SHA-256, loại tường minh `004092` khỏi tập primary (`n = 999`) kèm báo cáo độ nhạy riêng, và gắn cờ `is_exact_duplicate` thay vì xóa tùy tiện.
2. **Sai lầm ban đầu khi tin rằng chuẩn hóa cường độ và đệm đen (letterbox) là giải pháp tối ưu cho domain shift:**
   - *Sai lầm thực tế:* Ở giai đoạn đầu (Hướng 1), nhóm giả định rằng giữ nguyên tỷ lệ bằng crop chữ nhật + đệm đen (`P_base`) kết hợp chuẩn hóa biểu đồ (`P_nyul`) hoặc `P_percentile` sẽ xóa bỏ khác biệt độ sáng giữa máy Hitachi (ThyroidXL, `mean ~100`) và TN5000 (`mean ~58,8`). Kết quả thực tế lại cho thấy ngược lại: `P_nyul` làm tụt TN5000 AUC xuống `0,769–0,788`, còn `P_percentile + Aug` làm tụt độ nhạy TN5000 xuống `53,8%`. Đặc biệt, khi soi **Grad-CAM trên Hướng 1**, nhóm phát hiện mô hình thường đặt điểm nóng lên **dải đệm đen (padding) và biên ảnh** ở các ca âm tính giả và ca lành tính.
   - *Cách sửa:* Từ bằng chứng Grad-CAM đó, nhóm thiết kế **Hướng 2 (`P_square`)** — cắt khung vuông trực tiếp từ pixel mô thực xung quanh nhân (mở rộng 15% và dịch vào trong nếu chạm biên ảnh, loại bỏ hoàn toàn padding đen) và thử nghiệm kênh lọc thông cao Gaussian (`HP20`). Kết quả cải thiện TN5000 AUC lên `0,831 ± 0,017` (`P_square + Aug`) và `0,832 ± 0,027` (`P_square + HP20 + Aug`), đồng thời cải thiện mạnh ECE trên TN5000 (`0,211` so với `0,374–0,376` của Percentile/Nyúl).
3. **Biến gây nhiễu kỹ thuật (batch-size confound) giữa hai đợt chạy và thiếu kiểm định bất định ở giai đoạn giữa:**
   - *Sai lầm thực tế:* Do Hướng 1 (`P_base`) và Hướng 2 (`P_square`) được triển khai ở hai giai đoạn kế tiếp nhau bởi hai nhánh thực nghiệm, cấu hình `batch size` giữa `P_base` và `P_square` không hoàn toàn giống nhau; ngoài ra giai đoạn đầu chỉ báo cáo điểm AUC trung bình mà chưa có khoảng tin cậy phân cụm theo bệnh nhân hay mô hình đối chứng tuyến tính.
   - *Cách sửa:* Nhóm **không che giấu** mà báo cáo minh bạch biến gây nhiễu batch size trong bài báo và checklist PROBAST-AI (chỉ xem so sánh nội bộ Hướng 2 `P_square` vs. `P_square + HP20` và so sánh ghép cặp không/có augmentation là hoàn toàn sạch); đồng thời bổ sung ngay Logistic Regression baseline, 10.000-replicate patient-clustered bootstrap 95% CI, 10-bin ECE/Brier/Reliability diagram và Grad-CAM định lượng toàn tập test (chọn seed theo trung vị Validation AUC để tránh cherry-picking).

**Quyết định sẽ làm khác** (và lý do)

1. **Thống nhất cùng một tập 5 seed và cùng một siêu tham số (`batch size`) cho toàn bộ 10 cấu hình ngay từ đầu:**
   - *Lý do:* Hiện tại 3 nhóm pipeline của Hướng 1 dùng 3 khối seed riêng (`[3,4,5,42,123]`, `[6–10]`, `[11–15]`) và Hướng 1 vs. Hướng 2 lệch `batch size`. Nếu thống nhất chung một khối seed và một `batch size` cố định ngay từ đầu, nhóm có thể chạy trực tiếp **kiểm định ghép cặp $\Delta\text{AUC}$ có hiệu chỉnh đa so sánh** giữa mọi cặp pipeline mà không bị nhiễu.
2. **Đưa đánh giá hiệu chuẩn (ECE, Brier, Reliability diagram) và mô hình đối chứng tuyến tính vào pipeline đánh giá tự động ngay từ tuần đầu:**
   - *Lý do:* Việc bổ sung Logistic Regression và calibration ở giai đoạn cuối cho thấy hai phát hiện cực kỳ quan trọng (lợi thế ResNet-18 thu hẹp còn `0,05–0,07` AUC ngoài miền; xác suất bị lệch ngược chiều do prevalence shift `26,1%` vs. `73,1%`). Tích hợp sớm các chỉ số này ngay trong `scripts/modeling/metrics.py` sẽ giúp tiết kiệm rất nhiều thời gian hậu xử lý.
3. **Bổ sung thêm một tập kiểm tra ngoài thứ ba có đầy đủ `patient_id`:**
   - *Lý do:* TN5000 không có mã bệnh nhân nên không thể tính patient-clustered CI ngoài miền. Có thêm một bộ dữ liệu công khai đa trung tâm có `patient_id` sẽ làm bằng chứng khái quát hóa vững chắc hơn nhiều.

**Hướng phát triển** (dữ liệu, phân tích, ứng dụng)

- **Về dữ liệu:** Mở rộng kiểm định trên thêm các bộ dữ liệu siêu âm tuyến giáp công khai đa trung tâm/đa thiết bị (như TN3K, DDTI hoặc dữ liệu lâm sàng nội địa bổ sung có `patient_id` và thông số máy siêu âm) để đánh giá *leave-one-center-out* và kiểm tra công bằng theo phân nhóm.
- **Về phân tích & mô hình:**
  - Chạy lại phép so sánh ghép cặp đồng nhất `batch size` và đồng nhất seed kèm kiểm định $\Delta\text{AUC}$ (DeLong / paired patient-clustered bootstrap có hiệu chỉnh Holm–Bonferroni).
  - Thử nghiệm các chiến lược **tái hiệu chuẩn xác suất (post-hoc recalibration)** và điều chỉnh tiên nghiệm (prior shift adjustment) cho bài toán chênh lệch tỷ lệ ác tính.
  - Khảo sát các kiến trúc hiện đại hơn ngoài ResNet-18 (như ConvNeXt, EfficientNet, Swin/ViT hoặc mô hình nền tảng siêu âm y khoa) và thay thế *oracle ROI* bằng **pipeline hai giai đoạn tự động (phát hiện/phân đoạn nhân + phân loại)**.
- **Về ứng dụng:** Xây dựng giao diện web demo minh họa (chỉ phục vụ nghiên cứu và giáo dục) hiển thị đồng thời kết quả phân loại, mức độ tin cậy sau hiệu chuẩn và bản đồ Grad-CAM kèm cảnh báo giới hạn lâm sàng rõ ràng cho người dùng.

---

## Tiêu chí đạt

- [x] Đã nêu rõ nhiều sai lầm thực tế cụ thể trong quá trình làm dự án (giả định về padding/Nyúl, lỗ hổng Grad-CAM, biến gây nhiễu batch size, bất nhất dữ liệu gốc) cùng cách khắc phục minh bạch.
- [x] Đề xuất hướng làm khác và hướng phát triển cụ thể gắn trực tiếp với dữ liệu, mã nguồn và kết quả của đề tài.

## Lỗi thường gặp (đã phòng tránh)

- Không viết phản tư chung chung kiểu sách giáo khoa; mọi khó khăn, sai lầm và bài học đều gắn với con số, tên cấu hình và tình huống thực tế của dự án ThyroidXL → TN5000.
