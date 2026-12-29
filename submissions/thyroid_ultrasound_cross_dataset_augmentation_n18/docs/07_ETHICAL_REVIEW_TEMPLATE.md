# 07. Đánh giá đạo đức

> Dự án: **A Systematic Evaluation of Input Pipelines for Cross-Dataset Thyroid Nodule Classification**  
> Nhóm 18 — ET4248 Machine Learning in Healthcare (Lớp 176060) · ĐHBK Hà Nội (HUST)  
> Thành viên: MSSV `202414875`, MSSV `202414879` · GVHD: TS. Hoàng Quang Huy

| Mục đích | Sàng lọc sớm quyền dùng dữ liệu, rồi đánh giá đầy đủ |
|---|---|
| Chuẩn đầu ra | CLO7 |
| Hạn | Phần A: M2 (trước khi phân tích); Phần B: M4 |

---

## Phần A. Sàng lọc

**Có dữ liệu về người không** (loại dữ liệu)

- **Có.** Dự án sử dụng dữ liệu y sinh hồi cứu về người bệnh ở dạng **ảnh siêu âm B-mode tuyến giáp** kèm chú giải vùng nhân giáp (ROI), nhãn chẩn đoán tế bào học/mô bệnh học (lành tính / ác tính) và siêu dữ liệu lâm sàng ẩn danh:
  - **ThyroidXL:** `11.635` ảnh siêu âm từ `4.093` bệnh nhân tại Bệnh viện Nội tiết Trung ương Việt Nam, đi kèm bảng siêu dữ liệu `id2info_eng.json` chứa tuổi (`age`), giới tính (`gender`), phân độ `TIRADS`, kết quả `FNAC`, `Histopathology`, kích thước và vị trí nhân giáp.
  - **TN5000:** `5.000` ảnh siêu âm B-mode tuyến giáp (`999` ảnh tập test chính thức được sử dụng để đánh giá ngoài miền) kèm hộp giới hạn XML và nhãn nhị phân xác nhận qua sinh thiết FNA + giải phẫu bệnh; không chứa siêu dữ liệu nhân khẩu học hay mã bệnh nhân.

**Quyền sử dụng và chấp thuận** (giấy phép, hội đồng đạo đức, chấp thuận tham gia)

- **ThyroidXL:** Dữ liệu công bố công khai cho nghiên cứu khoa học trên Hugging Face (`VNPT-AI/ThyroidXL` / `hunglc007/ThyroidXL`), kèm bài báo gốc tại hội nghị **MICCAI 2025** (Duong et al., DOI: `10.1007/978-3-032-05182-0_60`). Nguồn gốc dữ liệu đã có **phê duyệt của Hội đồng Đạo đức** và **văn bản đồng thuận tham gia (written informed consent)** từ bệnh nhân tại cơ sở thu thập; nhóm tuân thủ nghĩa vụ trích dẫn và chỉ dùng cho mục đích học thuật.
- **TN5000:** Dữ liệu công khai trên **Figshare v1** (DOI: `10.6084/m9.figshare.28455641.v1`) và bài báo *Scientific Data* 2025 (DOI: `10.1038/s41597-025-05757-4`) dưới giấy phép mở **CC BY** (Creative Commons Attribution), đã được cấp **phê duyệt đạo đức mã số `24/243-4523`**.
- **Chấp thuận bổ sung:** Nhóm không thu thập thêm dữ liệu mới từ bệnh nhân và không can thiệp lâm sàng; phạm vi chỉ dừng ở phân tích thứ cấp trên hai bộ dữ liệu công khai đã được ẩn danh hóa.

**Nguy cơ định danh** (biến có thể tái định danh và cách xử lý)

- **Đánh giá không chỉ dựa vào việc "đã bỏ tên":** Dù cả hai bộ dữ liệu đều không chứa họ tên, số CCCD, ngày sinh hay mã bệnh án gốc, vẫn tồn tại hai nhóm nguy cơ tái định danh gián tiếp (quasi-identifiers):
  1. *Vùng chữ/biên màn hình siêu âm (burned-in text / PHI):* Trên ThyroidXL, các vùng ngoài khung siêu âm chứa thông tin bệnh nhân đã được nhóm tác giả gốc cắt bỏ trước khi phát hành; trên TN5000 chỉ lưu vùng ảnh B-mode. Nhóm đã kiểm tra trực quan hàng trăm mẫu ảnh trong bước QC và không phát hiện tên/mã bệnh án sót lại.
  2. *Tổ hợp biến lâm sàng trong `id2info_eng.json` (ThyroidXL):* Tổ hợp `age` (tuổi, trong đó có 39 ca ngoại lai `> 100` nghi nhập nhầm năm sinh), `gender`, vị trí nhân, kích thước chính xác và kết quả giải phẫu bệnh hiếm gặp về mặt lý thuyết có thể làm tăng nguy cơ tái định danh nếu ghép chéo với hồ sơ nội bộ của bệnh viện.
- **Cách xử lý của nhóm:** Pipeline mô hình **không sử dụng bất kỳ biến nhân khẩu học hay siêu dữ liệu lâm sàng nào** (chỉ dùng vùng crop ROI của ảnh siêu âm và nhãn nhị phân); không công bố bảng dữ liệu chi tiết từng cá nhân; không cố gắng liên kết ngược mã ẩn danh (`patient_id`) với nguồn bên ngoài; và không tải ngược dữ liệu gốc hay tệp `id2info_eng.json` lên GitHub công khai.

---

## Phần B. Đánh giá đầy đủ

**Riêng tư và bảo mật** (biện pháp đã thực hiện theo quy định áp dụng)

- **Lưu trữ cục bộ và tách khỏi kho công khai:** Toàn bộ dữ liệu ảnh thô (`data/train/`, `data/test/`, `data/TN5000_forReview.zip`), siêu dữ liệu bệnh nhân (`data/stats/id2info_eng.json`), manifest dẫn xuất và báo cáo kiểm toán cục bộ đều được đưa vào `.gitignore` và không bao giờ commit lên kho GitHub công khai.
- **Kiểm toán chỉ đọc (Read-only) và không truyền dữ liệu ra dịch vụ bên ngoài:** Mọi bước kiểm toán cấu trúc, kiểm tra mã băm SHA-256 và huấn luyện mô hình được thực thi cục bộ trên máy trạm của nhóm; không tải ảnh bệnh nhân hay bảng siêu dữ liệu cá nhân lên các dịch vụ đám mây/API bên ngoài không được phép.
- **Minh họa hình ảnh an toàn:** Các hình minh họa trong báo cáo và slide (ví dụ: ảnh ROI crop, Grad-CAM) chỉ sử dụng vùng cắt nhân giáp đã ẩn danh hoàn toàn, không kèm thông tin định danh cá nhân.

**Công bằng và sai lệch** (kết quả theo phân nhóm, giới hạn cỡ mẫu phân nhóm)

- **Sai lệch nguồn dữ liệu và thiết bị (Institutional & Scanner Bias):**
  - Bộ huấn luyện ThyroidXL đến từ **một bệnh viện tuyến cuối duy nhất tại Việt Nam** (BV Nội tiết TW) và **một dòng máy siêu âm duy nhất** (Hitachi Aloka Arietta V70). Khi đánh giá zero-shot trên tập TN5000 (máy khác, độ sáng nền thấp hơn ~40 mức xám, quần thể khác), ROC-AUC sụt giảm khoảng `0,10` (từ `0,910–0,935` xuống `0,769–0,832`), chứng minh mô hình chưa đảm bảo tính công bằng hiệu năng giữa các cơ sở y tế có thiết bị khác nhau.
- **Sai lệch do dịch chuyển tỷ lệ hiện mắc (Prevalence Shift Bias):**
  - Tỷ lệ ác tính chênh lệch rất lớn giữa ThyroidXL train/val (`26,1%`), ThyroidXL test (`46,5%`) và TN5000 test (`73,1%`). Điều này gây **lệch hiệu chuẩn ngược chiều**: trên TN5000 mọi mô hình đều đánh giá thấp nguy cơ ác tính (`Mean P = 0,432–0,524` so với thực tế `0,731`), và hai pipeline chuẩn hóa cường độ (`P_percentile + Aug`, `P_nyul + Aug`) làm độ nhạy phát hiện ung thư tụt xuống chỉ còn `53,8%–54,3%` — tạo ra bất bình đẳng nghiêm trọng về an toàn chẩn đoán đối với nhóm bệnh nhân ở cơ sở mới.
- **Giới hạn phân tích phân nhóm nhân khẩu học:**
  - Bộ TN5000 **không cung cấp** thông tin tuổi, giới tính, chủng tộc hay loại máy siêu âm; trên ThyroidXL, biến `age` có 39 bản ghi ngoại lai (`> 100`). Do đó, nhóm **không đưa ra tuyên bố về tính công bằng (fairness) theo giới tính hay nhóm tuổi** khi chưa có dữ liệu ngoại viện đủ cỡ mẫu và nhãn nhân khẩu học chuẩn hóa cho từng phân nhóm.

**An toàn khi triển khai** (vai trò hỗ trợ, giám sát của người chuyên môn)

- **Chưa đủ điều kiện triển khai lâm sàng độc lập:** Mô hình hiện tại phụ thuộc vào **oracle ROI** (hộp giới hạn do bác sĩ khoanh sẵn), vẫn tồn tại khoảng cách ~`0,10` AUC ngoài miền và sai số hiệu chuẩn lớn (`ECE = 0,211–0,376` trên TN5000). Do đó, mọi kết quả chỉ có giá trị nghiên cứu phương pháp luận, **không phải tư vấn y khoa** và không được dùng để tự động loại trừ hay chẩn đoán ung thư.
- **Nguyên tắc thiết kế an toàn nếu phát triển tiếp (Human-in-the-Loop):**
  1. **Vai trò hỗ trợ (Decision Support):** Hệ thống chỉ đóng vai trò công cụ tham khảo thứ hai (second reader) hỗ trợ bác sĩ chẩn đoán hình ảnh/nội tiết, không thay thế đánh giá ACR TI-RADS hay chỉ định FNA của bác sĩ.
  2. **Bắt buộc hiệu chuẩn tại chỗ (Local Recalibration):** Trước khi thử nghiệm tại bất kỳ bệnh viện hoặc dòng máy siêu âm mới nào, bắt buộc phải thẩm định lại và hiệu chuẩn ngưỡng/xác suất theo tỷ lệ hiện mắc cục bộ.
  3. **Sử dụng Grad-CAM thận trọng:** Phân tích của nhóm chứng minh Grad-CAM hữu ích để kiểm toán các ca bỏ sót (FN thường có chú ý lệch khỏi nhân) nhưng **không thể dùng như bằng chứng xác nhận kết quả đúng** vì các ca dương tính giả tự tin ($p \ge 0,99$) vẫn tập trung mạnh vào trung tâm nhân. Bác sĩ cần được cảnh báo rõ giới hạn này để tránh thiên kiến tự động hóa (automation bias).

---

## Tiêu chí đạt

- [x] Phần A (sàng lọc dữ liệu người, quyền sử dụng, phê duyệt đạo đức và nguy cơ định danh) đã được hoàn thành và rà soát trước khi chạy thí nghiệm chính thức.
- [x] Phần B đánh giá đầy đủ riêng tư/bảo mật, sai lệch thiết bị–quần thể và điều kiện an toàn triển khai.

## Lỗi thường gặp (đã phòng tránh)

- Không cho rằng bỏ tên bệnh nhân là đã ẩn danh hoàn toàn (đã phân tích nguy cơ tái định danh qua quasi-identifiers trong `id2info_eng.json` và vùng chữ trên ảnh siêu âm).
- Không kết luận cảm tính về công bằng theo nhóm tuổi/giới tính khi tập ngoại viện thiếu biến nhân khẩu học và chưa có phân tích phân nhóm đủ cỡ mẫu.
