# Phụ lục — FAIR, TRIPOD+AI và PROBAST+AI cho đề tài 2.2 (nhóm 14)

Khung tham chiếu: [Phụ lục FAIR, TRIPOD+AI, PROBAST+AI](https://fossbk-spec.github.io/hmyt-book/en/phu_luc_fair_tripod_probast) của học phần.
Nguồn bằng chứng: báo cáo `report/do_an_dr_slo_oct_nhom14.docx` (viết tắt **BC**), `results/`, `src/Code/`.

Quy ước: mỗi nhận định ghi vị trí bằng chứng. Chỗ **[NHÓM ĐIỀN]** là thông tin mà người soạn phụ lục không có; nhóm phải điền hoặc xóa trước khi nộp. Không tính "tỷ lệ tuân thủ" vì số mục áp dụng thay đổi theo thiết kế và không có quy tắc chấm mục "báo cáo một phần".

Ba loại bằng chứng này độc lập với nhau: dữ liệu FAIR không bảo đảm đại diện cho quần thể dùng mô hình; báo cáo đầy đủ không bảo đảm thiết kế đúng; AUC cao không chứng minh bệnh nhân được lợi. Ngoài ra **FAIR (quản trị dữ liệu) khác với fairness (công bằng thuật toán)**. Đề tài này làm cả hai: phần FAIR ở Mục 1, còn công bằng theo chủng tộc (ES-AUC, PSD, FIS) nằm trong BC Chương 4.

---

## 1. FAIR — quản trị dữ liệu

### 1.1 Bảng bằng chứng

| Thành phần | Harvard-FairVision (DR) | OLIVES | Còn thiếu |
|---|---|---|---|
| **F** | Dữ liệu công khai của Harvard Ophthalmology AI Lab; mã nguồn gốc ghi commit `f16fa27` (BC, tài liệu [21]) | Bài NeurIPS 2022 (BC [6]); mã `olivesgatech/OLIVES_Dataset` (BC [36]) | Mã định danh/phiên bản cố định cho bản dữ liệu nhóm dùng **[NHÓM ĐIỀN]** |
| **A** | Giấy phép CC BY-NC-ND 4.0 (README); tải theo quy trình của tác giả | Tải từ kho công khai của tác giả (README) | Điều kiện sử dụng/DUA chi tiết nếu có **[NHÓM ĐIỀN]** |
| **I** | 10.000 đối tượng; SLO 200×200 và OCT 128×200×200; tách tập chính thức 6.000/1.000/3.000 (README, BC Mục 3.1) | 87 bệnh nhân, 96 mắt, 78.185 lát OCT, 9.408 B-scan có biomarker (BC Mục 3.1, Phụ lục A) | Từ điển biến và đơn vị đầy đủ **[NHÓM ĐIỀN]**; bảng bệnh nhân OLIVES chưa liên kết được với nhãn ảnh (BC Mục 3.1) |
| **R** | Cách tiền xử lý và chuẩn hóa ghi trong BC Mục 3.2 | Như bên cạnh | Phiên bản thư viện chưa ghi lại (BC Chương 5); dữ liệu và checkpoint không đưa lên repo vì giấy phép và dung lượng |

Kết luận: dữ liệu gốc công khai và có tài liệu, nhưng **chưa đủ bằng chứng để nói gói của nhóm đạt FAIR** vì thiếu định danh/phiên bản/checksum của bản dữ liệu dùng để huấn luyện. Không gán nhãn "FAIR / không FAIR" bằng điểm tự đặt.

### 1.2 Datasheet rút gọn

| Mục | Harvard-FairVision (DR) | OLIVES |
|---|---|---|
| Động cơ | Đánh giá công bằng nhân khẩu học trong sàng lọc bệnh mắt | Nhãn biomarker OCT từ hai thử nghiệm lâm sàng |
| Thành phần | 10.000 đối tượng, 1 ảnh SLO và 1 thể tích OCT mỗi người; nhãn VTDR; test có 261 ca dương (Asian 16, Black 59, White 186, BC Bảng 4.30) | PRIME (DR, 40 mắt), TREX-DME (DME, 56 mắt); BCVA, CST, 16 biomarker lần khám đầu và cuối |
| Quy trình thu thập | Theo bài gốc [1]; nhóm không thu thập lại | Một phòng khám ở Texas, máy Heidelberg Spectralis (BC Mục 3.1) |
| Khuyến nghị dùng | Nghiên cứu học thuật (CC BY-NC-ND 4.0) | Nghiên cứu học thuật |
| Hạn chế | Dữ liệu một nguồn; nhóm Asian chỉ 16 ca dương nên CI rộng | 87 bệnh nhân; nhãn DR/DME trùng tên thử nghiệm; chưa phân tích công bằng được |

### 1.3 Quyền riêng tư
Cả hai bộ dữ liệu đã được ẩn danh theo tác giả. Repo không chứa dữ liệu bệnh nhân, ảnh gốc hay checkpoint; thành viên ghi bằng MSSV.

---

## 2. TRIPOD+AI — báo cáo

### 2.1 Chọn hướng dẫn theo câu hỏi nghiên cứu
Đồ án **phát triển và đánh giá nội bộ** các mô hình dự báo nguy cơ DR (FairVision) và phát hiện biomarker (OLIVES), nên áp dụng **TRIPOD+AI** (27 mục). Đồ án không phải thử nghiệm độ chính xác chẩn đoán so với chuẩn tham chiếu (STARD-AI) và không đánh giá lâm sàng sớm (DECIDE-AI). Bảng kiểm TRIPOD+AI 27 mục chính thức **[NHÓM TẢI TỪ TRANG TRIPOD VÀ ĐÍNH KÈM]**; bảng dưới chỉ là đối chiếu theo nhóm nội dung.

### 2.2 Đối chiếu theo nhóm nội dung

| Nhóm nội dung | Mức | Bằng chứng / ghi chú |
|---|---|---|
| Tiêu đề, tóm tắt, bối cảnh, mục tiêu | Đã báo cáo | BC Chương 1; bài IEEE `et4248e_n14.pdf` |
| Nguồn dữ liệu, cỡ mẫu, tách tập | Đã báo cáo | BC Mục 3.1; README; `results/` |
| Kết cục/nhãn | Báo cáo một phần | Nhãn lấy từ bộ dữ liệu gốc; nhóm không chấm lại. Với OLIVES, nhãn DR/DME trùng tên thử nghiệm (BC Mục 4.2.8) |
| Biến dự báo và thời điểm dự báo T0 | Báo cáo một phần | Đầu vào là ảnh (SLO, OCT); thuộc tính nhân khẩu không đưa vào mô hình (BC Mục 3.3). T0 chưa được định nghĩa tường minh **[NHÓM ĐIỀN]** |
| Phương pháp phát triển mô hình | Đã báo cáo | ViT-B/16, r3d_18, FIS, ResNet-18; siêu tham số (BC Mục 3.4–3.5, README) |
| Đánh giá: phân biệt | Đã báo cáo | AUC, AP, Se/Sp tại ngưỡng Youden, CI 95% (BC Chương 4) |
| Đánh giá: hiệu chuẩn | Báo cáo một phần | Brier, ECE, Hosmer–Lemeshow, Platt (BC Bảng 4.29). Chưa thấy calibration-in-the-large và calibration slope **[NHÓM XÁC NHẬN]** |
| Đánh giá: công bằng | Đã báo cáo | AUC theo nhóm, ES-AUC, PSD, DeLong ghép cặp (BC Bảng 4.12, 4.30, 4.31) |
| Tiện ích lâm sàng (decision curve) | Không tìm thấy trong BC | Không suy ra là "chưa làm" nếu có ở nơi khác **[NHÓM XÁC NHẬN]** |
| Phân tích lỗi, diễn giải | Báo cáo một phần | Phân tích lỗi theo nhóm/ngưỡng (BC Mục 4.6.3); **chưa có Grad-CAM**; chưa phân tích từng ảnh sai |
| Hạn chế, khả năng áp dụng | Đã báo cáo | BC Chương 5 |
| Mã nguồn và dữ liệu | Báo cáo một phần | Mã phân tích và chạy lại SLO có trong `src/Code/`; **mã nền huấn luyện chưa có trong repo** |
| Đăng ký giao thức, tài trợ, xung đột lợi ích | Không tìm thấy | Không suy ra là không có |

---

## 3. PROBAST+AI — rủi ro sai lệch và khả năng áp dụng

Phần **đánh giá mô hình** (model evaluation). Mã trả lời: Y, PY, PN, N, NI (không đủ thông tin), NA. Người đọc kiểm tra lại bằng các câu hỏi gợi ý trong bài gốc của PROBAST+AI.

| Miền | Nhận định chính | Kết luận miền |
|---|---|---|
| 1. Đối tượng, nguồn dữ liệu | Tách tập chính thức theo đối tượng (PY). Mỗi đối tượng một ảnh/một thể tích nên không có nhiều lần khám bị chia hai phía ở FairVision (PY). OLIVES: 9 bệnh nhân hai mắt, chia fold theo bệnh nhân (Y, BC Mục 3.1). Dữ liệu một nguồn, chưa kiểm thử ngoài (BC Chương 5) | Nguy cơ thấp với rò rỉ; **áp dụng hạn chế** |
| 2. Biến dự báo | Chuẩn hóa min–max theo từng ảnh, không dùng thống kê toàn tập (PY, BC Mục 3.2). Một phát hiện chính của đồ án: chuẩn hóa sai với trọng số augreg2 làm AUC giảm khoảng 1,9 điểm (BC Mục 4.2.1) | Thấp |
| 3. Kết cục | Nhãn lấy từ bộ dữ liệu gốc, nhóm không kiểm chứng độc lập (NI). OLIVES: nhãn DR/DME một phần là nhãn của tiêu chí tuyển chọn, siêu dữ liệu BCVA + CST đạt 0,986 ở lần khám đầu (BC Mục 4.2.8) | Không rõ với FairVision; **cao** với nhiệm vụ DR/DME của OLIVES (đã được đồ án nêu) |
| 4. Phân tích | Epoch và ngưỡng Youden chọn trên validation, test chạm một lần (PY). Nhiều seed (3–5) và CI. Hiệu chuẩn Platt học trên validation. Có đường cơ sở siêu dữ liệu cho OLIVES (Y); **không có đường cơ sở hồi quy logistic cho SLO/OCT FairVision** (N). Chưa có biện minh cỡ mẫu; nhóm Asian 16 ca dương (BC Bảng 4.30). Chưa có calibration slope và decision curve (NI) | Không rõ → có thể cao ở phân tích theo nhóm nhỏ |

**Kết luận tổng:** nguy cơ sai lệch **không rõ**, không hẳn "thấp" hay "cao". Phần thiết kế chống rò rỉ khá chặt; điểm yếu là thiếu kiểm thử ngoài, thiếu biện minh cỡ mẫu và cỡ nhóm con rất nhỏ. Mọi kết luận về công bằng cần đọc kèm CI (nhiều khoảng tin cậy của FIS chứa 0, BC Bảng 4.12).

### Các lỗi phương pháp hay gặp, đối chiếu với đồ án

| Lỗi | Tình trạng |
|---|---|
| Rò rỉ (scaler/imputer/chọn đặc trưng trên toàn tập) | Không có phép fit trên toàn tập; Platt và ngưỡng chỉ học trên validation |
| Chia theo hàng thay vì theo bệnh nhân | Tránh; OLIVES chia theo bệnh nhân (chia theo mắt làm AUC lạc quan khoảng +0,9 điểm, BC Mục 4.2.8) |
| Dùng thông tin tương lai | Không áp dụng (ảnh cùng thời điểm) |
| Incorporation bias | Có nguy cơ ở DR/DME của OLIVES; đồ án đã kiểm toán |
| Hoàn chỉnh dữ liệu ≠ nhãn đúng | Nhãn chưa được thẩm định độc lập |

---

## 4. Danh mục kiểm tra nhanh cho đồ án (mục 7 của phụ lục khóa học)

**Dữ liệu (FAIR)**
- [x] Datasheet rút gọn (Mục 1.2)
- [ ] Phiên bản và checksum của file dữ liệu dùng để huấn luyện **[NHÓM ĐIỀN]**
- [x] Không có định danh bệnh nhân; nêu cơ sở sử dụng (công khai, CC BY-NC-ND 4.0)

**Báo cáo (TRIPOD+AI)**
- [x] Chọn hướng dẫn theo câu hỏi nghiên cứu (Mục 2.1)
- [ ] Bảng kiểm TRIPOD+AI 27 mục chính thức đính kèm **[NHÓM TẢI VÀ ĐIỀN]**
- [ ] Định nghĩa tường minh T0 **[NHÓM ĐIỀN]**

**Phương pháp (PROBAST+AI)**
- [x] Chia theo bệnh nhân; mọi bước tiền xử lý không fit trên test
- [ ] Đường cơ sở hồi quy logistic: có cho OLIVES, **không có** cho FairVision
- [ ] AUC, đường hiệu chuẩn, calibration-in-the-large, slope, Brier kèm CI 95%: có AUC, Brier, ECE, CI; **chưa có slope/intercept**
- [ ] Biện minh cỡ mẫu và giới hạn áp dụng: nêu giới hạn (BC Chương 5), **chưa có tính cỡ mẫu**
