# 03. Tổng quan y văn

> Dự án: **A Systematic Evaluation of Input Pipelines for Cross-Dataset Thyroid Nodule Classification**  
> Nhóm 18 — ET4248 Machine Learning in Healthcare (Lớp 176060) · Trường Điện – Điện tử, ĐHBK Hà Nội (HUST)  
> Thành viên: MSSV `202414875`, MSSV `202414879` · GVHD: TS. Hoàng Quang Huy

| Mục đích | Tổng hợp bằng chứng với trích dẫn đã kiểm chứng |
|---|---|
| Chuẩn đầu ra | CLO1, CLO7 |
| Hạn | M2 (tuần 8) — Cập nhật hoàn thiện M4 |

---

## Tìm kiếm

**Chiến lược tìm kiếm** (từ khoá, toán tử Boolean, cơ sở dữ liệu, ngày tìm)

- **Cơ sở dữ liệu tra cứu:** PubMed / PMC, IEEE Xplore, SpringerLink (MICCAI), Nature Portfolio (*Scientific Data*, *Scientific Reports*), ScienceDirect (*Clinical Imaging*), MDPI (*Diagnostics*, *Big Data Cogn. Comput.*), Frontiers (*Front. Endocrinol.*), và arXiv (preprint kỹ thuật).
- **Truy vấn Boolean chính:**
  - `("thyroid nodule" OR "thyroid ultrasound") AND ("classification" OR "malignancy") AND ("domain generalization" OR "cross-dataset" OR "external validation" OR "scanner shift")`
  - `("ThyroidXL" OR "TN5000") AND ("ultrasound" AND "thyroid")`
  - `("ultrasound" AND "data augmentation") AND ("intensity normalization" OR "Nyul" OR "ROI" OR "preprocessing" OR "calibration" OR "Grad-CAM")`
- **Giới hạn thời gian:** Ưu tiên các công bố giai đoạn **2020–2026** cho nghiên cứu phân loại nhân giáp đa trung tâm và hai bộ dữ liệu mới (`ThyroidXL`, `TN5000`); giữ lại các bài báo nền tảng kinh điển về phương pháp (Youden 1950, Brier 1950, Nyúl 2000, He et al. 2016, ACR TI-RADS 2017, Guo et al. 2017, Selvaraju et al. 2017).
- **Ngày tìm kiếm & cập nhật cuối:** Tháng 11/2026 – 12/2026.

**Công cụ AI đã dùng** (công cụ, mục đích; ghi vào `prompts/`)

- **Công cụ:** Trợ lý AI tạo sinh (LLM) hỗ trợ phác thảo từ khóa Boolean, tóm tắt cấu trúc bài báo toàn văn mà nhóm đã tải về, hỗ trợ biên tập ngôn ngữ học thuật và rà soát độ nhất quán giữa bảng so sánh và văn bản.
- **Nguyên tắc kiểm soát:** Tuyệt đối **không** dùng AI để tự sinh danh mục trích dẫn hoặc bịa số liệu; mọi tài liệu đều được nhóm tìm kiếm trực tiếp trên cơ sở dữ liệu học thuật và mở toàn văn/trang xuất bản để kiểm chứng.

**Cách kiểm chứng trích dẫn** (đối chiếu thủ công tác giả, năm, DOI, số liệu gốc)

- **100% tài liệu** trong ma trận bằng chứng và danh mục tham khảo (`22` tài liệu) được kiểm tra thủ công trực tiếp qua đường dẫn DOI/PMID/URL chính thức của nhà xuất bản.
- Đối chiếu trực tiếp từng mục: tên tác giả đầu và đồng tác giả, năm xuất bản, tên tạp chí/hội nghị, mã DOI/PMID, cỡ mẫu thực tế, loại nhãn chuẩn vàng (mô bệnh học/FNA vs. phân độ TI-RADS của bác sĩ), thiết kế chia tập (nội viện vs. ngoại viện) và các chỉ số hiệu năng trong bảng gốc (ví dụ: phát hiện mâu thuẫn mô tả 144 ca TR6 giữa văn bản và Bảng 1 trong Fang et al., 2025; xác minh TN5000 trong Sherif et al., 2026 là tập con cân bằng 250 ảnh có fine-tuning + 8-view TTA).

---

## Bằng chứng

**Ma trận bằng chứng** (bảng: Tác giả/Năm, Thiết kế, Cỡ mẫu, Phương pháp, Kết quả chính, Hạn chế, DOI)

| Tác giả / Năm | Thiết kế nghiên cứu | Cỡ mẫu & Dữ liệu | Phương pháp chính | Kết quả chính | Hạn chế / Khoảng trống liên quan | DOI / Định danh |
|---|---|---|---|---|---|---|
| **Weng et al. (2023)** | Đánh giá ngoại viện độc lập trên đa máy siêu âm | 378 nhân giáp từ **9 loại máy siêu âm** khác nhau | Áp dụng mô hình CNN phân loại nhân giáp có sẵn sang tập độc lập | AUC tổng thể **0,69**; dao động mạnh từ **0,56 đến 0,75** tùy loại máy siêu âm | Định lượng rõ tác động của scanner shift nhưng **không thử nghiệm biện pháp khắc phục**; kích thước từng phân nhóm máy nhỏ | `10.1016/j.clinimag.2023.04.010` |
| **Duong et al. (2025)** *(ThyroidXL)* | Công bố bộ dữ liệu đơn trung tâm có đối chiếu mô bệnh học + benchmark | **11.635** ảnh / **4.093** bệnh nhân (BV Nội tiết TW, Hitachi Aloka Arietta V70) | Phân loại toàn ảnh (224×224) với AlexNet, ResNet-34/50, VGG-13 BN, EfficientNet-B7 | Acc cao nhất **0,831** (EfficientNet-B7); F1 cao nhất **0,824** (VGG-13 BN) / **0,839** (ResNet-34) | Chỉ đánh giá nội miền; **không kiểm tra trên tập ngoài miền** (như TN5000); chưa khảo sát pipeline ROI/tiền xử lý | `10.1007/978-3-032-05182-0_60` |
| **Zhang et al. (2025)** *(TN5000)* | Công bố bộ dữ liệu siêu âm B-mode cho phát hiện và phân loại | **5.000** ảnh siêu âm B-mode (chia 3.500 / 500 / 1.000), nhãn FNA + giải phẫu bệnh | Đóng gói ảnh JPEG + nhãn hộp giới hạn Pascal VOC XML | Tỷ lệ ác tính cao (~71,5%); dùng rộng rãi làm benchmark phát hiện/phân loại | Chia tập mức ảnh, **không có mã bệnh nhân (`patient_id`)**; có 2 ca lệch kích thước XML/JPEG (`004092`, `002589`) | `10.1038/s41597-025-05757-4` (Figshare: `10.6084/m9.figshare.28455641.v1`) |
| **Sherif et al. (2026)** | Nghiên cứu đa bộ dữ liệu (`ThyroidXL → TN5000`) có thích nghi miền | Tập test ThyroidXL + tập con cân bằng **250 ảnh** validation của TN5000 | Kiến trúc RCAF, thích nghi miền (fine-tuning trên TN5000 train) + 8-view Test-Time Augmentation (TTA) | Patient-level AUC **0,993** trên ThyroidXL test; AUC **0,914** trên tập con TN5000 (n = 250) | **Không phải zero-shot** (đã fine-tune trên TN5000); không cô lập vai trò của pipeline đầu vào; đơn vị và tập con đánh giá khác biệt nên không so sánh trực tiếp | `10.1038/s41598-026-61342-8` (PMID: `42463758`) |
| **Fang et al. (2025)** | Đa trung tâm (5 viện train + 1 viện test ngoại viện), phân loại 6 lớp TI-RADS | **2.654** ca nội bộ (5 viện) + **873** ca ngoại viện (máy khác) | 4 mạng phân đoạn (UNETR, nnU-Net, Swin-UNet, UNet) → 215 đặc trưng Radiomics (IBSI) + ViT → XGBoost | Với UNETR: Acc **93,0%**, AUC **93,6%**, Recall **92,0%**; giảm còn **89,0%** Acc với UNet (giảm 4 điểm do chất lượng ROI) | Nhãn là phân độ TI-RADS của bác sĩ (không phải ác tính xác thực hoàn toàn); phân bố bệnh nhân nội/ngoại viện gần như trùng khớp; **tiền xử lý cố định**, không đánh giá hiệu chuẩn (calibration) | `10.1016/j.jrras.2025.101782` |
| **Zhao et al. (2022)** | Thích nghi miền chéo phương thức (văn bản báo cáo ↔ ảnh siêu âm), 1 bệnh viện | **1.937** nhân giáp (tập test 137 ảnh cùng bệnh viện) | Semantic Consistency GAN (SCGAN) căn chỉnh từ khóa TI-RADS với ảnh + ResNet-50 (patch cố định `64×64`) | Acc **94,30%**, AUC **97,02%** (so với DCGAN 85,26% và 3 bác sĩ hội chẩn 93,67%) | **Đánh giá nội miền** (cùng 1 bệnh viện/máy); cần báo cáo văn bản ghép cặp khi train; cố định một kiểu chuẩn hóa duy nhất | `10.1007/s10489-021-03025-7` |
| **Zhang et al. (2024)** *(SHAN)* | Phân đoạn nhân giáp xuyên miền (cross-domain segmentation) | Đa bộ dữ liệu siêu âm tuyến giáp | Mạng dẫn hướng hình dạng (Shape-Guided Network) không dùng tăng cường dữ liệu cường độ mạnh | Dẫn hướng hình dạng cải thiện phân đoạn xuyên miền khi tránh augmentation phá vỡ độ hồi âm | Khác tác vụ (phân đoạn, không phải phân loại); **né tránh** thay vì kiểm định hệ thống tác động của intensity augmentation | `10.1007/978-3-031-72083-3_68` |
| **Tupper & Gagné (2025)** | Benchmark tăng cường dữ liệu trên nhiều tác vụ ảnh siêu âm | Nhiều bộ dữ liệu siêu âm y khoa khác nhau | So sánh augmentation ảnh tự nhiên với augmentation đặc thù siêu âm | Nhiều phép biến đổi ảnh tự nhiên hoạt động tốt; thay đổi độ sáng giúp ích ở đa số tác vụ, tương phản cho kết quả lẫn lộn | Không phải nghiên cứu phân loại nhân giáp chéo bộ dữ liệu (cross-dataset thyroid classification) | `10.48550/arXiv.2501.13193` |
| **Hung et al. (2026)** | Phân loại nhân giáp trên tập dữ liệu nhỏ bằng ensemble + attention | **522** ảnh siêu âm tuyến giáp | So sánh backbone ResNet-50 vs. ResNet-18, kết hợp cơ chế attention và focal loss | ResNet-50 overfitting nặng (Sens chỉ **13,6%**); chọn ResNet-18 làm backbone nhẹ nhờ tính điều chuẩn ngầm | Cỡ mẫu nhỏ hơn nhiều so với ThyroidXL; chỉ cung cấp cơ sở tham khảo cho việc chọn backbone gọn nhẹ (`ResNet-18`) | `10.3390/diagnostics16060825` |
| **Guo et al. (2026) & Savelonas (2025)** | Tổng quan lâm sàng & kỹ thuật về AI siêu âm tuyến giáp | Tổng hợp các nghiên cứu đơn & đa trung tâm | Tổng quan hệ thống về phân đoạn, phân loại, chuẩn hóa và rào cản triển khai | Nội viện thường đạt AUC **0,85–0,94**, nhưng suy giảm mạnh khi đánh giá ngoại viện đa trung tâm; khái quát hóa liên viện là nút thắt lớn nhất | Các nghiên cứu tổng quan chỉ ra tính bất nhất của quy trình tiền xử lý và khử nhiễu giữa các nhóm nghiên cứu nhưng chưa có thực nghiệm đối chứng trực tiếp | `10.3389/fendo.2026.1877780` · `10.3390/bdcc9100255` |
| **Nyúl et al. (2000), Geirhos et al. (2020), Guo et al. (2017), Selvaraju et al. (2017), Tessler et al. (2017)** | Bài báo phương pháp nền tảng | Tiêu chuẩn ACR TI-RADS, MRI/y ảnh, học sâu | Chuẩn hóa histogram Nyúl; Shortcut learning; Calibration (ECE/Reliability diagram); Grad-CAM; Tiêu chuẩn độ hồi âm & hình dạng *taller-than-wide* | Cung cấp cơ sở toán học và lâm sàng cho tiền xử lý cường độ, tránh học đường tắt từ viền/máy, đánh giá độ hiệu chuẩn và khả năng giải thích | Không phải thực nghiệm trực tiếp trên cặp ThyroidXL → TN5000 | `10.1109/42.836373` · `10.1038/s42256-020-00257-z` · `10.1109/ICCV.2017.74` · `10.1016/j.jacr.2017.01.046` |

**Khoảng trống** (điều y văn chưa trả lời)

Từ tổng quan y văn trên, nhóm xác định **4 khoảng trống tri thức cốt lõi**:

1. **Khó so sánh và diễn giải kết quả ngoại viện hiện có:** Các chỉ số AUC rất cao (0,94–0,97) chủ yếu đến từ đánh giá cùng bệnh viện (Zhao et al., 2022) hoặc tập ngoại viện có phân bố quần thể gần như trùng khớp và dùng nhãn TI-RADS của bác sĩ (Fang et al., 2025). Nghiên cứu duy nhất đánh giá cặp `ThyroidXL → TN5000` (Sherif et al., 2026) lại fine-tune trên TN5000 và dùng tập con cân bằng 250 ảnh + 8-view TTA, nên không thể phản ánh khả năng khái quát hóa **zero-shot** thuần túy.
2. **Các giải pháp hiện tại tập trung vào kiến trúc mô hình hoặc thích nghi miền thay vì pipeline đầu vào:** Y văn chủ yếu đề xuất mô hình phức tạp, GAN, TTA hoặc mạng phân đoạn mạnh hơn, nhưng chưa cô lập tác động của **từng yếu tố pipeline đầu vào** (hình học ROI, chuẩn hóa cường độ/tần số, tăng cường dữ liệu siêu âm) dưới một kiến trúc và giao thức huấn luyện cố định.
3. **Tiền xử lý và hình học ROI thường bị xem là chi tiết cố định:** Các nghiên cứu phân loại tuyến giáp trước đây cố định duy nhất một kiểu chuẩn hóa; tác động của việc **crop chữ nhật đệm đen (zero-padded letterbox)** so với **crop vuông từ pixel thực không đệm đen** dưới điều kiện dịch chuyển miền (domain shift) vẫn chưa được kiểm chứng thực nghiệm.
4. **Thiếu đánh giá hiệu chuẩn xác suất (Calibration) và kiểm tra vùng tập trung (Grad-CAM) dưới dịch chuyển tỷ lệ hiện mắc:** Phần lớn công trình chỉ báo cáo các chỉ số phân biệt (AUC, Accuracy) mà bỏ qua độ lệch xác suất (Brier score, ECE, reliability diagram) và thất bại chuyển giao ngưỡng khi tỷ lệ ác tính thay đổi mạnh (26,1% ở ThyroidXL train/val so với 73,1% ở TN5000 test).

---

## Tiêu chí đạt

- [x] 100% trích dẫn đã mở nguồn gốc để kiểm tra (22/22 tài liệu đã đối chiếu tác giả, năm, tạp chí và số liệu gốc).
- [x] Có DOI (và PMID/URL kho dữ liệu) đầy đủ cho tất cả tài liệu có mã định danh.

## Lỗi thường gặp (đã phòng tránh)

- Không sao chép trích dẫn do AI sinh ra chưa kiểm chứng.
- Không trích số liệu từ phần tóm tắt (abstract) mà không đối chiếu bảng số liệu và thiết kế thực nghiệm trong toàn văn (ví dụ: đã kiểm tra rõ tập con 250 ảnh và điều kiện fine-tuning của Sherif et al., 2026; phát hiện sự không khớp mô tả TR6 trong Fang et al., 2025).
