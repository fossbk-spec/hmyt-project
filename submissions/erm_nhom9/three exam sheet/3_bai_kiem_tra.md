**TỔNG HỢP BÀI KIỂM TRA LẦN 1, LẦN 2 VÀ LẦN 3**

Học phần: Học máy trong Y tế (ET4248)

Đề tài: Ứng dụng học sâu (SparseBagNet33) trong phát hiện Màng trước võng mạc (ERM) qua ảnh OCT

Topic slug: erm\_oct\_sparsebagnet \| GVHD: TS. Hoàng Quang Huy

**Thành viên thực hiện:** Nguyễn Thị Thùy Dương – 20233741 (Phụ trách chính: dữ liệu OCTDL, tiền xử lý, chia tập theo patient\_id, huấn luyện SparseBagNet33 Baseline & Cải tiến, trực quan hóa Heatmap và báo cáo).

| Phần | Nội dung chính | Trạng thái |
| :---- | :---- | :---- |
| Bài kiểm tra lần 1 | Phát biểu bài toán, phân tích rủi ro, tổng quan y văn, khám phá dữ liệu (EDA), tiền xử lý và Zero Data Leakage. | Đã tổng hợp |
| Bài kiểm tra lần 2 | Chiến lược tìm kiếm, ma trận y văn, khoảng trống nghiên cứu, kết quả Baseline/Cải tiến, ablation, timeline, FAIR/TRIPOD+AI/PROBAST+AI. | Đã tổng hợp |
| Bài kiểm tra lần 3 | Truy vết cam kết KT1–KT2, pipeline end-to-end, tái lập, review tự động, quản lý dữ liệu nghiên cứu (DMP), tự thẩm định PROBAST+AI lần 2\. | Đã tổng hợp |

**BÀI KIỂM TRA LẦN 1**

Phát biểu bài toán, tổng quan y văn, khám phá dữ liệu (EDA) và Zero Data Leakage

**PHẦN I. PHÁT BIỂU BÀI TOÁN VÀ PHÂN TÍCH RỦI RO**

**Câu 1.1. Đối tượng, đặc trưng và nhãn**

Đề tài thuộc miền xử lý ảnh y tế (chẩn đoán nhãn khoa qua ảnh OCT B-scan). Đối tượng nghiên cứu là bộ dữ liệu công khai OCTDL (2024) gồm 2.064 ảnh OCT B-scan thuộc 820 bệnh nhân duy nhất ghi nhận trong tệp OCTDL\_labels.csv. Đơn vị phân tích là một ảnh OCT B-scan được nhóm theo định danh bệnh nhân patient\_id để kiểm soát rò rỉ dữ liệu.

Đầu vào của mô hình là ảnh OCT B-scan chuẩn hóa về kích thước 384×384 px từ 78 kích thước ảnh gốc khác nhau. Nhãn mục tiêu là phân loại nhị phân có giám sát: Y \= 1 nếu ảnh thuộc lớp Màng trước võng mạc (ERM, 155 ảnh, chiếm khoảng 7,5%); Y \= 0 nếu ảnh thuộc các lớp Không ERM (1.909 ảnh, gồm bình thường và các bệnh lý khác trong OCTDL).

**Câu 1.2. Chi phí sai lầm và độ đo**

Âm tính giả (FN) xảy ra khi ảnh có ERM nhưng mô hình dự đoán Không ERM, dẫn đến bỏ sót ca bệnh cần bác sĩ nhãn khoa theo dõi hoặc can thiệp. Dương tính giả (FP) xảy ra khi ảnh Không ERM nhưng mô hình cảnh báo ERM, làm tăng số ca bác sĩ cần rà soát lại. Trong bài toán sàng lọc hỗ trợ chẩn đoán, chi phí bỏ sót ca bệnh (FN) cần được ưu tiên hạn chế.

Do dữ liệu mất cân bằng mạnh (ERM chỉ chiếm \~7,5%), độ chính xác (Accuracy) riêng lẻ dễ gây hiểu nhầm (một mô hình luôn dự đoán Không ERM vẫn đạt Accuracy khoảng 92,5%). Do đó, đề tài sử dụng ROC-AUC để đánh giá khả năng phân biệt tổng thể trên nhiều ngưỡng, kết hợp Sensitivity (Recall \= TP/(TP+FN)), Specificity (TN/(TN+FP)) và Accuracy. Ngưỡng phân loại được tối ưu trên tập Validation bằng chỉ số Youden (Youden's Index) và giữ nguyên khi đánh giá trên tập Test.

**PHẦN II. TỔNG QUAN Y VĂN**

**Câu 2.1. Xây dựng ma trận y văn**

Các bài báo ưu tiên công bố giai đoạn 2020–2026 trên các tạp chí uy tín (SJR Q1/Q2) hoặc nguồn tiền in/hội nghị liên quan trực tiếp đến phát hiện ERM bằng học sâu và OCT. Ma trận y văn gồm 8 nhóm trường: (1) tác giả, tên bài, năm, DOI; (2) nơi công bố; (3) dữ liệu và quần thể; (4) phương pháp/kiến trúc mô hình; (5) giao thức chia tập và kiểm định ngoài; (6) kết quả và metric; (7) phương pháp XAI/giải thích; (8) hạn chế và khả năng áp dụng.

**Câu 2.2. Khoảng trống nghiên cứu và mô hình cơ sở**

| Nghiên cứu | Nguồn / Dataset | Phương pháp | Kết quả chính | Khoảng trống / Định hướng |
| :---- | :---- | :---- | :---- | :---- |
| Ayhan et al. (2024) | Tübingen OCT (11.061 ảnh) | Deep neural network \+ evidence map | ROC-AUC 0,9039; Acc 89,33% | Khác thiết bị và quy mô so với OCTDL. |
| Mensah et al. (2025) | Tübingen & OCTDL (2.064 ảnh) | SparseBagNet (patch 33×33, Conv 1×1, SAP, sparsity L1) | OCTDL: ROC-AUC 0,890; Acc 89,03% | Cần tối ưu thêm độ nhạy trong bối cảnh phân loại nhị phân ERM lệch lớp. |

Mô hình cơ sở (Baseline) được lựa chọn là kiến trúc SparseBagNet33 với ngưỡng phân loại mặc định p \= 0,50 nhằm vừa giữ khả năng giải thích nội tại (Class Evidence Map 48×48×2) vừa làm mốc đối chứng cho phương pháp cải tiến (Class Weighting \[1.0, 9.1\] kết hợp ngưỡng Youden p \= 0,25).

**Câu 2.3. Quản lý nguồn và chống trích dẫn ma**

Mọi số liệu và nhận định đều đối chiếu trực tiếp từ bài báo gốc có DOI xác minh (Ayhan 2024: 10.1038/s41598-024-57798-1; Mensah 2025: 10.1101/2025.06.05.25329045) và kết quả thực nghiệm của nhóm. Không bịa đặt số liệu hoặc trích dẫn nguồn không kiểm chứng.

**PHẦN III. KHÁM PHÁ DỮ LIỆU (EDA)**

| Thuộc tính dữ liệu | Chi tiết trên OCTDL (2024) |
| :---- | :---- |
| Nguồn & thiết bị | Bộ dữ liệu mở OCTDL, ảnh OCT B-scan chụp bằng máy Optovue. |
| Số lượng & bệnh nhân | 2.064 ảnh OCT B-scan; 820 bệnh nhân duy nhất trong OCTDL\_labels.csv. |
| Phân bố nhãn nhị phân | ERM (Y=1): 155 ảnh (\~7,5%) \| Không ERM (Y=0): 1.909 ảnh (\~92,5%). |
| Kích thước ảnh gốc | 78 kích thước gốc khác nhau; chuẩn hóa đồng nhất về 384×384 px. |
| Chất lượng & vấn đề đặc thù | Mất cân bằng lớp mạnh (\~1:9); màng ERM giai đoạn sớm mỏng, dễ lẫn với nhiễu cấu trúc. |

**PHẦN IV. TIỀN XỬ LÝ VÀ ZERO DATA LEAKAGE**

Toàn bộ ảnh được thay đổi kích thước về 384×384 px. Kỹ thuật tăng cường dữ liệu (augmentation) chỉ áp dụng trên tập Train gồm: xoay ±10°, dịch ±30px, zoom ±10%, điều chỉnh độ sáng ±10%, lật ngang/dọc kết hợp Mixup (qua 20 epoch tạo 30.600 mẫu huấn luyện). Không áp dụng augmentation trên Validation và Test.

Để chống rò rỉ dữ liệu cấp bệnh nhân, dữ liệu được chia theo patient\_id bằng StratifiedGroupKFold theo tỷ lệ 75/10/15:

| Tập dữ liệu | Tỷ lệ | Tổng số ảnh | Số ảnh ERM | Số bệnh nhân ERM |
| :---- | :---- | :---- | :---- | :---- |
| Train | 75% | 1.530 | 116 | 54 |
| Validation | 10% | 220 | 8 | 3 |
| Test | 15% | 314 | 31 | 14 |
| Tổng cộng | 100% | 2.064 | 155 | – |

**BÀI KIỂM TRA LẦN 2**

Topic slug: erm\_oct\_sparsebagnet \| Fork: \<URL fork hmyt-project của nhóm\> \| Nhánh: gd5-proposed-model

**A. Literature Review và research gaps**

**A1. Chiến lược tìm kiếm**

| Nguồn | Từ khóa / truy vấn rà soát | Khoảng năm / bộ lọc | Số kết quả | Số bài giữ lại |
| :---- | :---- | :---- | :---- | :---- |
| PubMed | (epiretinal membrane OR ERM) AND OCT AND (deep learning OR classification) | 2021–2026 | \<điền số kết quả\> | Gộp chọn cùng các truy vấn khác |
| PubMed | (SparseBagNet OR BagNet OR interpretable) AND OCT AND retinal | 2021–2026 | \<điền số kết quả\> | Gộp chọn cùng các truy vấn khác |
| Google Scholar | OCTDL epiretinal membrane deep learning classification | 2023–2026 | \<ước tính\> | Gộp chọn cùng các truy vấn khác |
| Tổng hợp sau loại trùng | Bộ tài liệu trọng tâm phân tích tại A2 | 2024–2025 | Không cộng ba số trên | 2 bài trọng tâm đã xác minh (+ bổ sung \<8 bài\>) |

**A2. Ma trận y văn**

| Bài (tác giả, tên bài) | DOI / link | Dataset (n, nguồn) | Phương pháp | Kết quả chính | Kiểm định ngoài? | Hạn chế chính |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Ayhan et al. (2024) – Interpretable detection of epiretinal membrane from OCT with deep neural networks | 10.1038/s41598-024-57798-1 | Tübingen OCT (11.061 ảnh) | Mạng học sâu phát hiện ERM (evidence map) | ROC-AUC 0,9039; Acc 89,33% | \<Kiểm tra PDF gốc\> | Khác thiết bị và quy mô so với OCTDL. |
| Mensah et al. (2025) – Clinically Interpretable Deep Learning via Sparse BagNets for Epiretinal Membrane and Related Pathology Detection | 10.1101/2025.06.05.25329045 | Tübingen & OCTDL (2.064 ảnh, 7 lớp) | SparseBagNet (patch \+ Conv 1×1 \+ SAP \+ L1) | OCTDL: ROC-AUC 0,890; Acc 89,03% | Có (chéo OCTDL) | Bản preprint medRxiv; cần tối ưu độ nhạy. |

**A3. Research gaps**

| Mã | Khoảng trống (1–2 câu) | Bằng chứng (\# trong A2) | Dự án nhóm giải quyết như thế nào |
| :---- | :---- | :---- | :---- |
| G1 | Chưa tập trung đầy đủ vào phân loại nhị phân ERM / Không ERM chuyên biệt trên tập lệch lớp như OCTDL. | Ayhan 2024, Mensah 2025 | Định nghĩa bài toán nhị phân {0: Không ERM, 1: ERM} trên OCTDL (2.064 ảnh, 155 ERM). |
| G2 | Mất cân bằng dữ liệu (\~1:9) khiến ngưỡng mặc định p \= 0,50 bỏ sót nhiều ca ERM (FN cao, Sensitivity thấp). | Baseline tr. 36–39 | Áp dụng Class Weighting \[1.0, 9.1\] và tối ưu ngưỡng Youden's Index (p \= 0,25), kéo Sensitivity từ 54,84% lên 96,77%. |
| G3 | Nhiều mô hình CNN hộp đen khó giải thích vùng tổn thương trên ảnh OCT cho bác sĩ nhãn khoa. | Ayhan 2024, Mensah 2025 | Dùng SparseBagNet33 (patch 33×33, Conv 1×1, SAP, sparsity L1) xuất Class Evidence Map 48×48×2 nội tại. |

**A4. Thẩm định một bài trọng tâm bằng PROBAST+AI**

Bài chọn: Mensah et al. (2025), DOI: 10.1101/2025.06.05.25329045 — nền tảng trực tiếp của kiến trúc SparseBagNet33.

| Miền | Nguy cơ sai lệch | Căn cứ từ nghiên cứu |
| :---- | :---- | :---- |
| Người tham gia và nguồn dữ liệu | Không rõ / Trung bình | Đánh giá trên Tübingen và OCTDL; cần kiểm tra tiêu chí loại trừ ảnh kém chất lượng. |
| Biến dự báo | Thấp | Đầu vào là ảnh OCT B-scan chuẩn hóa, không dùng biến lâm sàng hậu biến cố. |
| Kết cục | Thấp | Nhãn bệnh lý võng mạc rõ ràng từ bộ dữ liệu chuyên khoa. |
| Phân tích | Trung bình | Bản preprint medRxiv, cần đối chiếu thêm bootstrap 95% CI và quy trình chọn ngưỡng. |

**B. Kết quả và timeline**

**B1–B2. Kết quả hiện có & Ablation**

| Mô hình / Cấu hình | Tập đánh giá | ROC-AUC | Accuracy | Specificity | Sensitivity | Ma trận (TN/FP/FN/TP) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Baseline – SparseBagNet33 (p \= 0,50) | Test (n \= 314, 31 ERM) | 0,9785 | 95,22% | 99,65% | 54,84% | 282 / 1 / 14 / 17 |
| Cải tiến – Class Weight \[1.0, 9.1\] \+ Youden p \= 0,25 | Test (n \= 314, 31 ERM) | 0,9839 | 89,49% | 88,69% | 96,77% | 251 / 32 / 1 / 30 |

**B3. Đối chiếu với y văn**

| Chỉ số đánh giá | Baseline (nhóm) | Cải tiến (nhóm) | Bài gốc (Ayhan 2024 / Mensah 2025\) |
| :---- | :---- | :---- | :---- |
| ROC-AUC | 0,9785 | 0,9839 | 0,9039 (Tübingen) / 0,890 (OCTDL) |
| Accuracy | 95,22% | 89,49% | 91,24% (Slide tr. 38, 45\) |
| Specificity | 99,65% | 88,69% | 88,59% (Slide tr. 38, 45\) |
| Sensitivity (Recall) | 54,84% | 96,77% | 92,19% (Slide tr. 38, 45\) |

**B4–B5. Timeline & Rủi ro**

| Việc | Phụ trách | Mốc | Trạng thái \+ bằng chứng |
| :---- | :---- | :---- | :---- |
| Thu thập OCTDL, kiểm tra nhãn và chia tập 75/10/15 theo patient\_id | 20233741 | M2 (W6–W7) | Hoàn thành – OCTDL\_labels.csv |
| Huấn luyện SparseBagNet33 Baseline (p \= 0,50) | 20233741 | M3 (W9) | Hoàn thành – AUC 0,9785 |
| Cải tiến Class Weighting \[1.0, 9.1\] \+ Youden p \= 0,25 & Heatmap | 20233741 | M4 (W10–W11) | Hoàn thành – AUC 0,9839, Sens 96,77% |
| Tính bootstrap 95% CI, hoàn thiện repo & báo cáo KT3/Final | 20233741 | Final (W14–W15) | Đang hoàn thiện – Poster & DOCX |

**C. Tự đánh giá FAIR, TRIPOD+AI, PROBAST+AI**

| Mục | Đánh giá / Trạng thái | Bằng chứng |
| :---- | :---- | :---- |
| FAIR – Nguồn & phiên bản | OCTDL (2024), Optovue B-scan, 2.064 ảnh (\~380,1 MB). SHA-256: \<điền từ sha256sum\>. | Drive/hocmay/, OCTDL\_labels.csv |
| FAIR – Giấy phép & khử định danh | Công khai cho nghiên cứu; đã khử định danh, không commit ảnh gốc lên GitHub. | Nguồn phát hành OCTDL |
| TRIPOD+AI – Hướng dẫn báo cáo | Ưu tiên TRIPOD+AI vì phát triển mô hình dự đoán/phân loại ảnh y tế. | T0 \= lúc chụp OCT B-scan |
| PROBAST+AI – Tổng hợp | Người tham gia/Phân tích: Trung bình (1 nguồn OCTDL, thiếu 95% CI); Biến/Kết cục: Thấp. | StratifiedGroupKFold 75/10/15 |

**BÀI KIỂM TRA LẦN 3**

Topic slug: erm\_oct\_sparsebagnet \| Fork: \<URL fork hmyt-project\> \| Nhánh: gd6-evaluation-xai \| Commit: \<SHA\>

**0\. Nối Bài kiểm tra 1 và 2**

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
| :---- | :---- | :---- | :---- | :---- |
| Bài toán | KT1 | Phân loại nhị phân ERM / Không ERM | Đã hoàn thành trên 2.064 ảnh (155 ERM) | OCTDL\_labels.csv |
| Chỉ số chính | KT1 | Ưu tiên Sensitivity bên cạnh ROC-AUC | Youden p \= 0,25, FN giảm 14 → 1 | Slide final.pdf (tr. 36–45) |
| G1 – Khái quát hóa | KT2 A3 | Đánh giá trên tập bệnh nhân độc lập | Đạt nội bộ (Test 314 ảnh); chưa kiểm định ngoài | StratifiedGroupKFold |
| G2 – Giải thích | KT2 A3 | Bản đồ bằng chứng tổn thương trên ảnh OCT | Đã xuất Class Evidence Map 48×48×2 | Slide final.pdf (tr. 46–47) |
| G3 – Mất cân bằng | KT2 A3 | Xử lý lệch lớp ERM (\~1:9) | Class Weight \[1.0, 9.1\] \+ Youden p \= 0,25 | KT2 B1–B2 |
| G4 – Trùng bệnh nhân | KT1–KT2 | Mỗi patient\_id chỉ thuộc một tập | StratifiedGroupKFold 75/10/15 | OCTDL\_labels.csv |

**A. Pipeline end-to-end và tái lập**

| Bước | Tên công đoạn | Đầu vào | Đầu ra chính | Phụ trách |
| :---- | :---- | :---- | :---- | :---- |
| 1 | Thu thập & kiểm tra dữ liệu | OCTDL (Optovue B-scan) \+ CSV | 2.064 ảnh, 820 BN, 78 kích thước gốc | 20233741 |
| 2 | Chia tập chống rò rỉ | OCTDL\_labels.csv (patient\_id) | Train 1.530 / Val 220 / Test 314 (75/10/15) | 20233741 |
| 3 | Tiền xử lý & Augmentation | Ảnh OCT gốc | Resize 384×384; Train: xoay ±10°, dịch ±30px, zoom ±10%, sáng ±10%, lật \+ Mixup | 20233741 |
| 4 | Huấn luyện Baseline | Train (30.600 mẫu qua 20 epoch) | SparseBagNet33 (p \= 0,50): AUC 0,9785, Sens 54,84% | 20233741 |
| 5 | Cải tiến & chọn ngưỡng | Train \+ Val | Class Weight \[1.0, 9.1\] \+ Youden p \= 0,25 | 20233741 |
| 6 | Đánh giá Test & XAI | Test (314 ảnh, 31 ERM) | AUC 0,9839, Sens 96,77%, Evidence Map 48×48×2 | 20233741 |

**B. Review & Biomedical Reproducibility Checklist**

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
| :---- | :---- | :---- | :---- |
| Quyền truy cập & an toàn dữ liệu | Đạt | OCTDL công khai, không PII, không commit ảnh gốc | – |
| Chia theo bệnh nhân | Đạt | StratifiedGroupKFold 75/10/15 theo patient\_id | – |
| Tiền xử lý / Augmentation chỉ trên Train | Đạt | Resize 384×384; xoay ±10° chỉ trên Train | – |
| Đánh giá đa độ đo & KTC 95% | Chưa | Đã có ROC-AUC, Acc, Spec, Sens, CM | Bổ sung bootstrap 95% CI và Brier score |
| XAI & phân tích lỗi | Đạt | Heatmap 48×48×2, phân tích FN/FP | – |
| Checksum dữ liệu (SHA-256) | Chưa | OCTDL 2024 (\~380,1 MB) | Bổ sung mã SHA-256 trước khi chốt nộp |

**C. Quản lý dự án & D. Quản lý dữ liệu (DMP)**

| Mục | Nội dung |
| :---- | :---- |
| Loại dữ liệu & chuẩn hóa | OCTDL (2024), ảnh OCT B-scan máy Optovue, 2.064 ảnh (820 BN), chuẩn hóa 384×384 px; Y=1 (ERM: 155), Y=0 (Không ERM: 1.909). |
| Bảo tồn & chia sẻ | Lưu trữ nội bộ trên Drive/máy cá nhân; không tải ảnh gốc lên GitHub công khai; chỉ chia sẻ mã nguồn và thống kê tổng hợp. |
| Phụ trách | 20233741 thực hiện toàn bộ quy trình từ M2 (dữ liệu), M3 (Baseline), M4 (Cải tiến & XAI) đến Final. |

**E. Tổng hợp, tự thẩm định & PROBAST+AI lần 2**

| \# | Ba điểm yếu lớn nhất | Bằng chứng | Ảnh hưởng & hướng sửa |
| :---- | :---- | :---- | :---- |
| 1 | Chưa có kiểm định ngoài bộ OCTDL | Test chỉ gồm 314 ảnh Optovue | Cần bổ sung tập kiểm định đa trung tâm độc lập. |
| 2 | Cảnh báo giả (FP) tăng khi hạ ngưỡng | FP: 1 → 32 tại p \= 0,25 | Định vị vai trò hỗ trợ sàng lọc cho bác sĩ. |
| 3 | Chưa tính khoảng tin cậy 95% CI & Brier | Mới có ước lượng điểm | Chạy bootstrap 1.000 lần trên tập Test. |

**F. Khai báo dùng AI**

| Công cụ | Phạm vi hỗ trợ | Cách kiểm chứng |
| :---- | :---- | :---- |
| Gemini | Rà soát lỗi đường dẫn ảnh OCTDL\_labels.csv, hỗ trợ trình bày cấu trúc báo cáo KT1–KT3 và định dạng bảng biểu Word. | Đối chiếu trực tiếp số liệu với Slide final.pdf và OCTDL\_labels.csv; giữ placeholder \<...\> cho các SHA/URL chưa cung cấp. |

