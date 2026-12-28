**BÀI KIỂM TRA LẦN 2 – PHÁT HIỆN MÀNG TRƯỚC VÕNG MẠC (ERM) QUA ẢNH OCT**

Topic slug: erm\_oct\_sparsebagnet \| Fork: \<URL fork hmyt-project của nhóm\> \| Nhánh: gd5-proposed-model

**Thành viên và phân công:** Nguyễn Thị Thùy Dương – 20233741 (Phụ trách chính: thu thập dữ liệu OCTDL, tiền xử lý, chia tập chống rò rỉ bệnh nhân, huấn luyện SparseBagNet33 Baseline & Cải tiến, trực quan hóa Heatmap và viết báo cáo).

**GVHD:** TS. Hoàng Quang Huy

**A. Literature Review và research gaps**

**A1. Chiến lược tìm kiếm**

**Mục đích:** Tìm các nghiên cứu trả lời ba vấn đề: (1) ứng dụng học sâu trong phát hiện và phân loại màng trước võng mạc (ERM) trên ảnh OCT; (2) cách xử lý mất cân bằng dữ liệu và tối ưu ngưỡng để giảm bỏ sót ca bệnh (FN); (3) các kiến trúc học sâu có khả năng giải thích nội tại (interpretable/sparse evidence map) phục vụ hỗ trợ sàng lọc nhãn khoa.

**Nguồn và phạm vi:** Rà soát PubMed và Google Scholar (các nghiên cứu giai đoạn 2020–2026); đối chiếu DOI và toàn văn trên trang nhà xuất bản (Nature Scientific Reports, medRxiv, v.v.).

| Nguồn | Từ khóa / truy vấn rà soát | Khoảng năm / bộ lọc | Số kết quả | Số bài giữ lại |
| :---- | :---- | :---- | :---- | :---- |
| PubMed | (epiretinal membrane OR ERM) AND OCT AND (deep learning OR classification) | 2021–2026 | \<điền số kết quả\> | Gộp chọn cùng các truy vấn khác |
| PubMed | (SparseBagNet OR BagNet OR interpretable) AND OCT AND retinal | 2021–2026 | \<điền số kết quả\> | Gộp chọn cùng các truy vấn khác |
| Google Scholar | OCTDL epiretinal membrane deep learning classification | 2023–2026 | \<ước tính\> | Gộp chọn cùng các truy vấn khác |
| Tổng hợp sau loại trùng | Bộ tài liệu trọng tâm phân tích tại A2 | 2024–2025 | Không cộng ba số trên | 2 bài trọng tâm đã xác minh (+ bổ sung \<8 bài\>) |

**Tiêu chí chọn và loại:** Tiêu chí chọn: liên quan trực tiếp đến phát hiện ERM/bệnh võng mạc trên ảnh OCT, có công bố phương pháp, tập dữ liệu và chỉ số đánh giá (ROC-AUC, Sensitivity, Specificity, Accuracy). Tiêu chí loại: bài trùng lặp, không rõ cách chia tập/dữ liệu hoặc không truy cập được nội dung cần thiết.

**A2. Ma trận y văn**

| Bài (tác giả, tên bài) | DOI / link | Dataset (n, nguồn) | Phương pháp | Kết quả chính | Kiểm định ngoài? | Hạn chế chính |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Ayhan et al. (2024) – Interpretable detection of epiretinal membrane from OCT with deep neural networks | 10.1038/s41598-024-57798-1 (Sci. Rep., 14, 8484\) | Tübingen OCT (11.061 ảnh) | Mạng học sâu phát hiện ERM có khả năng giải thích (evidence map) | ROC-AUC 0,9039 (Tübingen); Accuracy 89,33% | \<Kiểm tra PDF gốc\> | Dữ liệu Tübingen khác thiết bị và quy mô so với OCTDL. |
| Mensah et al. (2025) – Clinically Interpretable Deep Learning via Sparse BagNets for Epiretinal Membrane and Related Pathology Detection | 10.1101/2025.06.05.25329045 (medRxiv) | Tübingen & OCTDL (2.064 ảnh, 7 lớp) | SparseBagNet (patch cục bộ \+ Conv 1×1 \+ SAP \+ sparsity loss L1) | OCTDL: ROC-AUC 0,890; Acc 89,03% (trích từ Slide tr. 25, 45\) | Có (đánh giá chéo OCTDL) | Bản preprint (medRxiv); cần tối ưu thêm độ nhạy trong bối cảnh dữ liệu lệch. |
| OCTDL Dataset (2024) – Kulyabin et al. | \<điền DOI bài gốc\> | Optovue B-scan (2.064 ảnh, 820 BN trong CSV, 7 lớp: 155 ERM) | Bộ dữ liệu chuẩn mở | Cung cấp nhãn chuẩn 7 bệnh lý võng mạc | Không áp dụng (bộ dữ liệu) | Mất cân bằng lớp mạnh (ERM chiếm \~7,5%); 78 kích thước ảnh gốc khác nhau. |
| \<Bài bổ sung \#4–\#10 nếu nhóm mở rộng đủ 10 bài\> | \<DOI\> | \<...\> | \<...\> | \<...\> | \<...\> | \<...\> |

**A3. Research gaps**

| Mã | Khoảng trống (1–2 câu) | Bằng chứng (\# trong A2) | Dự án nhóm giải quyết như thế nào |
| :---- | :---- | :---- | :---- |
| G1 | Chưa tập trung đầy đủ vào bài toán phân loại nhị phân ERM / Không ERM chuyên biệt trên tập dữ liệu mất cân bằng như OCTDL. | Ayhan 2024, Mensah 2025 | Định nghĩa bài toán nhị phân {0: Không ERM, 1: ERM} trên OCTDL (2.064 ảnh, 155 ERM). |
| G2 | Mất cân bằng dữ liệu (\~1:9) khiến ngưỡng mặc định p \= 0,50 bỏ sót nhiều ca ERM (FN cao, Sensitivity thấp). | Slide kết quả Baseline tr. 36–39 | Áp dụng Class Weighting \[1.0, 9.1\] và tối ưu ngưỡng Youden's Index (p \= 0,25), kéo Sensitivity từ 54,84% lên 96,77%. |
| G3 | Nhiều mô hình CNN hộp đen khó giải thích vùng tổn thương trên ảnh OCT cho bác sĩ nhãn khoa. | Ayhan 2024, Mensah 2025 | Dùng SparseBagNet33 (patch 33×33, Conv 1×1, SAP, sparsity L1) xuất Class Evidence Map 48×48×2 nội tại. |

**A4. Thẩm định một bài trọng tâm bằng PROBAST+AI**

**Nguồn:** Bài chọn: Mensah et al. (2025), DOI: 10.1101/2025.06.05.25329045 — nền tảng trực tiếp của kiến trúc SparseBagNet33 áp dụng trong đề tài.

| Miền | Nguy cơ sai lệch | Căn cứ từ nghiên cứu |
| :---- | :---- | :---- |
| Người tham gia và nguồn dữ liệu | Không rõ / Trung bình | Đánh giá trên Tübingen và OCTDL; cần kiểm tra kỹ tiêu chí loại trừ ảnh kém chất lượng và phân bố nhân khẩu học trong bài gốc. |
| Biến dự báo | Thấp | Đầu vào là ảnh OCT B-scan chuẩn hóa, không sử dụng biến lâm sàng hậu biến cố. |
| Kết cục | Thấp | Nhãn bệnh lý võng mạc rõ ràng từ bộ dữ liệu chuyên khoa. |
| Phân tích | Trung bình | Cần lưu ý đây là bản preprint medRxiv, cần đối chiếu thêm bootstrap 95% CI và quy trình chọn ngưỡng khi áp dụng lại trên OCTDL. |

**B. Kết quả và timeline**

**B1. Kết quả hiện có**

**Dữ liệu & tiền xử lý:** Bộ dữ liệu OCTDL (2024): 2.064 ảnh OCT B-scan (820 bệnh nhân duy nhất trong OCTDL\_labels.csv), 78 kích thước gốc chuẩn hóa về 384×384 px. Chia 75/10/15 theo patient\_id (StratifiedGroupKFold): Train 1.530 ảnh (ERM: 116, 54 BN), Val 220 ảnh (ERM: 8, 3 BN), Test 314 ảnh (ERM: 31, 14 BN). Augmentation chỉ trên Train: xoay ±10°, dịch ±30px, zoom ±10%, độ sáng ±10%, lật ngang/dọc \+ Mixup (20 epoch → 30.600 mẫu huấn luyện).

| Mô hình | Tập đánh giá | Metric chính (ROC-AUC, 95% CI) | Metric phụ (Accuracy, Spec, Sens) | Nguồn số liệu |
| :---- | :---- | :---- | :---- | :---- |
| Baseline – SparseBagNet33 (ngưỡng p \= 0,50) | Test (n \= 314: 283 Normal, 31 ERM) | ROC-AUC \= 0,9785 (95% CI: chưa tính) | Acc \= 95,22%; Spec \= 99,65%; Sens \= 54,84% (TP=17, FN=14, FP=1, TN=282) | Slide final.pdf (tr. 36–38) |
| Cải tiến – SparseBagNet33 (Class Weight \[1.0, 9.1\] \+ Youden p \= 0,25) | Test (n \= 314: 283 Normal, 31 ERM) | ROC-AUC \= 0,9839 (95% CI: chưa tính) | Acc \= 89,49%; Spec \= 88,69%; Sens \= 96,77% (TP=30, FN=1, FP=32, TN=251) | Slide final.pdf (tr. 43–45) |

**B2. Ablation (Mốc 3\)**

| Cấu hình | ROC-AUC | Accuracy | Specificity | Sensitivity (Recall) | Chênh lệch FN so với Baseline |
| :---- | :---- | :---- | :---- | :---- | :---- |
| Baseline (p \= 0,50) | 0,9785 | 95,22% | 99,65% | 54,84% | Mốc đối chiếu (FN \= 14\) |
| \+ Class Weight \[1.0, 9.1\] \+ Youden (p \= 0,25) | 0,9839 | 89,49% | 88,69% | 96,77% | Giảm 13 ca bỏ sót (FN: 14 → 1\) |

**B3. Đối chiếu với y văn**

| Chỉ số đánh giá | Mô hình Baseline (nhóm) | Mô hình Cải tiến (nhóm) | Bài gốc (Ayhan 2024 / Mensah 2025\) |
| :---- | :---- | :---- | :---- |
| ROC-AUC | 0,9785 | 0,9839 | 0,9039 (Tübingen) / 0,890 (OCTDL) |
| Accuracy | 95,22% | 89,49% | 91,24% (Slide tr. 38, 45\) |
| Specificity | 99,65% | 88,69% | 88,59% (Slide tr. 38, 45\) |
| Sensitivity (Recall) | 54,84% | 96,77% | 92,19% (Slide tr. 38, 45\) |

Lưu ý: Khi so sánh với bài gốc cần tính đến sự khác biệt về quy mô tập dữ liệu, tỷ lệ mất cân bằng lớp và thiết bị chụp ảnh OCT (Optovue OCTDL so với Tübingen).

**B4. Timeline đến khi hoàn thành**

| Việc | Phụ trách | Mốc | Ngày dự kiến | Trạng thái \+ bằng chứng |
| :---- | :---- | :---- | :---- | :---- |
| Thu thập OCTDL, kiểm tra nhãn và chia tập 75/10/15 theo patient\_id | 20233741 | M2 (W6–W7) | \<điền ngày\> | Hoàn thành – OCTDL\_labels.csv, Slide tr. 26–29 |
| Huấn luyện SparseBagNet33 Baseline (p \= 0,50) | 20233741 | M3 (W9) | \<điền ngày\> | Hoàn thành – AUC 0,9785, Slide tr. 36–38 |
| Cải tiến Class Weighting \[1.0, 9.1\] \+ Youden p \= 0,25 & Heatmap | 20233741 | M4 (W10–W11) | \<điền ngày\> | Hoàn thành – AUC 0,9839, Sens 96,77%, Slide tr. 42–47 |
| Tính bootstrap 95% CI, hoàn thiện repo & báo cáo KT3/Final | 20233741 | Final (W14–W15) | \<điền ngày\> | Đang hoàn thiện – Poster & DOCX |

**B5. Rủi ro / đang vướng / câu hỏi cho GV**

* Màng ERM giai đoạn sớm mỏng, dễ nhầm với nhiễu cấu trúc khi tăng độ nhạy.  
* Khi hạ ngưỡng xuống p \= 0,25, False Positive tăng từ 1 → 32 ca (cần đánh giá vai trò sàng lọc hỗ trợ bác sĩ).  
* Chưa có tập kiểm định độc lập ngoài bộ OCTDL (Optovue) và chưa tính khoảng tin cậy 95% CI bootstrap.

**C. Tự đánh giá FAIR, TRIPOD+AI, PROBAST+AI**

**C1. FAIR – dữ liệu**

| Mục | Trả lời | Bằng chứng |
| :---- | :---- | :---- |
| Nguồn, phiên bản, ngày tải; checksum | OCTDL (2024), Optovue B-scan, 2.064 ảnh (nén \~380,1 MB) \+ OCTDL\_labels.csv. Mã SHA-256: \<điền từ sha256sum\>. | Drive/hocmay/, OCTDL\_labels.csv |
| Giấy phép / DUA | Bộ dữ liệu công khai phục vụ nghiên cứu học thuật; không commit ảnh gốc lên GitHub công khai. | Nguồn phát hành OCTDL |
| Datasheet | Đã mô tả đầy đủ 7 lớp, 78 kích thước ảnh gốc, 820 BN và quy trình chia 75/10/15. | Slide final.pdf (tr. 26–33) |
| Không có định danh bệnh nhân | Đã khử định danh; patient\_id chỉ dùng nội bộ để nhóm và chống rò rỉ. | OCTDL\_labels.csv |

**C2. Hướng dẫn báo cáo**

* **Câu hỏi nghiên cứu:** Mô hình SparseBagNet33 có phát hiện chính xác màng trước võng mạc (ERM) trên ảnh OCT mất cân bằng, hạn chế bỏ sót ca bệnh (FN) và giải thích được vùng tổn thương hay không?  
* **Hướng dẫn báo cáo:** Ưu tiên TRIPOD+AI vì đề tài phát triển và đánh giá mô hình học sâu dự đoán/phân loại ảnh y tế.  
* **Kết cục, nhãn, T0:** T0 là thời điểm chụp ảnh OCT B-scan lần đầu. Đầu vào tại T0 chỉ gồm ảnh OCT B-scan (384×384); nhãn Y \= 1 nếu ERM, Y \= 0 nếu Không ERM.

**C3. PROBAST+AI – tự thẩm định**

| Miền | Nguy cơ sai lệch | Căn cứ trong repo | Việc sẽ làm để giảm nguy cơ |
| :---- | :---- | :---- | :---- |
| Người tham gia / nguồn dữ liệu | Trung bình | Một bộ dữ liệu OCTDL (Optovue), chưa kiểm định ngoài. | Nêu rõ phạm vi áp dụng; định hướng kiểm định đa trung tâm. |
| Biến dự báo | Thấp | Ảnh chuẩn hóa 384×384; augmentation (±10°) chỉ áp dụng trên Train. | Lưu cố định tham số tiền xử lý và seed. |
| Kết cục | Thấp | Nhãn ERM rõ ràng từ OCTDL\_labels.csv. | Giữ nguyên quy tắc gán nhãn nhị phân. |
| Phân tích | Trung bình | Đã có StratifiedGroupKFold, Class Weight \[1.0, 9.1\] và Youden p \= 0,25; thiếu 95% CI. | Bổ sung bootstrap 95% CI và calibration. |

**C4. Bảng kiểm nhanh**

| Mục | Đạt / Chưa | Bằng chứng |
| :---- | :---- | :---- |
| Datasheet | Đạt | Slide final.pdf tr. 26–33 |
| Phiên bản \+ checksum dữ liệu | Chưa | OCTDL 2024; cần bổ sung SHA-256 |
| Không định danh; căn cứ được phép dùng | Đạt | OCTDL công khai, không PII |
| Chọn đúng hướng dẫn (TRIPOD+AI) | Đạt | Mục C2 |
| Định nghĩa kết cục, nhãn, T0 | Đạt | Mục C2 |
| Chia theo bệnh nhân; fit tiền xử lý chỉ Train | Đạt | StratifiedGroupKFold 75/10/15 theo patient\_id |
| Mô hình mốc (Baseline SparseBagNet33) | Đạt | ROC-AUC 0,9785; Sens 54,84% |
| AUC \+ calibration \+ Brier \+ 95% CI | Chưa | Đã có AUC, Acc, Sens, Spec; thiếu Brier & 95% CI |
| Cỡ mẫu và giới hạn áp dụng | Đạt | 2.064 ảnh (314 Test, 31 ERM); đã nêu hạn chế |

**D. Khai báo dùng AI**

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
| :---- | :---- | :---- |
| Gemini | Rà soát lỗi đường dẫn ảnh OCTDL\_labels.csv, hỗ trợ trình bày bảng biểu KT2, KT3 và Poster từ slide. | Đối chiếu trực tiếp mọi số liệu với Slide final.pdf và file CSV gốc; giữ placeholder \<...\> cho các SHA/CLI chưa cung cấp. |

