**BÀI KIỂM TRA LẦN 3 – PHÁT HIỆN MÀNG TRƯỚC VÕNG MẠC (ERM) QUA ẢNH OCT**

Topic slug: erm\_oct\_sparsebagnet \| Fork: \<URL fork hmyt-project\> \| Nhánh: gd6-evaluation-xai \| Commit: \<SHA\>

**Thành viên thực hiện:** Nguyễn Thị Thùy Dương – 20233741 (Phụ trách chính: dữ liệu OCTDL, tiền xử lý, chia tập theo patient\_id, huấn luyện SparseBagNet33 Baseline & Cải tiến, trực quan hóa Heatmap và báo cáo).

**GVHD:** TS. Hoàng Quang Huy

**Kết quả chính:** Phát hiện nhị phân màng trước võng mạc (ERM / Không ERM) trên bộ dữ liệu OCTDL (2.064 ảnh OCT B-scan, 820 bệnh nhân). Ở cấu hình cải tiến (Class Weight \[1.0, 9.1\] \+ ngưỡng Youden p \= 0,25), mô hình SparseBagNet33 đạt ROC-AUC \= 0,9839 trên tập Test (n \= 314, 31 ERM), phát hiện 30/31 ca bệnh (Sensitivity \= 96,77%, giảm FN từ 14 xuống 1 so với Baseline p \= 0,50). Specificity đạt 88,69% (32 FP), Accuracy \= 89,49%. Kết quả chứng minh tính khả thi trong hỗ trợ sàng lọc nhưng cần lưu ý tỷ lệ cảnh báo giả khi áp dụng thực tế.

**0\. Nối Bài kiểm tra 1 và 2**

**0.1. Truy vết cam kết**

| Cam kết | Nguồn | Nội dung đã cam kết | Hiện trạng | Bằng chứng |
| :---- | :---- | :---- | :---- | :---- |
| Bài toán | KT1 | Phân loại nhị phân ảnh OCT B-scan: 1 (ERM) vs 0 (Không ERM) | Đã hoàn thành trên 2.064 ảnh (155 ERM) bộ OCTDL | OCTDL\_labels.csv, KT1, KT2 |
| Chỉ số chính | KT1 | Ưu tiên Sensitivity (giảm bỏ sót ca bệnh FN) bên cạnh ROC-AUC | Đã tối ưu ngưỡng Youden p \= 0,25, FN giảm 14 → 1 | Slide final.pdf (tr. 36–45) |
| G1 – Khái quát hóa | KT2 A3 | Đánh giá trên tập bệnh nhân độc lập và nêu phạm vi áp dụng | Đạt đánh giá nội bộ (Test 314 ảnh, 14 BN ERM); chưa có kiểm định ngoài | StratifiedGroupKFold |
| G2 – Giải thích | KT2 A3 | Cung cấp bản đồ bằng chứng tổn thương trên ảnh OCT | Đã xuất Class Evidence Map 48×48×2 nội tại từ SparseBagNet33 | Slide final.pdf (tr. 46–47) |
| G3 – Mất cân bằng | KT2 A3 | Xử lý tỷ lệ lệch ERM (\~1:9) và chọn ngưỡng trên Validation | Đã áp dụng Class Weight \[1.0, 9.1\] và Youden p \= 0,25 | KT2 B1–B2 |
| G4 – Trùng bệnh nhân | KT1–KT2 | Mỗi patient\_id chỉ thuộc một tập Train/Val/Test | Đã kiểm soát bằng StratifiedGroupKFold 75/10/15 | OCTDL\_labels.csv |
| Baseline | KT1–KT2 | Huấn luyện mô hình mốc SparseBagNet33 (p \= 0,50) | Hoàn thành: ROC-AUC \= 0,9785, Acc \= 95,22%, Sens \= 54,84% | KT2 B1 |

**0.2. Sổ thay đổi và đính chính**

| \# | Thay đổi hoặc đính chính | So với | Lý do | Bằng chứng |
| :---- | :---- | :---- | :---- | :---- |
| 1 | Chuyển từ phân loại 7 lớp sang nhị phân ERM / Không ERM | Y văn gốc | Tập trung chuyên biệt vào phát hiện màng trước võng mạc | KT1–KT2 |
| 2 | Bổ sung Class Weight \[1.0, 9.1\] và hạ ngưỡng từ 0,50 xuống 0,25 | Baseline | Khắc phục FN cao (14 ca bỏ sót) do dữ liệu lệch | Slide tr. 42–45 |
| 3 | Chuẩn hóa góc xoay augmentation cố định ±10° | Tiền xử lý | Bảo toàn cấu trúc võng mạc trên ảnh OCT B-scan | KT1, KT2 B1 |

**A. Pipeline end-to-end và tái lập**

**A1. Bản đồ pipeline**

| Bước | Tên công đoạn | Đầu vào | Đầu ra chính | Phụ trách |
| :---- | :---- | :---- | :---- | :---- |
| 1 | Thu thập & kiểm tra dữ liệu | OCTDL (Optovue B-scan) \+ OCTDL\_labels.csv | 2.064 ảnh, 820 BN, 78 kích thước gốc | 20233741 |
| 2 | Chia tập chống rò rỉ | OCTDL\_labels.csv (patient\_id) | Train 1.530 / Val 220 / Test 314 (75/10/15) | 20233741 |
| 3 | Tiền xử lý & Augmentation | Ảnh OCT gốc | Resize 384×384; Train: xoay ±10°, dịch ±30px, zoom ±10%, độ sáng ±10%, lật \+ Mixup | 20233741 |
| 4 | Huấn luyện Baseline | Train (30.600 mẫu qua 20 epoch) | SparseBagNet33 (p \= 0,50): AUC 0,9785, Sens 54,84% | 20233741 |
| 5 | Cải tiến & chọn ngưỡng | Train \+ Val | Class Weight \[1.0, 9.1\] \+ Youden p \= 0,25 | 20233741 |
| 6 | Đánh giá Test & XAI | Test (314 ảnh, 31 ERM) | AUC 0,9839, Sens 96,77%, Evidence Map 48×48×2 | 20233741 |

**A2. Điểm kiểm soát chống rò rỉ**

| Bước phụ thuộc dữ liệu | Quy tắc thực thi | Trạng thái |
| :---- | :---- | :---- |
| Chia tập (Train/Val/Test) | StratifiedGroupKFold theo patient\_id (không có bệnh nhân trùng giữa 3 tập) | Đạt |
| Augmentation & Mixup | Chỉ áp dụng trên tập Train (xoay ±10°, dịch ±30px, zoom ±10%, độ sáng ±10%, lật) | Đạt |
| Chọn ngưỡng phân loại | Tối ưu Youden's Index (p \= 0,25) trên tập Validation, khóa trước khi đánh giá Test | Đạt |

**A3. Tái lập từ clone sạch**

| Chỉ số Test (n \= 314, 31 ERM) | Baseline (p \= 0,50) | Cải tiến (Class Weight \+ p \= 0,25) | Chênh lệch |
| :---- | :---- | :---- | :---- |
| ROC-AUC | 0,9785 | 0,9839 | \+0,0054 |
| Accuracy | 95,22% | 89,49% | \-5,73% |
| Specificity | 99,65% | 88,69% | \-10,96% |
| Sensitivity (Recall) | 54,84% | 96,77% | \+41,93% |
| Ma trận nhầm lẫn (TN / FP / FN / TP) | 282 / 1 / 14 / 17 | 251 / 32 / 1 / 30 | FN giảm 13 ca (14 → 1\) |

**B. Review**

**B1–B2. Review tự động & xử lý phát hiện**

| Mã kiểm tra | Nội dung kiểm tra | Trạng thái | Ghi chú / Hành động |
| :---- | :---- | :---- | :---- |
| M1.LIT\_MATRIX | Ma trận y văn và đối chiếu DOI | Cần bổ sung | Đã xác minh 2 bài trọng tâm (Ayhan 2024, Mensah 2025); bổ sung đủ 10 bài nếu yêu cầu |
| M2.ZERO\_LEAKAGE | Chia tập theo patient\_id, không trùng BN | Đạt | StratifiedGroupKFold 75/10/15 |
| M3.ABLATION | So sánh Baseline vs Cải tiến | Đạt | Class Weight \[1.0, 9.1\] \+ Youden p \= 0,25 kéo Sensitivity lên 96,77% |
| M4.XAI | Giải thích mô hình nội tại | Đạt | Xuất Class Evidence Map 48×48×2 từ SparseBagNet33 |
| F.CI\_CALIBRATION | Khoảng tin cậy 95% CI & Brier score | Chưa | Cần chạy bootstrap 95% CI trên tập Test |

**B4. Biomedical Reproducibility Checklist**

| Mục | Đạt / Chưa | Bằng chứng | Kế hoạch nếu Chưa |
| :---- | :---- | :---- | :---- |
| Quyền truy cập & an toàn dữ liệu | Đạt | OCTDL công khai, không PII, không commit ảnh gốc lên GitHub | – |
| Chia theo bệnh nhân | Đạt | StratifiedGroupKFold 75/10/15 theo patient\_id | – |
| Tiền xử lý / Augmentation chỉ trên Train | Đạt | Resize 384×384; xoay ±10° chỉ trên Train | – |
| Đánh giá đa độ đo & KTC 95% | Chưa | Đã có ROC-AUC, Acc, Spec, Sens, CM | Bổ sung bootstrap 95% CI và Brier score |
| XAI & phân tích lỗi | Đạt | Heatmap 48×48×2, phân tích FN/FP | – |
| Checksum dữ liệu (SHA-256) | Chưa | OCTDL 2024 (\~380,1 MB) | Bổ sung mã SHA-256 trước khi chốt nộp |

**C. Quản lý dự án**

| Giai đoạn / Việc | Phụ trách | Mốc | Trạng thái | Bằng chứng |
| :---- | :---- | :---- | :---- | :---- |
| Thu thập OCTDL, chia tập 75/10/15 theo patient\_id | 20233741 | M2 | Hoàn thành | OCTDL\_labels.csv |
| Huấn luyện SparseBagNet33 Baseline (p \= 0,50) | 20233741 | M3 | Hoàn thành | AUC 0,9785, Sens 54,84% |
| Cải tiến Class Weighting \[1.0, 9.1\] \+ Youden p \= 0,25 & Heatmap | 20233741 | M4 | Hoàn thành | AUC 0,9839, Sens 96,77% |
| Bổ sung SHA-256, 95% CI & chốt báo cáo Final | 20233741 | Final | Đang hoàn thiện | DOCX, Poster, Repo |

**D. Quản lý dữ liệu nghiên cứu**

**D1–D2. Vòng đời dữ liệu & DMP rút gọn**

| Mục | Nội dung |
| :---- | :---- |
| Loại dữ liệu | OCTDL (2024), ảnh OCT B-scan máy Optovue, 2.064 ảnh (820 bệnh nhân duy nhất trong CSV), đã khử định danh. |
| Cấu trúc & chuẩn hóa | Resize 384×384 px từ 78 kích thước gốc; nhãn nhị phân Y=1 (ERM: 155 ảnh), Y=0 (Không ERM: 1.909 ảnh). |
| Chia tập | Train: 1.530 ảnh (116 ERM, 54 BN) \| Val: 220 ảnh (8 ERM, 3 BN) \| Test: 314 ảnh (31 ERM, 14 BN). |
| Bảo tồn & chia sẻ | Lưu trữ nội bộ trên Drive/máy cá nhân; không tải ảnh gốc lên GitHub công khai; chỉ chia sẻ mã nguồn và thống kê tổng hợp. |

**D3. Từ điển dữ liệu rút gọn**

| Tên trường | Định nghĩa | Kiểu / Miền giá trị | Có tại T0? |
| :---- | :---- | :---- | :---- |
| image (OCT B-scan) | Ảnh cắt lớp quang học võng mạc | Ảnh RGB/Grayscale chuẩn hóa 384×384 px | Có |
| patient\_id | Mã bệnh nhân dùng để gom nhóm chống rò rỉ | Số/Chuỗi (820 BN duy nhất) | Chỉ dùng nội bộ |
| label (ERM) | Nhãn nhị phân mục tiêu | 0: Không ERM (1.909) \| 1: ERM (155) | Nhãn mục tiêu |

**E. Tổng hợp và tự thẩm định**

**E1. Chuỗi lập luận**

| Câu hỏi | Phương pháp | Kết quả Test (n \= 314, 31 ERM) | Hạn chế |
| :---- | :---- | :---- | :---- |
| Phát hiện được bao nhiêu ca ERM? | SparseBagNet33 \+ Class Weight \[1.0, 9.1\] \+ Youden p \= 0,25 | Sensitivity \= 96,77% (30/31 ca, FN \= 1\) | Cần kiểm định thêm ở cơ sở khác |
| Tỷ lệ cảnh báo đúng và sai? | Đánh giá ma trận nhầm lẫn tại p \= 0,25 | Specificity \= 88,69% (32 FP, 251 TN), Acc \= 89,49% | Tăng FP so với Baseline (1 → 32\) |
| Khả năng xếp hạng và giải thích? | ROC-AUC & Class Evidence Map 48×48×2 | ROC-AUC \= 0,9839 (so với Baseline 0,9785) | Chưa tính 95% CI bootstrap |

**E2. PROBAST+AI lần 2**

| Miền | Nguy cơ sai lệch | Lý do đánh giá | Hướng khắc phục |
| :---- | :---- | :---- | :---- |
| Người tham gia & nguồn | Trung bình | Một bộ dữ liệu OCTDL (Optovue), chưa kiểm định ngoài | Kiểm định đa trung tâm ở nghiên cứu tiếp theo |
| Biến dự báo | Thấp | Ảnh 384×384 chuẩn hóa; augmentation ±10° chỉ trên Train | Cố định tham số và seed |
| Kết cục | Thấp | Nhãn ERM rõ ràng từ bộ dữ liệu chuẩn | Giữ nguyên quy tắc nhị phân |
| Phân tích | Trung bình | Đã chống rò rỉ BN và tối ưu ngưỡng trên Val; thiếu 95% CI | Bổ sung bootstrap 95% CI và Brier score |

**E3. Ba điểm yếu lớn nhất**

| \# | Điểm yếu | Bằng chứng | Ảnh hưởng | Hướng sửa |
| :---- | :---- | :---- | :---- | :---- |
| 1 | Chưa có kiểm định ngoài bộ OCTDL | Test chỉ gồm 314 ảnh Optovue | Chưa đảm bảo khái quát hóa sang máy khác | Bổ sung tập kiểm định độc lập |
| 2 | Cảnh báo giả (FP) tăng khi hạ ngưỡng | FP: 1 → 32 tại p \= 0,25 | Tăng khối lượng rà soát cho bác sĩ | Định vị vai trò hỗ trợ sàng lọc |
| 3 | Chưa tính khoảng tin cậy 95% CI & Brier | Báo cáo mới có ước lượng điểm | Chưa lượng hóa đầy đủ độ bất định | Chạy bootstrap 1.000 lần trên Test |

**F. Khai báo dùng AI**

| Công cụ | Phạm vi hỗ trợ | Cách kiểm chứng |
| :---- | :---- | :---- |
| Gemini | Rà soát lỗi đường dẫn ảnh OCTDL\_labels.csv, hỗ trợ trình bày cấu trúc báo cáo KT1–KT3 và định dạng bảng biểu Word. | Đối chiếu trực tiếp số liệu với Slide final.pdf và OCTDL\_labels.csv; giữ placeholder \<...\> cho các SHA/URL chưa cung cấp. |

