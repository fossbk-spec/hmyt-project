# **Bài kiểm tra lần 2 — nhom06 — xo_gan_mri**

- **Fork:** https://github.com/nguyenthuylinh0903m-lang/hmyt-project · **Nhánh:** gd5-proposed-model · **PR:** https://github.com/fossbk-spec/hmyt-project/pull/25
- **Đề tài:** Ứng dụng học sâu trong phân vùng và phân loại xơ gan bằng ảnh MRI
- **Thành viên (MSSV) và vai trò:**
  - 20233772: đồng thực hiện; xử lý dữ liệu, huấn luyện và đánh giá U-Net, xây dựng mô hình phân loại, hoàn thiện báo cáo.
  - 20233735: đồng thực hiện; tổng quan y văn, xử lý dữ liệu, đánh giá mô hình, hoàn thiện báo cáo.

## **A. Literature Review và research gaps**

### **A1. Chiến lược tìm kiếm**

| Nguồn | Từ khóa / truy vấn | Khoảng năm | Số kết quả | Số bài giữ lại |
|---|---|---|---|---|
| PubMed | `("liver segmentation") AND ("U-Net") AND ("MRI")` | 2018–2026 | 24.600 | 6 |
| Google Scholar | `CirrMRI600+ liver cirrhosis T2-weighted classification` | 2022–2026 | 12 | 6 |
| arXiv | `liver cirrhosis stage MRI deep learning` | 2022–2026 | 17.000 | 7 |

Ngày tìm kiếm: 15/10/2026. Sau khi loại bài trùng giữa các nguồn, ma trận A2 giữ 11 bài.

**Tiêu chí chọn / loại bài:**
- Chọn: nghiên cứu dùng MRI để phát hiện hoặc phân giai đoạn xơ gan / xơ hóa gan, hoặc phân vùng gan trên MRI bằng học sâu; ưu tiên chuỗi xung T2W hoặc bộ dữ liệu CirrMRI600+; ưu tiên bài có Dice/IoU (phân vùng) hoặc Accuracy, Sensitivity, Specificity, AUC (phân loại); ưu tiên 3–5 năm gần nhất, giữ một số bài nền tảng.
- Loại: chỉ dùng siêu âm, CT hoặc xét nghiệm huyết thanh; không có số liệu hiệu năng để đối chiếu; bản trùng lặp.

### **A2. Ma trận y văn (11 bài)**

| # | Bài (tác giả, năm) | DOI / link | Dataset (n, nguồn) | Phương pháp | Kết quả chính (metric, giá trị) | Kiểm định ngoài? | Hạn chế chính |
|-|-|-|-|-|-|-|-|
| 1 | Raju & Ma, 2026, CirrGuide: A Deep Cascaded Framework for Liver Cirrhosis Segmentation and Severity Classification from T2-Weighted MRI. Workshop MLMI 2026, tổ chức cùng MICCAI 2026 | https://arxiv.org/abs/2609.14010 | CirrMRI600+, tập T2W 2D chia sẵn: 318 bệnh nhân xơ gan, chia 256/31/31 bệnh nhân (5.428 / 674 / 664 lát); nhãn mask gan và mức độ nhẹ/vừa/nặng | Hai giai đoạn: (1) ResNet50 encoder + Attention U-Net decoder cho ra mask mềm; (2) ResNet50 phân loại, kết hợp đặc trưng toàn cục (GAP, F3–F5) và đặc trưng vùng dẫn đường bằng mask (Mask-Guided Attention Pooling, F4–F5), qua MLP, 3 lớp | Phân vùng: Dice 0,8983; mIoU 0,8414. Phân loại theo lát: Acc 0,6958; macro F1 0,6155; QWK 0,7758; MAE 0,3102; F1 từng lớp: nhẹ 0,8608, nặng 0,6877, vừa 0,2979. Theo bệnh nhân (31 BN): Acc 0,7097; macro F1 0,5859 | Không (đánh giá trên tập test chính thức của cùng bộ dữ liệu) | Tập test chỉ 31 bệnh nhân, lớp vừa chỉ 6 bệnh nhân; không có nhóm khỏe; chưa thử mask dự đoán có nhiễu; xử lý 2D từng lát, chưa dùng quan hệ giữa các lát; nhãn mức độ dựa trên đánh giá hình ảnh |
| 2 | Gupta et al., 2025 (online), Abdominal Radiology 2026;51(4), Advanced liver fibrosis detection using a two-stage deep learning approach on standard T2-weighted MRI | https://doi.org/10.1007/s00261-025-05160-y | CirrMRI600+ (n = 374: 318 bệnh nhân xơ gan, 56 người khỏe mạnh) và dữ liệu nội bộ (n = 187 bệnh nhân mắc bệnh gan mạn tính) | Hai giai đoạn: nnU-Net phân vùng gan + Masked Attention ResNet phân loại xơ hóa tiến triển (METAVIR ≥ F3) | Dice 0,960 ± 0,009; IoU 0,923 ± 0,016; AUC 0,811; Acc 0,783; Sens 0,778; Spec 0,800 (tập kiểm tra n = 23) | Không (có tập kiểm tra độc lập nội bộ n = 23, chưa chứng minh kiểm định ngoài trung tâm) | Tập kiểm tra nhỏ; hiệu suất phân loại phụ thuộc chất lượng phân đoạn gan; chưa đánh giá trên nhiều trung tâm độc lập |
| 3 | Nowak et al., 2021, Detection of liver cirrhosis in standard T2-weighted MRI using deep transfer learning, European Radiology | https://doi.org/10.1007/s00330-021-07858-1 | 713 bệnh nhân tại một bệnh viện (553 xơ gan, 160 nhóm chứng); MRI T2W, một lát tại mức thùy đuôi | U-Net với encoder ResNet34 phân vùng gan + ResNet50 phân loại xơ gan | Dice > 0,98; Acc test = 0,96 khi có phân vùng và 0,95 khi không phân vùng; Sens = 1,00; Spec = 0,83 | Không (chia train/validation/test nội bộ 70/15/15) | Nghiên cứu một trung tâm; dùng một lát MRI chọn thủ công; chỉ phát hiện xơ gan, chưa phân loại các mức độ |
| 4 | Jha et al., 2025, Large Scale MRI Collection and Segmentation of Cirrhotic Liver (CirrMRI600+), Scientific Data | https://doi.org/10.1038/s41597-025-05201-7 | CirrMRI600+: 628 scan MRI từ 339 bệnh nhân (310 T1W, 318 T2W), gần 40.000 lát có nhãn phân vùng gan | Benchmark 11 mô hình phân vùng 3D và 6 mô hình 2D; gồm nnUNet, Attention U-Net, nnFormer, nnSynergyNet3D, MedSegDiff... | T2W 3D: nnSynergyNet3D đạt Dice 0,8651; T1W 3D: Dice 0,8789; T2W 2D: MedSegDiff đạt Dice 0,7667 | Có (kiểm định chéo tập LiTS, nhưng khác phương thức ảnh: CT) | Chỉ phân vùng gan, chưa có mô hình phân loại; dữ liệu một trung tâm; nhãn phân vùng có thể chưa chính xác hoàn toàn |
| 5 | Zeng et al., 2025, Liver Cirrhosis Stage Estimation from MRI with Deep Learning, arXiv:2502.18225 | https://arxiv.org/abs/2502.18225 | CirrMRI600+: 628 scan MRI từ 339 bệnh nhân (310 T1W, 318 T2W) | Deep learning đa chuỗi MRI, học đặc trưng đa tỷ lệ và attention đặc thù cho từng chuỗi; phân loại 3 giai đoạn (nhẹ, vừa, nặng) | T1W: Acc 72,8%; T2W: Acc 63,8% | Không (tập chia nội bộ của CirrMRI600+) | Chỉ 3 mức; hiệu suất trên T2W thấp; nhãn dựa trên đánh giá hình ảnh, chưa thay thế mô bệnh học |
| 6 | Liu et al., 2025 (bản arXiv 2024), MERIT: Multi-view Evidential Learning for Reliable and Interpretable Liver Fibrosis Staging, Medical Image Analysis | https://doi.org/10.1016/j.media.2025.103507 · https://arxiv.org/abs/2405.02918 | 703 bệnh nhân; MRI pha gan–mật có tiêm Gd-EOB-DTPA; đa trung tâm, nhiều máy MRI; nhãn xơ hóa S1–S4 | Multi-view Evidential Deep Learning; kết hợp 9 góc nhìn cục bộ và góc nhìn toàn cục bằng Subjective Logic, định lượng độ bất định | Cải thiện độ tin cậy và khả năng diễn giải; đánh giá khi dữ liệu dịch chuyển phân phối; chưa ghi chỉ số định lượng vì chưa đối chiếu bảng kết quả gốc | Không (có đánh giá đa trung tâm và OOD, chưa có cohort độc lập bên ngoài) | Phụ thuộc chất lượng và đặc trưng các góc nhìn MRI; cần thêm đánh giá trên nhóm bệnh nhân và điều kiện chụp khác |
| 7 | Lilhore et al., 2025, Advanced Liver Fibrosis Detection and Classification Through Deep Learning-Driven Image Analysis | https://doi.org/10.1007/s44196-025-01065-2 | Liver Fibrosis Dataset (LiverFib): 3.100 ảnh, gồm MRI và CT, 5 giai đoạn F0–F4 | EfficientNet-B7 + Dual Attention (không gian và kênh) + Dilated Convolutions | Accuracy 98,5%; Precision 97,2%; Recall 96,5%; F1 96,8%; AUC 0,98 | Không (chia nội bộ 70/15/15) | Chưa kiểm định đa trung tâm; trộn MRI và CT; chưa rõ tính độc lập theo bệnh nhân giữa các tập |
| 8 | Luetkens et al., 2022, Deep learning supports the differentiation of alcoholic and other-than-alcoholic cirrhosis based on MRI, Scientific Reports | https://doi.org/10.1038/s41598-022-12410-2 | 465 bệnh nhân xơ gan một trung tâm (221 do rượu, 244 không do rượu); MRI T2W, một lát tại mức thùy đuôi | Phân vùng gan tự động + ResNet50 và DenseNet121 pretrained ImageNet để phân biệt nguyên nhân xơ gan | ResNet50: AUC 0,82 (95% CI: 0,71–0,91); Acc 0,75 (95% CI: 0,64–0,85) | Không (85% train với 5-fold CV, 15% test) | Proof-of-concept, một trung tâm; một lát MRI; phân biệt nguyên nhân chứ không phân giai đoạn |
| 9 | Yu et al., 2018, Deep learning enables automated scoring of liver fibrosis stages, Scientific Reports | https://doi.org/10.1038/s41598-018-34300-2 | 25 chuột Wistar; 100 ảnh SHG của mô gan; 5 giai đoạn METAVIR F0–F4, mỗi giai đoạn 20 mẫu | AlexNet-CNN pretrained, transfer learning; so sánh ANN, MLR, SVM, Random Forest | AUROC của CNN: 0,93 (F0 vs F1–F4); 0,85 (F0–F1 vs F2–F4); 0,95 (F0–F2 vs F3–F4); 0,88 (F0–F3 vs F4) | Không (leave-one-out nội bộ) | Mô hình chuột gây xơ hóa bằng TAA, chưa kiểm chứng trên người; mẫu nhỏ; không phải ảnh MRI |
| 10 | Yasaka et al., 2018, Liver Fibrosis: Deep Convolutional Neural Network for Staging by Using Gadoxetic Acid-enhanced Hepatobiliary Phase MR Images, Radiology | https://doi.org/10.1148/radiol.2017171928 | 634 bệnh nhân một trung tâm; 534 train, 100 test; MRI pha gan–mật có tiêm Gd-EOB-DTPA; F0–F4 xác nhận bằng sinh thiết hoặc mẫu phẫu thuật | Deep Convolutional Neural Network, xây dựng điểm xơ hóa FDL từ ảnh MRI | Spearman r = 0,63 (p < 0,001); AUC: 0,84 (F4); 0,84 (F3); 0,85 (F2) | Không (tập test nội bộ) | Hồi cứu một trung tâm; cần thuốc tương phản; hiệu quả giữa các giai đoạn chưa đồng đều |
| 11 | Hectors et al., 2021, Fully automated prediction of liver fibrosis using deep learning analysis of gadoxetic acid-enhanced MRI, European Radiology | https://doi.org/10.1007/s00330-020-07475-4 | 355 bệnh nhân một trung tâm; train 178, validation 123, test 54; MRI gadoxetic acid pha gan–mật và mô bệnh học | Phân vùng gan tự động + VGG16 pretrained ImageNet dự đoán các ngưỡng F1–F4, F2–F4, F3–F4, F4 | AUC test: 0,77 (F1–F4); 0,91 (F2–F4); 0,90 (F3–F4); 0,85 (F4) | Không (tập test nội bộ) | Hồi cứu một trung tâm; test nhỏ (54 BN); AUC validation thấp hơn đáng kể so với train, khái quát hóa còn hạn chế |

### **A3. Research gaps**

| Mã | Khoảng trống | Bằng chứng (# trong A2) | Dự án của nhóm giải quyết bằng cách nào |
|---|---|---|---|
| G1 | Khả năng tổng quát hóa: phần lớn nghiên cứu dùng MRI một trung tâm, đánh giá trên tập chia nội bộ | #1, #2, #3, #4, #5, #7, #8, #10, #11 | Nhóm giảm rủi ro rò rỉ nội bộ bằng kiểm định chéo 5-fold chia theo bệnh nhân, kiểm tra số bệnh nhân trùng giữa train và validation bằng 0 ở cả 5 fold. Kiểm định ngoài là hướng phát triển tiếp theo |
| G2 | Phân loại chi tiết mức độ xơ gan trên MRI T2W: phần lớn bài T2W chỉ phát hiện xơ gan hoặc xơ hóa tiến triển; bài phân mức (CirrGuide, Zeng) còn hạn chế, nhất là lớp mức vừa | #1, #2, #3, #5, #8 | Phân loại 4 mức F0–F3 (người khỏe, nhẹ, vừa, nặng) trên 373 bệnh nhân bằng mô hình lai DenseNet-121 + ViT-B/16; báo cáo QWK, F1 và AUC từng lớp, theo lát và theo bệnh nhân |
| G3 | Vai trò của phân vùng gan đối với phân loại: chưa được khảo sát đầy đủ | #1, #2, #3, #4, #8, #11 | Nhóm xây dựng bước trộn ảnh α·(ảnh × mặt nạ) + (1 − α)·ảnh với α = 0,7 và đã cài sẵn công tắc để so sánh có/không phân vùng |
| G4 | Độ tin cậy khi đánh giá: một số bài báo cáo độ chính xác rất cao nhưng trộn nhiều phương thức ảnh hoặc chưa rõ tính độc lập giữa các tập | #7, #9, #10, #11 | Chia theo bệnh nhân (`StratifiedGroupKFold`); báo cáo Accuracy, Macro-F1, F1 từng lớp, QWK, MAE, AUC và khoảng tin cậy 95% theo 5 fold |
| G5 | Khai thác MRI T2W thường quy: nhiều phương pháp tốt cần MRI có thuốc tương phản | #1, #2, #3, #5, #6, #10, #11 | Chỉ dùng MRI T2W thường quy, không cần thuốc tương phản |

### **A4. Thẩm định 1 bài quan trọng nhất trong A2 bằng PROBAST+AI**

**Bài số #:** 1 (CirrGuide, Raju & Ma, 2026) · **Lý do chọn:** bài gần nhất với đề tài của nhóm (cùng CirrMRI600+ T2W, cùng hướng khoanh vùng gan rồi phân loại).

| Miền | Nguy cơ sai lệch | Căn cứ |
|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao | Chỉ có bệnh nhân đã xơ gan, một trung tâm (Đại học Istanbul), không có nhóm khỏe; không đánh giá được khả năng phân biệt khỏe / xơ gan |
| Biến dự báo | Thấp | Đầu vào là ảnh T2W 2D; mask ở giai đoạn 2 do giai đoạn 1 dự đoán nên suy luận không cần mask thật. Bài không ghi rõ cách crop, chuẩn hóa, augmentation, ngưỡng τ |
| Kết cục | Cao | Nhãn nhẹ/vừa/nặng lấy từ đánh giá hình ảnh, không phải mô bệnh học; ranh giới giữa các mức liền kề mơ hồ (F1 lớp vừa chỉ 0,2979) |
| Phân tích | Cao | Tập test 31 bệnh nhân, lớp vừa chỉ 6 bệnh nhân; không có khoảng tin cậy, không calibration, không kiểm định ngoài |

**Tính áp dụng cho bài toán của nhóm:** trung bình. Cùng dữ liệu và cùng hướng phương pháp nên đối chiếu được ở mức định tính; nhóm dùng 4 lớp có cả người khỏe, kiểm định chéo 5-fold và mô hình khác, nên các con số không so trực tiếp được (B3).

## **B. Kết quả và timeline**

### **B1. Kết quả hiện có**

Nguồn: notebook `src/notebooks/liver_fibrosis_pipeline.ipynb` (`SEED = 42`, `ALPHA = 0,7`), chạy trên GPU Kaggle.

| Mô hình | Tập đánh giá (cách chia, n) | Metric chính (giá trị, 95% CI) | Metric phụ | Nguồn số liệu |
|---|---|---|---|---|
| Giai đoạn 1: U-Net ResNet-34 (phân vùng gan) | Test 38 BN, 879 lát (chia 80/10/10 theo bệnh nhân) | Dice = 0,9487 | IoU = 0,9024; Dice validation tốt nhất 0,9449 | Notebook mục 6 |
| Mô hình đề xuất DenseNet-121 + ViT-B/16, theo lát | 7.752 lát của 373 BN; 5-fold theo bệnh nhân, kết quả out-of-fold | QWK = 0,7080 (CI 95% theo fold: 0,6357–0,7727) | Accuracy 0,5635; Macro-F1 0,5822; MAE 0,480; AUC Macro 0,8121; 95,8% lát đúng hoặc lệch một mức | Notebook mục 15, 17, 18 |
| Như trên, theo bệnh nhân (bỏ phiếu đa số các lát) | 373 BN | QWK = 0,7575; Accuracy = 0,6113 (228/373) | Macro-F1 0,638; MAE 0,416; 97,3% BN đúng hoặc lệch một mức | Notebook mục 19 |
| Như trên, có TTA (5 biến thể ảnh) | 7.752 lát | QWK = 0,7098 (CI 95%: 0,6339–0,7780) | Accuracy 0,5604; Macro-F1 0,5796 | Notebook mục 16 |

Dữ liệu: 373 bệnh nhân (F0 = 55, F1 = 131, F2 = 114, F3 = 73), 7.752 lát có gan (≥ 0,5% diện tích). Mỗi fold validation có 74–75 bệnh nhân; số bệnh nhân trùng giữa train và validation bằng 0 ở cả 5 fold. IoU, MAE và các chỉ số theo bệnh nhân (ngoài Accuracy, QWK) được tính lại từ ma trận nhầm lẫn của notebook.

**Kết quả theo từng lớp**

| Mức | Lớp | Precision | Recall | F1 | Specificity | AUC | Số mẫu |
|---|---|---|---|---|---|---|---|
| Theo lát | F0 | 0,612 | 0,795 | 0,692 | 0,898 | 0,934 | 1.307 |
| Theo lát | F1 | 0,631 | 0,445 | 0,522 | 0,857 | 0,756 | 2.745 |
| Theo lát | F2 | 0,452 | 0,562 | 0,501 | 0,711 | 0,696 | 2.311 |
| Theo lát | F3 | 0,649 | 0,583 | 0,614 | 0,931 | 0,863 | 1.389 |
| Theo bệnh nhân | F0 | 0,649 | 0,909 | 0,758 | 0,915 | – | 55 |
| Theo bệnh nhân | F1 | 0,686 | 0,450 | 0,544 | 0,888 | – | 131 |
| Theo bệnh nhân | F2 | 0,483 | 0,623 | 0,544 | 0,707 | – | 114 |
| Theo bệnh nhân | F3 | 0,762 | 0,658 | 0,706 | 0,950 | – | 73 |

**Kết quả theo fold (theo lát)**

| Fold | 1 | 2 | 3 | 4 | 5 | Trung bình ± độ lệch chuẩn |
|---|---|---|---|---|---|---|
| QWK | 0,7131 | 0,6335 | 0,7354 | 0,6663 | 0,7726 | 0,7042 ± 0,0493 |
| Accuracy | 0,5513 | 0,5390 | 0,5970 | 0,5207 | 0,6049 | 0,5626 ± 0,0329 |

**Ma trận nhầm lẫn theo bệnh nhân** (hàng = thật, cột = dự đoán)

| | F0 | F1 | F2 | F3 |
|---|---|---|---|---|
| Thật F0 | 50 | 4 | 1 | 0 |
| Thật F1 | 20 | 59 | 51 | 1 |
| Thật F2 | 7 | 22 | 71 | 14 |
| Thật F3 | 0 | 1 | 24 | 48 |

**Giải thích mô hình:** LayerCAM (nhánh DenseNet) và Attention Rollout (nhánh ViT) được minh họa định tính ở `results/figures/fig10_xai.png`.

### **B2. Ablation (Mốc 3)**

| Cấu hình | Metric chính (QWK, OOF theo lát) | Chênh lệch so với mô hình đầy đủ | Nguồn |
|---|---|---|---|
| Mô hình đầy đủ, không TTA | 0,7080 | – | Notebook mục 15 |
| Thêm TTA (5 biến thể) | 0,7098 | +0,0018 | Notebook mục 16 |

Nhóm đã cài sẵn trong code các công tắc cho thí nghiệm bỏ phân vùng (`ALPHA = 0`) và thử riêng từng nhánh DenseNet-121 / ViT-B/16 (`RUN_ABLATION`), dự kiến chạy ở giai đoạn Final cùng giao thức 5-fold.

### **B3. Đối chiếu với y văn**

Điều kiện so sánh khác nhau nên bảng dưới chỉ để tham chiếu.

| | Nhóm | CirrGuide (#1) | Điểm làm phép so sánh không công bằng |
|---|---|---|---|
| Dữ liệu phân loại | 373 BN, 4 lớp (có 55 người khỏe) | 318 BN xơ gan, 3 lớp | Khác số lớp; 4 lớp có mức đoán ngẫu nhiên thấp hơn 3 lớp |
| Cách chia | 5-fold theo bệnh nhân, đánh giá trên toàn bộ 373 BN | Chia sẵn 256/31/31, test 31 BN | Khác cách chia và cỡ mẫu đánh giá |
| Dice phân vùng | 0,9487 (test 38 BN, gộp pixel) | 0,8983 | Khác tập test, khác cách tính |
| QWK theo lát | 0,7080 | 0,7758 | Cùng lý do ở trên |
| Accuracy theo bệnh nhân | 0,6113 | 0,7097 | Nhóm 373 BN, bài gốc 31 BN |

- So với #5 Zeng (Accuracy 63,8% trên T2W, 3 lớp): khác số lớp và cách chia, chỉ tham khảo.
- So với #4 Jha (Dice T2W 3D tốt nhất 0,8651): nhóm đánh giá trên lát 2D, gộp pixel, nên không so trực tiếp.
- #2 Gupta và #3 Nowak là bài toán nhị phân, không đối chiếu số.
- Mô hình nhận ra nhóm F0 tốt nhất (Recall 0,795 theo lát, 50/55 theo bệnh nhân; AUC 0,934). Lỗi chủ yếu nằm ở các mức liền kề, khớp với QWK cao hơn Accuracy.
- Kết quả theo bệnh nhân cao hơn theo lát (Accuracy 0,6113 so với 0,5635) nhờ gộp nhiều lát của cùng một người.

**Kết luận đối chiếu:** phân vùng gan đạt Dice 0,9487; phân loại 4 mức đạt QWK 0,708 theo lát và 0,757 theo bệnh nhân. Nhóm đánh giá trên toàn bộ 373 bệnh nhân với chia theo bệnh nhân có kiểm tra không rò rỉ, nên các con số có độ tin cậy về mặt thống kê tốt hơn so với đánh giá trên tập test rất nhỏ.

### **B4. Timeline đến khi hoàn thành**

| Việc | Phụ trách | Mốc | Ngày dự kiến | Trạng thái (+ bằng chứng) |
|---|---|---|---|---|
| Tạo bộ dữ liệu F0–F3 từ ảnh gốc và CSV; kiểm tra khớp ID | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** khớp 318/318 ca xơ gan và 55/55 ca khỏe; 373 BN, 7.752 lát |
| Chia theo bệnh nhân, kiểm tra không rò rỉ | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** 5-fold, "Patient overlap = 0 in all folds" (notebook mục 10) |
| Tiền xử lý (cắt cường độ, median 3×3, CLAHE, 224×224) | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** `fig3_preprocessing.png` |
| Huấn luyện U-Net ResNet-34 phân vùng gan | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** Dice test 0,9487 |
| Trộn ảnh α = 0,7 và huấn luyện DenseNet-121 + ViT-B/16 5-fold | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** QWK OOF 0,7080 |
| Đánh giá theo lát, TTA, ROC, theo bệnh nhân | 20233772 + 20233735 | M4 tuần 12 | – | **Xong:** `results/metrics.csv`, `fig8`, `fig9`, `fig_patient_confusion` |
| LayerCAM và Attention Rollout | 20233772 + 20233735 | M4 tuần 12 | – | **Xong:** `fig10_xai.png` |
| Cấu trúc thư mục nộp, `submission.json`, README; chạy `validate_submission.py` | 20233772 + 20233735 | M4 tuần 12 | – | **Xong:** script báo PASSED |
| Hoàn thiện slide, ablation, checksum dữ liệu và nộp final | 20233772 + 20233735 | Final tuần 15 | Hạn Final | Đang thực hiện |

### **B5. Rủi ro / đang vướng / câu hỏi cho GV**

- **Cỡ mẫu và cách đánh giá:** các lớp F0 (55 BN) và F3 (73 BN) ít, nên nhóm dùng 5-fold trên toàn bộ 373 BN thay vì tách một tập test nhỏ. Checkpoint được chọn trên fold validation, nên số liệu có thể hơi lạc quan so với một tập test độc lập.
- **Hai giai đoạn dùng chung bệnh nhân:** U-Net và bước phân loại được huấn luyện trên cùng nguồn bệnh nhân; việc này nằm trong phần hạn chế.
- **Chọn lát:** quy trình hiện chọn lát có gan bằng mặt nạ thật; khi triển khai sẽ thay bằng mặt nạ dự đoán.
- **Nhóm F0:** người khỏe lấy từ nguồn riêng nên có thể mang khác biệt thu nhận ảnh.
- **Một lần chạy (seed 42):** khoảng tin cậy phản ánh biến thiên giữa 5 fold.
- **Câu hỏi cho GV:** thầy gợi ý làm nhị phân trước rồi 4 lớp. Nhóm làm trực tiếp 4 lớp F0–F3 (có cả người khỏe). Thầy có muốn nhóm bổ sung thêm mô hình nhị phân (khỏe / xơ gan) làm mốc so sánh không?

## **C. Tự đánh giá dự án theo Phụ lục FAIR, TRIPOD+AI, PROBAST+AI**

### **C1. FAIR — dữ liệu**

| Mục | Trả lời | Bằng chứng |
|---|---|---|
| Nguồn, phiên bản, ngày tải; checksum | CirrMRI600+ (Jha et al., Scientific Data 2025;12:896), tải từ OSF https://osf.io/cuk24/ ngày 20/9/2026. Checksum SHA-256 các tệp zip: sẽ ghi vào `Thong_tin_du_lieu.txt` | https://www.nature.com/articles/s41597-025-05201-7 |
| Giấy phép / DUA, căn cứ được phép dùng | Bài công bố dữ liệu ghi CC BY-SA 4.0; trang OSF hiển thị trường License là "Other", nhóm đối chiếu thêm với tệp `LICENSE.txt` trong gói dữ liệu. Dữ liệu công khai, dùng cho học tập, ghi nguồn đầy đủ, không đưa ảnh vào repo | https://osf.io/cuk24/ |
| Datasheet: quần thể, tiêu chí chọn/loại, định nghĩa và đơn vị biến, giới hạn | 373 bệnh nhân, ảnh T2W 3D (NIfTI) có mask gan: 318 ca xơ gan (nhãn mức độ từ cột "Radiological Evaluation": 131 nhẹ, 114 vừa, 73 nặng) và 55 người khỏe. Gán F0 = khỏe, F1 = nhẹ, F2 = vừa, F3 = nặng; mỗi volume cắt thành lát axial, giữ lát có gan ≥ 0,5% diện tích (7.752 lát). Thu tại Đại học Istanbul. Nhãn theo đánh giá hình ảnh | `report/datasheet.md`, `Thong_tin_du_lieu.txt` |
| Không có định danh bệnh nhân | Nhóm chỉ dùng mã bệnh nhân (C…, H…); dữ liệu gốc đã được ẩn danh theo IRB, chuyển từ DICOM sang NIfTI; repo không chứa ảnh hay họ tên | https://www.nature.com/articles/s41597-025-05201-7 |

### **C2. Hướng dẫn báo cáo**

- **Câu hỏi nghiên cứu của nhóm:** Với ảnh MRI T2W, quy trình hai giai đoạn (U-Net khoanh vùng gan, rồi mô hình lai DenseNet-121 + ViT-B/16 phân loại trên ảnh đã làm nổi vùng gan) phân loại được bốn mức F0–F3 đến mức nào, theo từng lát và theo từng bệnh nhân?
- **Hướng dẫn báo cáo phù hợp:** TRIPOD+AI, vì đề tài phát triển và đánh giá một mô hình dự đoán chẩn đoán. Không dùng STARD-AI (không đánh giá xét nghiệm AI có sẵn so với chuẩn tham chiếu) và DECIDE-AI (chưa đánh giá lâm sàng giai đoạn sớm).
- **Số mục checklist đã đáp ứng / tổng số mục; các mục còn thiếu:** nhóm đã báo cáo đầy đủ các nhóm mục về dữ liệu, tiền xử lý, mô hình, chia tập, chỉ số và hạn chế (bản tự đánh giá ở `report/TRIPOD_AI.md`). Các mục còn bổ sung: tính cỡ mẫu, calibration, kiểm định ngoài, thông tin đạo đức; nhóm sẽ đối chiếu với checklist chính thức để hoàn thiện số mục.
- **Kết cục, nhãn, T0, biến có sẵn tại T0:** kết cục là mức xơ gan 4 lớp (F0 người khỏe, F1 nhẹ, F2 vừa, F3 nặng). T0 là lúc có ảnh MRI T2W; biến dự báo chỉ gồm ảnh MRI (không dùng tuổi, giới, xét nghiệm).

### **C3. PROBAST+AI — tự thẩm định dự án của nhóm**

| Miền | Nguy cơ sai lệch | Căn cứ trong repo | Việc sẽ làm để giảm nguy cơ |
|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao | Một trung tâm; nhóm F0 lấy từ nguồn riêng; nhãn từ đánh giá hình ảnh. `src/notebooks/liver_fibrosis_pipeline.ipynb`, mục 4 | Nêu rõ hạn chế; bổ sung thí nghiệm chỉ dùng nhóm xơ gan (F1–F3) nếu còn thời gian |
| Biến dự báo | Không rõ | Việc chọn lát dùng mặt nạ thật; ảnh trộn dùng mặt nạ do U-Net dự đoán. Notebook mục 4 và 7 | Chọn lát bằng mặt nạ dự đoán và đánh giá lại |
| Kết cục (chú ý incorporation bias) | Cao | Nhãn theo đánh giá hình ảnh, cùng loại thông tin với đầu vào; không đối chiếu sinh thiết | Nêu rõ trong hạn chế |
| Phân tích | Cao | Có: chia theo bệnh nhân (`StratifiedGroupKFold`), kiểm tra trùng bệnh nhân bằng 0 (mục 10), chuẩn hóa theo từng volume nên không dùng thống kê của tập khác, CI theo 5 fold. Cần bổ sung: tập test độc lập, calibration, nhiều seed | Bổ sung ablation và calibration; ghi rõ giới hạn |

**Tính áp dụng (quần thể, bối cảnh dùng mô hình):** thấp ở giai đoạn này. Dữ liệu một nguồn, nhãn từ đọc ảnh, chưa kiểm định ngoài; kết quả phù hợp cho mục đích nghiên cứu và học tập, chưa dùng cho chẩn đoán.

### **C4. Bảng kiểm nhanh (Phụ lục §7)**

| Mục | Đạt / Chưa | Bằng chứng |
|---|---|---|
| Datasheet | Đạt | `report/datasheet.md`, `Thong_tin_du_lieu.txt` |
| Phiên bản + checksum dữ liệu | Một phần | Có nguồn, ngày tải và bài công bố (C1); checksum sẽ bổ sung |
| Không định danh; căn cứ được phép dùng dữ liệu | Đạt | Dữ liệu công khai, đã ẩn danh theo bài dữ liệu (C1) |
| Chọn đúng hướng dẫn báo cáo + checklist đã điền | Một phần | Đã chọn TRIPOD+AI (C2); `report/TRIPOD_AI.md` |
| Định nghĩa kết cục, nhãn, T0 | Đạt | Mục C2 |
| Chia theo bệnh nhân; tiền xử lý fit chỉ trên train | Đạt | Notebook mục 10 ("Patient overlap = 0"); chuẩn hóa theo từng volume |
| Mô hình mốc | Chưa | Đề xuất mốc: DenseNet-121 đơn lẻ và cấu hình không phân vùng (B2) |
| AUC + calibration + Brier, kèm 95% CI | Một phần | Có AUC và CI theo 5 fold (B1); calibration và Brier sẽ bổ sung |
| Cỡ mẫu có đủ không; giới hạn về tính áp dụng | Một phần | Nêu giới hạn ở B5 và C3 |

## **D. Khai báo dùng AI**

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Claude (Anthropic) | Hỗ trợ viết và sửa code (tải dữ liệu, huấn luyện, đánh giá, Grad-CAM); giải thích khái niệm và pipeline; hướng dẫn đọc và tóm tắt bài báo; rà soát số liệu; viết lại báo cáo, README và tài liệu Test 2; tính lại một số chỉ số phụ (IoU, MAE, F1 theo bệnh nhân) từ ma trận nhầm lẫn | Chạy code và đối chiếu output notebook; kiểm tra rò rỉ bằng số bệnh nhân trùng giữa train và validation; đối chiếu số liệu báo cáo với output; đối chiếu mô tả CirrGuide với trang arXiv 2609.14010; chạy `validate_submission.py` của lớp |
