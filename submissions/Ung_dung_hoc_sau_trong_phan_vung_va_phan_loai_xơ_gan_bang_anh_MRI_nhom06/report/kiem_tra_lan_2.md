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
| G1 | Khả năng tổng quát hóa: phần lớn nghiên cứu dùng MRI một trung tâm, đánh giá trên tập chia nội bộ | #1, #2, #3, #4, #5, #7, #8, #10, #11 | Nhóm giữ riêng 75 bệnh nhân (20%) làm tập kiểm tra độc lập, chỉ chấm một lần; 298 bệnh nhân còn lại dùng kiểm định chéo 5-fold chia theo bệnh nhân, số bệnh nhân trùng giữa train và validation bằng 0 ở cả 5 fold. Dữ liệu vẫn từ một nguồn; kiểm định ngoài là hướng phát triển tiếp theo |
| G2 | Phân loại chi tiết mức độ xơ gan trên MRI T2W: phần lớn bài T2W chỉ phát hiện xơ gan hoặc xơ hóa tiến triển; bài phân mức (CirrGuide, Zeng) còn hạn chế, nhất là lớp mức vừa | #1, #2, #3, #5, #8 | Phân loại 4 mức F0–F3 (người khỏe, nhẹ, vừa, nặng) trên 373 bệnh nhân bằng mô hình lai DenseNet-121 + ViT-B/16; báo cáo QWK, F1, AUC và độ đặc hiệu từng lớp, theo lát và theo bệnh nhân, cả trên tập kiểm tra độc lập lẫn kiểm định chéo |
| G3 | Vai trò của phân vùng gan đối với phân loại: chưa được khảo sát đầy đủ | #1, #2, #3, #4, #8, #11 | Nhóm xây dựng bước trộn ảnh I′ = 0,7·(mặt nạ × 255) + 0,3·ảnh (`FUSION_MODE = "shape"`), trong đó mặt nạ do U-Net dự đoán; đã cài sẵn công tắc để so sánh có/không phân vùng (`ALPHA = 0`) nhưng chưa chạy |
| G4 | Độ tin cậy khi đánh giá: một số bài báo cáo độ chính xác rất cao nhưng trộn nhiều phương thức ảnh hoặc chưa rõ tính độc lập giữa các tập | #7, #9, #10, #11 | Chia theo bệnh nhân (`StratifiedGroupKFold`); báo cáo Accuracy, Macro-F1, F1 từng lớp, QWK, MAE, AUC; khoảng tin cậy 95% theo 5 fold (kiểm định chéo) và bootstrap 2.000 lần theo bệnh nhân (tập kiểm tra) |
| G5 | Khai thác MRI T2W thường quy: nhiều phương pháp tốt cần MRI có thuốc tương phản | #1, #2, #3, #5, #6, #10, #11 | Chỉ dùng MRI T2W thường quy, không cần thuốc tương phản |

### **A4. Thẩm định 1 bài quan trọng nhất trong A2 bằng PROBAST+AI**

**Bài số #:** 1 (CirrGuide, Raju & Ma, 2026) · **Lý do chọn:** bài gần nhất với đề tài của nhóm (cùng CirrMRI600+ T2W, cùng hướng khoanh vùng gan rồi phân loại).

| Miền | Nguy cơ sai lệch | Căn cứ |
|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao | Chỉ có bệnh nhân đã xơ gan, một trung tâm (Đại học Istanbul), không có nhóm khỏe; không đánh giá được khả năng phân biệt khỏe / xơ gan |
| Biến dự báo | Thấp | Đầu vào là ảnh T2W 2D; mask ở giai đoạn 2 do giai đoạn 1 dự đoán nên suy luận không cần mask thật. Bài không ghi rõ cách crop, chuẩn hóa, augmentation, ngưỡng τ |
| Kết cục | Cao | Nhãn nhẹ/vừa/nặng lấy từ đánh giá hình ảnh, không phải mô bệnh học; ranh giới giữa các mức liền kề mơ hồ (F1 lớp vừa chỉ 0,2979) |
| Phân tích | Cao | Tập test 31 bệnh nhân, lớp vừa chỉ 6 bệnh nhân; không có khoảng tin cậy, không calibration, không kiểm định ngoài |

**Tính áp dụng cho bài toán của nhóm:** trung bình. Cùng dữ liệu và cùng hướng phương pháp nên đối chiếu được ở mức định tính; nhóm dùng 4 lớp có cả người khỏe, tập kiểm tra độc lập 75 bệnh nhân và mô hình khác, nên các con số không so trực tiếp được (B3).

## **B. Kết quả và timeline**

### **B1. Kết quả hiện có**

Nguồn: notebook `src/notebooks/liver_fibrosis_pipeline.ipynb` (`SEED = 42`, `ALPHA = 0,7`, `FUSION_MODE = "shape"`, `TEST_FRAC = 0,2`), chạy trên GPU Kaggle.

**Cách chia dữ liệu.** 373 bệnh nhân (F0 = 55, F1 = 131, F2 = 114, F3 = 73), 7.752 lát có gan (≥ 0,5% diện tích). Trước khi huấn luyện, nhóm giữ riêng 20% bệnh nhân (chia phân tầng theo mức) làm tập kiểm tra độc lập: 75 bệnh nhân (F0 = 11, F1 = 26, F2 = 23, F3 = 15), 1.574 lát. 298 bệnh nhân còn lại (F0 = 44, F1 = 105, F2 = 91, F3 = 58; 6.178 lát) là tập phát triển, chia 5-fold theo bệnh nhân: mỗi fold có 238–240 bệnh nhân train và 58–60 bệnh nhân validation, số bệnh nhân trùng giữa train và validation bằng 0 ở cả 5 fold. U-Net dùng đúng 75 bệnh nhân kiểm tra này làm tập test; 298 bệnh nhân còn lại chia thành 268 train và 30 validation.

**Kết quả chính**

| Mô hình | Tập đánh giá (cách chia, n) | Metric chính (giá trị, 95% CI) | Metric phụ | Nguồn số liệu |
|---|---|---|---|---|
| Giai đoạn 1: U-Net ResNet-34 (phân vùng gan) | Test 75 BN, 1.848 lát (chia 268/30/75 theo bệnh nhân) | Dice = 0,9528 | IoU = 0,9099 (suy ra từ Dice, tính gộp pixel); Dice validation tốt nhất 0,9458 | Notebook, mục phân vùng |
| **Mô hình đề xuất DenseNet-121 + ViT-B/16, theo lát, tập kiểm tra độc lập** | 75 BN, 1.574 lát; gộp 5 mô hình fold, chấm một lần | QWK = 0,7265 (CI 95% bootstrap theo bệnh nhân: 0,626–0,797) | Accuracy 0,6226 (0,5485–0,6941); Macro-F1 0,6378; MAE 0,425 | Notebook mục 21b |
| **Như trên, theo bệnh nhân (bỏ phiếu đa số các lát)** | 75 BN | QWK = 0,7936 (0,675–0,875); Accuracy = 0,6933 (52/75; 0,5867–0,8000) | Macro-F1 0,705; MAE 0,333; 97,3% BN đúng hoặc lệch một mức; nếu lấy trung bình xác suất thay cho bỏ phiếu: QWK 0,8243 | Notebook mục 21b |
| Từng mô hình fold chạy riêng, theo lát | 75 BN | QWK = 0,7119 ± 0,0068 | – | Notebook mục 21b |
| Kiểm định chéo, theo lát (out-of-fold) | 298 BN, 6.178 lát; 5-fold theo bệnh nhân | QWK = 0,7152 (CI 95% theo fold: 0,6744–0,7460; trung bình theo fold 0,7102 ± 0,0258) | Accuracy 0,5609; Macro-F1 0,5773; MAE 0,478; AUC Macro 0,8140; 96,2% lát đúng hoặc lệch một mức | Notebook, mục kiểm định chéo |
| Kiểm định chéo, theo bệnh nhân (bỏ phiếu đa số) | 298 BN | QWK = 0,7726; Accuracy = 0,6242 (186/298) | Macro-F1 0,639; MAE 0,396; 98,0% BN đúng hoặc lệch một mức | Notebook, mục đánh giá theo bệnh nhân |
| Kiểm định chéo có TTA (8 biến thể ảnh) | 6.178 lát | QWK = 0,7220 (CI 95%: 0,6778–0,7553) | Accuracy 0,5605; Macro-F1 0,578 | Notebook, mục TTA |

IoU, MAE, AUC Macro, Macro-F1 theo bệnh nhân và các chỉ số theo bệnh nhân (ngoài Accuracy, QWK) được tính lại từ ma trận nhầm lẫn và đường cong ROC của notebook.

**Kết quả theo từng lớp**

| Tập | Mức | Lớp | Precision | Recall | F1 | Specificity | AUC | Số mẫu |
|---|---|---|---|---|---|---|---|---|
| Kiểm tra độc lập | Theo lát | F0 | 0,611 | 0,911 | 0,732 | 0,886 | – | 259 |
| Kiểm tra độc lập | Theo lát | F1 | 0,653 | 0,501 | 0,567 | 0,865 | – | 529 |
| Kiểm tra độc lập | Theo lát | F2 | 0,546 | 0,635 | 0,587 | 0,751 | – | 504 |
| Kiểm tra độc lập | Theo lát | F3 | 0,811 | 0,564 | 0,665 | 0,971 | – | 282 |
| Kiểm tra độc lập | Theo bệnh nhân | F0 | 0,647 | 1,000 | 0,786 | 0,906 | – | 11 |
| Kiểm tra độc lập | Theo bệnh nhân | F1 | 0,800 | 0,615 | 0,696 | 0,918 | – | 26 |
| Kiểm tra độc lập | Theo bệnh nhân | F2 | 0,567 | 0,739 | 0,642 | 0,750 | – | 23 |
| Kiểm tra độc lập | Theo bệnh nhân | F3 | 1,000 | 0,533 | 0,696 | 1,000 | – | 15 |
| Kiểm định chéo | Theo lát | F0 | 0,566 | 0,728 | 0,637 | 0,886 | 0,916 | 1.048 |
| Kiểm định chéo | Theo lát | F1 | 0,599 | 0,484 | 0,535 | 0,819 | 0,750 | 2.216 |
| Kiểm định chéo | Theo lát | F2 | 0,468 | 0,525 | 0,495 | 0,754 | 0,709 | 1.807 |
| Kiểm định chéo | Theo lát | F3 | 0,671 | 0,615 | 0,642 | 0,934 | 0,880 | 1.107 |
| Kiểm định chéo | Theo bệnh nhân | F0 | 0,610 | 0,818 | 0,699 | 0,909 | – | 44 |
| Kiểm định chéo | Theo bệnh nhân | F1 | 0,685 | 0,581 | 0,629 | 0,855 | – | 105 |
| Kiểm định chéo | Theo bệnh nhân | F2 | 0,520 | 0,571 | 0,545 | 0,768 | – | 91 |
| Kiểm định chéo | Theo bệnh nhân | F3 | 0,740 | 0,638 | 0,685 | 0,946 | – | 58 |

**Kết quả theo fold (kiểm định chéo, theo lát)**

| Fold | 1 | 2 | 3 | 4 | 5 | Trung bình ± độ lệch chuẩn |
|---|---|---|---|---|---|---|
| QWK | 0,7027 | 0,7270 | 0,7409 | 0,6652 | 0,7152 | 0,7102 ± 0,0258 |
| Accuracy | 0,5634 | 0,5914 | 0,5818 | 0,5097 | 0,5566 | 0,5606 ± 0,0283 |

**Ma trận nhầm lẫn theo bệnh nhân** (hàng = thật, cột = dự đoán)

Tập kiểm tra độc lập (75 BN):

| | F0 | F1 | F2 | F3 |
|---|---|---|---|---|
| Thật F0 | 11 | 0 | 0 | 0 |
| Thật F1 | 4 | 16 | 6 | 0 |
| Thật F2 | 2 | 4 | 17 | 0 |
| Thật F3 | 0 | 0 | 7 | 8 |

Kiểm định chéo (298 BN):

| | F0 | F1 | F2 | F3 |
|---|---|---|---|---|
| Thật F0 | 36 | 8 | 0 | 0 |
| Thật F1 | 17 | 61 | 27 | 0 |
| Thật F2 | 6 | 20 | 52 | 13 |
| Thật F3 | 0 | 0 | 21 | 37 |

**Giải thích mô hình:** LayerCAM (nhánh DenseNet) và Attention Rollout (nhánh ViT) được minh họa định tính ở `results/figures/fig10_xai.png`; bản đồ lấy từ mô hình fold 1, các lát minh họa lấy từ tập phát triển.

### **B2. Ablation (Mốc 3)**

| Cấu hình | Metric chính (QWK, OOF theo lát) | Chênh lệch so với mô hình đầy đủ | Nguồn |
|---|---|---|---|
| Mô hình đầy đủ, không TTA | 0,7152 | – | Notebook, mục kiểm định chéo |
| Thêm TTA (8 biến thể) | 0,7220 | +0,0068 | Notebook, mục TTA |

Nhóm đã cài sẵn trong code các công tắc cho thí nghiệm bỏ phân vùng (`ALPHA = 0`) và thử riêng từng nhánh DenseNet-121 / ViT-B/16 (`RUN_ABLATION`, hiện đặt `False`), kèm kiểm định McNemar giữa các mô hình. Các thí nghiệm này tốn thêm nhiều giờ GPU, dự kiến chạy ở giai đoạn Final cùng giao thức 5-fold nếu còn thời gian.

### **B3. Đối chiếu với y văn**

Điều kiện so sánh khác nhau nên bảng dưới chỉ để tham khảo.

| | Nhóm | CirrGuide (#1) | Điểm làm phép so sánh không công bằng |
|---|---|---|---|
| Dữ liệu phân loại | 373 BN, 4 lớp (có 55 người khỏe) | 318 BN xơ gan, 3 lớp | Khác số lớp; 4 lớp có mức đoán ngẫu nhiên thấp hơn 3 lớp |
| Cách chia | 75 BN test độc lập (20%) + 5-fold theo bệnh nhân trên 298 BN còn lại | Chia sẵn 256/31/31, test 31 BN | Khác cách chia và cỡ mẫu đánh giá |
| Dice phân vùng | 0,9528 (test 75 BN, gộp pixel) | 0,8983 | Khác tập test, khác cách tính |
| QWK theo lát (test) | 0,7265 | 0,7758 | Cùng lý do ở trên |
| Accuracy theo bệnh nhân (test) | 0,6933 (75 BN) | 0,7097 (31 BN) | Khác số lớp và cỡ mẫu test |

- So với #5 Zeng (Accuracy 63,8% trên T2W, 3 lớp): khác số lớp và cách chia, chỉ tham khảo.
- So với #4 Jha (Dice T2W 3D tốt nhất 0,8651): nhóm đánh giá trên lát 2D, gộp pixel, nên không so trực tiếp.
- #2 Gupta và #3 Nowak là bài toán nhị phân, không đối chiếu số.
- Mô hình nhận ra nhóm F0 tốt nhất (Recall 0,911 theo lát và 11/11 theo bệnh nhân trên tập kiểm tra; AUC 0,916 trong kiểm định chéo). Lỗi chủ yếu nằm ở các mức liền kề, khớp với QWK cao hơn Accuracy.
- Kết quả theo bệnh nhân cao hơn theo lát (tập kiểm tra: Accuracy 0,6933 so với 0,6226; kiểm định chéo: 0,6242 so với 0,5609) nhờ gộp nhiều lát của cùng một người.
- Kết quả trên tập kiểm tra nhìn chung cao hơn kiểm định chéo, nhưng khoảng tin cậy rộng và các kết quả kiểm định chéo đều nằm trong khoảng tin cậy của tập kiểm tra, nên nhóm không kết luận mô hình tổng quát hóa tốt hơn dự kiến.

**Kết luận đối chiếu:** phân vùng gan đạt Dice 0,9528; phân loại 4 mức trên tập kiểm tra độc lập đạt QWK 0,727 theo lát và 0,794 theo bệnh nhân. Tập kiểm tra của nhóm (75 bệnh nhân) lớn hơn của CirrGuide (31 bệnh nhân) nhưng vẫn nhỏ, nên khoảng tin cậy còn rộng (ví dụ Accuracy theo bệnh nhân 0,587–0,800); các con số mới chỉ ở mức khảo sát.

### **B4. Timeline đến khi hoàn thành**

| Việc | Phụ trách | Mốc | Ngày dự kiến | Trạng thái (+ bằng chứng) |
|---|---|---|---|---|
| Tạo bộ dữ liệu F0–F3 từ ảnh gốc và CSV; kiểm tra khớp ID | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** khớp 318/318 ca xơ gan và 55/55 ca khỏe; 373 BN, 7.752 lát |
| Tách 75 bệnh nhân (20%) làm tập kiểm tra độc lập; chia 5-fold theo bệnh nhân trên 298 BN, kiểm tra không rò rỉ | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** 5-fold, "Patient overlap = 0" cho cả 5 fold; test 75 BN / 1.574 lát |
| Tiền xử lý (cắt cường độ, median 3×3, CLAHE, 224×224) | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** `fig3_preprocessing.png` |
| Huấn luyện U-Net ResNet-34 phân vùng gan | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** Dice test 0,9528 |
| Trộn ảnh (α = 0,7) và huấn luyện DenseNet-121 + ViT-B/16 5-fold | 20233772 + 20233735 | M3 tuần 10 | – | **Xong:** QWK OOF 0,7152 |
| Chấm tập kiểm tra độc lập (một lần) | 20233772 + 20233735 | M4 tuần 12 | – | **Xong:** QWK 0,7265 theo lát, 0,7936 theo bệnh nhân (notebook mục 21b) |
| Đánh giá theo lát, TTA, ROC, theo bệnh nhân | 20233772 + 20233735 | M4 tuần 12 | – | **Xong:** `results/metrics.csv`, ma trận nhầm lẫn, đường cong ROC |
| LayerCAM và Attention Rollout | 20233772 + 20233735 | M4 tuần 12 | – | **Xong:** `fig10_xai.png` |
| Cấu trúc thư mục nộp, `submission.json`, README; chạy `validate_submission.py` | 20233772 + 20233735 | M4 tuần 12 | – | **Xong:** script báo PASSED |
| Ablation (bỏ phân vùng, từng nhánh), calibration, checksum dữ liệu | 20233772 + 20233735 | Final tuần 15 | Hạn Final | **Chưa:** code đã cài công tắc, chưa chạy |
| Hoàn thiện slide, báo cáo và nộp final | 20233772 + 20233735 | Final tuần 15 | Hạn Final | Đang hoàn thiện |

### **B5. Rủi ro / đang vướng / câu hỏi cho GV**

- **Cỡ mẫu và cách đánh giá:** các lớp F0 (55 BN) và F3 (73 BN) ít; tập kiểm tra độc lập chỉ có 75 bệnh nhân (F0 = 11, F3 = 15) nên khoảng tin cậy rộng. Trong kiểm định chéo, checkpoint được chọn trên fold validation nên số liệu OOF có thể hơi lạc quan; tập kiểm tra không bị ảnh hưởng vì chỉ chấm một lần.
- **Hai giai đoạn dùng chung bệnh nhân:** U-Net được huấn luyện trên 268 bệnh nhân của tập phát triển, cũng là nguồn của kiểm định chéo, nên kết quả OOF không hoàn toàn tách bạch với bước phân vùng; tập kiểm tra thì không bị ảnh hưởng (nằm trong phần hạn chế).
- **Chọn lát:** quy trình hiện chọn lát có gan bằng mặt nạ thật (cả trên tập kiểm tra); khi triển khai sẽ thay bằng mặt nạ dự đoán.
- **Nhóm F0:** người khỏe lấy từ nguồn riêng nên có thể mang khác biệt thu nhận ảnh. Ảnh đưa vào mô hình còn chứa hình dạng gan nên chưa loại trừ được việc mô hình dựa vào đường tắt.
- **Một lần chạy (seed 42), chưa ablation:** khoảng tin cậy phản ánh biến thiên giữa 5 fold; chưa kết luận được đóng góp riêng của mô hình lai hay bước phân vùng.
- **Câu hỏi cho GV:** thầy gợi ý làm nhị phân trước rồi 4 lớp. Nhóm làm trực tiếp 4 lớp F0–F3 (có cả người khỏe). Thầy có muốn nhóm bổ sung thêm mô hình nhị phân (khỏe / xơ gan) làm mốc so sánh không?

## **C. Tự đánh giá dự án theo Phụ lục FAIR, TRIPOD+AI, PROBAST+AI**

### **C1. FAIR — dữ liệu**

| Mục | Trả lời | Bằng chứng |
|---|---|---|
| Nguồn, phiên bản, ngày tải; checksum | CirrMRI600+ (Jha et al., Scientific Data 2025;12:896), tải từ OSF https://osf.io/cuk24/ ngày 20/9/2026. Checksum SHA-256 các tệp zip: sẽ ghi vào `Thong_tin_du_lieu.txt` | https://www.nature.com/articles/s41597-025-05201-7 |
| Giấy phép / DUA, căn cứ được phép dùng | Bài công bố dữ liệu ghi CC BY-SA 4.0; trang OSF hiển thị trường License là "Other", nhóm đối chiếu thêm với tệp `LICENSE.txt` trong gói dữ liệu. Dữ liệu công khai, dùng cho học tập, ghi nguồn đầy đủ, không đưa ảnh vào repo | https://osf.io/cuk24/ |
| Datasheet: quần thể, tiêu chí chọn/loại, định nghĩa và đơn vị biến, giới hạn | 373 bệnh nhân, ảnh T2W 3D (NIfTI) có mask gan: 318 ca xơ gan (nhãn mức độ từ cột "Radiological Evaluation": 131 nhẹ, 114 vừa, 73 nặng) và 55 người khỏe. Gán F0 = khỏe, F1 = nhẹ, F2 = vừa, F3 = nặng; mỗi volume cắt thành lát axial, giữ lát có gan ≥ 0,5% diện tích (7.752 lát). Giữ riêng 75 bệnh nhân (20%) làm tập kiểm tra độc lập (F0 = 11, F1 = 26, F2 = 23, F3 = 15), 298 bệnh nhân còn lại là tập phát triển. Thu tại Đại học Istanbul. Nhãn theo đánh giá hình ảnh | `report/datasheet.md`, `Thong_tin_du_lieu.txt` |
| Không có định danh bệnh nhân | Nhóm chỉ dùng mã bệnh nhân (C…, H…); dữ liệu gốc đã được ẩn danh theo IRB, chuyển từ DICOM sang NIfTI; repo không chứa ảnh hay họ tên | https://www.nature.com/articles/s41597-025-05201-7 |

### **C2. Hướng dẫn báo cáo**

- **Câu hỏi nghiên cứu của nhóm:** Với ảnh MRI T2W, quy trình hai giai đoạn (U-Net khoanh vùng gan, rồi mô hình lai DenseNet-121 + ViT-B/16 phân loại trên ảnh đã làm nổi vùng gan) phân loại được bốn mức F0–F3 đến mức nào, theo từng lát và theo từng bệnh nhân, trên tập kiểm tra độc lập?
- **Hướng dẫn báo cáo phù hợp:** TRIPOD+AI, vì đề tài phát triển và đánh giá một mô hình dự đoán chẩn đoán. Không dùng STARD-AI (không đánh giá xét nghiệm AI có sẵn so với chuẩn tham chiếu) và DECIDE-AI (chưa đánh giá lâm sàng giai đoạn sớm).
- **Số mục checklist đã đáp ứng / tổng số mục; các mục còn thiếu:** nhóm đã báo cáo đầy đủ các nhóm mục về dữ liệu, tiền xử lý, mô hình, chia tập, chỉ số và hạn chế (bản tự đánh giá ở `report/TRIPOD_AI.md`). Các mục còn bổ sung: tính cỡ mẫu, calibration, kiểm định ngoài, thông tin đạo đức; nhóm sẽ đối chiếu với checklist chính thức để hoàn thiện số mục.
- **Kết cục, nhãn, T0, biến có sẵn tại T0:** kết cục là mức xơ gan 4 lớp (F0 người khỏe, F1 nhẹ, F2 vừa, F3 nặng). T0 là lúc có ảnh MRI T2W; biến dự báo chỉ gồm ảnh MRI (không dùng tuổi, giới, xét nghiệm).

### **C3. PROBAST+AI — tự thẩm định dự án của nhóm**

| Miền | Nguy cơ sai lệch | Căn cứ trong repo | Việc sẽ làm để giảm nguy cơ |
|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao | Một trung tâm; nhóm F0 lấy từ nguồn riêng; nhãn từ đánh giá hình ảnh. `src/notebooks/liver_fibrosis_pipeline.ipynb`, mục dữ liệu | Nêu rõ hạn chế; bổ sung thí nghiệm chỉ dùng nhóm xơ gan (F1–F3) nếu còn thời gian |
| Biến dự báo | Không rõ | Việc chọn lát dùng mặt nạ thật (cả trên tập kiểm tra); ảnh trộn dùng mặt nạ do U-Net dự đoán | Chọn lát bằng mặt nạ dự đoán và đánh giá lại |
| Kết cục (chú ý incorporation bias) | Cao | Nhãn theo đánh giá hình ảnh, cùng loại thông tin với đầu vào; không đối chiếu sinh thiết | Nêu rõ trong hạn chế |
| Phân tích | Cao | Có: chia theo bệnh nhân (`StratifiedGroupKFold`), tập kiểm tra độc lập 75 bệnh nhân chỉ chấm một lần, kiểm tra trùng bệnh nhân (notebook in "Patient overlap = 0" cho 5 fold), chuẩn hóa theo từng volume nên không dùng thống kê của tập khác, CI theo 5 fold và bootstrap 2.000 lần theo bệnh nhân. Còn thiếu: calibration, PR-AUC, nhiều seed, ablation; tập kiểm tra nhỏ | Bổ sung ablation và calibration; ghi rõ giới hạn |

**Tính áp dụng (quần thể, bối cảnh dùng mô hình):** thấp ở giai đoạn này. Dữ liệu một nguồn, nhãn từ đọc ảnh, chưa kiểm định ngoài; kết quả phù hợp cho mục đích nghiên cứu và học tập, chưa dùng cho chẩn đoán.

### **C4. Bảng kiểm nhanh (Phụ lục §7)**

| Mục | Đạt / Chưa | Bằng chứng |
|---|---|---|
| Datasheet | Đạt | `report/datasheet.md`, `Thong_tin_du_lieu.txt` |
| Phiên bản + checksum dữ liệu | Một phần | Có nguồn, ngày tải và bài công bố (C1); checksum sẽ bổ sung |
| Không định danh; căn cứ được phép dùng dữ liệu | Đạt | Dữ liệu công khai, đã ẩn danh theo bài dữ liệu (C1) |
| Chọn đúng hướng dẫn báo cáo + checklist đã điền | Một phần | Đã chọn TRIPOD+AI (C2); `report/TRIPOD_AI.md` |
| Định nghĩa kết cục, nhãn, T0 | Đạt | Mục C2 |
| Chia theo bệnh nhân; tiền xử lý fit chỉ trên train | Đạt | Notebook in "Patient overlap = 0" cho 5 fold; tập kiểm tra tách từ đầu; chuẩn hóa theo từng volume |
| Mô hình mốc | Chưa | Đề xuất mốc: DenseNet-121 đơn lẻ và cấu hình không phân vùng (B2); code đã có, chưa chạy |
| AUC + calibration + Brier, kèm 95% CI | Một phần | Có AUC (kiểm định chéo) và CI theo 5 fold, bootstrap theo bệnh nhân trên tập kiểm tra (B1); calibration và Brier sẽ bổ sung |
| Cỡ mẫu có đủ không; giới hạn về tính áp dụng | Một phần | Nêu giới hạn ở B5 và C3; tập kiểm tra 75 bệnh nhân còn nhỏ |

## **D. Khai báo dùng AI**

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|---|---|---|
| Claude  | Hỗ trợ viết và sửa code; giải thích khái niệm và pipeline; hướng dẫn đọc và tóm tắt bài báo; rà soát số liệu; tính lại một số chỉ số phụ (IoU, MAE, F1 theo bệnh nhân) từ ma trận nhầm lẫn | Chạy code và đối chiếu output notebook; kiểm tra rò rỉ bằng số bệnh nhân trùng giữa train và validation; đối chiếu số liệu báo cáo với output và với ma trận nhầm lẫn trong hình; đối chiếu mô tả CirrGuide với trang arXiv 2609.14010; chạy `validate_submission.py` của lớp |
