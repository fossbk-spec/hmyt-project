# Bài kiểm tra lần 2 — Nhóm 06 — Ứng dụng học sâu trong phân vùng và phân loại xơ gan bằng ảnh MRI

Fork: https://github.com/nguyenthuylinh0903m-lang/hmyt-project · Nhánh: gd5-proposed-model · PR: https://github.com/fossbk-spec/hmyt-project/pull/25

Thành viên (MSSV) và vai trò:

* 20233772 — Đồng thực hiện; tham gia xử lý dữ liệu, huấn luyện và đánh giá U-Net, xây dựng mô hình phân loại và hoàn thiện báo cáo.
* 20233735 — Đồng thực hiện; tham gia tổng quan y văn, xử lý dữ liệu, đánh giá mô hình và hoàn thiện báo cáo.

Phân công chi tiết giữa hai thành viên chưa được ghi chính thức trong tài liệu hiện có.

**Bài toán và hướng tham chiếu.** Nhóm xây dựng quy trình hai giai đoạn trên ảnh MRI T2W của CirrMRI600+: (1) U-Net với bộ mã hóa ResNet-34 khoanh vùng gan; (2) mô hình lai DenseNet-121 và ViT-B/16 phân loại 4 mức F0–F3 trên ảnh đã làm nổi vùng gan. Ý tưởng "khoanh vùng gan rồi mới phân loại" cùng hướng với CirrGuide (Raju & Ma, 2026), nhưng nhóm **không tái hiện đúng pipeline của bài này**. Khác biệt chính nằm ở mục C2.

---

## A. Literature Review và research gaps

### A1. Chiến lược tìm kiếm

| Nguồn | Từ khóa / truy vấn | Khoảng năm | Số kết quả | Số bài giữ lại |
|-|-|-|-|-|
| PubMed | `("liver segmentation") AND ("U-Net") AND ("MRI")` | 2018–2026 | 24.600 | 6 |
| Google Scholar | `CirrMRI600+ liver cirrhosis T2-weighted classification` | 2022–2026 | 12 | 6 |
| arXiv | `liver cirrhosis stage MRI deep learning` | 2022–2026 | 17.000 | 7 |

Ngày tìm kiếm: 15/10/2026. Các nguồn có bài trùng nhau; sau khi loại trùng và áp dụng tiêu chí bên dưới, ma trận A2 giữ 11 bài.

Tiêu chí chọn / loại bài:

* Chọn nghiên cứu dùng MRI để phát hiện hoặc phân giai đoạn xơ gan / xơ hóa gan, hoặc phân vùng gan trên MRI bằng học sâu.
* Ưu tiên bài dùng chuỗi xung T2W hoặc bộ dữ liệu CirrMRI600+, vì cùng dữ liệu với đề tài của nhóm.
* Ưu tiên bài có báo cáo Dice/IoU (phân vùng) hoặc Accuracy, Sensitivity, Specificity, AUC (phân loại).
* Ưu tiên nghiên cứu 3–5 năm gần nhất, giữ một số bài cũ có giá trị nền tảng hoặc so sánh trực tiếp.
* Loại nghiên cứu chỉ dùng siêu âm, CT hoặc xét nghiệm huyết thanh, không dùng ảnh MRI.
* Loại bài không có số liệu hiệu năng đủ để đối chiếu, và bản trùng lặp của cùng một nghiên cứu.

### A2. Ma trận y văn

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

Ghi chú: các bài dùng số lớp, cách chia tập và đơn vị đánh giá (lát hay bệnh nhân) khác nhau, nên chỉ so sánh trực tiếp khi nêu rõ điều kiện (xem B3).

### A3. Research gaps

| Mã | Khoảng trống | Bằng chứng | Dự án của nhóm giải quyết bằng cách nào |
|---|---|---|---|
| G1 | Khả năng tổng quát hóa: phần lớn nghiên cứu dùng MRI một trung tâm và đánh giá trên tập chia nội bộ, chưa chứng minh trên nguồn dữ liệu độc lập | #1, #2, #3, #4, #5, #7, #8, #10, #11 | **Không giải quyết trực tiếp**, vì nhóm cũng chỉ dùng CirrMRI600+ (một trung tâm). Nhóm chỉ giảm rủi ro rò rỉ nội bộ: kiểm định chéo 5-fold chia theo bệnh nhân, kiểm tra số bệnh nhân trùng giữa train và validation bằng 0 ở cả 5 fold, và nêu rõ đây là hạn chế |
| G2 | Phân loại chi tiết mức độ xơ gan trên MRI T2W: phần lớn nghiên cứu T2W chỉ phát hiện xơ gan hoặc xơ hóa tiến triển; bài phân loại mức độ trên T2W (CirrGuide, Zeng) cho hiệu năng còn thấp, đặc biệt lớp mức vừa (F1 = 0,2979 ở CirrGuide) | #1, #2, #3, #5, #8 | Phân loại 4 mức F0–F3 (người khỏe, nhẹ, vừa, nặng) trên cả 373 bệnh nhân, bằng mô hình lai DenseNet-121 + ViT-B/16; báo cáo QWK, F1 và AUC từng lớp, theo lát và theo bệnh nhân. Nhãn là mức độ theo đánh giá hình ảnh của bộ dữ liệu, không phải thang METAVIR |
| G3 | Ảnh hưởng của phân vùng gan đến phân loại: sai số phân vùng có thể ảnh hưởng đặc trưng đầu vào, nhưng chưa được khảo sát đầy đủ | #1, #2, #3, #4, #8, #11 | **Giải quyết một phần.** Nhóm triển khai bước trộn ảnh α·(ảnh × mặt nạ) + (1 − α)·ảnh với α = 0,7 và có công tắc α = 0 để tắt phân vùng, nhưng chưa chạy ablation nên chưa đo được ảnh hưởng. Đây là việc ưu tiên nếu còn thời gian (B2) |
| G4 | Độ tin cậy và tính nhất quán đánh giá: một số bài báo cáo độ chính xác rất cao nhưng trộn nhiều phương thức ảnh, mẫu nhỏ hoặc chưa rõ tính độc lập giữa các tập | #7, #9, #10, #11 | Chia theo bệnh nhân (StratifiedGroupKFold) và kiểm tra không trùng bệnh nhân; báo cáo Accuracy, Macro-F1, F1 từng lớp, QWK, MAE, AUC; có khoảng tin cậy 95% tính từ 5 fold. **Chưa có** calibration, Brier và bootstrap theo bệnh nhân |
| G5 | Khai thác MRI T2W tiêu chuẩn: các phương pháp tốt trên MRI có tiêm thuốc tương phản chưa chắc duy trì được trên T2W | #1, #2, #3, #5, #6, #10, #11 | Chỉ dùng MRI T2W thường quy, không dùng thuốc tương phản |

### A4. Thẩm định bài quan trọng nhất trong A2 bằng PROBAST+AI

Bài được chọn: **#1 CirrGuide (Raju & Ma, 2026)**, vì đây là bài gần nhất với đề tài của nhóm (cùng CirrMRI600+ T2W, cùng hướng khoanh vùng gan rồi phân loại).

| Miền thẩm định | Mức độ nguy cơ sai lệch | Cơ sở đánh giá | Nhận xét và hạn chế |
|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao | Chỉ gồm bệnh nhân đã xơ gan, một trung tâm (Đại học Istanbul), không có nhóm khỏe | Bài chỉ phân biệt 3 mức trong nhóm đã xơ gan nên không đánh giá được khả năng phân biệt khỏe / xơ gan; kết quả khó suy ra cho quần thể thực tế |
| Biến dự báo | Thấp | Đầu vào là ảnh T2W 2D; mask dùng ở giai đoạn 2 là mask do giai đoạn 1 dự đoán, nên lúc suy luận không cần mask thật | Bài không ghi cách crop, cách chuẩn hóa, danh sách augmentation, ngưỡng τ nên khó tái hiện chính xác |
| Kết cục | Cao | Nhãn nhẹ/vừa/nặng lấy từ đánh giá hình ảnh học (radiological evaluation), không phải mô bệnh học | Nhãn và đầu vào cùng là ảnh, có nguy cơ nhãn không độc lập với dự báo; ranh giới giữa các mức liền kề mơ hồ (lớp mức vừa F1 chỉ 0,2979) |
| Phân tích | Cao | Tập test 31 bệnh nhân, lớp mức vừa chỉ 6 bệnh nhân (đúng 1/6); không có khoảng tin cậy, không có calibration, không kiểm định ngoài; so sánh với Zeng chỉ tham khảo vì khác cách chia | Chọn mô hình theo macro F1 trên validation là hợp lý, nhưng số liệu theo bệnh nhân dao động rất mạnh với cỡ mẫu này |

Tính áp dụng cho bài toán của nhóm: **trung bình**. Cùng dữ liệu và cùng hướng phương pháp nên đối chiếu được ở mức định tính, nhưng nhóm dùng 4 lớp có cả người khỏe, kiểm định chéo 5-fold và mô hình khác, nên các con số không so trực tiếp được (B3).

---

## B. Kết quả và timeline

### B1. Kết quả hiện có

Toàn bộ kết quả lấy từ notebook `src/notebooks/liver_fibrosis_pipeline.ipynb` (`SEED = 42`, `ALPHA = 0,7`, `QUICK_TEST = False`, chạy trên GPU Kaggle), **một lần chạy**.

**Dữ liệu và chia tập.**

* Phân vùng gan: 373 bệnh nhân chia 80/10/10 theo bệnh nhân. Train 298 BN (7.370 lát), validation 37 BN (931 lát), test 38 BN (879 lát). Số lát lớn hơn phần phân loại vì có giữ thêm một phần lát không có gan.
* Phân loại: 7.752 lát có gan (≥ 0,5% diện tích) của 373 bệnh nhân, trung bình 20,8 lát mỗi bệnh nhân. Kiểm định chéo `StratifiedGroupKFold` 5 fold theo bệnh nhân: mỗi fold validation có 74–75 bệnh nhân (1.450–1.598 lát), số bệnh nhân trùng giữa train và validation bằng 0 ở cả 5 fold. Phần phân loại không có tập test riêng.

| Mô hình | Tập đánh giá | Metric chính (giá trị, khoảng tin cậy) | Metric phụ | Nguồn |
|---|---|---|---|---|
| U-Net ResNet-34 (phân vùng gan) | Test 38 BN, 879 lát | Dice = 0,9487 (gộp mọi điểm ảnh). Chưa có CI | IoU gộp = 0,9024 (suy ra từ Dice: D/(2 − D)). Validation: Dice tốt nhất 0,9449 ở epoch 18 | Notebook mục 6 |
| DenseNet-121 + ViT-B/16, theo lát | 7.752 lát, out-of-fold (OOF) | QWK = 0,7080; trung bình theo fold 0,7042 ± 0,0493, CI 95% [0,6357; 0,7727] | Accuracy 0,5635 (CI theo fold [0,5169; 0,6083]); Macro-F1 0,5822; Balanced Accuracy 0,5961; MAE 0,480; AUC Macro 0,8121, Micro 0,8203; 95,8% lát đúng hoặc lệch một mức | Notebook mục 15, 17, 18 |
| Như trên, có TTA (5 biến thể ảnh) | 7.752 lát, OOF | QWK = 0,7098; CI 95% [0,6339; 0,7780] | Accuracy 0,5604; Macro-F1 0,5796 | Notebook mục 16 |
| DenseNet-121 + ViT-B/16, theo bệnh nhân (bỏ phiếu đa số các lát) | 373 BN | QWK = 0,7575; Accuracy = 0,6113 (228/373) | Macro-F1 0,638; MAE 0,416; 97,3% BN đúng hoặc lệch một mức | Notebook mục 19 |

CI 95% ở trên được tính từ kết quả của 5 fold (không phải bootstrap theo bệnh nhân). Các chỉ số IoU, MAE, Macro-F1 theo bệnh nhân và số liệu theo lớp ở mức bệnh nhân được tính lại từ ma trận nhầm lẫn do notebook in ra.

**Phân loại theo từng lớp.**

| Mức | Lớp | Precision | Recall | F1 | Specificity | AUC (một-với-còn-lại) | Số mẫu |
|---|---|---|---|---|---|---|---|
| Theo lát | F0 | 0,612 | 0,795 | 0,692 | 0,898 | 0,934 | 1.307 |
| Theo lát | F1 | 0,631 | 0,445 | 0,522 | 0,857 | 0,756 | 2.745 |
| Theo lát | F2 | 0,452 | 0,562 | 0,501 | 0,711 | 0,696 | 2.311 |
| Theo lát | F3 | 0,649 | 0,583 | 0,614 | 0,931 | 0,863 | 1.389 |
| Theo bệnh nhân | F0 | 0,649 | 0,909 | 0,758 | 0,915 | – | 55 |
| Theo bệnh nhân | F1 | 0,686 | 0,450 | 0,544 | 0,888 | – | 131 |
| Theo bệnh nhân | F2 | 0,483 | 0,623 | 0,544 | 0,707 | – | 114 |
| Theo bệnh nhân | F3 | 0,762 | 0,658 | 0,706 | 0,950 | – | 73 |

**Kết quả theo fold (theo lát, không TTA).**

| Fold | 1 | 2 | 3 | 4 | 5 | Trung bình ± độ lệch chuẩn |
|---|---|---|---|---|---|---|
| QWK | 0,7131 | 0,6335 | 0,7354 | 0,6663 | 0,7726 | 0,7042 ± 0,0493 |
| Accuracy | 0,5513 | 0,5390 | 0,5970 | 0,5207 | 0,6049 | 0,5626 ± 0,0329 |

**Ma trận nhầm lẫn** (hàng = nhãn thật, cột = dự đoán F0 / F1 / F2 / F3).

| Mức lát | F0 | F1 | F2 | F3 | | Mức bệnh nhân | F0 | F1 | F2 | F3 |
|---|---|---|---|---|---|---|---|---|---|---|
| Thật F0 | 1.039 | 201 | 64 | 3 | | Thật F0 | 50 | 4 | 1 | 0 |
| Thật F1 | 492 | 1.221 | 978 | 54 | | Thật F1 | 20 | 59 | 51 | 1 |
| Thật F2 | 156 | 476 | 1.298 | 381 | | Thật F2 | 7 | 22 | 71 | 14 |
| Thật F3 | 10 | 38 | 531 | 810 | | Thật F3 | 0 | 1 | 24 | 48 |

**Giải thích mô hình.** LayerCAM (nhánh DenseNet) và Attention Rollout (nhánh ViT) được vẽ trên vài ca bằng mô hình của fold 1 (hình `fig10_xai.png`). Đây chỉ là minh họa định tính, nhóm chưa đo tỷ lệ chú ý nằm trong vùng gan; một số bản đồ sáng cả vùng ngoài gan, nên chưa thể khẳng định mô hình chỉ dựa vào nhu mô gan.

**Lưu ý không báo cáo.** Notebook có một bước "giao diện lâm sàng" dự đoán đúng 18/20 ca (90%) bằng ensemble 5 mô hình. Các mô hình này đã được huấn luyện trên chính những ảnh đó, nên con số **không dùng làm kết quả đánh giá**.

### B2. Ablation (Mốc 3)

Nhóm **chưa thực hiện ablation** (`RUN_ABLATION = False`). Vì vậy chưa trả lời được các câu hỏi: (a) bước khoanh vùng và trộn ảnh có giúp phân loại không; (b) mô hình lai có tốt hơn dùng riêng DenseNet-121 hoặc ViT-B/16 không. Nhóm không kết luận về lợi ích của hai thành phần này.

Thí nghiệm duy nhất so sánh hai cấu hình là TTA:

| Cấu hình | QWK (OOF) | Accuracy (OOF) | Macro-F1 (OOF) |
|---|---|---|---|
| Không TTA | 0,7080 | 0,5635 | 0,5822 |
| Có TTA (5 biến thể) | 0,7098 | 0,5604 | 0,5796 |
| Chênh lệch | +0,0018 | −0,0031 | −0,0026 |

Mức chênh nhỏ hơn nhiều so với độ lệch chuẩn giữa các fold (0,049), nên TTA không cải thiện đáng kể. Nguồn: notebook mục 16.

Kế hoạch nếu còn thời gian: chạy `ALPHA = 0` (không dùng phân vùng), và `RUN_ABLATION = True` (DenseNet-only, ViT-only), cùng giao thức 5-fold và cùng seed.

### B3. Đối chiếu với y văn

Điều kiện so sánh khác nhau, nên bảng dưới chỉ để tham chiếu, **không kết luận hơn hay kém**.

| | Nhóm | CirrGuide (#1) | Khác biệt về điều kiện |
|---|---|---|---|
| Dữ liệu phân loại | 373 BN gồm 55 người khỏe; 4 lớp | 318 BN xơ gan; 3 lớp | Nhóm có thêm lớp F0 (người khỏe) |
| Cách chia | 5-fold theo bệnh nhân, OOF trên toàn bộ 373 BN | Chia sẵn 256/31/31; test 31 BN | Nhóm không có tập test riêng |
| Dice phân vùng | 0,9487 (test 38 BN, gộp pixel) | 0,8983 | Khác tập test; bài gốc không nêu rõ cách tính |
| Accuracy theo lát | 0,5635 | 0,6958 | 4 lớp thấp hơn 3 lớp ở mức đoán ngẫu nhiên |
| QWK theo lát | 0,7080 | 0,7758 | Cùng lý do |
| Accuracy theo bệnh nhân | 0,6113 | 0,7097 | Nhóm 373 BN, bài gốc 31 BN |

* So với **#5 Zeng** (Accuracy 63,8% trên T2W, 3 lớp): nhóm đạt 56,35% theo lát với 4 lớp. Khác số lớp và cách chia, chỉ tham khảo.
* So với **#4 Jha** (Dice T2W 3D tốt nhất 0,8651): Dice của nhóm cao hơn nhưng *không công bằng* vì nhóm tính trên lát 2D, gộp pixel, có cả người khỏe.
* So với **#2 Gupta** và **#3 Nowak**: đây là bài toán nhị phân, nên không đối chiếu số.
* Lỗi chủ yếu ở các mức liền kề: 978/2.745 lát F1 bị đoán thành F2 và 531/1.389 lát F3 bị đoán thành F2. Có 95,8% lát đúng hoặc lệch một mức, khớp với QWK cao hơn Accuracy.
* F0 nhận ra tốt nhất (Recall 0,795; AUC 0,934; theo bệnh nhân 50/55). Nhóm người khỏe lấy từ nguồn riêng, nên một phần khả năng phân biệt F0 có thể đến từ khác biệt thu nhận ảnh chứ không chỉ do tình trạng gan.
* Theo bệnh nhân cao hơn theo lát (Accuracy 0,6113 so với 0,5635; QWK 0,7575 so với 0,7080) do bỏ phiếu giảm ảnh hưởng của các lát sai lẻ. Hai con số tính trên hai đơn vị khác nhau, nên đây chỉ là dấu hiệu, không phải chứng minh.
* Quá khớp vừa phải: ở fold 5, Accuracy huấn luyện khoảng 0,68 trong khi validation khoảng 0,60.
* Bước trộn ảnh và mô hình lai **chưa có bằng chứng giúp ích** vì chưa chạy ablation (B2).

**Kết luận đối chiếu.** Phân vùng gan chạy tốt (Dice 0,9487). Phân loại 4 mức đạt QWK 0,708 theo lát và 0,757 theo bệnh nhân, trong đó nhầm lẫn chủ yếu giữa F1 và F2. Do khác biệt về số lớp, cách chia và cỡ mẫu, nhóm không kết luận hơn hay kém bài gốc. Điểm mạnh của dự án là dùng toàn bộ 373 bệnh nhân với chia theo bệnh nhân có kiểm tra không rò rỉ, đánh giá theo cả lát và bệnh nhân, và nêu rõ các hạn chế.

### B4. Timeline đến khi hoàn thành

Mốc: M3 tuần 10 · M4 tuần 12 · Final tuần 15.

| Việc | Phụ trách | Mốc | Trạng thái (Chưa / Đang / Xong + bằng chứng) |
|-|-|-|-|
| Tạo bộ dữ liệu F0–F3 từ ảnh gốc và CSV; kiểm tra khớp ID | 20233772 + 20233735 | M3 tuần 10 | Xong — khớp 318/318 ca xơ gan và 55/55 ca khỏe; 373 BN, 7.752 lát |
| Chia theo bệnh nhân và kiểm tra không rò rỉ | 20233772 + 20233735 | M3 tuần 10 | Xong — 5-fold, "Patient overlap = 0 in all folds" (notebook mục 10) |
| Tiền xử lý (cắt cường độ, median 3×3, CLAHE, 224×224) | 20233772 + 20233735 | M3 tuần 10 | Xong — `fig3_preprocessing.png` |
| U-Net ResNet-34 phân vùng gan | 20233772 + 20233735 | M3 tuần 10 | Xong — Dice test 0,9487 |
| Trộn ảnh α = 0,7 và huấn luyện DenseNet-121 + ViT-B/16 5-fold | 20233772 + 20233735 | M3 tuần 10 | Xong — QWK OOF 0,7080 |
| Đánh giá theo lát, TTA, ROC, theo bệnh nhân | 20233772 + 20233735 | M4 tuần 12 | Xong — `results/metrics.csv`, `fig8`, `fig9`, `fig_patient_confusion` |
| LayerCAM và Attention Rollout | 20233772 + 20233735 | M4 tuần 12 | Xong (định tính) — `fig10_xai.png` |
| Slide báo cáo | 20233772 + 20233735 | M3 tuần 10 | Cần cập nhật số liệu theo notebook rồi đưa file vào `slides/` của repo |
| Ablation (`ALPHA = 0`, DenseNet-only, ViT-only) | 20233772 + 20233735 | M4 tuần 12 | Chưa — công tắc có sẵn trong notebook |
| Calibration, Brier, bootstrap CI theo bệnh nhân | 20233772 + 20233735 | M4 tuần 12 | Chưa |
| SHA-256 dữ liệu, xác nhận giấy phép trên OSF | 20233772 + 20233735 | M4 tuần 12 | Chưa — lệnh: `sha256sum <tệp zip>` |
| Cấu trúc thư mục nộp, `submission.json`, README; chạy `validate_submission.py` và `review_project.py`; cập nhật PR #25 | 20233772 + 20233735 | M4 tuần 12 | Đang — `validate_submission.py` đã báo "PASSED" trên bản dựng lại |
| Nộp final, báo cáo và Pull Request | 20233772 + 20233735 | Final tuần 15 | Chưa |

### B5. Rủi ro / đang vướng / câu hỏi cho GV

* **Rò rỉ nhẹ giữa hai giai đoạn.** U-Net được huấn luyện trên 298 bệnh nhân, trong đó có bệnh nhân sau đó nằm trong fold validation của bước phân loại.
* **Chọn lát cần mặt nạ thật** (giữ lát có gan ≥ 0,5%), nên quy trình chưa hoàn toàn tự động; khi dùng thật cần chọn lát bằng mặt nạ dự đoán.
* **Nhóm F0 có nguồn riêng** (người khỏe), có thể gây nhiễu do khác biệt thu nhận ảnh.
* **Chỉ chạy một seed (42)**; chưa biết mức dao động do khởi tạo. CI trong báo cáo chỉ phản ánh biến thiên giữa 5 fold.
* **Nhãn theo đánh giá hình ảnh**, không đối chiếu sinh thiết; ranh giới F1–F2 mơ hồ.
* **Câu hỏi cho GV:** thầy gợi ý làm nhị phân trước rồi 4 lớp. Nhóm làm trực tiếp 4 lớp F0–F3 (có cả người khỏe) và chưa có mô hình nhị phân làm mốc. Cách này có được chấp nhận không, hay nhóm cần bổ sung mô hình nhị phân (khỏe / xơ gan)?

---

## C. Tự đánh giá dự án theo Phụ lục FAIR, TRIPOD+AI, PROBAST+AI

### C1. FAIR — dữ liệu

| Mục | Trả lời | Bằng chứng |
|-|-|-|
| Nguồn, phiên bản, ngày tải; checksum file dùng để huấn luyện | CirrMRI600+ (Jha et al., Scientific Data 2025;12:896, công bố 28/05/2025), tải từ OSF https://osf.io/cuk24/. Ngày tải: 20/9/2026. SHA-256 của các tệp zip dùng để huấn luyện: chưa tính (lệnh `sha256sum`) | https://www.nature.com/articles/s41597-025-05201-7 |
| Giấy phép / DUA, căn cứ được phép dùng | Bản tóm tắt của bài dữ liệu ghi CC BY-SA 4.0. **Chưa khớp hoàn toàn với OSF:** trang dự án OSF (kiểm tra 28/11/2026) hiển thị trường License là "Other". Nhóm cần mở mục Files/Wiki và tệp `LICENSE.txt` của OSF để đọc điều khoản thực tế. Trong lúc chờ xác nhận: dữ liệu công khai, dùng cho học tập, ghi nguồn, không đưa dữ liệu ảnh vào repo | https://osf.io/cuk24/ |
| Datasheet: quần thể, tiêu chí chọn/loại, định nghĩa và đơn vị biến, giới hạn | Nhóm dùng ảnh T2W 3D (NIfTI) có mask gan của **373 bệnh nhân**: 318 ca xơ gan (nhãn mức độ từ file CSV "Radiological Evaluation": 131 nhẹ, 114 vừa, 73 nặng) và 55 người khỏe. Gán nhãn F0 = người khỏe, F1 = nhẹ, F2 = vừa, F3 = nặng. Mỗi volume được cắt thành lát axial; phần phân loại giữ 7.752 lát có gan (≥ 0,5% diện tích). Dữ liệu gốc thu tại Đại học Istanbul (một trung tâm, nhiều hãng máy). Giới hạn: nhãn mức độ từ đọc ảnh, không phải sinh thiết; nhóm khỏe nhỏ và lấy từ nguồn riêng; một nguồn dữ liệu. Datasheet đầy đủ: `report/datasheet.md` | `Thong_tin_du_lieu.txt` |
| Không có định danh bệnh nhân | Nhóm chỉ dùng mã bệnh nhân (C…, H…); không đưa ảnh hay họ tên vào repo. Theo bài dữ liệu, dữ liệu gốc đã được ẩn danh theo yêu cầu IRB, loại bỏ thông tin sức khỏe cá nhân (PHI) và chuyển từ DICOM sang NIfTI | https://www.nature.com/articles/s41597-025-05201-7 |

### C2. Hướng dẫn báo cáo

* **Câu hỏi nghiên cứu của nhóm:** Với ảnh MRI T2W, quy trình hai giai đoạn (U-Net khoanh vùng gan, rồi mô hình lai DenseNet-121 + ViT-B/16 phân loại trên ảnh đã làm nổi vùng gan) phân loại được bốn mức F0–F3 (người khỏe, nhẹ, vừa, nặng) đến mức nào, theo từng lát và theo từng bệnh nhân?
* **Hướng dẫn báo cáo phù hợp:** *TRIPOD+AI*, vì đề tài phát triển và đánh giá một mô hình dự đoán chẩn đoán. Không dùng STARD-AI vì nhóm không đánh giá một xét nghiệm AI có sẵn so với chuẩn tham chiếu; không dùng DECIDE-AI vì chưa đánh giá lâm sàng giai đoạn sớm.
* **Số mục checklist đã đáp ứng / tổng số mục:** nhóm chưa đếm theo checklist chính thức. Tự đánh giá theo nhóm mục: đã báo cáo dữ liệu, tiền xử lý, mô hình, chia tập, chỉ số, hạn chế; còn thiếu cỡ mẫu, calibration, kiểm định ngoài, công bằng giữa các phân nhóm, thông tin đạo đức. Chi tiết trong `report/TRIPOD_AI.md`.
* **Kết cục, nhãn, T0, biến có sẵn tại T0:** kết cục là mức xơ gan 4 lớp (F0 người khỏe, F1 nhẹ, F2 vừa, F3 nặng). T0 là lúc có ảnh MRI T2W; biến dự báo chỉ gồm ảnh MRI (không dùng tuổi, giới, xét nghiệm).

**Thiết kế mô hình và đối chiếu với CirrGuide.**

| Thành phần | Nhóm thực hiện | CirrGuide (theo bài) |
|-|-|-|
| Dữ liệu và chia tập | T2W 3D của 373 BN (có 55 người khỏe), cắt lát axial; phân vùng chia 80/10/10; phân loại 5-fold theo bệnh nhân | T2W 2D chia sẵn, 318 BN xơ gan, 256/31/31 |
| Số lớp | 4 (F0–F3) | 3 (nhẹ, vừa, nặng) |
| Tiền xử lý | Cắt cường độ ở phân vị 0,5–99,5 theo volume, lọc median 3×3, CLAHE (clip 2,0; lưới 8×8), resize 224×224, chuẩn hóa ImageNet | Crop, resize 256×256, chuẩn hóa (bài không nêu chi tiết) |
| Giai đoạn 1: phân vùng | U-Net, encoder ResNet-34 tiền huấn luyện ImageNet; BCE + Dice; AdamW (lr 2×10⁻⁴), batch 16, tối đa 30 epoch, dừng sớm 7 epoch; augmentation affine (xoay ±15°), độ sáng và tương phản | ResNet50 + Attention U-Net; 0,5 Dice + 0,5 BCE |
| Hậu xử lý và trộn ảnh | Giữ vùng liên thông ≥ 20% vùng lớn nhất, giãn 5×5; ảnh vào = 0,7·(ảnh × mặt nạ) + 0,3·ảnh; nếu vùng gan < 0,5% thì dùng ảnh gốc | Mask mềm đưa vào cơ chế Mask-Guided Attention Pooling bên trong mạng |
| Giai đoạn 2: phân loại | DenseNet-121 và ViT-B/16 (tiền huấn luyện ImageNet), ghép đặc trưng 1.792 chiều, đầu phân loại 512 → 128 → 4 | ResNet50 + GAP + MAP, MLP, 3 lớp |
| Huấn luyện giai đoạn 2 | 15 epoch đầu chỉ train đầu phân loại, sau đó mở khối dense cuối của DenseNet và 3 khối cuối của ViT; AdamW (weight decay 0,02), lịch cosine, batch 16 tích lũy 2 bước, tối đa 50 epoch, dừng sớm 15 epoch; chọn checkpoint theo QWK | AdamW, lr 1×10⁻⁴, batch 12, tối đa 40 epoch, chọn theo macro-F1 |
| Hàm mất mát | Cross-entropy có trọng số lớp (nghịch tần suất, F2 nhân đôi), làm mịn nhãn 0,1, cộng 0,3 lần thành phần phạt thứ tự | Cross-entropy, lấy mẫu có trọng số |
| Từ lát lên bệnh nhân | Bỏ phiếu đa số các lát | Trung bình softmax các lát |
| Chỉ số | Dice; Accuracy, Macro-F1, QWK, MAE, AUC, độ nhạy/đặc hiệu từng lớp; theo lát và theo bệnh nhân | Dice, mIoU; Accuracy, macro-F1, QWK, MAE |
| Giải thích | LayerCAM (DenseNet), Attention Rollout (ViT) | Grad-CAM |

Nhóm **không** tái hiện đúng pipeline CirrGuide: khác số lớp, kiến trúc, cách chia tập và cách gộp theo bệnh nhân.

### C3. PROBAST+AI — tự thẩm định dự án của nhóm

| Miền | Nguy cơ sai lệch (thấp / cao / không rõ) | Căn cứ trong repo | Việc sẽ làm để giảm nguy cơ |
|-|-|-|-|
| Người tham gia và nguồn dữ liệu | Cao | Một trung tâm; nhóm khỏe (F0) lấy từ nguồn riêng nên có thể gây nhiễu khác biệt thu nhận ảnh; nhãn mức độ đến từ đọc ảnh, không phải mô bệnh học. `src/notebooks/liver_fibrosis_pipeline.ipynb`, mục 4 | Nêu rõ hạn chế; nếu còn thời gian, thêm mô hình chỉ dùng nhóm xơ gan (F1–F3) để loại nhiễu từ F0 |
| Biến dự báo | Không rõ | Việc chọn lát dùng mặt nạ thật (≥ 0,5% gan), không tái hiện được khi triển khai; mặt nạ trộn ảnh do U-Net dự đoán. Notebook mục 4 và 7 | Chọn lát bằng mặt nạ dự đoán và đánh giá lại |
| Kết cục | Cao | Nhãn theo đánh giá hình ảnh, cùng loại thông tin với đầu vào, không đối chiếu sinh thiết | Nêu rõ hạn chế |
| Phân tích | Cao | Có: chia theo bệnh nhân (`StratifiedGroupKFold`) và kiểm tra trùng bệnh nhân bằng 0 (mục 10); chuẩn hóa theo từng volume nên không dùng thống kê của tập khác; CI từ 5 fold. Thiếu: tập test độc lập (checkpoint chọn trên fold đánh giá), U-Net train trên bệnh nhân cũng nằm trong fold đánh giá, chưa ablation, chưa calibration, một seed, chưa kiểm định ngoài | Ghi rõ trong hạn chế; bổ sung ablation và calibration nếu còn thời gian |

Tính áp dụng (quần thể, bối cảnh dùng mô hình): thấp. Dữ liệu một nguồn, nhãn từ đọc ảnh, chưa có kiểm định ngoài, hiệu năng phân loại còn khiêm tốn (QWK 0,708 theo lát; Accuracy 56,35%), nên chưa đủ để dùng trong lâm sàng.

### C4. Bảng kiểm nhanh (Phụ lục §7)

| Mục | Đạt / Chưa | Bằng chứng |
|-|-|-|
| Datasheet | Đạt | `report/datasheet.md`, `Thong_tin_du_lieu.txt` |
| Phiên bản + checksum dữ liệu | Chưa | Có nguồn và bài công bố (C1); SHA-256 chưa tính |
| Không định danh; căn cứ được phép dùng dữ liệu | Một phần | Dữ liệu công khai, đã ẩn danh theo bài dữ liệu; giấy phép cần đối chiếu lại với OSF (C1) |
| Chọn đúng hướng dẫn báo cáo + checklist đã điền | Một phần | Đã chọn TRIPOD+AI (C2); `report/TRIPOD_AI.md` là bản tự đánh giá rút gọn |
| Định nghĩa kết cục, nhãn, T0 | Đạt | Mục C2 |
| Chia theo bệnh nhân; tiền xử lý fit chỉ trên train | Đạt | Notebook mục 10 ("Patient overlap = 0"); chuẩn hóa theo từng volume |
| Mô hình mốc | Chưa | Chưa có mô hình nhị phân hoặc cấu hình ablation làm mốc (B2) |
| AUC + calibration + Brier + 95% CI | Một phần | Có AUC và CI theo 5 fold (B1); chưa có calibration, Brier và bootstrap theo bệnh nhân |
| Cỡ mẫu và giới hạn về tính áp dụng | Một phần | Nêu giới hạn (B5, C3); chưa có tính cỡ mẫu chính thức |

---

## D. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|-|-|-|
| Claude (Anthropic) | Hỗ trợ viết và sửa code Colab/Kaggle, hướng dẫn đọc và tóm tắt các bài báo; rà soát tính nhất quán số liệu;; tính lại một số chỉ số phụ (IoU, MAE, F1 theo bệnh nhân) từ ma trận nhầm lẫn | Đối chiếu output của notebook; kiểm tra rò rỉ bằng số bệnh nhân trùng giữa train và validation; đối chiếu số liệu trong báo cáo với output notebook; đối chiếu mô tả CirrGuide với trang arXiv 2609.14010; chạy `validate_submission.py` của lớp |
