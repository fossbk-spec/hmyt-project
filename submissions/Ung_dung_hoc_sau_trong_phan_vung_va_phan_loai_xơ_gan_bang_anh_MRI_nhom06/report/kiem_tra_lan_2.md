# Bài kiểm tra lần 2 — Nhóm 06 — Ứng dụng học sâu trong phân vùng và phân loại xơ gan bằng ảnh MRI

Fork: https://github.com/nguyenthuylinh0903m-lang/hmyt-project · Nhánh: gd5-proposed-model · PR: https://github.com/fossbk-spec/hmyt-project/pull/25

Thành viên (MSSV hoặc alias) và vai trò:

* 20233772 — Đồng thực hiện; tham gia xử lý dữ liệu, huấn luyện và đánh giá U-Net, xây dựng mô hình phân loại và hoàn thiện báo cáo. Phân công chi tiết giữa hai thành viên chưa được ghi chính thức trong tài liệu hiện có.
* 20233735 — Đồng thực hiện; tham gia tổng quan y văn, xử lý dữ liệu, đánh giá mô hình và hoàn thiện báo cáo. Phân công chi tiết giữa hai thành viên chưa được ghi chính thức trong tài liệu hiện có.

**Bài báo nền của đề tài:** CirrGuide (Raju & Ma, 2026), nhóm tái hiện đúng pipeline của bài này (xem mục C2).

---

## A. Literature Review và research gaps

### A1. Chiến lược tìm kiếm

| Nguồn | Từ khóa / truy vấn | Khoảng năm | Số kết quả | Số bài giữ lại |
|-|-|-|-|-|
| PubMed | `("liver segmentation") AND ("U-Net") AND ("MRI")` | 2018–2026 | [24.600] | [6] |
| Google Scholar | `CirrMRI600+ liver cirrhosis T2-weighted classification` | 2022–2026 | [12] | [6] |
| arXiv | `liver cirrhosis stage MRI deep learning` | 2022–2026 | [17.000] | [7] |

Ngày tìm kiếm: [15/10/2026].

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
| 1 | Raju & Ma, 2026, CirrGuide: A Deep Cascaded Framework for Liver Cirrhosis Segmentation and Severity Classification from T2-Weighted MRI. Workshop MLMI 2026, tổ chức cùng MICCAI 2026 | https://arxiv.org/abs/2609.14010 | CirrMRI600+, tập T2W 2D chia sẵn: 318 bệnh nhân xơ gan, chia 256/31/31 bệnh nhân (5.428 / 674 / 664 lát); nhãn mask gan và mức độ nhẹ/vừa/nặng | Hai giai đoạn: (1) ResNet50 encoder + Attention U-Net decoder cho ra mask mềm; (2) ResNet50 phân loại, kết hợp đặc trưng toàn cục (GAP, F3–F5) và đặc trưng vùng dẫn đường bằng mask (Mask-Guided Attention Pooling, F4–F5), qua MLP, 3 lớp | Phân vùng: Dice 0,8983; mIoU 0,8414. Phân loại theo lát: Acc 0,6958; macro F1 0,6155; QWK 0,7758; MAE 0,3102; F1 từng lớp: nhẹ 0,8608, nặng 0,6877, vừa 0,2979. Theo bệnh nhân (31 BN): Acc 0,7097; macro F1 0,5859 | Không (đánh giá trên tập test chính thức của cùng bộ dữ liệu) | Tập test chỉ 31 bệnh nhân, lớp vừa chỉ 6 bệnh nhân; không có nhóm khỏe; mask dự đoán chưa được thử với nhiễu; xử lý 2D từng lát, chưa dùng quan hệ giữa các lát; nhãn mức độ dựa trên đánh giá hình ảnh |
| 2 | Gupta et al., 2025, Advanced liver fibrosis detection using a two-stage deep learning approach on standard T2-weighted MRI | https://doi.org/10.1007/s00261-025-05160-y | CirrMRI600+ (n = 374: 318 bệnh nhân xơ gan, 56 người khỏe mạnh) và dữ liệu nội bộ (n = 187 bệnh nhân mắc bệnh gan mạn tính) | Hai giai đoạn: nnU-Net phân vùng gan + Masked Attention ResNet phân loại xơ hóa tiến triển (METAVIR ≥ F3) | Dice 0,960 ± 0,009; IoU 0,923 ± 0,016; AUC 0,811; Acc 0,783; Sens 0,778; Spec 0,800 (tập kiểm tra n = 23) | Không (có tập kiểm tra độc lập nội bộ n = 23, chưa chứng minh kiểm định ngoài trung tâm) | Tập kiểm tra nhỏ; hiệu suất phân loại phụ thuộc chất lượng phân đoạn gan; chưa đánh giá trên nhiều trung tâm độc lập |
| 3 | Nowak et al., 2021, Detection of liver cirrhosis in standard T2-weighted MRI using deep transfer learning, European Radiology | https://doi.org/10.1007/s00330-021-07858-1 | 713 bệnh nhân tại một bệnh viện (553 xơ gan, 160 nhóm chứng); MRI T2W, một lát tại mức thùy đuôi | U-Net với encoder ResNet34 phân vùng gan + ResNet50 phân loại xơ gan | Dice > 0,98; Acc test = 0,96 khi có phân vùng và 0,95 khi không phân vùng; Sens = 1,00; Spec = 0,83 | Không (chia train/validation/test nội bộ 70/15/15) | Nghiên cứu một trung tâm; dùng một lát MRI chọn thủ công; chỉ phát hiện xơ gan, chưa phân loại các mức độ |
| 4 | Jha et al., 2025, Large Scale MRI Collection and Segmentation of Cirrhotic Liver (CirrMRI600+), Scientific Data | https://doi.org/10.1038/s41597-025-05201-7 | CirrMRI600+: 628 scan MRI từ 339 bệnh nhân (310 T1W, 318 T2W), gần 40.000 lát có nhãn phân vùng gan | Benchmark 11 mô hình phân vùng 3D và 6 mô hình 2D; gồm nnUNet, Attention U-Net, nnFormer, nnSynergyNet3D, MedSegDiff... | T2W 3D: nnSynergyNet3D đạt Dice 0,8651; T1W 3D: Dice 0,8789; T2W 2D: MedSegDiff đạt Dice 0,7667 | Có (kiểm định chéo tập LiTS, nhưng khác phương thức ảnh: CT) | Chỉ phân vùng gan, chưa có mô hình phân loại; dữ liệu một trung tâm; nhãn phân vùng có thể chưa chính xác hoàn toàn |
| 5 | Zeng et al., 2025, Liver Cirrhosis Stage Estimation from MRI with Deep Learning, arXiv:2502.18225 | https://arxiv.org/abs/2502.18225 | CirrMRI600+: 628 scan MRI từ 339 bệnh nhân (310 T1W, 318 T2W) | Deep learning đa chuỗi MRI, học đặc trưng đa tỷ lệ và attention đặc thù cho từng chuỗi; phân loại 3 giai đoạn (nhẹ, vừa, nặng) | T1W: Acc 72,8%; T2W: Acc 63,8% | Không (tập chia nội bộ của CirrMRI600+) | Chỉ 3 mức; hiệu suất trên T2W thấp; nhãn dựa trên đánh giá hình ảnh, chưa thay thế mô bệnh học |
| 6 | Liu et al., 2025 (bản arXiv 2024), MERIT: Multi-view Evidential Learning for Reliable and Interpretable Liver Fibrosis Staging, Medical Image Analysis | https://doi.org/10.1016/j.media.2025.103507 · https://arxiv.org/abs/2405.02918 | 703 bệnh nhân; MRI pha gan–mật có tiêm Gd-EOB-DTPA; đa trung tâm, nhiều máy MRI; nhãn xơ hóa S1–S4 | Multi-view Evidential Deep Learning; kết hợp 9 góc nhìn cục bộ và góc nhìn toàn cục bằng Subjective Logic, định lượng độ bất định | Cải thiện độ tin cậy và khả năng diễn giải; đánh giá khi dữ liệu dịch chuyển phân phối; chưa ghi chỉ số định lượng vì chưa đối chiếu bảng kết quả gốc | Không (có đánh giá đa trung tâm và OOD, chưa có cohort độc lập bên ngoài) | Phụ thuộc chất lượng và đặc trưng các góc nhìn MRI; cần thêm đánh giá trên nhóm bệnh nhân và điều kiện chụp khác |
| 7 | Lilhore et al., 2025, Advanced Liver Fibrosis Detection and Classification Through Deep Learning-Driven Image Analysis | https://doi.org/10.1007/s44196-025-01065-2 | Liver Fibrosis Dataset (LiverFib): 3.100 ảnh, gồm MRI và CT, 5 giai đoạn F0–F4 | EfficientNet-B7 + Dual Attention (không gian và kênh) + Dilated Convolutions | Accuracy 98,5%; Precision 97,2%; Recall 96,5%; F1 96,8%; AUC 0,98 | Không (chia nội bộ 70/15/15) | Chưa kiểm định đa trung tâm; trộn MRI và CT; chưa rõ tính độc lập theo bệnh nhân giữa các tập |
| 8 | Luetkens et al., 2022, Deep learning supports the differentiation of alcoholic and other-than-alcoholic cirrhosis based on MRI, Scientific Reports | https://doi.org/10.1038/s41598-022-12410-2 | 465 bệnh nhân xơ gan một trung tâm (221 do rượu, 244 không do rượu); MRI T2W, một lát tại mức thùy đuôi | Phân vùng gan tự động + ResNet50 và DenseNet121 pretrained ImageNet để phân biệt nguyên nhân xơ gan | ResNet50: AUC 0,82 (95% CI: 0,71–0,91); Acc 0,75 (95% CI: 0,64–0,85) | Không (85% train với 5-fold CV, 15% test) | Proof-of-concept, một trung tâm; một lát MRI; phân biệt nguyên nhân chứ không phân giai đoạn |
| 9 | Yu et al., 2018, Deep learning enables automated scoring of liver fibrosis stages, Scientific Reports | https://doi.org/10.1038/s41598-018-34300-2 | 25 chuột Wistar; 100 ảnh SHG của mô gan; 5 giai đoạn METAVIR F0–F4, mỗi giai đoạn 20 mẫu | AlexNet-CNN pretrained, transfer learning; so sánh ANN, MLR, SVM, Random Forest | AUROC của CNN: 0,93 (F0 vs F1–F4); 0,85 (F0–F1 vs F2–F4); 0,95 (F0–F2 vs F3–F4); 0,88 (F0–F3 vs F4) | Không (leave-one-out nội bộ) | Mô hình chuột gây xơ hóa bằng TAA, chưa kiểm chứng trên người; mẫu nhỏ; không phải ảnh MRI |
| 10 | Yasaka et al., 2018, Liver Fibrosis: Deep Convolutional Neural Network for Staging by Using Gadoxetic Acid-enhanced Hepatobiliary Phase MR Images, Radiology | https://doi.org/10.1148/radiol.2017171928 | 634 bệnh nhân một trung tâm; 534 train, 100 test; MRI pha gan–mật có tiêm Gd-EOB-DTPA; F0–F4 xác nhận bằng sinh thiết hoặc mẫu phẫu thuật | Deep Convolutional Neural Network, xây dựng điểm xơ hóa FDL từ ảnh MRI | Spearman r = 0,63 (p < 0,001); AUC: 0,84 (F4); 0,84 (F3); 0,85 (F2) | Không (tập test nội bộ) | Hồi cứu một trung tâm; cần thuốc tương phản; hiệu quả giữa các giai đoạn chưa đồng đều |
| 11 | Hectors et al., 2021, Fully automated prediction of liver fibrosis using deep learning analysis of gadoxetic acid-enhanced MRI, European Radiology | https://doi.org/10.1007/s00330-020-07475-4 | 355 bệnh nhân một trung tâm; train 178, validation 123, test 54; MRI gadoxetic acid pha gan–mật và mô bệnh học | Phân vùng gan tự động + VGG16 pretrained ImageNet dự đoán các ngưỡng F1–F4, F2–F4, F3–F4, F4 | AUC test: 0,77 (F1–F4); 0,91 (F2–F4); 0,90 (F3–F4); 0,85 (F4) | Không (tập test nội bộ) | Hồi cứu một trung tâm; test nhỏ (54 BN); AUC validation thấp hơn đáng kể so với train, khái quát hóa còn hạn chế |

Ghi chú: Dice valid (gộp pixel theo batch) và Dice test (trung bình từng lát) tính khác nhau nên không so trực tiếp. Với Baseline 1 (có nhóm khỏe), trên test có 83 lát không có gan (238 lát nhóm khỏe trừ 155 lát có gan), mô hình dự đoán nhầm có gan ở 6 lát. Kết quả phân loại theo pipeline CirrGuide xem mục B1.

### A3. Research gaps

| Mã | Khoảng trống | Bằng chứng | Dự án của nhóm giải quyết bằng cách nào |
|---|---|---|---|
| G1 | Khả năng tổng quát hóa: phần lớn nghiên cứu dùng MRI một trung tâm và đánh giá trên tập chia nội bộ, chưa chứng minh trên nguồn dữ liệu độc lập | #1, #2, #3, #4, #5, #7, #8, #10, #11 | Dự án **không giải quyết trực tiếp** khoảng trống này vì cũng chỉ dùng CirrMRI600+ (một trung tâm). Nhóm chỉ giảm rủi ro rò rỉ nội bộ: dùng đúng split chính thức theo bệnh nhân, kiểm tra giao các tập = 0, và nêu rõ đây là hạn chế |
| G2 | Phân loại chi tiết mức độ xơ gan trên MRI T2W: các nghiên cứu T2W chủ yếu phát hiện xơ gan hoặc xơ hóa tiến triển; bài phân loại mức độ trên T2W (CirrGuide, Zeng) cho hiệu năng còn thấp, đặc biệt lớp mức vừa (F1 = 0,2979 ở CirrGuide) | #1, #2, #3, #5, #8 | Tái hiện CirrGuide phân loại 3 mức (nhẹ, vừa, nặng) theo nhãn CirrMRI600+ (đánh giá hình ảnh, không phải thang METAVIR F0–F4), báo cáo F1 từng lớp để theo dõi lớp mức vừa. Nhóm không mở rộng sang 4 lớp |
| G3 | Ảnh hưởng của phân vùng gan đến phân loại: sai số phân vùng có thể ảnh hưởng đặc trưng đầu vào, nhưng chưa được khảo sát đầy đủ | #1, #2, #3, #4, #8, #11 | Dùng mask mềm của giai đoạn 1 làm tiền đề cho giai đoạn 2 đúng như CirrGuide; ablation so sánh cấu hình đầy đủ với cấu hình chỉ đặc trưng toàn cục (không dùng mask), theo Bảng 4 của bài; báo cáo Dice theo khối từng bệnh nhân (CirrGuide chưa thử nhiễu mask) |
| G4 | Độ tin cậy và tính nhất quán đánh giá: một số bài báo cáo độ chính xác rất cao nhưng trộn nhiều phương thức ảnh, mẫu nhỏ hoặc chưa rõ tính độc lập giữa các tập | #7, #9, #10, #11 | Dữ liệu có nguồn gốc xác định, chia theo bệnh nhân, báo cáo Accuracy, macro F1, F1 từng lớp, QWK, MAE (theo CirrGuide), thêm AUC, calibration, Brier và 95% CI bootstrap theo bệnh nhân |
| G5 | Khai thác MRI T2W tiêu chuẩn: các phương pháp tốt trên MRI có tiêm thuốc tương phản chưa chắc duy trì được trên T2W | #1, #2, #3, #5, #6, #10, #11 | Tập trung vào T2W 2D của CirrMRI600+ giống CirrGuide |

### A4. Thẩm định bài quan trọng nhất trong A2 bằng PROBAST+AI

Bài được chọn: **#1 CirrGuide (Raju & Ma, 2026)**, vì đây là bài nền mà nhóm tái hiện, cùng dữ liệu (CirrMRI600+ T2W 2D) và cùng split.

| Miền thẩm định | Mức độ nguy cơ sai lệch | Cơ sở đánh giá | Nhận xét và hạn chế |
|---|---|---|---|
| Người tham gia và nguồn dữ liệu | Cao | Chỉ gồm bệnh nhân đã xơ gan, một trung tâm (Đại học Istanbul), không có nhóm khỏe | Bài chỉ phân biệt 3 mức trong nhóm đã xơ gan nên không đánh giá được khả năng phân biệt khỏe / xơ gan; kết quả khó suy ra cho quần thể thực tế |
| Biến dự báo | Thấp | Đầu vào là ảnh T2W 2D; mask dùng ở giai đoạn 2 là mask do giai đoạn 1 dự đoán, nên lúc suy luận không cần mask thật | Bài không ghi cách crop, cách chuẩn hóa, danh sách augmentation, ngưỡng τ nên khó tái hiện chính xác |
| Kết cục | Cao | Nhãn nhẹ/vừa/nặng lấy từ đánh giá hình ảnh học (radiological evaluation), không phải mô bệnh học | Nhãn và đầu vào cùng là ảnh, có nguy cơ nhãn không độc lập với dự báo; ranh giới giữa các mức liền kề mơ hồ (lớp mức vừa F1 chỉ 0,2979) |
| Phân tích | Cao | Tập test 31 bệnh nhân, lớp mức vừa chỉ 6 bệnh nhân (đúng 1/6); không có khoảng tin cậy, không có calibration, không kiểm định ngoài; so sánh với Zeng chỉ tham khảo vì khác cách chia | Chọn mô hình theo macro F1 trên validation là hợp lý, nhưng số liệu theo bệnh nhân dao động rất mạnh với cỡ mẫu này |

Tính áp dụng cho bài toán của nhóm: **cao** về phương pháp, vì nhóm dùng cùng dữ liệu, cùng split, cùng pipeline nên có thể đối chiếu trực tiếp. Hạn chế cần lưu ý: bài không có nhóm khỏe, nên kết quả không suy ra được cho bài toán phân biệt khỏe / xơ gan; nhóm cũng không làm bài toán này.

---

## B. Kết quả và timeline

### B1. Kết quả hiện có

Có hai nhóm kết quả, không gộp với nhau:

* **Baseline 1 (Mốc 2)**: U-Net phân vùng gan, huấn luyện ở giai đoạn trước với tiền xử lý cũ, trên tập 37 bệnh nhân gồm cả nhóm khỏe (902 lát = 664 lát xơ gan + 238 lát khỏe; 155 lát khỏe có gan, 83 lát không có gan; dự đoán nhầm có gan ở 6/83 lát; 819 lát có gan).
* **Pipeline CirrGuide (Mốc 3)**: notebook `CirrGuide_Colab_v2.ipynb`, `SEED = 42`, `MODE = full`, **một lần chạy**. Chỉ dùng bệnh nhân xơ gan theo split chính thức: train 253 ca / 5.364 lát (bài gốc 256 / 5.428, nhóm loại 3 ca `cirr_343`, `cirr_429`, `cirr_440` = 64 lát vì thiếu nhãn mức độ trong CSV), val 31 ca / 674 lát, test 31 ca / 664 lát (16 nhẹ, 6 vừa, 9 nặng).

| Mô hình | Tập đánh giá | Metric chính (giá trị, 95% CI) | Metric phụ | Nguồn số liệu |
|---|---|---|---|---|
| Baseline 1: U-Net phân vùng | Test 37 BN, 902 lát (tiền xử lý cũ) | Dice từng lát toàn bộ test = 0,9025 ± 0,1760; trên 819 lát có gan = 0,8994; Dice theo khối bệnh nhân = 0,9513 (37 BN). Không có CI | IoU = 0,8522 ± 0,1895; Precision = 0,9066 ± 0,1722; Recall = 0,9136 ± 0,1834. Trên 819 lát có gan: IoU 0,8476, Precision 0,9256, Recall 0,9116. Nhóm xơ gan: Dice từng lát 0,9006; theo khối 0,9482 (31 BN) | Notebook đánh giá phân vùng giai đoạn trước |
| CirrGuide-Seg: ResNet50 + Attention U-Net | Test 31 BN xơ gan, 664 lát | Dice từng lát = 0,9136 ± 0,1387; mIoU = 0,8608 ± 0,1596; Dice theo khối bệnh nhân = 0,9470 ± 0,0247 (min 0,838; max 0,969). Chưa có CI | Precision 0,9020; Recall 0,9390. Val: Dice 0,9393, mIoU 0,8926 | `CirrGuide_Colab_v2.ipynb`, `cirr_runs_v2/seed42` (`seg_results.json`) |
| CirrGuide-Cls 3 lớp (ResNet50, GAP + MAP, MLP) | Test, theo lát (664 lát) | Accuracy = 0,6009 [0,470; 0,735]; macro-F1 = 0,5709 [0,451; 0,675] | QWK 0,6993 [0,541; 0,813]; MAE 0,4021; AUC (OvR) 0,7830 [0,689; 0,878]; Brier 0,6534 [0,428; 0,881]; ECE 0,2902 [0,172; 0,418] | `cirrguide_extra_metrics.json`, `cirrguide_summary_table.csv` |
| CirrGuide-Cls 3 lớp | Test, theo bệnh nhân (31 BN, trung bình softmax các lát) | Accuracy = 0,6129 [0,452; 0,774]; macro-F1 = 0,5813 [0,409; 0,736] | BalAcc 0,5810; QWK 0,7125 [0,533; 0,842]; MAE 0,3871; AUC 0,8437 [0,747; 0,924]; Brier 0,4923 [0,300; 0,704]; ECE 0,1987 [0,133; 0,389] | như trên |

CI 95% lấy bằng bootstrap lấy mẫu lại theo bệnh nhân.

**Phân loại trên test, theo từng lớp** (điểm [CI 95% bootstrap theo bệnh nhân]).

| Mức | Lớp | Precision | Recall | F1 | Số mẫu |
|---|---|---|---|---|---|
| Theo lát | Nhẹ | 0,888 [0,704; 1,000] | 0,657 [0,450; 0,845] | 0,755 [0,575; 0,883] | 350 |
| Theo lát | Vừa | 0,234 [0,066; 0,462] | 0,429 [0,240; 0,679] | 0,302 [0,110; 0,478] | 133 |
| Theo lát | Nặng | 0,696 [0,359; 0,968] | 0,619 [0,398; 0,886] | 0,655 [0,408; 0,846] | 181 |
| Theo lát | Macro | 0,606 | 0,568 | 0,571 [0,451; 0,675] | 664 |
| Theo bệnh nhân | Nhẹ | 0,917 [0,714; 1,000] | 0,688 [0,429; 0,917] | 0,786 [0,560; 0,929] | 16 |
| Theo bệnh nhân | Vừa | 0,250 [0,000; 0,500] | 0,500 [0,000; 1,000] | 0,333 [0,000; 0,583] | 6 |
| Theo bệnh nhân | Nặng | 0,714 [0,333; 1,000] | 0,556 [0,200; 0,875] | 0,625 [0,267; 0,857] | 9 |
| Theo bệnh nhân | Macro | 0,627 | 0,581 | 0,581 [0,409; 0,736] | 31 |

CI của lớp vừa ở mức bệnh nhân trải gần hết thang 0–1 vì chỉ có 6 bệnh nhân.

**Ma trận nhầm lẫn trên test** (hàng = thật, cột = dự đoán nhẹ / vừa / nặng).

| Mức lát | Đoán nhẹ | Đoán vừa | Đoán nặng | | Mức bệnh nhân | Đoán nhẹ | Đoán vừa | Đoán nặng |
|---|---|---|---|---|---|---|---|---|
| Thật nhẹ | 230 | 118 | 2 | | Thật nhẹ | 11 | 5 | 0 |
| Thật vừa | 29 | 57 | 47 | | Thật vừa | 1 | 3 | 2 |
| Thật nặng | 0 | 69 | 112 | | Thật nặng | 0 | 4 | 5 |

**Phân vùng theo từng mức độ (test, từng lát, trung bình ± độ lệch chuẩn).**

| Mức độ | Dice | IoU | Precision | Recall | Số lát | Dice theo khối BN |
|---|---|---|---|---|---|---|
| Nhẹ | 0,9132 ± 0,1469 | 0,8622 ± 0,1653 | 0,9030 ± 0,1467 | 0,9385 ± 0,1442 | 350 | 0,9513 ± 0,0160 (16 BN) |
| Vừa | 0,9193 ± 0,1125 | 0,8651 ± 0,1429 | 0,9184 ± 0,1123 | 0,9296 ± 0,1298 | 133 | 0,9535 ± 0,0103 (6 BN) |
| Nặng | 0,9099 ± 0,1405 | 0,8549 ± 0,1605 | 0,8881 ± 0,1559 | 0,9468 ± 0,1229 | 181 | 0,9351 ± 0,0389 (9 BN) |
| Tất cả | 0,9136 ± 0,1387 | 0,8608 ± 0,1596 | 0,9020 ± 0,1434 | 0,9390 ± 0,1357 | 664 | 0,9470 ± 0,0247 (31 BN) |

**Val để so với test** (val dùng để chọn epoch nên lạc quan): theo lát Acc 0,7463, macro-F1 0,7294, QWK 0,8057; theo bệnh nhân Acc 0,8387, macro-F1 0,8185. Epoch tốt nhất là epoch 3, dừng sớm ở epoch 11.

**Grad-CAM** (layer4 của ResNet50 phân loại, 120 lát test ngẫu nhiên có gan; hình `cirrguide_gradcam.png`). Phần "năng lượng" của bản đồ CAM nằm trong vùng gan thật trung bình 0,120 ở mô hình đầy đủ, trong khi vùng gan chỉ chiếm 0,084 diện tích ảnh; tức chỉ nhỉnh hơn mức ngẫu nhiên. Ở cấu hình chỉ đặc trưng toàn cục, con số là 0,208. Trong 6 lát minh họa (2 lát mỗi mức độ), CAM phần lớn nằm ở cấu trúc ngoài gan (vùng bụng phía dưới hoặc cạnh gan). Vậy mô hình **không chủ yếu dựa vào vùng gan**. Hạn chế: Grad-CAM ở layer4 có độ phân giải thô (8 × 8), chỉ là chỉ báo định tính, và một số dấu hiệu ngoài gan (như lách to) vốn liên quan đến xơ gan.

**Thí nghiệm bổ sung (không thuộc CirrGuide):** gộp theo diện tích gan với alpha = 1 cho Acc 0,6452, macro-F1 0,6148 theo bệnh nhân; chênh macro-F1 so với trung bình đều có CI [0,000; +0,111], chưa chứng minh được khác biệt. Alpha chọn trên val là 0, nên kết quả chính ở trên dùng đúng cách gộp của bài gốc.

### B2. Ablation (Mốc 3)

Do giới hạn thời gian, nhóm chỉ làm hai cấu hình trong Bảng 4 của CirrGuide, đủ để trả lời câu hỏi "có dùng mask phân vùng có tốt hơn không dùng không". Các cấu hình còn lại của bài (không mask + attention, mask cứng, average pooling) nhóm **không thực hiện**. Số của nhóm là test, seed 42, cùng giao thức; cột "Số của bài" chỉ để tham chiếu.

| Cấu hình | Theo lát: Acc / macro-F1 | Theo bệnh nhân: Acc / macro-F1 | F1 lớp vừa (theo lát) | AUC theo lát / bệnh nhân | Số của bài (Acc / macro-F1, theo lát) |
|-|-|-|-|-|-|
| Chỉ đặc trưng toàn cục (GAP): phân loại không dùng mask phân vùng (mạng phân vùng vẫn chạy bình thường) | 0,5934 / 0,5387 [0,435; 0,628] | 0,6452 / 0,5768 [0,412; 0,741] | 0,2391 | 0,7624 / 0,8154 | 0,5828 / 0,5535 |
| CirrGuide đầy đủ (mask mềm + Attention pooling) | 0,6009 / 0,5709 [0,451; 0,675] | 0,6129 / 0,5813 [0,409; 0,736] | 0,3024 | 0,7830 / 0,8437 | 0,6958 / 0,6155 |
| Chênh lệch (đầy đủ trừ chỉ toàn cục) | +0,0075 / +0,0322 | −0,0323 / +0,0045 | +0,0633 | +0,0206 / +0,0283 | +0,1130 / +0,0620 |

Nguồn: `cirrguide_summary_table.csv` và `cirrguide_global_summary_table.csv` (`cirr_runs_v2/seed42`).

**Nhận xét.** Dùng mask cho điểm cao hơn một chút ở macro-F1 theo lát (+0,032), F1 lớp vừa và AUC, nhưng theo bệnh nhân hai cấu hình gần như bằng nhau (macro-F1 +0,005; Acc thấp hơn 0,032). Mức chênh này nhỏ hơn dao động giữa hai lần chạy cùng một cấu hình (khoảng 0,03 macro-F1) và các CI chồng lên nhau gần như hoàn toàn. Vì vậy nhóm **không kết luận được mask có giúp hay không**. Kết quả không tái hiện được mức chênh của bài gốc (đầy đủ hơn chỉ toàn cục 0,113 Acc và 0,062 macro-F1). Nhóm chưa tính CI cho chính hiệu số giữa hai cấu hình.

### B3. Đối chiếu với y văn

**Phân vùng.** Mô hình CirrGuide-Seg của nhóm đạt Dice từng lát 0,9136 và mIoU 0,8608 trên test (31 bệnh nhân xơ gan, 664 lát); Dice theo khối bệnh nhân 0,9470. Precision (0,9020) thấp hơn Recall (0,9390), nghĩa là mô hình có xu hướng tô thừa hơn bỏ sót vùng gan. Dice gần như bằng nhau giữa ba mức độ (0,910–0,919), nên phân vùng không phải điểm nghẽn của phân loại.

* So với **#1 CirrGuide** (cùng dataset, cùng tập test 31 ca): Dice 0,9136 so với 0,8983 và mIoU 0,8608 so với 0,8414. Số của nhóm cao hơn nhưng chưa kết luận hơn bài gốc, vì bài không nêu rõ cách tính Dice/mIoU, chi tiết huấn luyện có thể khác (nhóm dùng trọng số ImageNet, augmentation riêng), và nhóm chưa có CI.
* So với **#4 (CirrMRI600+)**: Dice của các mô hình 2D trên T2W là 0,69–0,77 và 3D tốt nhất là 0,8651. Dice của nhóm cao hơn, nhưng *không công bằng* vì bài #4 có thể tính theo khối bệnh nhân và khác chiến lược huấn luyện.
* So với **#3 (Nowak 2021)**: Dice 0,983 cao hơn nhóm. *Không công bằng* vì bài #3 chỉ dùng một lát ở thùy đuôi, nơi gan lớn và rõ, còn nhóm dùng mọi lát (có lát Dice bằng 0).
* Baseline 1 (Dice 0,8994, tiền xử lý cũ, có nhóm khỏe) không so trực tiếp được với CirrGuide-Seg (chỉ nhóm xơ gan). Nhóm không chạy lại U-Net cùng giao thức.

**Phân loại 3 lớp** (nhẹ / vừa / nặng, seed 42, một lần chạy):

| | Nhóm | CirrGuide #1 | CI 95% của nhóm có chứa số bài gốc? |
|---|---|---|---|
| Theo lát: Acc | 0,6009 | 0,6958 | Có [0,470; 0,735] |
| Theo lát: macro-F1 | 0,5709 | 0,6155 | Có [0,451; 0,675] |
| Theo lát: F1 lớp vừa | 0,3024 | 0,2979 | Có [0,110; 0,478] |
| Theo bệnh nhân: Acc | 0,6129 | 0,7097 | Có [0,452; 0,774] |
| Theo bệnh nhân: macro-F1 | 0,5813 | 0,5859 | Có [0,409; 0,736] |
| Theo bệnh nhân: lớp vừa đúng (Recall) | 3/6 = 0,50 | 1/6 = 0,17 | Có [0,000; 1,000] |

* Mọi số của bài gốc đều nằm trong CI của nhóm, nên **chưa chứng minh được nhóm khác bài gốc**. Theo bệnh nhân, macro-F1 gần như bằng nhau; theo lát, điểm của nhóm thấp hơn nhưng CI rất rộng do chỉ có 31 ca test. Chênh 3/6 so với 1/6 ở lớp vừa chỉ là 2 bệnh nhân (CI của Recall từ 0 đến 1) nên không có ý nghĩa.
* So với **#5 Zeng** (Acc 0,638, 3 lớp T2W): nhóm theo lát 0,6009 thấp hơn nhưng khác cách chia, chỉ tham khảo (CirrGuide cũng ghi như vậy).
* **#3 Nowak** là bài nhị phân khỏe / xơ gan nên không đối chiếu số.
* Giống bài gốc, lớp mức vừa là điểm yếu nhất (F1 theo lát 0,30). Mô hình đoán "vừa" quá nhiều: 244 lát được đoán vừa trong khi chỉ có 133 lát thật. Lỗi chủ yếu ở các mức liền kề (chỉ 2 lát nhẹ bị đoán thành nặng, 0 lát nặng bị đoán thành nhẹ), khớp với QWK 0,70.
* Calibration kém: ECE theo lát 0,29, Brier 0,65, tức mô hình quá tự tin. Mô hình học thuộc train ở mức vừa phải (train loss xuống khoảng 0,05, val macro-F1 dao động 0,63–0,73 và đạt đỉnh ở epoch 3), và hiệu năng val (macro-F1 theo bệnh nhân 0,82) cao hơn test (0,58) rõ rệt vì val nhỏ và được dùng để chọn mô hình.
* Độ nhiễu giữa các lần chạy: một lần chạy trước của cùng cấu hình cho Acc / macro-F1 theo lát là 0,5904 / 0,5373, chênh khoảng 0,03 macro-F1 so với lần chạy được báo cáo. Nhóm không chạy nhiều seed vì giới hạn thời gian, nên chênh lệch nhỏ giữa các cấu hình hoặc so với bài gốc có thể chỉ là nhiễu huấn luyện.

* **Ablation:** dùng mask chỉ hơn chỉ-toàn-cục một chút và không chắc chắn (B2); không tái hiện được lợi ích rõ của mask trong bài gốc. **Grad-CAM:** mô hình không chủ yếu nhìn vào vùng gan (B1), nên cơ chế "dẫn đường bằng mask" của bài gốc chưa thể hiện trong kết quả của nhóm.

**Kết luận đối chiếu.** Pipeline tái hiện cho phân vùng tốt (Dice 0,91, ổn định giữa các mức độ) và phân loại 3 lớp ở mức chưa phân biệt được với bài gốc nhưng điểm ước lượng thấp hơn. Với 31 ca test, 6 ca lớp vừa và một seed, nhóm không kết luận "hơn" hay "kém" bài gốc. Điểm mạnh của dự án là chia dữ liệu theo bệnh nhân với kiểm tra không rò rỉ, báo cáo CI bootstrap theo bệnh nhân, calibration, và nêu thẳng các hạn chế (overfit, lớp vừa, hiệu chỉnh xác suất).

### B4. Timeline đến khi hoàn thành

Mốc: M3 tuần 10 · M4 tuần 12 · Final tuần 15. Cột "Ngày dự kiến" ghi theo hạn của mốc; nhóm thay bằng ngày cụ thể nếu có.

| Việc | Phụ trách | Mốc | Ngày dự kiến | Trạng thái (Chưa / Đang / Xong + bằng chứng) |
|-|-|-|-|-|
| Chia dữ liệu theo bệnh nhân, kiểm tra không rò rỉ | 20233772 + 20233735 | M3 tuần 10 | Xong | Xong — Baseline 1: train 300 / valid 36 / test 37 BN; pipeline CirrGuide: train 253 / val 31 / test 31 BN xơ gan; `check_manifest` báo "Manifest OK", không ca nào ở hai split |
| Huấn luyện và đánh giá U-Net phân vùng (Baseline 1) | 20233772 + 20233735 | M3 tuần 10 | Xong | Xong — Dice valid 0,9561 (epoch 9); Dice test 0,8994 (tiền xử lý cũ) |
| Slide báo cáo | 20233772 + 20233735 | M3 tuần 10 | Xong | Xong — đã đưa lên Google Drive: [dán link]; còn phải đưa file slide vào repo/PR |
| Tiền xử lý theo CirrGuide (resize 256 × 256, z-score từng lát, augmentation affine ±10° và đổi độ sáng, không crop) | 20233772 + 20233735 | M3 tuần 10 | Xong | Xong — `preproc_seg_examples_test.png` |
| Phân vùng giai đoạn 1: ResNet50 + Attention U-Net, loss 0,5 Dice + 0,5 BCE (trọng số dương 5,0), đóng băng | 20233772 + 20233735 | M3 tuần 10 | Xong (seed 42) | Xong — Dice test 0,9136; mIoU 0,8608; Dice theo khối 0,9470 |
| Phân loại giai đoạn 2, 3 lớp (ResNet50, GAP + MAP, MLP, weighted sampling) | 20233772 + 20233735 | M3 tuần 10 | Xong (seed 42) | Xong — theo lát Acc 0,6009, macro-F1 0,5709; theo bệnh nhân Acc 0,6129, macro-F1 0,5813 |
| Tổng hợp theo bệnh nhân; Dice theo khối bệnh nhân | 20233772 + 20233735 | M3 tuần 10 | Xong (seed 42) | Xong — Acc 0,6129, macro-F1 0,5813 theo bệnh nhân |
| AUC, Brier, ECE, 95% CI bootstrap theo bệnh nhân (tổng và từng lớp) | 20233772 + 20233735 | M4 tuần 12 | Xong (seed 42) | Xong — `cirrguide_extra_metrics.json`, `cirrguide_per_class_ci.csv`, `cirrguide_reliability.png` |
| Ablation: chỉ đặc trưng toàn cục (`MODE = global`) so với đầy đủ | 20233772 + 20233735 | M4 tuần 12 | Xong (seed 42) | Xong — macro-F1 theo lát 0,5387 so với 0,5709 (B2); `cirrguide_global_summary.json` |
| Grad-CAM kiểm tra mô hình nhìn vào vùng nào | 20233772 + 20233735 | M4 tuần 12 | Xong (seed 42) | Xong — `cirrguide_gradcam.png`; CAM trong vùng gan 0,120 so với diện tích gan 0,084 |
| Điền SHA-256, checklist TRIPOD+AI, xác nhận giấy phép trên OSF | 20233772 + 20233735 | M4 tuần 12 | [điền ngày] | Chưa — lệnh: `sha256sum Cirrhosis_T2_2D.zip` |
| Bổ sung `submission.json`, README, `src/`, slide; chạy `validate_submission.py` và `review_project.py`; cập nhật PR #25 (hoặc đóng PR và nộp Test 2 qua comment SHA ở issue #19/#20) | 20233772 + 20233735 | M4 tuần 12 | [điền ngày] | Chưa |
| Hoàn thiện FAIR (datasheet riêng, checksum) | 20233772 + 20233735 | M4 tuần 12 | Hạn M4 | Chưa |
| Nộp final, báo cáo và Pull Request | 20233772 + 20233735 | Final tuần 15 | Hạn Final | Chưa |

### B5. Rủi ro / đang vướng / câu hỏi cho GV

* Cỡ mẫu test nhỏ: 31 bệnh nhân, lớp vừa chỉ 6 bệnh nhân (như CirrGuide), nên số theo bệnh nhân rất dao động; CI của Accuracy rộng khoảng 0,32 (0,452–0,774).
* Chỉ chạy một seed (42) do giới hạn thời gian. Hai lần chạy cùng cấu hình cho macro-F1 theo lát lệch khoảng 0,03. CI bootstrap theo bệnh nhân chỉ phản ánh biến thiên giữa các bệnh nhân, không phản ánh biến thiên do khởi tạo và huấn luyện.
* Grad-CAM cho thấy mô hình không tập trung vào vùng gan (CAM trong gan 0,120 so với diện tích gan 0,084), và mask phân vùng chưa cho lợi ích rõ so với không dùng mask (B2). Điều này làm giảm độ tin cậy của diễn giải rằng mô hình "nhìn vào gan để phân loại xơ gan".
* Overfit và calibration kém: train loss thấp (khoảng 0,05), epoch tốt nhất là epoch 3, ECE test 0,29; val (31 ca) dùng để chọn mô hình nên lạc quan so với test.
* Train thiếu 3 ca (`cirr_343`, `cirr_429`, `cirr_440`; 64 lát) do CSV thiếu nhãn mức độ; nhóm loại, nên train là 253/256 ca. Val và test trùng split chính thức.
* Mô hình phân loại dự đoán lớp vừa quá nhiều (244 lát được đoán vừa, 133 lát thật); lớp vừa vẫn là điểm yếu, giống bài gốc.
* Ảnh có nhiều kích thước không vuông (ví dụ 512×384, 320×260); nhóm resize thẳng về 256×256 nên ảnh bị méo nhẹ. Bài gốc không nêu cách xử lý. Nhóm không crop; bài gốc có bước crop nhưng không nêu cách làm.
* Bài gốc không công bố cách chuẩn hóa, augmentation, ngưỡng τ và kích thước lớp ẩn MLP; nhóm tự chọn (z-score từng lát, affine ±10°, MLP lớp ẩn 256, dropout 0,3, trọng số ImageNet) và ghi trong README. Kết quả có thể không trùng bài gốc.
* Nhóm khỏe (55 BN) chỉ xuất hiện ở Baseline 1 phân vùng; khoảng 38% lát nhóm khỏe không có gan (trên tập test là 83/238 lát, khoảng 34,9%). Phần phân loại không dùng nhóm khỏe nên không có rủi ro "không có gan thì là khỏe".
* Mô hình mới được kiểm định nội bộ trên một bộ dữ liệu (một trung tâm), chưa có kiểm định ngoài.
* Câu hỏi cho GV: thầy gợi ý làm nhị phân trước rồi 4 lớp. Nhóm xin chỉ tái hiện đúng CirrGuide (3 mức độ nhẹ/vừa/nặng, chỉ nhóm xơ gan, split chính thức) để có mốc đối chiếu trực tiếp với y văn, và không làm nhị phân hay 4 lớp. Cách này có được chấp nhận không?

---

## C. Tự đánh giá dự án theo Phụ lục FAIR, TRIPOD+AI, PROBAST+AI

### C1. FAIR — dữ liệu

| Mục | Trả lời | Bằng chứng |
|-|-|-|
| Nguồn, phiên bản, ngày tải; checksum file dùng để huấn luyện | CirrMRI600+ (Jha et al., Scientific Data 2025;12:896, công bố 28/05/2025), tải từ OSF https://osf.io/cuk24/. Ngày tải: [20/9/2026]. SHA-256 của file zip dùng để huấn luyện: | https://www.nature.com/articles/s41597-025-05201-7 |
| Giấy phép / DUA, căn cứ được phép dùng | Bản tóm tắt của bài dữ liệu ghi CC BY-SA 4.0. **Chưa khớp hoàn toàn với OSF:** trang dự án OSF (kiểm tra 28/11/2026) hiển thị trường License là "Other". Nhóm mở mục Files/Wiki của OSF để đọc điều khoản thực tế . Trong lúc chờ xác nhận: dữ liệu công khai, dùng cho học tập, ghi nguồn, không đưa dữ liệu ảnh vào repo | https://osf.io/cuk24/ |
| Datasheet: quần thể, tiêu chí chọn/loại, định nghĩa và đơn vị biến, giới hạn | Quần thể: 373 BN, ảnh T2W (318 xơ gan có mask gan và mức độ 1–3 từ "Radiological Evaluation", gồm 131 nhẹ, 114 vừa, 73 nặng; 55 khỏe mạnh có mask gan). Phần phân loại chỉ dùng 315 BN xơ gan có nhãn (129 nhẹ, 113 vừa, 73 nặng; 3 ca thiếu nhãn bị loại), nhóm khỏe không dùng. Ảnh xơ gan là PNG 2D chia sẵn train/valid/test (6.766 lát = 5.428 + 674 + 664); ảnh khỏe là NIfTI 3D nhóm tự tách thành 2.143 lát (thang 0–255, mask nhị phân); tổng 8.909 lát. Dữ liệu gốc thu tại Đại học Istanbul (một trung tâm, nhiều hãng máy). Giới hạn: nhãn mức độ từ đọc ảnh, không phải sinh thiết; nhóm khỏe nhỏ; một nguồn dữ liệu | `CirrMRI600_full_dataset.csv` |
| Không có định danh bệnh nhân | Nhóm chỉ dùng mã dạng cirr_xxx, healthy_xx; không đưa ảnh hay họ tên vào repo. Theo bài dữ liệu, dữ liệu gốc đã được ẩn danh theo yêu cầu IRB, loại bỏ thông tin sức khỏe cá nhân (PHI) và chuyển từ DICOM sang NIfTI | https://www.nature.com/articles/s41597-025-05201-7 |

### C2. Hướng dẫn báo cáo

* **Câu hỏi nghiên cứu của nhóm:** Với ảnh MRI T2W 2D, pipeline hai giai đoạn của CirrGuide (ResNet50 + Attention U-Net tạo mask mềm; ResNet50 phân loại có Mask-Guided Attention Pooling) có tái hiện được kết quả phân loại 3 mức độ xơ gan (nhẹ, vừa, nặng) trên split chính thức của CirrMRI600+ không, và mask mềm có cải thiện so với chỉ dùng đặc trưng toàn cục không?
* **Hướng dẫn báo cáo phù hợp:** *TRIPOD+AI*, vì đề tài phát triển và đánh giá một mô hình dự đoán chẩn đoán (Phụ lục §3.2). Không dùng STARD-AI vì nhóm không đánh giá một xét nghiệm AI có sẵn so với chuẩn tham chiếu; không dùng DECIDE-AI vì chưa đánh giá lâm sàng giai đoạn sớm.
* **Số mục checklist đã đáp ứng / tổng số mục; các mục còn thiếu:** 
* **Kết cục, nhãn, T0, biến có sẵn tại T0:** mức độ xơ gan 3 lớp (0 nhẹ, 1 vừa, 2 nặng). T0 là lúc có ảnh MRI T2W; biến dự báo chỉ gồm ảnh MRI (không dùng tuổi, giới, xét nghiệm).

**Thiết kế mô hình và đối chiếu với CirrGuide.** Nhóm chỉ dùng 318 bệnh nhân xơ gan, split chính thức 256/31/31, bám đúng bài gốc.

| Thành phần | CirrGuide (theo bài) | Nhóm thực hiện | Ghi chú |
|-|-|-|-|
| Dữ liệu và chia tập | CirrMRI600+ T2W 2D chính thức; 256/31/31 BN; 5.428/674/664 lát | Chỉ bệnh nhân xơ gan, split chính thức; train 253 ca / 5.364 lát (loại 3 ca `cirr_343`, `cirr_429`, `cirr_440` thiếu nhãn); val 31 / 674 và test 31 / 664 khớp bài gốc | Khác bài gốc ở train 3 ca (64 lát) |
| Tiền xử lý | Crop, resize 256 × 256, chuẩn hóa, augmentation giữ căn chỉnh ảnh–mask (chỉ train) | Resize 256 × 256, z-score từng lát, augmentation affine (±10°, dịch 5%, co giãn 0,9–1,1) và đổi độ sáng, chỉ ở train; không crop (`CROP = False`) | Bài không ghi cách crop, kiểu chuẩn hóa, phép augmentation: nhóm tự chọn như bên cạnh |
| Giai đoạn 1: phân vùng | ResNet50 encoder + Attention U-Net decoder (cổng chú ý ở các đường nối, upsample bilinear ×2); sigmoid → mask mềm M | Giống | Baseline 1 (U-Net) giữ làm mốc so sánh, tương ứng dòng U-Net trong Bảng 1 của bài |
| Loss phân vùng | 0,5 Dice + 0,5 BCE, trọng số pixel dương 5,0 | Giống | Bài không nêu ngưỡng τ để lấy mask cứng |
| Sau giai đoạn 1 | Đóng băng toàn bộ trọng số | Giống | Giai đoạn 2 dùng mask mềm do mạng này dự đoán |
| Giai đoạn 2: phân loại | ResNet50 riêng; dùng F3, F4, F5; GAP trên F3–F5 → g3, g4, g5; MAP trên F4, F5 với M4, M5 (Ã = σ(conv1×1(ReLU(conv1×1(F))) + M); r = ΣFÃ / (ΣÃ + ε)); z = [g3, g4, g5, r4, r5] → MLP → softmax 3 lớp | Giống (thay ResNet18 cũ bằng ResNet50) | Bài không ghi số nơ-ron lớp ẩn của MLP: nhóm dùng 256, dropout 0,3, trọng số ImageNet |
| Loss và cân bằng lớp | Cross-entropy; lấy mẫu có trọng số (train: 2.215 nhẹ, 2.097 vừa, 1.116 nặng) | Giống. Thay "class weight" cũ bằng weighted sampling | |
| Tối ưu | AdamW, lr 1×10⁻⁴, weight decay 1×10⁻⁴, batch 12, tối đa 40 epoch, early stopping, chọn mô hình theo macro F1 trên validation | Giống | |
| Từ lát lên bệnh nhân | Trung bình softmax các lát của một bệnh nhân, chọn lớp cao nhất | Giống | |
| Metric | Dice, mIoU; Accuracy, macro F1, F1 từng lớp, QWK, MAE; theo lát và theo bệnh nhân | Giống, thêm AUC, calibration, Brier, 95% CI bootstrap theo bệnh nhân | Phần thêm là đóng góp của nhóm, không có trong bài gốc |

### C3. PROBAST+AI — tự thẩm định dự án của nhóm

| Miền | Nguy cơ sai lệch (thấp / cao / không rõ) | Căn cứ trong repo (file, dòng) | Việc sẽ làm để giảm nguy cơ |
|-|-|-|-|
| Người tham gia và nguồn dữ liệu | Cao | Phần phân loại chỉ có bệnh nhân xơ gan, một trung tâm, không có nhóm khỏe nên không phản ánh phổ bệnh thực tế; nhãn mức độ đến từ đọc ảnh, không phải mô bệnh học; 3 ca thiếu nhãn bị loại. [file code: điền tên file và dòng] | Grad-CAM; nêu rõ hạn chế về một nguồn dữ liệu và nhãn từ đọc ảnh |
| Phân tích (chia theo bệnh nhân, fit chỉ trên train, cỡ mẫu, dữ liệu thiếu) | Cao | Có: chia theo bệnh nhân (train 253 / val 31 / test 31 BN) và `check_manifest` không phát hiện ca ở hai split; chuẩn hóa z-score từng lát nên không fit từ tập nào; weighted sampling tính từ train; epoch và alpha chọn trên val, test chỉ báo cáo; có CI bootstrap theo bệnh nhân, AUC, Brier, ECE (seed 42). Thiếu: chạy nhiều seed, chứng minh cỡ mẫu, kiểm định ngoài; test chỉ 31 BN, lớp vừa 6 BN; mô hình quá tự tin (ECE 0,29). [file code: điền tên file và dòng] | Báo cáo theo bệnh nhân kèm CI; nêu rõ chỉ chạy một seed và hiệu chỉnh xác suất kém |

Tính áp dụng (quần thể, bối cảnh dùng mô hình): thấp. Dữ liệu một nguồn, nhãn từ đọc ảnh, chưa có kiểm định ngoài, hiệu năng phân loại chỉ ở mức 0,6 nên chưa đủ để dùng trong lâm sàng.

### C4. Bảng kiểm nhanh (Phụ lục §7)

| Mục | Đạt / Chưa | Bằng chứng |
|-|-|-|
| Datasheet | Một phần | Mục C1 (bản tóm tắt); chưa có file datasheet riêng |
| Phiên bản + checksum dữ liệu | Chưa | Có nguồn và bài công bố (mục C1); SHA-256: [CẦN ĐIỀN sau khi chạy `sha256sum`] |
| Không định danh; căn cứ được phép dùng dữ liệu | Đạt một phần | Dữ liệu công khai, đã ẩn danh theo bài dữ liệu; giấy phép cần đối chiếu lại với OSF (mục C1) |
| Chọn đúng hướng dẫn báo cáo + checklist đã điền | Một phần | Đã chọn TRIPOD+AI (mục C2); checklist chưa điền |
| Định nghĩa kết cục, nhãn, T0 | Đạt | Mục C2 |
| Chia theo bệnh nhân; tiền xử lý fit chỉ trên train | Đạt | `check_manifest` "Manifest OK" trong notebook; z-score từng lát; mục C3 |
| Mô hình mốc | Đạt | Phân vùng: Baseline 1 U-Net (Dice test 0,8994, giao thức cũ, không cùng tập test với CirrGuide-Seg). Phân loại: cấu hình "chỉ đặc trưng toàn cục" (B2): macro-F1 theo lát 0,5387 |
| AUC + calibration + Brier + 95% CI | Một phần | Seed 42 có AUC, Brier, ECE, CI bootstrap theo bệnh nhân (B1); chỉ một seed; biểu đồ calibration `cirrguide_reliability.png` |
| Cỡ mẫu và giới hạn về tính áp dụng | Một phần | Nêu giới hạn (B5, C3) và CI rộng; chưa có tính cỡ mẫu chính thức |

---

## D. Khai báo dùng AI

| Công cụ | Dùng cho phần nào | Nhóm đã kiểm chứng lại bằng cách nào |
|-|-|-|
| Claude (Anthropic) | Hỗ trợ viết và sửa code Colab (tải dữ liệu, huấn luyện, đánh giá, ablation, bảng số liệu, Grad-CAM); giải thích khái niệm và pipeline CirrGuide; hướng dẫn đọc và tóm tắt các bài báo; rà soát tính nhất quán số liệu và soạn lại bản Test 2 theo nhận xét của GV | Chạy code trên Colab và đối chiếu output; `check_manifest` kiểm tra rò rỉ; đối chiếu số liệu phân vùng với slide và notebook; đối chiếu mô tả pipeline và số liệu CirrGuide với bản PDF và trang arXiv 2609.14010; đọc lại abstract các bài #3, #4, #5, #8, #10, #11 |
