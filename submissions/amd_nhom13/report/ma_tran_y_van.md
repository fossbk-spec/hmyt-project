# Ma trận khảo sát y văn – đề tài AMD

Bản đầy đủ của Bảng 2.1 trong báo cáo v3. Số trong ngoặc vuông là số thứ tự tài liệu tham khảo của báo cáo. Tra cứu ngày 24/12/2026.

- **(*)**: nhận xét rút ra từ phần tóm tắt, không phải do tác giả nêu.
- **Mức đọc**: nguồn đã dùng để điền bảng. Các bài ghi "Tóm tắt" cần nhóm đọc thêm toàn văn trước khi bảo vệ.

| Tác giả (năm) | Dataset (dữ liệu) | Kiến trúc | Kết quả (Accuracy, AUC, F1) | XAI | Hạn chế | Mức đọc | DOI |
|---|---|---|---|---|---|---|---|
| Grassmann và cs. (2018) [18] | AREDS: 120.656 ảnh của 3.654 người; kiểm định trên KORA | Tổ hợp 6 mạng CNN, phân 13 lớp | Kappa có trọng số 92%; Accuracy 63,3% (13 lớp) | Không nêu (*) | Trên KORA, nhầm phản xạ hoàng điểm ở người trẻ thành AMD | Tóm tắt | [10.1016/j.ophtha.2018.02.037](https://doi.org/10.1016/j.ophtha.2018.02.037) |
| Peng và cs. (2019) [19] | AREDS: 58.402 ảnh huấn luyện, 900 ảnh test (450 người) | DeepSeeNet: ba mạng Inception-v3 | Accuracy 0,671 (bác sĩ 0,599); AMD muộn: AUC 0,97 | Saliency map, t-SNE | AMD muộn chỉ khoảng 13% ảnh huấn luyện; phụ thuộc chất lượng ảnh | Toàn văn (arXiv) | [10.1016/j.ophtha.2018.11.015](https://doi.org/10.1016/j.ophtha.2018.11.015) |
| Yoo và cs. (2019) [1] | Project Macula: ảnh OCT và ảnh đáy mắt | VGG-19 + Random Forest | Ảnh đáy mắt: AUC 0,914; kết hợp OCT: AUC 0,969 | Không nêu (*) | Nghiên cứu sơ bộ trên mắt tử thi | Tóm tắt | [10.1007/s11517-018-1915-z](https://doi.org/10.1007/s11517-018-1915-z) |
| Bhuiyan và cs. (2020) [20] | AREDS: 116.875 ảnh của 4.139 người; kiểm định trên NAT-2 | Tổ hợp 6 mạng CNN + logistic model tree | Sàng lọc: Accuracy 99,2%, Sensitivity 98,9%. Dự báo 2 năm trên NAT-2: Accuracy 84% | Bản đồ nhiệt kích hoạt lớp | 95,6% người tham gia là da trắng; có thể nhầm với bệnh mắt khác | Toàn văn | [10.1167/tvst.9.2.25](https://doi.org/10.1167/tvst.9.2.25) |
| Abd El-Khalek và cs. (2024) [17] | Ảnh đáy mắt 4 lớp: bình thường, trung gian, teo địa, ướt | Hệ thống CAD dùng học máy | Accuracy 96,85% | Chưa đối chiếu | Chưa đối chiếu toàn văn | Tóm tắt | [10.1038/s41598-024-52131-2](https://doi.org/10.1038/s41598-024-52131-2) |
| Mathieu và cs. (2024) [21] | ALIENOR (Pháp): 1.178 ảnh, người từ 77 tuổi | DeepAlienorNet, đa nhãn 7 dấu hiệu lâm sàng | Trung bình: Sensitivity 0,77; Specificity 0,83; AUROC 0,87 | Bản đồ nhiệt | Một đoàn hệ người rất cao tuổi, chỉ cross-validation (*) | Tóm tắt | [10.1111/aos.16660](https://doi.org/10.1111/aos.16660) |
| Wan và cs. (2024) [10] | Bệnh viện Mắt Thâm Quyến: 745 ảnh, 3 lớp | HCSP-Net: CSPDarknet53 + SPPF + Transformer | F1 98,7%; AUC 0,988–1,000 tùy lớp | t-SNE, không có bản đồ nhiệt | Dữ liệu ít; chưa tích hợp vào quy trình lâm sàng | Toàn văn | [10.32604/cmc.2024.048307](https://doi.org/10.32604/cmc.2024.048307) |
| Shi (2025) [9] | ADAM: 400 ảnh có nhãn tổn thương (89 AMD, 311 không AMD) | DLMX: U-Net đa nhiệm, encoder EfficientNet-B7 | AUC 0,96; Accuracy 0,94; Dice drusen 0,59 | Grad-CAM, chỉ số MXI | Bản đồ nhiệt thường nằm ở đĩa thị; chưa kiểm định ngoài | Toàn văn | [10.1038/s41598-025-01496-z](https://doi.org/10.1038/s41598-025-01496-z) |
| Agarwal và cs. (2026) [8] | STARE: 35 bình thường, 74 AMD; ODIR: 270 bình thường, 266 AMD | Cắt ROI hoàng điểm, đặc trưng kết cấu, màu + SVM | Accuracy: STARE 98,89%; ODIR 95,43% | Không có phương pháp XAI chính thức | Dữ liệu ít; không nêu chia theo bệnh nhân; chưa kiểm định ngoài | Toàn văn | [10.1038/s41598-026-35428-2](https://doi.org/10.1038/s41598-026-35428-2) |
| Hsu và cs. (2026) [22] | 6.801 ảnh phát triển; 937 ảnh kiểm định ngoài | VeriSee AMD, phát hiện AMD cần chuyển tuyến | Kiểm định ngoài: Sensitivity 90,03%; Specificity 96,44% | Không nêu (*) | Phần tóm tắt không nêu hạn chế | Tóm tắt | [10.1016/j.jfma.2024.12.008](https://doi.org/10.1016/j.jfma.2024.12.008) |
| Najman và cs. (2026) [2] | 91 ảnh đánh giá; 10 bác sĩ nhãn khoa đọc | Lirot.ai | AMD cần chuyển tuyến: AUROC 0,923; Sensitivity 92,9%; Specificity 89,6% | Bản đồ nhiệt chú ý | Tập đánh giá nhỏ; cần nghiên cứu tiến cứu đa trung tâm | Trang của nhóm tác giả | [10.1088/3049-477X/ae81b9](https://doi.org/10.1088/3049-477X/ae81b9) |
| Sobahi và cs. (2026) [3] | HYAMD: 1.560 ảnh của 325 người; kiểm định trên AMDNet23 | TPA-ConvNeXt (ConvNeXt-Small + khối chú ý) | HYAMD: Macro-F1 0,894; AUC 0,945. AMDNet23: Macro-F1 0,931 | Grad-CAM | Chênh lệch với ConvNeXt-Small không có ý nghĩa thống kê (p = 0,189) | Phần lớn toàn văn | [10.3390/bioengineering13070781](https://doi.org/10.3390/bioengineering13070781) |
| Abraham và cs. (2026) [4] | 1.200 ảnh từ 4 bộ công khai (250 AMD) | EfficientNet-B0 + tăng cường dữ liệu theo bệnh | AUC 0,980 (95% CI 0,968–0,990); Precision AMD 96% | Không nêu (*) | Lớp gần cân bằng, khác phân bố sàng lọc thật (*) | Tóm tắt | [10.1177/20552076261461391](https://doi.org/10.1177/20552076261461391) |
| Fathee và cs. (2026) [5] | 1.783 ảnh chụp mạch huỳnh quang của 163 người | VGG16 tinh chỉnh, so với 5 mạng khác | Accuracy 88%; F1 83% | Chưa có | Không có ROC/AUC, ma trận nhầm lẫn; chưa kiểm định ngoài | Toàn văn | [10.3390/vision10020028](https://doi.org/10.3390/vision10020028) |

## Khoảng trống nghiên cứu

- **G1. Chia dữ liệu theo bệnh nhân chưa được nêu rõ.** Agarwal [8] dùng cross-validation phân tầng và Sobahi [3] dùng 5-fold nhưng không nêu có chia theo bệnh nhân hay không. Đề tài chia theo patient_id, có assert, và bootstrap theo bệnh nhân.
- **G2. Tập đánh giá thường được cân bằng nhân tạo.** Ví dụ ODIR trong [8] chỉ lấy 270 ảnh bình thường và 266 ảnh AMD, khiến Accuracy khó đại diện cho sàng lọc thật. Đề tài giữ phân bố thật (6,7% AMD ở tập test) và báo cáo PR-AUC.
- **G3. Lợi ích của khối chú ý chưa chắc chắn.** TPA-ConvNeXt không khác biệt có ý nghĩa thống kê so với ConvNeXt-Small [3]. Đề tài làm ablation từng thành phần với ba seed.
- **G4. Kiểm định ngoài còn ít.** Trong 14 công trình, chỉ [3], [18], [20], [22] kiểm định mô hình trên bộ dữ liệu độc lập theo các nguồn đã đọc. Đề tài chưa giải quyết được khoảng trống này.

## Tổng quan hệ thống tham khảo

- Zhu và cs. (2026) [7]: 28 nghiên cứu, 77.485 mẫu cho bài toán phát hiện AMD. DOI: [10.2196/97174](https://doi.org/10.2196/97174)
- Luo và Wang (2026) [23]: tổng quan về phát hiện AMD cần chuyển tuyến trên ảnh đáy mắt. DOI: [10.3390/diagnostics16040633](https://doi.org/10.3390/diagnostics16040633)

## Tên đầy đủ của các bài

- [18] A Deep Learning Algorithm for Prediction of Age-Related Eye Disease Study Severity Scale for Age-Related Macular Degeneration from Color Fundus Photography
- [19] DeepSeeNet: A Deep Learning Model for Automated Classification of Patient-based Age-related Macular Degeneration Severity from Color Fundus Photographs
- [1] The possibility of the combination of OCT and fundus images for improving the diagnostic accuracy of deep learning for age-related macular degeneration: a preliminary experiment
- [20] Artificial Intelligence to Stratify Severity of Age-Related Macular Degeneration (AMD) and Predict Risk of Progression to Late AMD
- [17] A concentrated machine learning-based classification system for age-related macular degeneration (AMD) diagnosis using fundus images
- [21] DeepAlienorNet: A deep learning model to extract clinical features from colour fundus photography in age-related macular degeneration
- [10] HCSP-Net: A Novel Model of Age-Related Macular Degeneration Classification Based on Color Fundus Photography
- [9] Enhancing medical explainability in deep learning for age-related macular degeneration diagnosis
- [8] Automatic diagnosis of age-related macular degeneration using machine learning and image processing techniques
- [22] A deep learning approach for the screening of referable age-related macular degeneration – Model development and external validation
- [2] Benchmarking Lirot.ai against expert ophthalmologists for clinical detection of referable eye diseases
- [3] TPA-ConvNeXt: Trigonometric Phase Attention for Robust Retinal Disease Classification Across Fundus and OCT
- [4] Disease-specific data augmentation enhances deep learning classification of age-related macular degeneration, diabetic retinopathy, and glaucoma
- [5] Advancing AMD Detection: Dataset Design and Deep Learning Optimization for Unconstrained Retinal Images
