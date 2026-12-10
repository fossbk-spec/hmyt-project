# Bảng ma trận so sánh y văn — Nhóm 14, đề tài 2.2

Nguồn: Bảng 1.1 và Bảng 4.25 của báo cáo. Báo cáo ghi các số liệu lấy từ tệp tổng hợp của nhóm, chưa đối chiếu toàn văn. Bản đầy đủ có thêm cột trạng thái xác minh: `report/review_paper.xlsx`.

| Tác giả/Năm | Dataset | Kiến trúc | Kết quả chính (AUC/F1) | XAI | Hạn chế |
|---|---|---|---|---|---|
| FairVision, Luo và cộng sự, 2024 | FairVision-DR, chia 6.000/1.000/3.000 | SLO: ViT-B; OCT 3D: ResNet; Fair Identity Scaling (FIS) | SLO ViT-B 85,22; OCT 3D ResNet 92,22 (AUC) | Chưa ghi trong báo cáo | Không mô tả chuẩn hóa/tiền xử lý; mã OCT 3D không pretrain, chọn epoch theo AUC tập test |
| Eye Fairness, bản nộp ICLR 2024 | Như FairVision-DR | EfficientNet-B1 (2D), 3D dẫn xuất VGG; 10 epoch, lr 1e-4 | OCT 3D: FIS 93,27 (chủng tộc), 93,58 (thuộc tính khác) | Chưa ghi trong báo cáo | Bản nộp hội nghị; giao thức khác bài khác |
| FAS, Shi và cộng sự, TVST 2025 | FairVision30k OCT, DR | Fair Adaptive Scaling; ResNet-18 3D, DenseNet-121 3D | ResNet-18: 87,6 → 88,9 (ES-AUC 80,5 → 85,2); DenseNet-121: 91,4 → 92,4 (ES-AUC 81,2 → 86,7) | Chưa ghi trong báo cáo | Giao thức không đồng nhất giữa các bài nên không so thẳng |
| RED-Sphere, 2026 | SLO; huấn luyện chỉ trên nhóm White | Đánh giá tổng quát hóa giữa các nhóm | AUC TB trên Asian và Black: 55,54 → 59,47 | Chưa ghi trong báo cáo | Chỉ huấn luyện trên một nhóm |
| OcularBench, Zoellin và cộng sự, 2026 | Chia lại 70/15/15 theo bệnh nhân | Benchmark các bộ mã hóa thị giác | Báo cáo accuracy, không phải AUC | Chưa ghi trong báo cáo | Độ đo khác AUC nên không so thẳng |
| OLIVES, Prabhushankar và cộng sự, 2022 | 87 bệnh nhân, 96 mắt, 2 thử nghiệm (PRIME, TREX-DME) | ResNet-18 không pretrain | bAcc 70,15 ± 4,69 (mức B-scan) | Chưa ghi trong báo cáo | Nhãn DR/DME trùng tên thử nghiệm |
| MIRAGE, Morano và cộng sự, 2025 | OLIVES, chia theo bệnh nhân | Mô hình nền đa phương thức (so với RETFound) | RETFound AUROC 98,8 (lần đầu) → 94,0 (lần cuối) | Chưa ghi trong báo cáo | Lần khám cuối khó hơn lần đầu |
| VLFAT, Oghbaie và cộng sự, MICCAI 2023 | OLIVES, 3.135 volume, chia theo bệnh nhân 80/10/10 | Transformer cho dữ liệu thể tích độ dài biến thiên | bAcc 0,95; AUROC 0,97 | Chưa ghi trong báo cáo | Dùng mọi lần khám |
| Sükei và cộng sự, 2024 | OLIVES, học biểu diễn tự giám sát | CLOOB, linear probing | Hồi quy CST từ đặc trưng OCT: R² 0,864 | Chưa ghi trong báo cáo | Bài toán hồi quy CST, không phải phân loại |
| Kokilepersaud và cộng sự, 2023 | OLIVES; chia theo mắt 76/20; test cân bằng 500/500 từ 20 mắt | ResNet-50, encoder đóng băng; học tương phản | 5 biomarker: AUROC 0,676–0,819 tùy phương pháp | Chưa ghi trong báo cáo | Chia theo mắt (không theo bệnh nhân); test nhỏ, 20 mắt |
| Giải nhất VIP Cup, Shahgir và cộng sự, 2023 | OLIVES; 5-fold CV; test của cuộc thi | Ensemble; ảnh 384–512 px; AdamW 3e-5 | 6 biomarker: F1 macro 0,724 (val), 0,814 và 0,8527 (test 1, 2) | Chưa ghi trong báo cáo | Độ đo F1 macro, test của cuộc thi nên không so thẳng với AUROC của nhóm |

**Khoảng trống** (BC Mục 1.3): dữ liệu ít ca dương theo nhóm và nhãn OLIVES trùng thử nghiệm; hai bài gốc không mô tả chuẩn hóa; ít seed, không kiểm định ghép cặp, không đánh giá hiệu chuẩn.
