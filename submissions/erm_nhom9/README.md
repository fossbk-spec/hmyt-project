# Nhóm 9 – Phát hiện Màng trước võng mạc (ERM) qua ảnh OCT bằng SparseBagNet33

Đồ án học máy ứng dụng kiến trúc học sâu có khả năng giải thích nội tại (SparseBagNet33) trong bài toán phát hiện nhị phân Màng trước võng mạc (ERM / Không ERM) trên ảnh OCT B-scan. Mỗi dự báo ứng với một lát cắt OCT B-scan độc lập (đã chống rò rỉ theo mã bệnh nhân patient_id).

Trên tập Test nội bộ gồm 314 ảnh (31 ảnh ERM, 283 ảnh Không ERM), mô hình SparseBagNet33 cải tiến (Class Weight [1.0, 9.1] kết hợp tối ưu ngưỡng Youden $p = 0,25$) đạt ROC-AUC = 0,9839. Tại ngưỡng 0,25, mô hình phát hiện 30/31 ca ERM (Sensitivity = 96,77%, giảm bỏ sót FN từ 14 xuống 1 so với Baseline), Specificity = 88,69% (32 FP) và Accuracy = 89,49%.

Topic slug: erm_oct_sparsebagnet

Thành viên thực hiện: Nguyễn Thị Thùy Dương – 20233741 (Phụ trách chính: thu thập dữ liệu OCTDL, tiền xử lý, chia tập chống rò rỉ bệnh nhân, huấn luyện SparseBagNet33 Baseline & Cải tiến, trực quan hóa Heatmap và báo cáo).

GVHD: TS. Hoàng Quang Huy

Fork: <URL fork hmyt-project của nhóm> · Nhánh: gd6-evaluation-xai

1. Dữ liệu, cohort và nhãn

Nguồn dữ liệu là bộ dữ liệu công khai OCTDL (2024) chụp trên máy Optovue, gồm ảnh cắt lớp quang học võng mạc (OCT B-scan) và tệp nhãn OCTDL_labels.csv.

Quy mô gốc: 2.064 ảnh OCT B-scan thuộc 820 bệnh nhân duy nhất trong OCTDL_labels.csv.

Phân bố gốc (7 lớp): AMD (1.231), NO (332), ERM (155), DME (147), RVO (101), VID (76), RAO (22).

Nhãn nhị phân mục tiêu:

Y = 1 (ERM): 155 ảnh (~7,5%).

Y = 0 (Không ERM): 1.909 ảnh (~92,5%, gồm bình thường và các bệnh lý khác trong OCTDL).

Chia tập chống rò rỉ dữ liệu cấp bệnh nhân (StratifiedGroupKFold)

Mọi lát cắt ảnh của cùng một patient_id chỉ được nằm trong một tập duy nhất để đảm bảo Zero Data Leakage theo tỷ lệ 75 / 10 / 15:

Tập dữ liệu

Tỷ lệ

Tổng số ảnh

Số ảnh ERM

Số bệnh nhân ERM

Train

75%

1.530

116

54

Validation

10%

220

8

3

Test

15%

314

31

14

Tổng cộng

100%

2.064

155

–

2. Đặc trưng và tiền xử lý

Chuẩn hóa kích thước: Toàn bộ ảnh từ 78 kích thước gốc khác nhau được thay đổi kích thước đồng nhất về 384 × 384 × 3 (RGB, HWC) — tương ứng tensor PyTorch (3, 384, 384) — và chuẩn hóa theo thống kê ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).

Tăng cường dữ liệu (chỉ áp dụng trên tập Train):

Xoay ±10° (bảo toàn cấu trúc giải phẫu các lớp võng mạc trên ảnh B-scan)

Dịch chuyển ±30 px, zoom ±10%, điều chỉnh độ sáng ±10%, lật ngang/dọc

Kết hợp Mixup (tạo tổng cộng 30.600 mẫu huấn luyện qua 20 epoch).

Kiểm soát rò rỉ dữ liệu: Tập Validation và Test không áp dụng augmentation hay Mixup. Ngưỡng phân loại được tối ưu trên tập Validation và khóa trước khi đánh giá trên tập Test.

3. Huấn luyện và lựa chọn ngưỡng

Đề tài sử dụng kiến trúc SparseBagNet33 (patch cục bộ 33×33, tích chập 1×1, Spatial Average Pooling – SAP, kèm phạt thưa $\ell_1$ sparsity loss) để vừa phân loại vừa xuất bản đồ bằng chứng tổn thương nội tại.

Thành phần cấu hình

Baseline

Cải tiến

Kiến trúc mô hình

SparseBagNet33

SparseBagNet33

Xử lý mất cân bằng (~1:9)

Không ([1.0, 1.0])

Class Weight [1.0, 9.1]

Ngưỡng phân loại

Mặc định p = 0,50

Tối ưu Youden's Index (p = 0,25 trên Val)

Kích thước ảnh & Epoch

384 × 384 × 3, 20 epoch

384 × 384 × 3, 20 epoch

4. Kết quả Test nội bộ & Ablation Study

Đánh giá trên tập Test độc lập (n = 314: 283 Không ERM, 31 ERM):

Chỉ số đánh giá

Baseline (p = 0,50)

Cải tiến (Class Weight [1.0, 9.1] + p = 0,25)

Chênh lệch

ROC-AUC

0,9785

0,9839

+0,0054

Accuracy

95,22%

89,49%

-5,73%

Specificity

99,65%

88,69%

-10,96%

Sensitivity (Recall)

54,84%

96,77%

+41,93%

Ma trận nhầm lẫn (TN / FP / FN / TP)

282 / 1 / 14 / 17

251 / 32 / 1 / 30

FN giảm 13 ca (14 → 1)

Khoảng tin cậy 95% CI & Calibration: <Chưa tính — kế hoạch bổ sung bootstrap 1.000 lần và Brier score trên tập Test>.

Đối chiếu với y văn

Chỉ số

Baseline (nhóm)

Cải tiến (nhóm)

Bài gốc (Ayhan 2024 / Mensah 2025)

ROC-AUC

0,9785

0,9839

0,9039 (Tübingen) / 0,890 (OCTDL)

Accuracy

95,22%

89,49%

91,24%

Specificity

99,65%

88,69%

88,59%

Sensitivity (Recall)

54,84%

96,77%

92,19%

Lưu ý: Khi so sánh với y văn cần tính đến sự khác biệt về quy mô dữ liệu, tỷ lệ mất cân bằng lớp và thiết bị chụp ảnh OCT (Optovue OCTDL so với Tübingen).

5. Giải thích mô hình (XAI) & Phân tích lỗi

Class Evidence Map (XAI nội tại): Từ lớp cuối của SparseBagNet33, mô hình xuất trực tiếp bản đồ bằng chứng 48 × 48 × 2 (được nội suy bilinear lên 384 × 384 để chồng lên ảnh OCT gốc), chỉ rõ vùng võng mạc kích hoạt dự đoán ERM mà không cần các phương pháp xấp xỉ hậu kiểm hộp đen.

Phân tích sai số & đánh đổi ngưỡng:

Màng ERM giai đoạn sớm rất mỏng, dễ bị bỏ sót ở ngưỡng mặc định p = 0,50 (14 ca FN).

Khi áp dụng trọng số lớp và hạ ngưỡng xuống p = 0,25, số ca bỏ sót giảm mạnh từ 14 xuống còn 1, nhưng số cảnh báo giả (FP) tăng từ 1 lên 32 ca. Do đó, mô hình phù hợp với vai trò công cụ hỗ trợ sàng lọc, giúp bác sĩ ưu tiên kiểm tra các ca nghi ngờ thay vì chẩn đoán tự động độc lập.

6. Tái lập trên máy cục bộ / Google Colab

6.1. Môi trường & Thư viện chính

Python: 3.10+ / 3.11+ (khuyến nghị chạy trên Google Colab GPU hoặc máy có CUDA).

Thư viện: torch, torchvision, scikit-learn, numpy, pandas, Pillow, matplotlib.

6.2. Chuẩn bị dữ liệu

Tải bộ dữ liệu OCTDL (2024) (~380,1 MB nén) và tệp OCTDL_labels.csv.

Lưu vào Google Drive theo đường dẫn mặc định trong notebook: /content/drive/MyDrive/hocmay/ (hoặc cập nhật lại biến PROJECT / DATA_DIR trong mã nguồn).

Kiểm tra toàn vẹn dữ liệu bằng lệnh:

sha256sum OCTDL_labels.csv


(Điền mã SHA-256 thực tế vào báo cáo trước khi chốt nộp: <điền từ sha256sum>).

6.3. Quy trình chạy thực nghiệm

Chạy notebook huấn luyện & đánh giá (Phần 1 → Phần 5): nạp dữ liệu, chia tập StratifiedGroupKFold 75/10/15 theo patient_id, chuẩn hóa 384×384×3, augmentation ±10° trên Train.

Huấn luyện mô hình SparseBagNet33 Baseline (p = 0,50) và Cải tiến (Class Weight [1.0, 9.1] + Youden p = 0,25).

Trích xuất ma trận nhầm lẫn, ROC-AUC, Sensitivity, Specificity, Accuracy và bản đồ nhiệt Class Evidence Map 48×48×2.

7. Tài liệu, phạm vi chia sẻ & Giới hạn sử dụng

Tệp / Tài liệu

Nội dung

hmyt (2).ipynb

Mã nguồn thực nghiệm (nạp OCTDL, chia tập, SparseBagNet33, đánh giá & Heatmap)

kiem_tra_lan_2.md

Báo cáo Bài kiểm tra lần 2 (Ma trận y văn, Research gaps, FAIR/TRIPOD+AI/PROBAST+AI)

tong_hop_kt1_kt2_kt3_erm_oct.docx

Báo cáo tổng hợp cả 3 bài kiểm tra (KT1, KT2, KT3)

README.md

Tổng quan dự án, kết quả chính và hướng dẫn tái lập

Phạm vi chia sẻ: Repository GitHub chỉ chứa mã nguồn, báo cáo và kết quả tổng hợp; không tải ảnh OCT gốc lên GitHub công khai.

Giới hạn sử dụng:

Đánh giá nội bộ trên một nguồn dữ liệu duy nhất (OCTDL – Optovue), chưa có tập kiểm định độc lập đa trung tâm.

Chưa tính khoảng tin cậy 95% CI bootstrap và Brier score để lượng hóa độ bất định.

Cảnh báo giả (FP = 32 tại p = 0,25) cần được kiểm chứng thêm trong quy trình sàng lọc thực tế.

8. Tài liệu tham khảo chính

Ayhan et al. (2024). Interpretable detection of epiretinal membrane from OCT with deep neural networks. Scientific Reports, 14, 8484. DOI: 10.1038/s41598-024-57798-1.

Mensah et al. (2025). Clinically Interpretable Deep Learning via Sparse BagNets for Epiretinal Membrane and Related Pathology Detection. medRxiv. DOI: 10.1101/2025.06.05.25329045.

Kulyabin et al. (2024). OCTDL: Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods. Scientific Data. DOI: 10.1038/s41597-024-03182-7.
