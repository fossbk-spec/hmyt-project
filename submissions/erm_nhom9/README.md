**Phát hiện Màng trước võng mạc (ERM) qua ảnh OCT bằng SparseBagNet33**

GVHD: TS. Hoàng Quang Huy \| Sinh viên thực hiện: Nguyễn Thị Thùy Dương – 20233741

Đồ án học máy ứng dụng kiến trúc học sâu có khả năng giải thích nội tại SparseBagNet33 trong phát hiện Màng trước võng mạc (Epiretinal Membrane – ERM) trên ảnh cắt lớp quang học OCT B-scan (bộ dữ liệu công khai OCTDL 2024). Trên tập Test nội bộ gồm 314 ảnh (31 ảnh ERM, 283 ảnh Không ERM) được chia độc lập theo bệnh nhân, mô hình cải tiến (Class Weighting \[1.0, 9.1\] kết hợp ngưỡng Youden p \= 0,25) đạt ROC-AUC 0,9839, phát hiện 96,77% số ca bệnh ERM (giảm âm tính giả FN từ 14 xuống 1 ca so với Baseline) và xuất bản đồ bằng chứng Class Evidence Map 48×48×2 hỗ trợ bác sĩ nhãn khoa.

**1\. Dữ liệu, cohort và nhãn**

Nguồn dữ liệu là bộ dữ liệu công khai OCTDL (2024) gồm các ảnh OCT B-scan chụp bằng thiết bị Optovue kèm tệp nhãn OCTDL\_labels.csv. Toàn bộ bộ dữ liệu gồm 2.064 ảnh OCT B-scan thuộc 820 bệnh nhân duy nhất (định danh qua cột patient\_id).

Nhãn mục tiêu của bài toán chính là phân loại nhị phân có giám sát: Y \= 1 nếu ảnh thuộc lớp Màng trước võng mạc (ERM, 155 ảnh, chiếm khoảng 7,5%); Y \= 0 nếu ảnh thuộc các lớp Không ERM (1.909 ảnh, chiếm khoảng 92,5%, bao gồm ảnh bình thường NO và các bệnh lý võng mạc khác trong OCTDL: AMD, DME, RAO, RVO, VID).

| Tập dữ liệu | Tỷ lệ | Tổng số ảnh | Số ảnh ERM (Y=1) | Số bệnh nhân ERM |
| :---- | :---- | :---- | :---- | :---- |
| Train | 75% | 1.530 | 116 | 54 |
| Validation | 10% | 220 | 8 | 3 |
| Test | 15% | 314 | 31 | 14 |
| Tổng cộng | 100% | 2.064 | 155 (\~7,5%) | – |

Nhóm sử dụng StratifiedGroupKFold nhóm theo patient\_id để chống rò rỉ dữ liệu cấp bệnh nhân (Zero Data Leakage). Mọi ảnh thuộc cùng một patient\_id chỉ nằm duy nhất trong một tập (Train, Validation hoặc Test).

**2\. Tiền xử lý và kiến trúc SparseBagNet33**

* **Chuẩn hóa đầu vào:** Toàn bộ ảnh từ 78 kích thước ảnh gốc khác nhau được chuẩn hóa đồng nhất về kích thước 384×384×3 (RGB, HWC; tensor PyTorch CHW kích thước (3, 384, 384)).  
* **Tăng cường dữ liệu (Augmentation):** Chỉ áp dụng trên tập Train gồm xoay ±10°, dịch chuyển ±30px, zoom ±10%, điều chỉnh độ sáng ±10%, lật ngang/dọc kết hợp Mixup (qua 20 epoch tạo 30.600 mẫu huấn luyện). Không áp dụng augmentation trên Validation và Test.  
* **Kiến trúc mô hình:** Sử dụng SparseBagNet33 với patch cục bộ 33×33, lớp Conv 1×1, Spatial Average Pooling (SAP) và thành phần phạt thưa (sparsity loss L1) để xuất trực tiếp bản đồ bằng chứng tổn thương Class Evidence Map kích thước 48×48×2 nội tại.  
* **Phân loại mở rộng 7 lớp:** Ngoài mô hình nhị phân ERM / Không ERM chính, notebook mở rộng đa nhiệm (DualHeadSparseBagNet33) cho phép đồng thời phân loại nhị phân ERM (2 lớp) và phân loại đa lớp 7 bệnh lý OCTDL (AMD, DME, ERM, NO, RAO, RVO, VID).

**3\. Huấn luyện và lựa chọn ngưỡng**

Do dữ liệu mất cân bằng mạnh (\~1:9), việc sử dụng ngưỡng mặc định p \= 0,50 trên mô hình cơ sở (Baseline) gây bỏ sót nhiều ca ERM (FN cao, Sensitivity thấp). Để giải quyết vấn đề này, đề tài áp dụng trọng số lớp Class Weighting \[1.0, 9.1\] trong hàm mất mát kết hợp tối ưu hóa ngưỡng phân loại trên tập Validation bằng chỉ số Youden (Youden's Index), chọn được ngưỡng tối ưu p \= 0,25 và giữ cố định khi đánh giá trên tập Test.

**4\. Kết quả Test nội bộ và Ablation study**

| Mô hình / Cấu hình | Tập đánh giá | ROC-AUC | Accuracy | Specificity | Sensitivity | Ma trận (TN/FP/FN/TP) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Baseline – SparseBagNet33 (p \= 0,50) | Test (n \= 314, 31 ERM) | 0,9785 | 95,22% | 99,65% | 54,84% | 282 / 1 / 14 / 17 |
| Cải tiến – Class Weight \[1.0, 9.1\] \+ Youden p \= 0,25 | Test (n \= 314, 31 ERM) | 0,9839 | 89,49% | 88,69% | 96,77% | 251 / 32 / 1 / 30 |

**Nhận xét Ablation:** Khi áp dụng đồng thời Class Weighting \[1.0, 9.1\] và ngưỡng Youden p \= 0,25, ROC-AUC tăng từ 0,9785 lên 0,9839, Sensitivity tăng mạnh từ 54,84% lên 96,77%, giảm được 13 ca bỏ sót bệnh nhân ERM (FN: 14 → 1 ca). Đổi lại, số ca dương tính giả (FP) tăng từ 1 lên 32 ca (phù hợp với mục tiêu ưu tiên sàng lọc hỗ trợ bác sĩ nhãn khoa).

**Đối chiếu với y văn**

| Chỉ số đánh giá | Baseline (nhóm) | Cải tiến (nhóm) | Bài gốc (Ayhan 2024 / Mensah 2025\) |
| :---- | :---- | :---- | :---- |
| ROC-AUC | 0,9785 | 0,9839 | 0,9039 (Tübingen) / 0,890 (OCTDL) |
| Accuracy | 95,22% | 89,49% | 91,24% (Slide tr. 38, 45\) |
| Specificity | 99,65% | 88,69% | 88,59% (Slide tr. 38, 45\) |
| Sensitivity (Recall) | 54,84% | 96,77% | 92,19% (Slide tr. 38, 45\) |

**5\. Giải thích mô hình (XAI) và phân tích lỗi**

* **Heatmap nội tại:** Kiến trúc SparseBagNet33 xuất trực tiếp Class Evidence Map kích thước 48×48×2 nội tại và nội suy song tuyến lên 384×384 để hiển thị vùng tổn thương màng trước võng mạc trực quan cho bác sĩ.  
* **Phân tích lỗi:** Màng ERM giai đoạn sớm rất mỏng, dễ bị nhầm với nhiễu cấu trúc khi tăng độ nhạy. Khi hạ ngưỡng xuống p \= 0,25, số ca báo động giả FP tăng từ 1 → 32 ca.

**6\. Tái lập và kiểm tra tính toàn vẹn dữ liệu**

Toàn bộ pipeline huấn luyện được thực hiện trên Google Colab / Python 3 với các thư viện chính: PyTorch, torchvision, scikit-learn, pandas, numpy, Pillow và matplotlib.

1\. Tải bộ dữ liệu OCTDL (2024) và tệp OCTDL\_labels.csv đặt vào thư mục dự án (ví dụ: /content/drive/MyDrive/hocmay/).

2\. Chạy notebook theo thứ tự các phần từ Phần 1 (Cấu hình & nạp dữ liệu) đến Phần 5 (Huấn luyện, đánh giá & trích xuất bản đồ nhiệt).

3\. Kiểm tra mã SHA-256 của tệp dữ liệu nén OCTDL (\~380,1 MB) trước khi đối chiếu:

sha256sum OCTDL.zip  
\# Hoặc trên Windows PowerShell:  
Get-FileHash 'OCTDL.zip' \-Algorithm SHA256

**7\. Tài liệu, phạm vi chia sẻ và giới hạn sử dụng**

| Tệp / thư mục | Nội dung |
| :---- | :---- |
| README.md | Tài liệu tổng quan, dữ liệu, kiến trúc, kết quả và hướng dẫn tái lập. |
| kiem\_tra\_lan\_2.md | Báo cáo Kiểm tra lần 2 (Literature Review, kết quả, FAIR/TRIPOD+AI/PROBAST+AI). |
| 3_bai_kiem_tra.md | Bản tổng hợp đầy đủ 3 bài kiểm tra lần 1, 2 và 3\. |
| erm.ipynb | Mã nguồn huấn luyện và đánh giá DualHeadSparseBagNet33. |
| OCTDL\_labels.csv | Tệp nhãn nội bộ (không commit ảnh gốc bệnh nhân lên GitHub công khai). |

**Giới hạn sử dụng:** Đây là đánh giá nội bộ trên một bộ dữ liệu duy nhất (OCTDL, máy Optovue), chưa có kiểm định độc lập đa trung tâm. Chưa tính khoảng tin cậy bootstrap 95% CI và điểm Brier/calibration. Mô hình hiện phục vụ mục đích học tập và nghiên cứu hỗ trợ sàng lọc, không thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa.

**8\. Khai báo dùng AI**

| Công cụ | Phạm vi hỗ trợ | Cách kiểm chứng |
| :---- | :---- | :---- |
| Gemini | Rà soát lỗi đường dẫn ảnh OCTDL\_labels.csv, sửa lỗi confusion\_matrix trong evaluate\_dual, định dạng README và báo cáo KT1–KT3. | Đối chiếu trực tiếp số liệu với Slide final.pdf và OCTDL\_labels.csv; giữ placeholder \<...\> cho các URL/SHA chưa cung cấp. |

## Cấu trúc dự án

```text
submissions/erm_nhom9/
├── data/
│   └── OCTDL_labels.csv                         # Tệp nhãn dữ liệu OCTDL (2.064 ảnh, 820 bệnh nhân)
├── report/
│   ├── Report N09 (1).pdf                       # Báo cáo dự án bản thảo
│   ├── Report final.pdf                         # Báo cáo tổng kết cuối kỳ
│   └── report n09.pdf                           # Báo cáo tổng hợp Nhóm 9
├── result/
│   ├── best_sparse_bagnet_oct...                # Trọng số mô hình SparseBagNet33 tốt nhất
│   ├── label_map.json                           # Bảng ánh xạ nhãn lớp
│   ├── labels.csv                               # Tệp nhãn bài toán nhị phân
│   └── labels_multiclass.csv                    # Tệp nhãn bài toán đa lớp (7 bệnh lý)
├── review paper/
│   ├── 2022_Automated Detect...                 # Tài liệu tham khảo (2022)
│   ├── 2023_Clinical evaluation ...             # Tài liệu tham khảo (2023)
│   ├── 2024_Development of a ...                # Tài liệu tham khảo (2024)
│   ├── 2024_Interpretable dete...               # Ayhan et al. (2024)
│   ├── 2025_Artificial intelligen...            # Tài liệu tham khảo (2025)
│   ├── 2025_Clinically Interpret...             # Mensah et al. (2025) - Sparse BagNets
│   ├── 2025_Using a Deep Lear...                # Tài liệu tham khảo (2025)
│   └── Review học máy (1).xlsx                  # Bảng tổng hợp rà soát y văn
├── slide/
│   ├── N09_20233741.pdf                         # Slide thuyết trình cá nhân/nhóm
│   └── Slide final.pdf                          # Slide báo cáo cuối kỳ
├── src/
│   └── erm.ipynb                                # Notebook huấn luyện, đánh giá & trực quan hóa Heatmap
├── three exam sheet/
│   ├── 3_bai_kiem_tra.md                        # Tổng hợp cả 3 bài kiểm tra
│   ├── Phụ lục FAIR, TRIPOD+A...                # Phụ lục tự đánh giá FAIR, TRIPOD+AI, PROBAST+AI
│   ├── kiem_tra_lan_1 (3).pdf                   # Bài kiểm tra lần 1
│   ├── kiem_tra_lan_2.md                        # Bài kiểm tra lần 2
│   └── kiem_tra_lan_3.md                        # Bài kiểm tra lần 3
└── README.md                                    # Tài liệu tổng quan và hướng dẫn dự án
