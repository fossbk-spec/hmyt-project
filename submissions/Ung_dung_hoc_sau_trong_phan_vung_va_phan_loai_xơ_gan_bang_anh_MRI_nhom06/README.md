# Đề tài: Ứng dụng học sâu trong phân vùng và phân loại xơ gan bằng ảnh MRI

**Python 3.10+ | PyTorch | Deep Learning | MRI | CirrMRI600+ | U-Net | ResNet50**

Đề tài tập trung nghiên cứu và thực nghiệm các phương pháp học sâu trong phân vùng gan và phân loại mức độ xơ gan từ ảnh cộng hưởng từ (MRI), sử dụng bộ dữ liệu **CirrMRI600+**.

Nghiên cứu triển khai mô hình phân vùng gan dựa trên kiến trúc Attention U-Net kết hợp ResNet50 và mô hình phân loại mức độ xơ gan sử dụng ResNet50 với cơ chế Mask-Guided Attention Pooling. Ngoài đánh giá trên từng lát cắt MRI, nghiên cứu còn xem xét tổng hợp dự đoán ở cấp độ bệnh nhân.

---

## 1. Mục tiêu

| # | Mục tiêu | Cách thực hiện |
|---|---|---|
| 1 | Khảo sát và chuẩn bị dữ liệu MRI | Kiểm tra ảnh MRI, mask phân vùng gan, metadata và nhãn mức độ xơ gan từ CirrMRI600+ |
| 2 | Phân vùng gan trên ảnh MRI | ResNet50 kết hợp Attention U-Net để dự đoán vùng gan |
| 3 | Phân loại mức độ xơ gan | ResNet50 kết hợp Mask-Guided Attention Pooling, sử dụng thông tin vùng gan hỗ trợ phân loại |
| 4 | Chống rò rỉ dữ liệu | Chia tập dữ liệu theo bệnh nhân (patient-level split), kiểm tra bệnh nhân không xuất hiện đồng thời ở nhiều tập |
| 5 | Đánh giá mô hình | Dice, IoU, Accuracy, Macro F1-score, QWK, MAE và các chỉ số đánh giá theo từng lớp |
| 6 | Đánh giá ở cấp độ bệnh nhân | Tổng hợp xác suất dự đoán từ nhiều lát cắt MRI của cùng bệnh nhân để đưa ra mức độ bệnh |
| 7 | Phân tích ảnh hưởng của vùng gan | So sánh các phương pháp tổng hợp dự đoán, bao gồm trung bình xác suất và trung bình có trọng số theo diện tích vùng gan |

## 2. Kết quả thực nghiệm

### 2.1. Kết quả phân vùng gan

| Chỉ số | Kết quả |
|---|---:|
| Dice coefficient | 0.8983 |
| Mean IoU | 0.8414 |

### 2.2. Kết quả phân loại mức độ xơ gan

**Kết quả phân loại ở cấp độ lát cắt MRI:**

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 69.58% |
| Macro F1-score | 0.6155 |
| Quadratic Weighted Kappa (QWK) | 0.7758 |
| Mean Absolute Error (MAE) | 0.3102 |

**F1-score theo từng lớp:**

| Lớp | F1-score |
|---|---:|
| Mild | 0.8608 |
| Moderate | 0.2979 |
| Severe | 0.6877 |

### 2.3. Kết quả phân loại ở cấp độ bệnh nhân

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 70.97% |
| Macro F1-score | 0.5859 |

*Lưu ý: Đây là các kết quả thực nghiệm đã ghi nhận trong lần chạy trước. Cần đối chiếu lại checkpoint, cấu hình và tập test trước khi sử dụng làm kết quả cuối cùng trong báo cáo.*

---

## 3. Cấu trúc dự án

```text
CirrGuide_Project/
│
├── dataset/                       # Dữ liệu và thông tin bộ dữ liệu
│   ├── README.md                  # Nguồn dữ liệu, giấy phép và hướng dẫn tải
│   ├── raw/                       # Dữ liệu gốc
│   │   ├── Metadata.zip
│   │   ├── LICENSE.txt
│   │   ├── Healthy_subjects.zip
│   │   └── Cirrhosis_T2_2D.zip
│   │
│   └── processed/                 # Dữ liệu sau chuẩn bị
│       ├── manifest_train.csv
│       ├── manifest_val.csv
│       ├── manifest_test.csv
│       └── dataset_info.json
│
├── report/                        # Báo cáo khoa học
│   └── report.pdf
│
├── review_paper/                  # Các bài báo tham khảo
│
├── slide/                         # Slide thuyết trình
│   └── presentation.pdf
│
├── src/                           # Mã nguồn chính
│   ├── prepare_dataset.py         # Chuẩn bị và kiểm tra dữ liệu
│   ├── train_segmentation.py      # Huấn luyện mô hình phân vùng gan
│   ├── train_classification.py    # Huấn luyện mô hình phân loại
│   ├── evaluate_segmentation.py   # Đánh giá phân vùng
│   ├── evaluate_classification.py # Đánh giá phân loại
│   └── patient_aggregation.py     # Tổng hợp dự đoán theo bệnh nhân
│
├── notebooks/                     # Notebook thực nghiệm
│   └── CirrGuide_Colab.ipynb
│
├── results/                       # Kết quả thực nghiệm
│   ├── checkpoints/               # Trọng số mô hình
│   ├── metrics/                   # Các chỉ số đánh giá
│   ├── figures/                   # Biểu đồ và hình ảnh
│   └── logs/                      # Nhật ký huấn luyện
│
├── .gitignore
├── README.md
├── requirements.txt
└── submission.json
```

*Lưu ý: Các file manifest và thư mục processed sẽ được tạo trong bước chuẩn bị dữ liệu. Không đưa toàn bộ ảnh MRI hoặc checkpoint dung lượng lớn lên GitHub.*

## 4. Pipeline thực hiện

```text
CirrMRI600+ (MRI T2W + Mask + Metadata)
                  │
                  ▼
        [1] DATA PREPARATION
        Kiểm tra ảnh, mask, nhãn
        Chuẩn hóa đường dẫn dữ liệu
                  │
                  ▼
        [2] PATIENT-LEVEL SPLIT
        Chia train / validation / test
        Kiểm tra rò rỉ bệnh nhân
                  │
                  ▼
        [3] LIVER SEGMENTATION
        ResNet50 + Attention U-Net
        Dự đoán vùng gan trên ảnh MRI
                  │
                  ▼
        [4] SEVERITY CLASSIFICATION
        ResNet50 + Mask-Guided
        Attention Pooling
        Phân loại Mild / Moderate / Severe
                  │
                  ▼
        [5] SLICE-LEVEL EVALUATION
        Accuracy, Macro F1, QWK, MAE
        Dice, IoU
                  │
                  ▼
        [6] PATIENT-LEVEL AGGREGATION
        Tổng hợp dự đoán nhiều lát cắt
        So sánh các phương pháp aggregation
                  │
                  ▼
        [7] FINAL EVALUATION
        Đánh giá kết quả và phân tích lỗi
```

## 5. Phương pháp thực hiện

### 5.1. Phân vùng gan

- Kiến trúc: ResNet50 kết hợp Attention U-Net.
- Đầu vào: Ảnh MRI T2W.
- Đầu ra: Mask xác định vùng gan.
- Đánh giá: Dice coefficient và Mean IoU.

### 5.2. Phân loại mức độ xơ gan

- Backbone: ResNet50.
- Sử dụng đặc trưng từ nhiều tầng của mạng.
- Kết hợp Mask-Guided Attention Pooling để khai thác thông tin vùng gan.
- Đầu ra: Ba mức độ xơ gan Mild, Moderate và Severe.

### 5.3. Tổng hợp dự đoán cấp độ bệnh nhân

Một bệnh nhân có thể có nhiều lát cắt MRI. Vì vậy, nghiên cứu thực hiện tổng hợp xác suất dự đoán từ các lát cắt để đưa ra kết quả ở cấp độ bệnh nhân.

Các phương pháp được xem xét:
- Mean aggregation: Trung bình xác suất dự đoán.
- Area-weighted aggregation: Trung bình xác suất có trọng số theo diện tích vùng gan dự đoán.

## 6. Cách chạy dự án

| File | Nội dung |
|---|---|
| `src/prepare_dataset.py` | Kiểm tra dữ liệu, metadata, mask và tạo manifest |
| `src/train_segmentation.py` | Huấn luyện mô hình phân vùng gan |
| `src/train_classification.py` | Huấn luyện mô hình phân loại mức độ xơ gan |
| `src/evaluate_segmentation.py` | Đánh giá Dice và IoU |
| `src/evaluate_classification.py` | Đánh giá Accuracy, F1, QWK, MAE |
| `src/patient_aggregation.py` | Tổng hợp kết quả dự đoán theo bệnh nhân |

Ví dụ thứ tự thực hiện:

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Chuẩn bị dữ liệu
python src/prepare_dataset.py

# 3. Huấn luyện phân vùng
python src/train_segmentation.py

# 4. Huấn luyện phân loại
python src/train_classification.py

# 5. Đánh giá mô hình
python src/evaluate_segmentation.py
python src/evaluate_classification.py

# 6. Tổng hợp dự đoán theo bệnh nhân
python src/patient_aggregation.py
```


## 7. Lưu ý

- Dữ liệu MRI và thông tin bệnh nhân cần được quản lý theo đúng giấy phép sử dụng của bộ dữ liệu.
- Không đưa ảnh MRI, metadata nhạy cảm hoặc checkpoint dung lượng lớn lên GitHub công khai.
- Cần kiểm tra patient-level split để tránh rò rỉ dữ liệu giữa train, validation và test.
- Cần phân biệt kết quả phân loại ở cấp độ lát cắt và cấp độ bệnh nhân.
- Kết quả nghiên cứu chỉ phục vụ mục đích học thuật, không thay thế chẩn đoán của bác sĩ.

## 8. Nguồn dữ liệu và tài liệu tham khảo

**Bộ dữ liệu:** CirrMRI600+.

- Dữ liệu ảnh MRI T2-weighted.
- Bao gồm dữ liệu bệnh nhân khỏe mạnh và bệnh nhân xơ gan.
- Có thông tin metadata, ảnh MRI và mask phân vùng gan.
- Dữ liệu gốc được lưu trữ trên Google Drive của nhóm.

**Tài liệu phương pháp:** CirrGuide – nghiên cứu về phân vùng gan và phân loại mức độ xơ gan sử dụng học sâu trên ảnh MRI.

**Nguyên tắc báo cáo:** FAIR, TRIPOD và PROBAST được sử dụng để hỗ trợ đánh giá tính minh bạch, khả năng tái lập và nguy cơ sai lệch của nghiên cứu.
