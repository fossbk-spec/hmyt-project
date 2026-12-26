# Ứng dụng học sâu trong phân vùng gan và phân loại mức độ xơ hóa trên ảnh MRI T2W

**Python · PyTorch · MRI T2W · CirrMRI600+ · U-Net (ResNet-34) · DenseNet-121 + ViT-B/16**

## 1. Giới thiệu

Dự án xây dựng một quy trình học sâu gồm hai giai đoạn nhằm phân vùng gan và phân loại mức độ xơ hóa gan trên ảnh cộng hưởng từ T2W (T2-weighted MRI).

- **Giai đoạn 1 – Phân vùng gan:** Sử dụng U-Net với encoder ResNet-34 để xác định vùng gan trên ảnh MRI.
- **Giai đoạn 2 – Phân loại:** Kết hợp DenseNet-121 và Vision Transformer (ViT-B/16) để phân loại ảnh thành bốn nhóm F0–F3. Đầu vào được kết hợp giữa hình dạng gan dự đoán và ảnh MRI gốc.

Dự án đánh giá mô hình theo cả lát cắt và bệnh nhân, sử dụng kiểm định chéo 5-fold và một tập kiểm tra độc lập.

## 2. Mục tiêu

| # | Mục tiêu | Phương pháp |
|---|---|---|
| 1 | Chuẩn bị dữ liệu | MRI T2W, mask gan và nhãn phân loại từ CirrMRI600+ |
| 2 | Phân vùng gan | U-Net với encoder ResNet-34 |
| 3 | Phân loại mức độ | Hybrid DenseNet-121 + ViT-B/16, đầu ra 4 lớp F0–F3 |
| 4 | Hạn chế rò rỉ dữ liệu | Chia tập theo bệnh nhân, sử dụng StratifiedGroupKFold |
| 5 | Đánh giá phân vùng | Dice, IoU |
| 6 | Đánh giá phân loại | Accuracy, Macro-F1, QWK, MAE, Precision, Recall, Specificity và ROC-AUC |
| 7 | Đánh giá theo bệnh nhân | Tổng hợp dự đoán các lát bằng bỏ phiếu đa số |
| 8 | Giải thích mô hình | LayerCAM và Attention Rollout |

## 3. Dữ liệu

- **Dataset:** [CirrMRI600+](https://osf.io/cuk24/)
- **Loại ảnh:** MRI T2W dạng 3D (NIfTI).
- **Tổng số bệnh nhân:** 373.
- **Tổng số lát ảnh sử dụng cho phân loại:** 7.752.

### Phân bố dữ liệu

| Nhóm | Nhãn | Số bệnh nhân | Số lát |
|---|---|---:|---:|
| F0 | Người khỏe mạnh | 55 | 1.307 |
| F1 | Xơ hóa nhẹ | 131 | 2.745 |
| F2 | Xơ hóa vừa | 114 | 2.311 |
| F3 | Xơ hóa nặng | 73 | 1.389 |
| **Tổng** | | **373** | **7.752** |

Nhãn F0–F3 được xây dựng từ đánh giá hình ảnh trong bộ dữ liệu, không phải kết quả phân độ METAVIR dựa trên sinh thiết gan.

### Chia tập dữ liệu

**Phân loại:**

Tách riêng 20% bệnh nhân làm tập kiểm tra độc lập trước khi huấn luyện mô hình.

| Tập dữ liệu | Bệnh nhân | Số lát |
|---|---:|---:|
| Development (5-fold CV) | 298 | 6.178 |
| Independent Test | 75 | 1.574 |
| **Tổng** | **373** | **7.752** |

Tập phát triển được chia thành 5 fold bằng `StratifiedGroupKFold`, đảm bảo các lát của cùng một bệnh nhân không xuất hiện đồng thời trong tập huấn luyện và kiểm định của cùng một fold.

**Phân vùng gan:**

| Tập dữ liệu | Bệnh nhân | Số lát |
|---|---:|---:|
| Training | 268 | 6.610 |
| Validation | 30 | 722 |
| Independent Test | 75 | 1.848 |
| **Tổng** | **373** | **9.180** |

Phân vùng sử dụng thêm một số lát không có gan, vì vậy tổng số lát ở giai đoạn này khác với giai đoạn phân loại.

## 4. Phương pháp

### 4.1. Tiền xử lý

Quy trình tiền xử lý gồm:

1. Đọc ảnh MRI T2W và chuyển về định dạng ảnh phù hợp.
2. Lọc median với kernel 3×3 để giảm nhiễu.
3. Sử dụng CLAHE để tăng cường độ tương phản cục bộ.
4. Resize ảnh về kích thước 224×224.
5. Chuẩn hóa theo mean và standard deviation của ImageNet.

Đối với ảnh 3D dùng cho phân vùng, cường độ được cắt tại phân vị 0,5 và 99,5 trước khi đưa về thang 0–255.

### 4.2. Giai đoạn 1: Phân vùng gan

Sử dụng U-Net với encoder ResNet-34 được khởi tạo bằng trọng số ImageNet.

- Optimizer: AdamW.
- Learning rate: 2×10⁻⁴.
- Batch size: 16.
- Số epoch tối đa: 30.
- Learning rate scheduler: Cosine Annealing.
- Loss function: BCE + Dice Loss.
- Early stopping: 7 epoch không cải thiện.
- Chọn checkpoint tốt nhất dựa trên Dice của tập validation.

### 4.3. Giai đoạn 2: Kết hợp hình dạng gan và ảnh MRI

Mask gan được dự đoán từ U-Net, sau đó xử lý bằng cách giữ các vùng liên thông đủ lớn và giãn mask bằng kernel 5×5.

Cấu hình mặc định:

- `ALPHA = 0.7`
- `FUSION_MODE = "shape"`
- `CROP_TO_LIVER = False`

Ảnh đầu vào được tạo theo công thức:

`I_fused = 0.7 × (255 × M) + 0.3 × I`

Trong đó:
- `I`: ảnh MRI sau tiền xử lý.
- `M`: mask gan dự đoán từ U-Net.
- `I_fused`: ảnh kết hợp đưa vào mô hình phân loại.

Phương pháp này làm nổi bật hình dạng gan, đồng thời giữ lại một phần thông tin từ ảnh MRI gốc.

### 4.4. Mô hình phân loại Hybrid DenseNet-ViT

Hai nhánh trích xuất đặc trưng:

- **DenseNet-121:** Trích xuất đặc trưng cục bộ và thông tin kết cấu.
- **ViT-B/16:** Mô hình hóa mối quan hệ giữa các vùng ảnh và thông tin ngữ cảnh toàn cục.

Đặc trưng từ hai nhánh được kết hợp thành vector 1.792 chiều, sau đó đưa qua classification head để dự đoán bốn lớp F0–F3.

Quy trình huấn luyện:

| Tham số | Giá trị |
|---|---|
| Optimizer | AdamW |
| Batch size | 16 |
| Gradient accumulation | 2 bước |
| Effective batch size | 32 |
| Maximum epochs | 50 |
| Early stopping patience | 15 |
| Label smoothing | 0.1 |
| Weight decay | 0.02 |
| Learning rate của classification head | 5×10⁻⁵ |
| Số fold | 5 |

Trong 15 epoch đầu, backbone được đóng băng và chỉ huấn luyện classification head. Sau đó, mô hình mở phần cuối của DenseNet-121 và ViT-B/16 để fine-tune.

Loss sử dụng weighted cross-entropy kết hợp với thành phần sai số bình phương giữa mức kỳ vọng dự đoán và nhãn thật, nhằm tận dụng thứ tự của các mức F0–F3.

### 4.5. Đánh giá theo bệnh nhân

Mỗi bệnh nhân có nhiều lát MRI. Kết quả cuối cùng được xác định bằng cách lấy nhãn xuất hiện nhiều nhất trong các dự đoán theo lát (majority voting).

Ngoài ra, notebook còn thực hiện đánh giá bằng cách lấy trung bình xác suất dự đoán của các lát để so sánh.

### 4.6. Giải thích mô hình

Sử dụng hai phương pháp trực quan hóa:

- **LayerCAM:** Quan sát các đặc trưng không gian được nhánh DenseNet-121 sử dụng.
- **Attention Rollout:** Quan sát vùng ảnh được nhánh ViT-B/16 chú ý.

Các bản đồ này hỗ trợ phân tích hành vi mô hình, không phải bằng chứng xác nhận mô hình chỉ dựa vào vùng gan để đưa ra dự đoán.

## 5. Kết quả thực nghiệm

### 5.1. Phân vùng gan

Đánh giá trên tập test độc lập gồm 75 bệnh nhân và 1.848 lát.

| Chỉ số | Kết quả |
|---|---:|
| Dice (pixel-level) | **0.9528** |
| IoU | **0.9099** |

IoU được suy ra từ Dice theo công thức:

`IoU = Dice / (2 - Dice)`

### 5.2. Phân loại theo lát cắt – 5-fold OOF

Đánh giá trên 6.178 lát thuộc 298 bệnh nhân của tập phát triển.

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 56.09% |
| Balanced Accuracy | 58.80% |
| Macro-F1 | 0.5773 |
| QWK | 0.7152 |
| QWK trung bình ± độ lệch chuẩn giữa các fold | 0.7102 ± 0.0258 |
| QWK 95% CI | 0.6744–0.7460 |

**Kết quả theo từng lớp:**

| Lớp | Precision | Recall | F1-score | Specificity |
|---|---:|---:|---:|---:|
| F0 | 0.5660 | 0.7281 | 0.6369 | 0.8860 |
| F1 | 0.5992 | 0.4838 | 0.5353 | 0.8190 |
| F2 | 0.4684 | 0.5252 | 0.4952 | 0.7536 |
| F3 | 0.6709 | 0.6152 | 0.6418 | 0.9341 |

**Test-Time Augmentation (TTA):**

TTA sử dụng 5 biến thể của cùng một ảnh: ảnh gốc, xoay ±5°, dịch chuyển và thay đổi tỷ lệ.

| Chỉ số | Không TTA | Có TTA |
|---|---:|---:|
| Accuracy | 56.09% | 56.05% |
| QWK | 0.7152 | 0.7220 |
| Macro-F1 | 0.5773 | 0.5781 |

TTA cải thiện nhẹ QWK nhưng gần như không thay đổi Accuracy.

### 5.3. Phân loại theo bệnh nhân – 5-fold OOF

Đánh giá trên 298 bệnh nhân thuộc tập phát triển, bằng phương pháp bỏ phiếu đa số.

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 62.42% (186/298) |
| QWK | 0.7726 |

**Accuracy theo từng lớp:**

| Lớp | Dự đoán đúng | Tổng bệnh nhân | Accuracy |
|---|---:|---:|---:|
| F0 | 36 | 44 | 81.8% |
| F1 | 61 | 105 | 58.1% |
| F2 | 52 | 91 | 57.1% |
| F3 | 37 | 58 | 63.8% |

### 5.4. Kết quả trên tập kiểm tra độc lập

Sử dụng ensemble gồm 5 mô hình được huấn luyện từ 5 fold. Kết quả được đánh giá một lần trên 75 bệnh nhân chưa tham gia huấn luyện hoặc lựa chọn mô hình.

**Theo lát cắt:**

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 62.26% |
| Macro-F1 | 0.6378 |
| QWK | 0.7265 |
| QWK 95% CI | 0.6260–0.7974 |
| Accuracy 95% CI | 54.85–69.41% |

**Theo bệnh nhân (majority voting):**

| Chỉ số | Kết quả |
|---|---:|
| Accuracy | 69.33% (52/75) |
| QWK | 0.7936 |
| QWK 95% CI | 0.6750–0.8754 |
| Accuracy 95% CI | 58.67–80.00% |

Nếu sử dụng trung bình xác suất thay vì bỏ phiếu đa số, QWK theo bệnh nhân đạt 0.8243.

Khoảng tin cậy được tính bằng bootstrap 2.000 lần, lấy mẫu theo bệnh nhân.

## 6. Cấu trúc dự án

```text
├── README.md
├── submission.json
├── requirements.txt
├── references.bib
├── Thong_tin_du_lieu.txt
│
├── report/
│   ├── Báo cáo nghiên cứu
│   ├── Datasheet
│   ├── TRIPOD+AI
│   └── PROBAST+AI
│
├── slide/
│   └── Slide thuyết trình
│
├── src/
│   ├── notebooks/
│   │   └── notebook4a14fe8398.ipynb
│   ├── train.py
│   └── evaluate.py
│
├── results/
│   ├── summary.json
│   ├── test_predictions.csv
│   ├── metrics.csv
│   └── figures/
│
└── docs/
    └── Nhật ký sử dụng AI
```

*Lưu ý: Cấu trúc trên mô tả cách tổ chức dự án. Notebook hiện tại là chương trình thực thi chính; các file `train.py`, `evaluate.py` và những file kết quả riêng chỉ có khi được tách hoặc xuất ra tương ứng.*

## 7. Cách chạy

### Môi trường

Khuyến nghị sử dụng Kaggle Notebook với GPU T4.

Các thư viện chính:

- Python
- PyTorch
- torchvision
- segmentation-models-pytorch
- timm
- Albumentations
- OpenCV
- nibabel
- scikit-learn
- pytorch-grad-cam
- pandas, numpy, matplotlib, seaborn

### Chuẩn bị dữ liệu

Notebook hỗ trợ hai cách:

1. Tải dữ liệu từ Google Drive thông qua `gdown` (mặc định).
2. Gắn dataset vào Kaggle bằng Add Input.

Nếu sử dụng Google Drive, cần cấu hình ID của bốn file dữ liệu trong `GDRIVE_IDS`:

- `cirr.zip`
- `healthy.zip`
- `T2_age_gender_evaluation.csv`
- `Healthy_demographics.csv`

Các file Drive cần được cấp quyền truy cập phù hợp để Kaggle tải xuống.

### Thực thi

1. Mở notebook trên Kaggle.
2. Chọn GPU T4 trong Settings → Accelerator.
3. Bật Internet nếu sử dụng Google Drive.
4. Kiểm tra các đường dẫn và ID dữ liệu.
5. Đặt `QUICK_TEST = True` để kiểm tra pipeline nếu cần.
6. Đặt `QUICK_TEST = False` để chạy thực nghiệm đầy đủ.
7. Chạy toàn bộ notebook bằng Save Version → Save & Run All.

Các kết quả và checkpoint được lưu tại:

```text
/kaggle/working/outputs/alpha0.7_shape/
```

Notebook hỗ trợ khôi phục checkpoint từ các phiên Kaggle trước để tiếp tục huấn luyện nếu cần.

## 8. Hạn chế

- Tập kiểm tra độc lập gồm 75 bệnh nhân, vẫn còn tương đối nhỏ và cùng nguồn dữ liệu với tập phát triển.
- Trong kiểm định chéo phân loại, checkpoint được lựa chọn dựa trên kết quả validation của chính fold đang đánh giá, do đó kết quả OOF có thể lạc quan hơn so với một quy trình nested cross-validation.
- U-Net được huấn luyện trên 268 bệnh nhân của tập phát triển và sử dụng để tạo mask cho toàn bộ 298 bệnh nhân phát triển. Vì vậy, một số bệnh nhân trong các fold kiểm định đã xuất hiện trong dữ liệu huấn luyện của U-Net.
- Việc lựa chọn lát ảnh phân loại vẫn dựa trên mask thật, nên pipeline chưa tự động hoàn toàn.
- Nhóm F0 đến từ nguồn dữ liệu riêng, có thể tạo ra sai lệch do khác biệt về quy trình thu nhận ảnh.
- Chưa thực hiện ablation study để xác định đóng góp riêng của DenseNet-121, ViT-B/16 và phương pháp trộn hình dạng gan.
- Chưa kiểm định ngoài trên dữ liệu từ cơ sở y tế khác.
- Chưa đánh giá calibration của xác suất dự đoán và chưa thực hiện nhiều random seed.

Do các hạn chế trên, kết quả chỉ thể hiện khả năng thực nghiệm trên bộ dữ liệu hiện tại, chưa đủ cơ sở để sử dụng mô hình như một công cụ chẩn đoán lâm sàng.

## 9. Tính minh bạch và tài liệu

- Dữ liệu MRI được lấy từ CirrMRI600+ trên OSF.
- Không đưa ảnh MRI gốc hoặc checkpoint dung lượng lớn lên GitHub.
- Tuân thủ điều kiện sử dụng và giấy phép của bộ dữ liệu.
- Tài liệu tham khảo được lưu trong `references.bib`.
- Nhóm tự đánh giá mức độ báo cáo theo TRIPOD+AI và nguy cơ sai lệch theo PROBAST+AI.
- Nhật ký sử dụng công cụ AI được lưu trong thư mục `docs/`.

## 10. Kết luận

Dự án xây dựng thành công pipeline hai giai đoạn kết hợp phân vùng gan và phân loại bốn nhóm F0–F3 trên ảnh MRI T2W.

Mô hình U-Net đạt Dice 0.9528 trên tập kiểm tra phân vùng. Mô hình Hybrid DenseNet-121 + ViT-B/16 đạt QWK 0.7152 trong kiểm định chéo theo lát và 0.7936 trên tập kiểm tra độc lập theo bệnh nhân.

Kết quả cho thấy việc tổng hợp thông tin từ nhiều lát ảnh giúp cải thiện hiệu quả đánh giá ở cấp độ bệnh nhân. Tuy nhiên, việc phân biệt các nhóm xơ hóa liền kề vẫn là thách thức chính.

**Dự án mang tính nghiên cứu và thử nghiệm, không thay thế đánh giá hoặc chẩn đoán của bác sĩ.**
