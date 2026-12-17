# Ứng dụng học sâu trong phân vùng và phân loại xơ gan bằng ảnh MRI

Python · PyTorch · MRI T2W · CirrMRI600+ · U-Net ResNet-34 · DenseNet-121 + ViT-B/16


Đề tài # Ứng dụng học sâu trong phân vùng và phân loại xơ gan bằng ảnh MRI

## 1. Mục tiêu

| # | Mục tiêu | Cách thực hiện |
|---|---|---|
| 1 | Chuẩn bị dữ liệu | Ảnh MRI T2W, mask gan và nhãn mức độ từ CirrMRI600+ |
| 2 | Phân vùng gan | U-Net với encoder ResNet-34 |
| 3 | Phân loại mức độ xơ gan | DenseNet-121 + ViT-B/16, đầu ra F0–F3 |
| 4 | Hạn chế rò rỉ dữ liệu | Chia theo bệnh nhân, 5-fold không trùng bệnh nhân |
| 5 | Đánh giá | Dice, QWK, accuracy, precision, recall, F1, specificity, ROC |
| 6 | Đánh giá theo bệnh nhân | Bỏ phiếu đa số từ các lát ảnh |
| 7 | Giải thích mô hình | LayerCAM và Attention Rollout |

## 2. Dữ liệu

- Nguồn: CirrMRI600+ (https://osf.io/cuk24/)
- 373 bệnh nhân, 7.752 lát có gan
- Số bệnh nhân: F0 = 55, F1 = 131, F2 = 114, F3 = 73
- Nhãn: F0 (khỏe), F1 (nhẹ), F2 (vừa), F3 (nặng), theo đánh giá hình ảnh, không phải METAVIR từ sinh thiết

## 3. Pipeline

    MRI T2W
      → chọn lát có gan (>= 0,5% diện tích theo mask thật)
      → lọc median + CLAHE
      → U-Net ResNet-34 phân vùng gan
      → trộn ảnh (alpha = 0,7)
      → DenseNet-121 + ViT-B/16
      → dự đoán F0–F3 theo lát
      → bỏ phiếu đa số theo bệnh nhân

## 4. Kết quả

### 4.1. Phân vùng gan (tập test: 38 bệnh nhân, 879 lát)

Chia train/validation/test theo bệnh nhân với tỉ lệ 80/10/10.

| Chỉ số | Kết quả |
|---|---|
| Dice (gộp pixel) | 0,9487 |
| IoU (gộp pixel, suy ra từ Dice) | 0,9024 |

### 4.2. Phân loại theo lát ảnh (5-fold, out-of-fold)

| Chỉ số | Kết quả |
|---|---|
| Accuracy | 56,35% |
| Macro F1-score | 0,5822 |
| QWK | 0,7080 (KTC 95%: 0,636–0,773) |

| Lớp | Precision | Recall | F1-score | Specificity |
|---|---|---|---|---|
| F0 | 0,612 | 0,795 | 0,692 | 0,898 |
| F1 | 0,631 | 0,445 | 0,522 | 0,857 |
| F2 | 0,452 | 0,562 | 0,501 | 0,711 |
| F3 | 0,649 | 0,583 | 0,614 | 0,931 |

Test-time augmentation: QWK 0,7098, accuracy 56,04% (gần như không cải thiện).

### 4.3. Phân loại theo bệnh nhân (373 bệnh nhân)

| Chỉ số | Kết quả |
|---|---|
| Accuracy | 61,13% |
| Macro F1-score | 0,638 |
| QWK | 0,757 |
| MAE (số mức) | 0,416 |

## 5. Cấu trúc dự án

    ├── README.md
    ├── submission.json
    ├── requirements.txt
    ├── references.bib
    ├── Thong_tin_du_lieu.txt
    ├── report/        Báo cáo, datasheet, TRIPOD+AI, PROBAST+AI
    ├── slide/         Slide thuyết trình
    ├── src/           train.py, evaluate.py, notebooks/
    ├── results/       metrics.csv, predictions.csv, figures/
    └── docs/          Nhật ký sử dụng AI

## 6. Cách chạy

    pip install -r requirements.txt
    python src/train.py       # cần GPU; chỉnh đường dẫn dữ liệu trước khi chạy
    python src/evaluate.py    # đọc results/predictions.csv

## 7. Hạn chế

- Không có tập test độc lập cho phân loại và không kiểm định ngoài. Checkpoint được chọn trên chính fold đánh giá nên kết quả có thể lạc quan.
- U-Net được train trên một phần bệnh nhân sau đó dùng để đánh giá phân loại.
- Việc chọn lát ảnh cần mask thật, nên pipeline chưa tự động hoàn toàn.
- Nhóm F0 có nguồn riêng, có thể gây nhiễu.
- Chưa chạy ablation, nên chưa kết luận được lợi ích của mô hình lai hay bước phân vùng.

## 8. Lưu ý và tài liệu

Không đưa ảnh MRI gốc hoặc checkpoint dung lượng lớn lên GitHub. Tuân theo giấy phép của bộ dữ liệu. Tài liệu tham khảo nằm trong `references.bib`; mức độ báo cáo và nguy cơ sai lệch được tự đánh giá theo TRIPOD+AI và PROBAST+AI.
