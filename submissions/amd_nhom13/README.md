# Đề tài 2.4: Phân loại thoái hóa hoàng điểm tuổi già (AMD) qua ảnh đáy mắt

- **Nhóm:** nhom13
- **Bài toán:** phân loại nhị phân một ảnh đáy mắt màu thành **AMD** hoặc **Normal**
- **Dữ liệu:** ODIR-5K, chỉ giữ hai nhãn AMD và Normal
- **Baseline:** ResNet-18 + Cross-Entropy
- **Mô hình đề xuất:** ResNet-18 + CBAM + Focal Loss, có tăng cường dữ liệu

## Trạng thái kết quả

> **Chưa có kết quả thực nghiệm truy vết được.** Notebook trong `src/` đã được viết lại và kiểm thử bằng dữ liệu giả, nhưng chưa chạy trên ODIR-5K.
>
> Báo cáo và slide bản v2 còn chứa **số liệu dự kiến** của mô hình đề xuất (Bảng 7.3, 7.4, Hình 7.1, 7.2). Các số này không phải kết quả thực nghiệm và sẽ được thay sau lần chạy thật. Số liệu baseline ở Chương 6 lấy từ lần chạy ngày 24/10/2026, mã nguồn và output của lần đó chưa có trong thư mục này.

## Dữ liệu

ODIR-5K là bộ ảnh đáy mắt của 5.000 bệnh nhân với 8 nhóm nhãn. Notebook tải dữ liệu tự động, theo thứ tự ưu tiên:

1. Hugging Face: <https://huggingface.co/datasets/bumbledeep/odir>
2. Kaggle (Larxel): <https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k>

Nguồn đã dùng thực tế được ghi vào `run_config.json`. Repo không chứa ảnh. Chi tiết và giới hạn của dữ liệu: [`docs/datasheet_odir5k.md`](docs/datasheet_odir5k.md).

## Phương pháp

| Thành phần | Thiết lập |
|---|---|
| Chia dữ liệu | Theo `patient_id`, khoảng 70/15/15, có `assert` không trùng bệnh nhân giữa các tập |
| Tiền xử lý | Resize 224×224, chuẩn hóa ImageNet |
| Tăng cường (chỉ train) | Lật ngang, xoay ±15°, đổi nhẹ độ sáng, tương phản, màu |
| Mất cân bằng lớp | Lấy mẫu có trọng số trên train; validation và test giữ phân bố thật |
| Huấn luyện | AdamW, lr 1e-4, batch 32, tối đa 12 epoch, early stopping |
| Chọn checkpoint | Macro-F1 trên validation; tập test không dùng để lựa chọn |
| Seed | Chia dữ liệu: 42. Huấn luyện: 42 (kết quả chính), 43, 44 |

Ablation: mỗi cấu hình thêm một thành phần.

| Cấu hình | Augmentation | CBAM | Focal Loss |
|---|:---:|:---:|:---:|
| A0 – baseline | | | |
| A1 | ✓ | | |
| A2 | ✓ | ✓ | |
| A3 – đề xuất | ✓ | ✓ | ✓ |

Độ đo: Accuracy, Balanced accuracy, Precision, Sensitivity, Specificity, F1, Macro-F1, ROC-AUC, PR-AUC và Brier. Kết quả chính có khoảng tin cậy 95% bằng bootstrap theo bệnh nhân (2.000 lần).

## Cấu trúc thư mục

```
amd_nhom13/
├── README.md
├── submission.json
├── requirements.txt              Phiên bản thư viện
├── run_all.sh                    Chạy lại toàn bộ bằng một lệnh
├── references.bib                Tài liệu tham khảo kèm DOI
├── src/
│   └── AMD_ODIR5K_ResNet18_CBAM_FocalLoss_Thuc_nghiem.ipynb
├── report/
│   ├── 176336_Report_N13_20233811_v2.docx
│   ├── bao_cao_m1.md             Kế hoạch mốc M1
│   └── kiem_tra_lan_2.md         Bài kiểm tra lần 2, nguyên bản nộp ngày 09/11/2026
├── slides/
│   └── 176336_Slide_N13_20233811_v2.pptx
└── docs/
    ├── datasheet_odir5k.md
    ├── phu_luc_tripod_probast.md
    ├── xac_minh_trich_dan.md
    └── ai_disclosure_log.md
```

Thư mục `results/` sẽ được thêm sau lần chạy thật.

## Cách chạy lại kết quả

**Google Colab (khuyến nghị):**

1. Mở notebook trong `src/` bằng Google Colab.
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Chọn **Runtime → Run all**, chờ dòng `HOÀN TẤT`.
4. Tải `amd_odir5k_outputs.zip` và notebook đã chạy.

**Trên máy có GPU, một lệnh:**

```bash
bash run_all.sh
```

Khi chạy bằng lệnh này, kết quả nằm trong `src/amd_odir5k_outputs/`.

Các file kết quả chính trong `amd_odir5k_outputs/`:

| File | Nội dung |
|---|---|
| `run_config.json` | Nguồn dữ liệu, cấu hình, phiên bản thư viện, GPU, ma trận nhầm lẫn |
| `split_summary.csv`, `split_assignments.csv` | Kích thước và danh sách phân tập |
| `test_metrics_ci95.csv` | Kết quả chính kèm khoảng tin cậy 95% |
| `difference_proposed_minus_baseline.csv` | Chênh lệch đề xuất − baseline kèm khoảng tin cậy |
| `ablation_mean_std.csv` | Trung bình ± độ lệch chuẩn trên ba seed |
| `test_probabilities.csv` | Xác suất dự đoán từng ảnh, đủ để tính lại mọi độ đo |
| `*.png` | Đường huấn luyện, ROC, PR, hiệu chuẩn, ma trận nhầm lẫn, Grad-CAM |

## Giới hạn

Mô hình chỉ phục vụ học tập, không dùng để chẩn đoán. Bài toán không phân biệt giai đoạn AMD, đã loại các bệnh mắt khác và chưa kiểm định trên dữ liệu ngoài.
