# Đề tài 2.4: Phân loại thoái hóa hoàng điểm tuổi già (AMD) qua ảnh đáy mắt

- **Nhóm:** nhom13
- **Bài toán:** phân loại nhị phân một ảnh đáy mắt màu thành **AMD** hoặc **Normal**
- **Dữ liệu:** ODIR-5K, chỉ giữ hai nhãn AMD và Normal
- **Baseline:** ResNet-18 + Cross-Entropy
- **Mô hình đề xuất:** ResNet-18 + CBAM + Focal Loss, có tăng cường dữ liệu

## Kết quả

Chạy thật trên Google Colab (GPU T4) ngày 24/12/2026. Tập test: 465 ảnh, trong đó 31 ảnh AMD. Kết quả chính ở seed 42, ngưỡng 0,5, kèm khoảng tin cậy 95%:

| Chỉ số | Baseline (A0) | Đề xuất (A3) | Chênh lệch A3 − A0 |
|---|---|---|---|
| Sensitivity (AMD) | 0,484 (0,250–0,730) | 0,355 (0,156–0,556) | −0,129 (−0,308 đến 0,033) |
| Specificity | 0,988 (0,978–0,998) | 0,991 (0,979–1,000) | +0,002 (−0,007 đến 0,012) |
| Precision (AMD) | 0,750 (0,500–0,929) | 0,733 (0,429–1,000) | −0,017 (−0,223 đến 0,246) |
| F1 (AMD) | 0,588 (0,341–0,778) | 0,478 (0,240–0,667) | −0,110 (−0,282 đến 0,054) |
| Macro-F1 | 0,782 (0,656–0,882) | 0,726 (0,605–0,825) | −0,057 (−0,146 đến 0,029) |
| ROC-AUC | 0,884 (0,804–0,958) | 0,908 (0,848–0,958) | +0,024 (−0,043 đến 0,091) |
| PR-AUC | 0,587 (0,340–0,790) | 0,611 (0,391–0,790) | +0,023 (−0,105 đến 0,158) |
| Accuracy | 0,955 (0,928–0,978) | 0,948 (0,919–0,973) | −0,006 (−0,022 đến 0,009) |

**Kết luận:** khoảng tin cậy của mọi chênh lệch đều chứa 0, nên chưa đủ bằng chứng để nói mô hình đề xuất tốt hơn baseline. Accuracy cao chủ yếu do lớp Normal chiếm đa số: đoán toàn bộ là Normal đã đạt 0,933. Cả hai mô hình bỏ sót hơn một nửa số ảnh AMD ở ngưỡng 0,5.

Ablation trung bình ba seed: [`results/ablation_mean_std.csv`](results/ablation_mean_std.csv).

## Dữ liệu

ODIR-5K là bộ ảnh đáy mắt của 5.000 bệnh nhân với 8 nhóm nhãn. Notebook tải dữ liệu tự động, theo thứ tự ưu tiên:

1. Hugging Face: <https://huggingface.co/datasets/bumbledeep/odir>
2. Kaggle (Larxel): <https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k>

Lần chạy đã nộp dùng nguồn Hugging Face (ghi trong `results/run_config.json`): 3.139 ảnh của 1.985 bệnh nhân, gồm 266 ảnh AMD và 2.873 ảnh Normal. Repo không chứa bộ dữ liệu. Chi tiết và giới hạn của dữ liệu: [`docs/datasheet_odir5k.md`](docs/datasheet_odir5k.md).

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
│   ├── AMD_ODIR5K_ResNet18_CBAM_FocalLoss_Thuc_nghiem.ipynb   Notebook đã chạy, kèm output
│   └── ve_hinh_bao_cao.py        Vẽ hình cho báo cáo và slide từ results/
├── results/                      File kết quả của lần chạy ngày 24/12/2026
│   └── hinh_bao_cao/
├── report/
│   ├── 176336_Report_N13_20233811_v3.docx
│   ├── ma_tran_y_van.md          Ma trận 14 công trình liên quan, kèm DOI và mức đọc
│   ├── bao_cao_m1.md             Kế hoạch mốc M1
│   └── kiem_tra_lan_2.md         Bài kiểm tra lần 2, nguyên bản nộp ngày 09/11/2026
├── slides/
│   └── 176336_Slide_N13_20233811_v3.pptx
└── docs/
    ├── datasheet_odir5k.md
    ├── phu_luc_tripod_probast.md
    ├── xac_minh_trich_dan.md
    └── ai_disclosure_log.md
```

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

Vẽ lại hình của báo cáo: `python src/ve_hinh_bao_cao.py`.

Các file kết quả chính (thư mục `results/`, chép từ `amd_odir5k_outputs/` của lần chạy):

| File | Nội dung |
|---|---|
| `run_config.json` | Nguồn dữ liệu, cấu hình, phiên bản thư viện, GPU, ma trận nhầm lẫn |
| `split_summary.csv`, `split_assignments.csv` | Kích thước và danh sách phân tập |
| `test_metrics_ci95.csv` | Kết quả chính kèm khoảng tin cậy 95% |
| `difference_proposed_minus_baseline.csv` | Chênh lệch đề xuất − baseline kèm khoảng tin cậy |
| `ablation_mean_std.csv` | Trung bình ± độ lệch chuẩn trên ba seed |
| `test_probabilities.csv` | Xác suất dự đoán từng ảnh, đủ để tính lại mọi độ đo |
| `training_history.csv` | Loss và độ đo validation theo từng epoch |
| `*.png` | Đường huấn luyện, ROC, PR, hiệu chuẩn, ma trận nhầm lẫn, Grad-CAM |

## Giới hạn

Mô hình chỉ phục vụ học tập, không dùng để chẩn đoán. Bài toán không phân biệt giai đoạn AMD, đã loại các bệnh mắt khác và chưa kiểm định trên dữ liệu ngoài.
