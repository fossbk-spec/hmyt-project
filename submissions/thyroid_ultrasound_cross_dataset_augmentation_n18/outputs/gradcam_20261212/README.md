# Grad-CAM — 10 checkpoint

## Preflight và phương pháp

- Kiến trúc: ResNet18, `backbone.fc` là linear 512→1; logit duy nhất biểu thị lớp malignant. Tất cả 10 checkpoint strict-load thành công và hash khớp summary.
- Target layer dùng chung: `backbone.layer4[-1]` (BasicBlock cuối). Grad-CAM dùng gradient của malignant logit, spatial-average gradient làm trọng số kênh, tổng có trọng số qua activation, ReLU rồi chuẩn hóa max theo ảnh.
- Inference ở `eval()`, không train/fine-tune. Ảnh, nhãn, thứ tự và xác suất được đối chiếu với prediction CSV bằng `run_evaluation_epoch` đúng snapshot; sai khác xác suất lớn nhất trên 20 run/dataset là 0. Ngưỡng phân loại lấy từ `locked_threshold` trong summary, được chọn trên validation.
- ROI ratio = `sum(CAM dương trong bbox gốc) / sum(CAM dương trong context crop sau khi bỏ letterbox padding)`. `outside_ROI_attention_ratio = 1 − ROI_attention_ratio`. “Outside” chỉ tính phần crop mà model nhận, không tính phần ảnh gốc nằm ngoài crop. Nếu tổng CAM bằng 0, ratio để NaN, không bù giá trị.
- CAM 224×224 được bỏ padding, nội suy về kích thước context crop, overlay lên ảnh gốc; bbox vẽ xanh. Thư mục ảnh phân nhóm benign/malignant và correct/incorrect.

## Preprocessing đã xác minh

Mọi profile dùng bbox cộng context 15% mỗi chiều; grayscale BT.601 lặp RGB; resize bilinear giữ tỉ lệ về 224×224, đệm đối xứng; ImageNet normalization.

| Profile | Crop / intensity | High-pass |
|---|---|---|
| `p_base` | chữ nhật/letterbox; none | none |
| `p_square` | square; none | none |
| `p_square_hp20` | square; none | σ=20, scale=73; `[gray, gray, HP]`, `clip(127.5 + 127.5*(I−Gaussian(I,20))/73, 0, 255)` |
| `p_percentile` | chữ nhật/letterbox; P1–P99 theo crop | none |
| `p_nyul` | chữ nhật/letterbox; landmarks đóng băng, fit trên ThyroidXL train | none |

`C0_none`/`C7_all` không làm thay đổi test input: augmentation chỉ được áp dụng trên split train. Nyul landmarks có SHA khớp input metadata; không fit lại trên test/TN5000.

## Checkpoint mapping

| Profile | Augmentation | Seed | Best epoch | Checkpoint (relative to project root) |
|---|---:|---:|---:|---|
| `p_base` | C0_none | 42 | 8 | `outputs/models/baseline_augmentation_comparison_20261203/run1_baseline/p_base_v16_C0_none_seed42/best_model.pt` |
| `p_base` | C7_all | 3 | 15 | `outputs/models/baseline_augmentation_comparison_seed3/run2_baseline_plus_augmentation/p_base_v16_C7_all_seed3/best_model.pt` |
| `p_square` | C0_none | 123 | 6 | `outputs/models/square_gaussian_earlystop_20261208_complete/run1_baseline_no_aug/p_square_v16_C0_none_seed123/best_model.pt` |
| `p_square` | C7_all | 42 | 5 | `outputs/models/square_gaussian_earlystop_20261208_complete/run2_baseline_aug/p_square_v16_C7_all_seed42/best_model.pt` |
| `p_square_hp20` | C0_none | 42 | 6 | `outputs/models/square_gaussian_earlystop_20261208_complete/run3_hp20_no_aug/p_square_hp20_v16_C0_none_seed42/best_model.pt` |
| `p_square_hp20` | C7_all | 4 | 3 | `outputs/models/square_gaussian_earlystop_20261208_complete/run4_hp20_aug/p_square_hp20_v16_C7_all_seed4/best_model.pt` |
| `p_percentile` | C0_none | 7 | 42 | `outputs/models/run3_percentile_seed7/p_percentile_v16_C0_none_seed7/best_model.pt` |
| `p_percentile` | C7_all | 9 | 46 | `outputs/models/run3_5_percentile_aug_seed9/p_percentile_v16_C7_all_seed9/best_model.pt` |
| `p_nyul` | C0_none | 13 | 39 | `outputs/models/run4_nyul_seed13/p_nyul_v16_C0_none_seed13/best_model.pt` |
| `p_nyul` | C7_all | 13 | 39 | `outputs/models/run4_5_nyul_aug_seed13/p_nyul_v16_C7_all_seed13/best_model.pt` |

Source snapshots: p_base `97934ce633febde5314f955fae94ce13783f0ce7`; p_percentile/Nyul `295d74eeb46f017562506bdd097a45bc255a4013`; p_square/HP20 uses the `e4de2aa0ffd0da9100f28d2e7f4f96be58e8da8c` base tree plus all 11 code files copied from the byte-exact SHA-verified run snapshot. See [`source_snapshot_mapping.json`](./source_snapshot_mapping.json).

## Data integrity and outputs

- ThyroidXL Test: 2,094 images. TN5000 primary External Test: 999 images. All source image hashes match the canonical manifests; all ROI boxes are valid. Every model used the same ordered IDs and labels within each dataset.
- Generated 30,930 JPEG overlays. 1,631 CAMs had zero positive mass; their ratios remain undefined and are enumerated in [`processing_issues.csv`](./processing_issues.csv).
- [`per_image_gradcam.csv`](./per_image_gradcam.csv): per-image probability, prediction, correctness, ROI/outside ratios, bbox, and overlay path.
- [`summary_by_config_dataset.csv`](./summary_by_config_dataset.csv): attention summary for each run and dataset. [`cross_dataset_comparison.csv`](./cross_dataset_comparison.csv): ThyroidXL-vs-TN5000 summary.
- [`sample_mapping.csv`](./sample_mapping.csv): ordered IDs and labels. Overlays: [`overlays/`](./overlays/).
- TN5000 was used only as an external diagnostic; no checkpoint or parameter was selected or adjusted from either test set.
