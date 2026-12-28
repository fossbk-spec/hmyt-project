# Final comparison: ResNet18 và Logistic Regression

## 1. Logistic Regression

`logistic_baseline.csv` ghi một mô hình `p_square_handcrafted_logistic_regression`. AUC 95% CI là bootstrap phân tầng theo nhãn, 2.000 lần (seed 20261210); Brier được lưu, nhưng không có cột ECE hoặc prediction theo từng ảnh nên ECE là N/A.

- AUC/Brier: validation `0.7206 / 0.1686`; ThyroidXL test `0.7316 / 0.2415`; TN5000 primary `0.7644 / 0.4198`.
- CI: validation `[0.6939, 0.7474]`; ThyroidXL test `[0.7115, 0.7521]`; TN5000 `[0.7313, 0.7971]`.
- Đầu vào 12 đặc trưng: mean, std, skewness, entropy, percentile 10/50/90; GLCM contrast/homogeneity/energy/correlation; tỷ lệ diện tích bbox ROI trên crop. Thống kê ảnh/GLCM được trích từ vùng grayscale của square context crop sau khi bỏ phần padding, không chỉ từ pixel bên trong bbox ROI.
- Dùng `StandardScaler` + LogisticRegression (`lbfgs`, max_iter=3000); chọn C trong `{0.001, 0.01, 0.1, 1, 10, 100}` bằng 5-fold `StratifiedGroupKFold`, nhóm `patient_id`, chỉ trên ThyroidXL train; C được chọn là `0.1`, CV mean AUC `0.7501`. Không chọn threshold; đánh giá dùng xác suất.

Đây là baseline hợp lệ về quy trình chọn C (không dùng validation/test/TN5000 để tune). So sánh không hoàn toàn apples-to-apples: Logistic dùng `p_square`, không augmentation; ResNet18 dùng `p_base + C7_all`. Cỡ split khớp (validation 1.906, internal test 2.094, TN5000 999), nhưng CSV Logistic chỉ có metric tổng hợp nên không xác minh được sample ID ghép cặp với ResNet hoặc làm kiểm định chênh lệch AUC có ghép cặp.

## 2. Đối chiếu calibration

`calibration_per_run.csv` có một dòng/seed, còn `calibration_config_mean.csv` lấy trung bình metric của 5 seed. Với `p_base/C7_all`, TN5000, các giá trị mean-per-run là Brier `0.2563`, ECE `0.2456` (các cột `brier_mean`, `ece_10_equal_width_mean`).

`calibration_metrics_ensemble.csv` dùng trung bình xác suất theo ảnh của 5 seed (`seed_or_ensemble=ensemble_mean_score`), rồi tính metric một lần: Brier `0.2198`, ECE `0.2269` (cột `brier_score`, `ece_10_equal_width`). Cả hai bộ dùng Brier và ECE 10-bin equal-width; chênh lệch là do “trung bình metric từng seed” khác “metric trên xác suất ensemble” — ECE và Brier không tuyến tính theo phép lấy trung bình xác suất.

Nguồn chính cho bảng dưới là metric ensemble để đi cùng ensemble AUC. Phase5 đã có calibration ensemble cho validation/TN5000. Phase5 không có ThyroidXL test ensemble calibration; giá trị test dưới đây được tính chỉ từ 5 prediction CSV đã lưu, lấy trung bình xác suất sau khi xác nhận sample ID/label trùng giữa seed. Cách tính tái tạo chính xác Brier/ECE Phase5 trên validation và TN5000 (chênh lệch 0); không ghi thêm artifact.

## 3. Bảng kết quả cuối

ResNet18 là pipeline `p_base + C7_all`, chọn bằng validation. Trong cột AUC, “seed mean ± SD” là mean của 5 AUC seed; “ensemble” là AUC trên xác suất trung bình 5 seed. CI chỉ áp dụng cho ensemble; Brier/ECE cũng là ensemble. Logistic là một mô hình duy nhất.

| Model | Dataset | AUC | 95% CI | Brier | ECE (10 bin) |
|---|---|---:|---|---:|---:|
| ResNet18 `p_base+C7_all` | Validation | seed mean `0.9272 ± 0.0015`; ensemble `0.9391` | ensemble bootstrap `[0.9260, 0.9511]` | `0.0840` | `0.0501` |
| Logistic Regression | Validation | `0.7206` | bootstrap `[0.6939, 0.7474]` | `0.1686` | N/A |
| ResNet18 `p_base+C7_all` | Internal test (ThyroidXL) | seed mean `0.9307 ± 0.0034`; ensemble `0.9451` | ensemble bootstrap `[0.9357, 0.9536]` | `0.0995` | `0.0573` |
| Logistic Regression | Internal test (ThyroidXL) | `0.7316` | bootstrap `[0.7115, 0.7521]` | `0.2415` | N/A |
| ResNet18 `p_base+C7_all` | External test (TN5000 primary) | seed mean `0.8121 ± 0.0201`; ensemble `0.8348` | ensemble bootstrap `[0.8062, 0.8622]` | `0.2198` | `0.2269` |
| Logistic Regression | External test (TN5000 primary) | `0.7644` | bootstrap `[0.7313, 0.7971]` | `0.4198` | N/A |

## 4. Nhận xét

Mô tả theo artifacts hiện có, ResNet18 có AUC ensemble cao hơn Logistic ở cả ba split; chênh lệch TN5000 là `0.0704` AUC, và Brier thấp hơn (`0.2198` so với `0.4198`). Đây là đánh giá hậu nghiệm trên TN5000, không phải lựa chọn pipeline. Không kết luận ý nghĩa thống kê từ CI riêng lẻ: chưa có Logistic per-image predictions để tính CI của chênh lệch AUC có ghép cặp.

## 5. Giới hạn và nguồn truy vết

- Logistic: [logistic_baseline.csv](D:/thyroidxl_research/analysis_seed/results_A/logistic_baseline.csv), cột `auc`, `auc_bootstrap_ci95_low/high`, `brier_score`, `selected_C`, `train_group_cv_best_mean_auc`, `feature_names`, `preprocessing`; logic trích đặc trưng/CV trong [run_logistic_baseline.py](D:/thyroidxl_research/analysis_seed/results_A/run_logistic_baseline.py). Hai file này hiện ở working copy, chưa được commit vào branch A3.
- ResNet AUC/CI: [selected_pipeline_metrics.csv](./selected_pipeline_metrics.csv), lọc `selection=selected_by_validation`, `profile=p_base`, `condition=C7_all`; seed rows dùng `seed_auc`, `seed_auc_mean`, `seed_auc_sd_sample`; ensemble row dùng `ensemble_auc`, `ensemble_bootstrap_ci95_low/high`.
- Calibration seed-level: [calibration_per_run.csv](./calibration_per_run.csv) (`brier_score`, `ece_10_equal_width`) và [calibration_config_mean.csv](./calibration_config_mean.csv) (`brier_mean`, `ece_10_equal_width_mean`). Calibration ensemble validation/TN: [calibration_metrics_ensemble.csv](D:/thyroidxl_research/analysis_seed/results_phase5/calibration_metrics_ensemble.csv), dòng `p_base/C7_all`, `seed_or_ensemble=ensemble_mean_score`.
- ResNet test ensemble calibration được tính từ `summary_metrics.json` → `internal_test_predictions_path` của seed 3, 4, 5, 42, 123; prediction CSV có `sample_id`, `label`, `probability`. Validation/TN ensemble cross-check dùng cùng các path `validation_prediction_path` / `external_tn5000_primary_predictions_path`.
- Hạn chế báo cáo: khác preprocessing/augmentation giữa hai model; không có ECE/prediction theo ảnh cho Logistic; không có kiểm định paired giữa model; ECE phụ thuộc quy ước chia bin. DeLong CI không có trong artifact ResNet (`delong_status` báo không có implementation).
