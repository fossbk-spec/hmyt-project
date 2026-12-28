"""
Milestone 3 – Main Execution Runner
===================================
Thực thi toàn bộ quy trình Milestone 3:
1. Nạp tập Train & Val (Khóa tập Test).
2. Khởi tạo Experiment Tracker (TensorBoard).
3. Chạy 4 Thí nghiệm Bóc tách (Ablation Studies).
4. Đánh giá Mô hình Đề xuất (LightGBM, XGBoost, Voting Ensemble).
5. Trực quan hóa kết quả (Ablation bars, Confusion Matrices, ROC/PR Curves).
6. Xuất báo cáo số liệu JSON, CSV và sao chép ảnh vào artifact directory.
"""

import os
import sys
import json
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, precision_recall_curve, auc
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from src.m2_feature_selection import FEATURE_BLOCKS, TARGET_COL
from src.m3_tracking import ExperimentTracker
from src.m3_ablation import (
    run_ablation_imputation, run_ablation_modalities,
    run_ablation_indicators, run_ablation_imbalance,
    run_proposed_benchmark, CLASSES
)

RESULTS_DIR = "artifacts/milestone3_results"
PLOTS_DIR   = "artifacts/milestone3_results/plots"
LOGS_DIR    = "artifacts/tensorboard_logs"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

print("="*75)
print("🚀 BẮT ĐẦU MILESTONE 3: MÔ HÌNH ĐỀ XUẤT & ABLATION + TRACKING TENSORBOARD")
print("="*75)

# 1. Load Data
df_train = pd.read_csv("artifacts/train.csv")
df_val   = pd.read_csv("artifacts/val.csv")
print(f"✓ Nạp tập Train ({len(df_train)} dòng) và Val ({len(df_val)} dòng). Tập Test KHÓA KÍN.")

# Thêm Protocol Indicators
protocol_vars = ["Composite_Language", "Composite_Visuospatial"]
for col in protocol_vars:
    if col in df_train.columns:
        df_train[f"{col}_missing_indicator"] = df_train[col].isna().astype(int)
        df_val[f"{col}_missing_indicator"]   = df_val[col].isna().astype(int)

num_cols = (
    ["Age", "Education"] +
    FEATURE_BLOCKS["cognitive"] +
    [f"{col}_missing_indicator" for col in protocol_vars] +
    FEATURE_BLOCKS["mri"] +
    FEATURE_BLOCKS["genetics"]
)
# Lọc các cột có trong dữ liệu
num_cols = [c for c in num_cols if c in df_train.columns]
cat_cols = [c for c in ["Sex", "Ethnicity", "Race"] if c in df_train.columns]

print(f"✓ Bộ đặc trưng: {len(num_cols)} số (bao gồm 2 indicator), {len(cat_cols)} phân loại.")

# 2. Khởi tạo Tracker
tracker = ExperimentTracker(log_dir=LOGS_DIR, exp_name="m3_runs")

# 3. Chạy 4 Ablation Studies
print("\n" + "#"*75)
print("PHẦN 1: CÁC THÍ NGHIỆM BÓC TÁCH (ABLATION STUDIES)")
print("#"*75)

df_abl1 = run_ablation_imputation(df_train, df_val, num_cols, cat_cols, tracker=tracker)
df_abl2 = run_ablation_modalities(df_train, df_val, tracker=tracker)
df_abl3 = run_ablation_indicators(df_train, df_val, num_cols, cat_cols, tracker=tracker)
df_abl4 = run_ablation_imbalance(df_train, df_val, num_cols, cat_cols, tracker=tracker)

# 4. Chạy Proposed Benchmark
print("\n" + "#"*75)
print("PHẦN 2: ĐÁNH GIÁ MÔ HÌNH ĐỀ XUẤT (PROPOSED CLASSIFIERS)")
print("#"*75)

df_bench, fitted_models = run_proposed_benchmark(df_train, df_val, num_cols, cat_cols, tracker=tracker)

# 5. Lưu toàn bộ kết quả CSV & JSON
df_abl1.to_csv(os.path.join(RESULTS_DIR, "ablation_1_imputation.csv"), index=False)
df_abl2.to_csv(os.path.join(RESULTS_DIR, "ablation_2_modalities.csv"), index=False)
df_abl3.to_csv(os.path.join(RESULTS_DIR, "ablation_3_indicators.csv"), index=False)
df_abl4.to_csv(os.path.join(RESULTS_DIR, "ablation_4_imbalance.csv"), index=False)
df_bench.to_csv(os.path.join(RESULTS_DIR, "proposed_benchmark.csv"), index=False)

summary_json = {
    "ablation_1_imputation": df_abl1.to_dict(orient="records"),
    "ablation_2_modalities": df_abl2.to_dict(orient="records"),
    "ablation_3_indicators": df_abl3.to_dict(orient="records"),
    "ablation_4_imbalance": df_abl4.to_dict(orient="records"),
    "proposed_benchmark": df_bench.to_dict(orient="records")
}
with open(os.path.join(RESULTS_DIR, "m3_metrics_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary_json, f, indent=2, ensure_ascii=False)

# 6. Đóng Tracker
tracker_summary_path = tracker.close()

# 7. Trực quan hóa đồ thị
print("\n" + "#"*75)
print("PHẦN 3: VẼ VÀ XUẤT ĐỒ THỊ TRỰC QUAN")
print("#"*75)

# Đồ thị 1: Ablation 1 - Imputation
fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(df_abl1))
w = 0.25
ax.bar(x - w, df_abl1["Macro_F1"], w, label="Macro F1", color="#3498db")
ax.bar(x, df_abl1["ROC_AUC_OvR"], w, label="ROC-AUC (OvR)", color="#2ecc71")
ax.bar(x + w, df_abl1["AD_Sensitivity"], w, label="Độ nhạy AD", color="#e67e22")
ax.set_xticks(x)
ax.set_xticklabels(df_abl1["Strategy"].str.upper(), fontweight="bold")
ax.set_ylim(0, 1.1)
ax.set_title("Ablation 1: So sánh Hiệu quả các Phương pháp Xử lý Dữ liệu Khuyết", fontsize=11, fontweight="bold")
ax.set_ylabel("Điểm số")
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.legend(loc="lower right")
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h),
                    ha="center", va="bottom", xytext=(0, 2), textcoords="offset points", fontsize=8)
plt.tight_layout()
p1 = os.path.join(PLOTS_DIR, "m3_ablation_imputation.png")
plt.savefig(p1, dpi=150)
plt.close()

# Đồ thị 2: Ablation 2 - Modalities
fig, ax = plt.subplots(figsize=(9, 4.8))
x = np.arange(len(df_abl2))
w = 0.25
ax.bar(x - w, df_abl2["Macro_F1"], w, label="Macro F1", color="#9b59b6")
ax.bar(x, df_abl2["ROC_AUC_OvR"], w, label="ROC-AUC (OvR)", color="#1abc9c")
ax.bar(x + w, df_abl2["AD_Sensitivity"], w, label="Độ nhạy AD", color="#e74c3c")
ax.set_xticks(x)
ax.set_xticklabels(df_abl2["Configuration"], fontweight="bold", rotation=10)
ax.set_ylim(0, 1.1)
ax.set_title("Ablation 2: Đóng góp của từng Khối Đặc trưng Đa phương thức (Multimodal)", fontsize=11, fontweight="bold")
ax.set_ylabel("Điểm số")
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.legend(loc="lower right")
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h),
                    ha="center", va="bottom", xytext=(0, 2), textcoords="offset points", fontsize=8)
plt.tight_layout()
p2 = os.path.join(PLOTS_DIR, "m3_ablation_modalities.png")
plt.savefig(p2, dpi=150)
plt.close()

# Đồ thị 3: Proposed Classifiers Benchmark
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(df_bench))
w = 0.22
ax.bar(x - 1.5*w, df_bench["Macro_F1"], w, label="Macro F1", color="#2980b9")
ax.bar(x - 0.5*w, df_bench["Balanced_Acc"], w, label="Balanced Acc", color="#27ae60")
ax.bar(x + 0.5*w, df_bench["ROC_AUC_OvR"], w, label="ROC-AUC (OvR)", color="#f39c12")
ax.bar(x + 1.5*w, df_bench["AD_Sensitivity"], w, label="Độ nhạy AD", color="#d35400")
ax.set_xticks(x)
ax.set_xticklabels(df_bench["Model"].str.upper(), fontweight="bold")
ax.set_ylim(0, 1.15)
ax.set_title("Benchmark Các Mô hình Phân loại Đề xuất trên Tập Validation", fontsize=12, fontweight="bold")
ax.set_ylabel("Điểm số")
ax.grid(axis="y", linestyle="--", alpha=0.6)
ax.legend(loc="upper left", ncol=4)
for p in ax.patches:
    h = p.get_height()
    if h > 0:
        ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h),
                    ha="center", va="bottom", xytext=(0, 2), textcoords="offset points", fontsize=8)
plt.tight_layout()
p3 = os.path.join(PLOTS_DIR, "m3_proposed_benchmark.png")
plt.savefig(p3, dpi=150)
plt.close()

# Đồ thị 4: Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
models_to_show = ["randomforest", "lightgbm", "ensemble"]
for ax, m_name in zip(axes, models_to_show):
    y_p = fitted_models[m_name]["y_pred"]
    ConfusionMatrixDisplay.from_predictions(df_val[TARGET_COL], y_p, labels=CLASSES, ax=ax, cmap="Blues", colorbar=False)
    f1 = fitted_models[m_name]["metrics"]["macro_f1"]
    auc_val = fitted_models[m_name]["metrics"]["roc_auc_ovr"]
    ax.set_title(f"{m_name.upper()}\n(Macro F1: {f1:.4f} | AUC: {auc_val:.4f})", fontsize=10, fontweight="bold")
plt.tight_layout()
p4 = os.path.join(PLOTS_DIR, "m3_confusion_matrices.png")
plt.savefig(p4, dpi=150)
plt.close()

# Đồ thị 5: ROC & PR Curves for Best Model (Ensemble / LightGBM)
best_model_name = "ensemble"
best_prob = fitted_models[best_model_name]["y_prob"]
pipe_cls  = fitted_models[best_model_name]["pipeline"].classes_
col_order = [list(pipe_cls).index(c) for c in CLASSES]
probs_ordered = best_prob[:, col_order]
y_bin = label_binarize(df_val[TARGET_COL], classes=CLASSES)

fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
colors = ["#2ecc71", "#f39c12", "#e74c3c"]
for i, cls in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(y_bin[:, i], probs_ordered[:, i])
    roc_auc = auc(fpr, tpr)
    ax_roc.plot(fpr, tpr, color=colors[i], lw=2, label=f"{cls} (AUC = {roc_auc:.3f})")
    
    prec, rec, _ = precision_recall_curve(y_bin[:, i], probs_ordered[:, i])
    pr_auc = auc(rec, prec)
    ax_pr.plot(rec, prec, color=colors[i], lw=2, label=f"{cls} (PR-AUC = {pr_auc:.3f})")

ax_roc.plot([0, 1], [0, 1], "k--", lw=1)
ax_roc.set_title(f"ROC Curves (OvR) - {best_model_name.upper()}", fontsize=11, fontweight="bold")
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.legend(loc="lower right")
ax_roc.grid(True, alpha=0.3)

ax_pr.set_title(f"Precision-Recall Curves - {best_model_name.upper()}", fontsize=11, fontweight="bold")
ax_pr.set_xlabel("Recall (Độ nhạy)")
ax_pr.set_ylabel("Precision (Độ chuẩn xác)")
ax_pr.legend(loc="lower left")
ax_pr.grid(True, alpha=0.3)

plt.tight_layout()
p5 = os.path.join(PLOTS_DIR, "m3_roc_pr_curves.png")
plt.savefig(p5, dpi=150)
plt.close()

print("\n" + "="*75)
print("✅ HOÀN THÀNH TOÀN BỘ QUY TRÌNH MILESTONE 3!")
print(f"  Kết quả số liệu: {RESULTS_DIR}")
print(f"  Biểu đồ hình ảnh: {PLOTS_DIR}")
print(f"  TensorBoard logs: {LOGS_DIR}")
print("="*75)
