"""
Milestone 4 – Main Execution Runner
===================================
Thực thi toàn bộ quy trình Milestone 4:
1. Nạp tập Train (2,439), Val (523) và CHÍNH THỨC MỞ KHÓA tập Test (523 bệnh nhân).
2. Huấn luyện 5 mô hình (LR, RF, LightGBM, XGBoost, Voting Ensemble) trên Train.
3. Đánh giá đa độ đo y tế trên Test và kiểm chứng Overfitting với Val.
4. Ước lượng khoảng tin cậy 95% Bootstrap CI (1,000 lần lặp).
5. Phân tích khả năng giải thích XAI với SHAP (TreeSHAP):
   - Global Feature Importance
   - Phân tích Beeswarm phân tầng theo 3 bệnh cảnh lâm sàng (AD, CN, MCI)
   - Phân tích tương tác đặc trưng (Dependence Plot)
   - 4 Ca bệnh lâm sàng chuyên sâu với đồ thị Waterfall
6. Xuất toàn bộ biểu đồ chất lượng cao và bảng tổng hợp số liệu.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from src.m2_feature_selection import FEATURE_BLOCKS, TARGET_COL, ID_COL
from src.m4_evaluation import (
    evaluate_models_on_test_set,
    run_shap_analysis,
    generate_evaluation_plots,
    CLASSES
)

OUT_DIR   = "artifacts/milestone4_results"
PLOTS_DIR = "artifacts/milestone4_results/plots"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

print("="*85)
print("🚀 BẮT ĐẦU MILESTONE 4: ĐÁNH GIÁ TẬP TEST ĐỘC LẬP, 95% BOOTSTRAP CI & SHAP XAI")
print("="*85)

# 1. Nạp dữ liệu
df_train = pd.read_csv("artifacts/train.csv")
df_val   = pd.read_csv("artifacts/val.csv")
df_test  = pd.read_csv("artifacts/test.csv")

print(f"✓ Tập Train: {len(df_train)} bệnh nhân")
print(f"✓ Tập Val  : {len(df_val)} bệnh nhân")
print(f"✓ Tập Test : {len(df_test)} bệnh nhân (CHÍNH THỨC MỞ KHÓA CHO ĐÁNH GIÁ CUỐI CÙNG)")

# Kiểm tra phân phối nhãn tập Test
vc_test = df_test[TARGET_COL].value_counts()
print(f"  Phân phối nhãn Test: CN={vc_test.get('CN',0)}, MCI={vc_test.get('MCI',0)}, AD={vc_test.get('AD',0)}")

# Thêm Protocol Indicators tương thích Milestone 3
protocol_vars = ["Composite_Language", "Composite_Visuospatial"]
for col in protocol_vars:
    if col in df_train.columns:
        df_train[f"{col}_missing_indicator"] = df_train[col].isna().astype(int)
        df_val[f"{col}_missing_indicator"]   = df_val[col].isna().astype(int)
        df_test[f"{col}_missing_indicator"]  = df_test[col].isna().astype(int)

num_cols = (
    ["Age", "Education"] +
    FEATURE_BLOCKS["cognitive"] +
    [f"{col}_missing_indicator" for col in protocol_vars] +
    FEATURE_BLOCKS["mri"] +
    FEATURE_BLOCKS["genetics"]
)
num_cols = [c for c in num_cols if c in df_train.columns]
cat_cols = [c for c in ["Sex", "Ethnicity", "Race"] if c in df_train.columns]
all_features = num_cols + cat_cols

print(f"✓ Số lượng đặc trưng sử dụng: {len(num_cols)} số, {len(cat_cols)} phân loại. Tổng cộng: {len(all_features)}")

# 2. Đánh giá 5 mô hình trên tập Test & Bootstrap CI 1,000 lần
df_val_res, df_test_res, df_ci, fitted_pipes, test_preds = evaluate_models_on_test_set(
    train_df=df_train,
    val_df=df_val,
    test_df=df_test,
    num_cols=num_cols,
    cat_cols=cat_cols,
    out_dir=OUT_DIR
)

# In bảng so sánh tóm tắt trên Test Set
print("\n" + "="*85)
print("📊 BẢNG TỔNG HỢP KẾT QUẢ ĐÁNH GIÁ TRÊN TẬP TEST (ĐỘC LẬP)")
print("="*85)
summary_cols = ["Model", "macro_f1", "balanced_accuracy", "roc_auc_ovr", "brier_score", "sensitivity_AD", "sensitivity_MCI", "sensitivity_CN"]
print(df_test_res[summary_cols].to_string(index=False))

# 3. Phân tích Khả năng giải thích SHAP XAI trên mô hình tốt nhất (LightGBM)
print("\n" + "="*85)
print("🔍 TRIỂN KHAI PHÂN TÍCH SHAP EXPLAINABLE AI (TREE-SHAP)")
print("="*85)
best_model_name = "lightgbm"
best_pipeline = fitted_pipes[best_model_name]

shap_importance_df, case_metadata = run_shap_analysis(
    pipeline=best_pipeline,
    train_df=df_train,
    test_df=df_test,
    num_cols=num_cols,
    cat_cols=cat_cols,
    out_dir=OUT_DIR
)

# 4. Sinh toàn bộ các biểu đồ trực quan hóa
print("\n" + "="*85)
print("📈 XUẤT CÁC BIỂU ĐỒ BÁO CÁO CHUẨN MỰC (PLOTS)")
print("="*85)
generate_evaluation_plots(
    y_test=df_test[TARGET_COL],
    df_val_res=df_val_res,
    df_test_res=df_test_res,
    df_ci=df_ci,
    test_predictions=test_preds,
    out_dir=OUT_DIR
)

# 5. Lưu summary JSON hoàn chỉnh
m4_summary = {
    "test_set_size": len(df_test),
    "test_label_distribution": vc_test.to_dict(),
    "test_results": df_test_res.to_dict(orient="records"),
    "val_results": df_val_res.to_dict(orient="records"),
    "top_5_shap_features": shap_importance_df.head(5).to_dict(orient="records"),
    "clinical_cases": case_metadata
}

with open(os.path.join(OUT_DIR, "milestone4_summary.json"), "w", encoding="utf-8") as f:
    json.dump(m4_summary, f, indent=2, ensure_ascii=False)

print("\n" + "="*85)
print("✅ HOÀN THÀNH TOÀN BỘ QUY TRÌNH MILESTONE 4!")
print(f"  Thư mục kết quả: {OUT_DIR}")
print(f"  Thư mục hình ảnh: {PLOTS_DIR}")
print("="*85)
