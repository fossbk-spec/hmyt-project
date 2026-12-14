"""
Milestone 2 – Runner
====================
Chạy toàn bộ Milestone 2: Steps 1-5 theo thứ tự.
"""
import os, sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

print("=" * 70)
print("MILESTONE 2 – ADNI Data Processing & Baseline")
print("=" * 70)

# Step 1: Feature Selection
print("\n[STEP 1/5] Feature Audit & Selection")
from src.m2_feature_selection import load_and_prep, get_feature_subsets, DATA_PATH
df = load_and_prep(DATA_PATH)
X_main, X_leak, y, rids = get_feature_subsets(df)

# Step 2: Patient-level Split
print("\n[STEP 2/5] Patient-level Stratified Split")
from src.m2_split import patient_level_split, assert_no_rid_overlap, print_split_table, save_split, SPLIT_ARTIFACT
split_dict = patient_level_split(df)
assert_no_rid_overlap(df, split_dict)
print_split_table(df, split_dict)
save_split(split_dict)

import pandas as pd
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
df.iloc[split_dict["train"]].reset_index(drop=True).to_csv(os.path.join(ARTIFACTS_DIR, "train.csv"), index=False)
df.iloc[split_dict["val"]  ].reset_index(drop=True).to_csv(os.path.join(ARTIFACTS_DIR, "val.csv"),   index=False)
df.iloc[split_dict["test"] ].reset_index(drop=True).to_csv(os.path.join(ARTIFACTS_DIR, "test.csv"),  index=False)

# Step 3: Pipeline smoke-test
print("\n[STEP 3/5] Pipeline Cô lập (Anti-leakage) – Smoke Test")
from src.m2_pipeline import make_lr_pipeline, make_rf_pipeline, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from src.m2_feature_selection import ALL_FEATURES, TARGET_COL
avail_num = [c for c in NUMERIC_FEATURES if c in df.columns]
avail_cat = [c for c in CATEGORICAL_FEATURES if c in df.columns]
df_train = df.iloc[split_dict["train"]]
df_val   = df.iloc[split_dict["val"]]
pipe_demo = make_lr_pipeline(imputer_strategy="mean", numeric_feats=avail_num, cat_feats=avail_cat)
pipe_demo.fit(df_train[avail_num + avail_cat], df_train[TARGET_COL])
print(f"✓ Pipeline fit OK. Predict Val sample: {pipe_demo.predict(df_val[avail_num + avail_cat].iloc[:3]).tolist()}")
print("Pipeline structure:\n", pipe_demo)

# Step 4: Imputation Comparison
print("\n[STEP 4/5] Imputation Comparison (Mean / KNN / MICE)")
from src.m2_imputation_comparison import run_imputation_comparison, add_protocol_indicators
df_with_indicators = add_protocol_indicators(df)
imputation_results = run_imputation_comparison(df_with_indicators, split_dict)

# Step 5: Baseline Models
print("\n[STEP 5/5] Baseline Models (LR + RF, 2 configs)")
from src.m2_baseline import run_baseline, print_comparison_table
all_results = run_baseline(df_with_indicators, split_dict)
print_comparison_table(all_results)

print("\n" + "=" * 70)
print("✅ MILESTONE 2 HOÀN THÀNH")
print("  artifacts/split_indices.json  → dùng lại trong M3")
print("  artifacts/train|val|test.csv  → dùng trong M3/M4")
print("  artifacts/imputation_comparison.csv")
print("  artifacts/baseline_results/metrics_summary.json")
print("  artifacts/baseline_results/plots/")
print("=" * 70)
