from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

try:
    from lightgbm import LGBMClassifier
except ImportError as e:
    raise ImportError(
        "\nChưa cài thư viện lightgbm.\n"
        "Hãy chạy lệnh:\n"
        "    python -m pip install lightgbm\n"
        "sau đó chạy lại file 06_train_lightgbm.py\n"
    ) from e


# ============================================================
# CONFIG
# ============================================================

RANDOM_STATE = 42

DATA_FILE = Path(
    r"D:\MIMIC_IV_3_1\processed\hf_model_dataset_final.csv.gz"
)

RESULT_DIR = Path(
    r"D:\MIMIC_IV_3_1\results"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("[1/8] Loading final pre-model dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Admissions: {len(df):,}")
print(f"Patients:   {df['subject_id'].nunique():,}")
print(f"Positive:   {df['readmit_30d'].sum():,}")
print(f"Rate:       {df['readmit_30d'].mean() * 100:.2f}%")


# ============================================================
# 2. PATIENT-LEVEL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\n[2/8] Creating Train / Validation / Test sets...")

# cv_fold đã được tạo bằng StratifiedGroupKFold theo subject_id
# Fold 0       -> Test
# Fold 1       -> Validation
# Fold 2,3,4   -> Train

train_df = df[df["cv_fold"].isin([2, 3, 4])].copy()
val_df   = df[df["cv_fold"] == 1].copy()
test_df  = df[df["cv_fold"] == 0].copy()

print(f"Train:      {len(train_df):,} admissions")
print(f"Validation: {len(val_df):,} admissions")
print(f"Test:       {len(test_df):,} admissions")


# ============================================================
# 3. ZERO-LEAKAGE ASSERTIONS
# ============================================================

print("\n[3/8] Checking patient overlap...")

train_ids = set(train_df["subject_id"])
val_ids   = set(val_df["subject_id"])
test_ids  = set(test_df["subject_id"])

assert train_ids.isdisjoint(val_ids), \
    "DATA LEAKAGE: Train và Validation có bệnh nhân trùng!"

assert train_ids.isdisjoint(test_ids), \
    "DATA LEAKAGE: Train và Test có bệnh nhân trùng!"

assert val_ids.isdisjoint(test_ids), \
    "DATA LEAKAGE: Validation và Test có bệnh nhân trùng!"

print("[PASSED] Train ∩ Validation = empty")
print("[PASSED] Train ∩ Test       = empty")
print("[PASSED] Validation ∩ Test  = empty")


# ============================================================
# 4. FEATURE SELECTION
# ============================================================

print("\n[4/8] Preparing model features...")

TARGET = "readmit_30d"

NON_FEATURE_COLS = [
    "subject_id",
    "hadm_id",
    "admittime",
    "dischtime",
    "readmit_30d",
    "cv_fold",
]

HIGH_MISSING_COLS = [
    "egfr_last",
    "sbp_last",
    "dbp_last",
    "bmi_last",
    "weight_kg_last",
]

drop_cols = [
    c for c in NON_FEATURE_COLS + HIGH_MISSING_COLS
    if c in df.columns
]

feature_cols = [
    c for c in df.columns
    if c not in drop_cols
]

print(f"Total columns in dataset: {df.shape[1]}")
print(f"Columns excluded:         {len(drop_cols)}")
print(f"Predictors used:          {len(feature_cols)}")

X_train = train_df[feature_cols].copy()
y_train = train_df[TARGET].astype(int).copy()

X_val = val_df[feature_cols].copy()
y_val = val_df[TARGET].astype(int).copy()

X_test = test_df[feature_cols].copy()
y_test = test_df[TARGET].astype(int).copy()

print("\nShapes before preprocessing:")
print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)

assert "subject_id" not in X_train.columns
assert "hadm_id" not in X_train.columns
assert "readmit_30d" not in X_train.columns
assert "cv_fold" not in X_train.columns

print("[PASSED] ID / target / fold columns are excluded from predictors.")


# ============================================================
# 5. PREPROCESSING
# Fit ONLY on Train
# ============================================================

print("\n[5/8] Building preprocessing pipeline...")

categorical_cols = [
    "gender",
    "admission_type",
    "insurance",
    "race",
    "marital_status",
    "admission_location",
    "discharge_location",
]

structural_cols = [
    "days_since_last_discharge",
]

numeric_cols = [
    c for c in feature_cols
    if c not in categorical_cols + structural_cols
]

assert (
    len(categorical_cols) + len(structural_cols) + len(numeric_cols)
    == len(feature_cols)
), "ERROR: Feature groups không bao phủ đúng toàn bộ predictors."

print(f"Categorical features: {len(categorical_cols)}")
print(f"Structural features:  {len(structural_cols)}")
print(f"Numeric features:     {len(numeric_cols)}")

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

structural_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_cols),
        ("struct", structural_pipeline, structural_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ]
)

print("\nFitting preprocessing on TRAIN only...")

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed   = preprocessor.transform(X_val)

# Test chỉ được transform để kiểm tra preprocessing.
# KHÔNG dùng để chọn model / threshold.
X_test_processed  = preprocessor.transform(X_test)

print("[PASSED] Preprocessor fitted on Train only.")

print("\nProcessed shapes:")
print("Train:     ", X_train_processed.shape)
print("Validation:", X_val_processed.shape)
print("Test:      ", X_test_processed.shape)

assert X_train_processed.shape[1] == X_val_processed.shape[1]
assert X_train_processed.shape[1] == X_test_processed.shape[1]

print("[PASSED] Train / Validation / Test have identical feature dimensions.")


def count_nan(matrix):
    if hasattr(matrix, "data"):
        return int(np.isnan(matrix.data).sum())
    return int(np.isnan(matrix).sum())


train_nan = count_nan(X_train_processed)
val_nan   = count_nan(X_val_processed)
test_nan  = count_nan(X_test_processed)

assert train_nan == 0
assert val_nan == 0
assert test_nan == 0

print("[PASSED] No missing values remain after preprocessing.")


# ============================================================
# 6. LIGHTGBM BASELINE
# Chưa class weighting, chưa hyperparameter tuning
# ============================================================

print("\n[6/8] Training LightGBM baseline...")

lgbm_model = LGBMClassifier(
    objective="binary",
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=0.0,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbosity=-1,
)

lgbm_model.fit(
    X_train_processed,
    y_train,
)

print("[PASSED] LightGBM training completed.")


# ============================================================
# 7. VALIDATION EVALUATION AT DEFAULT THRESHOLD = 0.50
# ============================================================

print("\n[7/8] Evaluating LightGBM on Validation set...")

val_prob = lgbm_model.predict_proba(X_val_processed)[:, 1]

threshold = 0.50
val_pred = (val_prob >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_val, val_pred).ravel()

sensitivity = recall_score(y_val, val_pred)
specificity = tn / (tn + fp)
precision = precision_score(y_val, val_pred, zero_division=0)
f1 = f1_score(y_val, val_pred)
roc_auc = roc_auc_score(y_val, val_prob)
pr_auc = average_precision_score(y_val, val_prob)

print("\n========================================")
print("LIGHTGBM - VALIDATION RESULTS")
print("========================================")

print(f"Threshold:   {threshold:.2f}")
print(f"Sensitivity: {sensitivity:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"F1-score:    {f1:.4f}")
print(f"ROC-AUC:     {roc_auc:.4f}")
print(f"PR-AUC:      {pr_auc:.4f}")

print("\nConfusion Matrix:")
print(f"TN = {tn:,}")
print(f"FP = {fp:,}")
print(f"FN = {fn:,}")
print(f"TP = {tp:,}")

default_result = pd.DataFrame([{
    "model": "LightGBM",
    "threshold": threshold,
    "sensitivity": sensitivity,
    "specificity": specificity,
    "precision": precision,
    "f1": f1,
    "roc_auc": roc_auc,
    "pr_auc": pr_auc,
    "tn": tn,
    "fp": fp,
    "fn": fn,
    "tp": tp,
}])

default_csv = RESULT_DIR / "lightgbm_validation_default_threshold.csv"
default_result.to_csv(default_csv, index=False)

print(f"\n[SAVED] Default-threshold result: {default_csv}")


# ============================================================
# 8. THRESHOLD ANALYSIS ON VALIDATION
# ============================================================

print("\n[8/8] Threshold analysis on Validation set...")

threshold_rows = []

for th in np.arange(0.05, 0.51, 0.01):
    pred = (val_prob >= th).astype(int)

    tn_th, fp_th, fn_th, tp_th = confusion_matrix(y_val, pred).ravel()

    sensitivity_th = tp_th / (tp_th + fn_th)
    specificity_th = tn_th / (tn_th + fp_th)

    precision_th = (
        tp_th / (tp_th + fp_th)
        if (tp_th + fp_th) > 0
        else 0.0
    )

    if precision_th + sensitivity_th > 0:
        f1_th = (
            2 * precision_th * sensitivity_th
            / (precision_th + sensitivity_th)
        )
    else:
        f1_th = 0.0

    beta = 2.0
    if (beta**2 * precision_th + sensitivity_th) > 0:
        f2_th = (
            (1 + beta**2)
            * precision_th
            * sensitivity_th
            / (beta**2 * precision_th + sensitivity_th)
        )
    else:
        f2_th = 0.0

    threshold_rows.append({
        "threshold": round(float(th), 2),
        "sensitivity": sensitivity_th,
        "specificity": specificity_th,
        "precision": precision_th,
        "f1": f1_th,
        "f2": f2_th,
        "tn": int(tn_th),
        "fp": int(fp_th),
        "fn": int(fn_th),
        "tp": int(tp_th),
    })

threshold_df = pd.DataFrame(threshold_rows)

threshold_csv = RESULT_DIR / "lightgbm_validation_threshold_analysis.csv"
threshold_df.to_csv(threshold_csv, index=False)

print(f"\n[SAVED] Threshold table: {threshold_csv}")


# Candidate 1: Best F1
best_f1 = threshold_df.loc[threshold_df["f1"].idxmax()]

print("\n========================================")
print("CANDIDATE 1 - BEST F1")
print("========================================")
print(f"Threshold:   {best_f1['threshold']:.2f}")
print(f"Sensitivity: {best_f1['sensitivity']:.4f}")
print(f"Specificity: {best_f1['specificity']:.4f}")
print(f"Precision:   {best_f1['precision']:.4f}")
print(f"F1-score:    {best_f1['f1']:.4f}")
print(f"F2-score:    {best_f1['f2']:.4f}")
print(f"FN = {int(best_f1['fn']):,}")
print(f"FP = {int(best_f1['fp']):,}")


# Candidate 2: Best F2
best_f2 = threshold_df.loc[threshold_df["f2"].idxmax()]

print("\n========================================")
print("CANDIDATE 2 - BEST F2 (RECALL-ORIENTED)")
print("========================================")
print(f"Threshold:   {best_f2['threshold']:.2f}")
print(f"Sensitivity: {best_f2['sensitivity']:.4f}")
print(f"Specificity: {best_f2['specificity']:.4f}")
print(f"Precision:   {best_f2['precision']:.4f}")
print(f"F1-score:    {best_f2['f1']:.4f}")
print(f"F2-score:    {best_f2['f2']:.4f}")
print(f"FN = {int(best_f2['fn']):,}")
print(f"FP = {int(best_f2['fp']):,}")


# Candidate 3: Recall >= 0.60, chọn Specificity cao nhất
recall_target = 0.60

candidates_recall = threshold_df[
    threshold_df["sensitivity"] >= recall_target
].copy()

if len(candidates_recall) > 0:
    recall60 = candidates_recall.loc[
        candidates_recall["specificity"].idxmax()
    ]

    print("\n========================================")
    print("CANDIDATE 3 - RECALL >= 0.60")
    print("========================================")
    print(f"Threshold:   {recall60['threshold']:.2f}")
    print(f"Sensitivity: {recall60['sensitivity']:.4f}")
    print(f"Specificity: {recall60['specificity']:.4f}")
    print(f"Precision:   {recall60['precision']:.4f}")
    print(f"F1-score:    {recall60['f1']:.4f}")
    print(f"F2-score:    {recall60['f2']:.4f}")
    print(f"FN = {int(recall60['fn']):,}")
    print(f"FP = {int(recall60['fp']):,}")
else:
    print(
        "\n[INFO] Không có threshold trong khoảng 0.05-0.50 "
        "đạt Sensitivity >= 0.60."
    )


# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

try:
    feature_names = preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": lgbm_model.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False
    )

    importance_csv = RESULT_DIR / "lightgbm_feature_importance.csv"
    importance_df.to_csv(importance_csv, index=False)

    print(f"\n[SAVED] Feature importance: {importance_csv}")

    print("\nTop 20 LightGBM features:")
    print(importance_df.head(20).to_string(index=False))

except Exception as e:
    print(f"\n[WARNING] Không xuất được feature importance: {e}")


print(
    "\n[DONE] LightGBM evaluated on Validation only. "
    "Test remains untouched for final evaluation."
)
