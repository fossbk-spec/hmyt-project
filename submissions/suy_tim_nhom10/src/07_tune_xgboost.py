from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, PredefinedSplit
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

try:
    from xgboost import XGBClassifier
except ImportError as e:
    raise ImportError(
        "\nChưa cài thư viện xgboost.\n"
        "Hãy chạy:\n"
        "    python -m pip install xgboost\n"
        "sau đó chạy lại file 07_tune_xgboost.py\n"
    ) from e

warnings.filterwarnings("ignore", category=UserWarning)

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

N_ITER_SEARCH = 24

# ============================================================
# 1. LOAD DATA
# ============================================================

print("[1/9] Loading final pre-model dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Admissions: {len(df):,}")
print(f"Patients:   {df['subject_id'].nunique():,}")
print(f"Positive:   {df['readmit_30d'].sum():,}")
print(f"Rate:       {df['readmit_30d'].mean() * 100:.2f}%")

# ============================================================
# 2. PATIENT-LEVEL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\n[2/9] Creating Train / Validation / Test sets...")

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

print("\n[3/9] Checking patient overlap...")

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

print("\n[4/9] Preparing model features...")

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

# Test chỉ được giữ lại để kiểm tra cấu trúc, KHÔNG đánh giá
X_test = test_df[feature_cols].copy()
y_test = test_df[TARGET].astype(int).copy()

assert "subject_id" not in X_train.columns
assert "hadm_id" not in X_train.columns
assert "readmit_30d" not in X_train.columns
assert "cv_fold" not in X_train.columns

print("[PASSED] ID / target / fold columns are excluded from predictors.")

# ============================================================
# 5. PREPROCESSING PIPELINE
# Pipeline nằm BÊN TRONG RandomizedSearchCV để preprocessing
# được fit riêng trên từng training fold, tránh leakage nội bộ.
# ============================================================

print("\n[5/9] Building preprocessing + XGBoost pipeline...")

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

base_xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=1,  # tránh nested parallelism vì RandomizedSearchCV đã dùng n_jobs=-1
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", base_xgb),
    ]
)

# ============================================================
# 6. INTERNAL CV ON TRAIN ONLY
# Dùng chính cv_fold 2/3/4 làm 3 validation folds nội bộ.
# PredefinedSplit:
#   cv_fold 2 -> internal fold 0
#   cv_fold 3 -> internal fold 1
#   cv_fold 4 -> internal fold 2
# ============================================================

print("\n[6/9] Preparing 3-fold internal CV inside Train...")

fold_map = {2: 0, 3: 1, 4: 2}
test_fold = train_df["cv_fold"].map(fold_map).to_numpy()

assert not pd.isna(test_fold).any(), "ERROR: Internal CV fold mapping failed."

cv = PredefinedSplit(test_fold=test_fold.astype(int))

for internal_fold, (_, idx_valid) in enumerate(cv.split()):
    fold_subjects = set(train_df.iloc[idx_valid]["subject_id"])
    other_subjects = set(
        train_df.drop(train_df.index[idx_valid])["subject_id"]
    )
    assert fold_subjects.isdisjoint(other_subjects), \
        f"DATA LEAKAGE trong internal fold {internal_fold}!"

print("[PASSED] Internal CV remains patient-level separated.")

# ============================================================
# 7. RANDOMIZED HYPERPARAMETER SEARCH
# Primary selection metric: PR-AUC (average precision)
# ============================================================

print("\n[7/9] Tuning XGBoost on TRAIN only...")
print(f"RandomizedSearchCV candidates: {N_ITER_SEARCH}")
print("Primary refit metric: PR-AUC")
print("Validation and Test are NOT used in tuning.")

param_distributions = {
    "model__n_estimators": [200, 300, 400, 600, 800],
    "model__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.10],
    "model__max_depth": [2, 3, 4, 5, 6],
    "model__min_child_weight": [1, 3, 5, 8],
    "model__subsample": [0.70, 0.80, 0.90, 1.00],
    "model__colsample_bytree": [0.70, 0.80, 0.90, 1.00],
    "model__reg_alpha": [0.0, 0.01, 0.1, 0.5, 1.0],
    "model__reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
    "model__scale_pos_weight": [1.0, 1.5, 2.0, 3.0],
}

scoring = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=N_ITER_SEARCH,
    scoring=scoring,
    refit="pr_auc",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=2,
    return_train_score=False,
)

search.fit(X_train, y_train)

print("\n[PASSED] XGBoost tuning completed.")
print(f"Best internal CV PR-AUC:  {search.best_score_:.4f}")
print("Best parameters:")

for key, value in search.best_params_.items():
    print(f"  {key}: {value}")

# Save full tuning results
cv_results = pd.DataFrame(search.cv_results_).sort_values(
    "rank_test_pr_auc"
)

cv_results_csv = RESULT_DIR / "xgboost_tuning_cv_results.csv"
cv_results.to_csv(cv_results_csv, index=False)

print(f"\n[SAVED] CV tuning results: {cv_results_csv}")

# Save best params
best_params_clean = {
    key.replace("model__", ""): value
    for key, value in search.best_params_.items()
}

best_params_json = RESULT_DIR / "xgboost_best_params.json"
with open(best_params_json, "w", encoding="utf-8") as f:
    json.dump(best_params_clean, f, ensure_ascii=False, indent=2)

print(f"[SAVED] Best parameters:   {best_params_json}")

# ============================================================
# 8. VALIDATION EVALUATION OF TUNED MODEL
# ============================================================

print("\n[8/9] Evaluating tuned XGBoost on Validation...")

best_model = search.best_estimator_

# RandomizedSearchCV refit=True đã fit best_model trên toàn bộ Train
val_prob = best_model.predict_proba(X_val)[:, 1]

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
print("TUNED XGBOOST - VALIDATION RESULTS")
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

validation_result = pd.DataFrame([{
    "model": "Tuned XGBoost",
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
    "internal_cv_best_pr_auc": search.best_score_,
}])

validation_csv = RESULT_DIR / "xgboost_tuned_validation_default_threshold.csv"
validation_result.to_csv(validation_csv, index=False)

print(f"\n[SAVED] Validation result: {validation_csv}")

# Optional comparison with old baseline result if present
baseline_csv = RESULT_DIR / "xgboost_validation_default_threshold.csv"

if baseline_csv.exists():
    old = pd.read_csv(baseline_csv).iloc[0]

    print("\n----------------------------------------")
    print("BASELINE XGBOOST vs TUNED XGBOOST")
    print("----------------------------------------")
    print(
        f"ROC-AUC: {old['roc_auc']:.4f} -> {roc_auc:.4f} "
        f"({roc_auc - old['roc_auc']:+.4f})"
    )
    print(
        f"PR-AUC:  {old['pr_auc']:.4f} -> {pr_auc:.4f} "
        f"({pr_auc - old['pr_auc']:+.4f})"
    )

# ============================================================
# 9. THRESHOLD ANALYSIS ON VALIDATION
# ============================================================

print("\n[9/9] Threshold analysis on Validation...")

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

threshold_csv = RESULT_DIR / "xgboost_tuned_validation_threshold_analysis.csv"
threshold_df.to_csv(threshold_csv, index=False)

print(f"[SAVED] Threshold table: {threshold_csv}")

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

# ============================================================
# FEATURE IMPORTANCE OF TUNED MODEL
# ============================================================

try:
    fitted_preprocessor = best_model.named_steps["preprocessor"]
    fitted_xgb = best_model.named_steps["model"]

    feature_names = fitted_preprocessor.get_feature_names_out()

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": fitted_xgb.feature_importances_,
    }).sort_values(
        "importance",
        ascending=False
    )

    importance_csv = RESULT_DIR / "xgboost_tuned_feature_importance.csv"
    importance_df.to_csv(importance_csv, index=False)

    print(f"\n[SAVED] Tuned feature importance: {importance_csv}")

    print("\nTop 20 tuned XGBoost features:")
    print(importance_df.head(20).to_string(index=False))

except Exception as e:
    print(f"\n[WARNING] Không xuất được feature importance: {e}")

print(
    "\n[DONE] XGBoost tuning completed using TRAIN only. "
    "Validation used for model assessment/threshold selection. "
    "TEST remains untouched for final evaluation."
)
