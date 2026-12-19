from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    roc_curve,
    precision_recall_curve,
)

try:
    from xgboost import XGBClassifier
except ImportError as e:
    raise ImportError(
        "\nChưa cài thư viện xgboost.\n"
        "Hãy chạy:\n"
        "    python -m pip install xgboost\n"
        "sau đó chạy lại file 09_final_test_xgboost.py\n"
    ) from e


# ============================================================
# CONFIG - FINAL MODEL ĐÃ KHÓA
# ============================================================

RANDOM_STATE = 42

DATA_FILE = Path(
    r"D:\MIMIC_IV_3_1\processed\hf_model_dataset_final.csv.gz"
)

RESULT_DIR = Path(
    r"D:\MIMIC_IV_3_1\results"
)

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Cấu hình XGBoost tốt nhất đã chọn từ bước tuning
FINAL_XGB_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.03,
    "max_depth": 3,
    "min_child_weight": 8,
    "subsample": 0.9,
    "colsample_bytree": 0.7,
    "reg_alpha": 0.01,
    "reg_lambda": 0.5,
    "scale_pos_weight": 1.5,
}


# Threshold đã chọn trên Validation
FINAL_THRESHOLD = 0.30


# ============================================================
# 1. LOAD DATA
# ============================================================

print("[1/7] Loading final pre-model dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Admissions: {len(df):,}")
print(f"Patients:   {df['subject_id'].nunique():,}")
print(f"Positive:   {df['readmit_30d'].sum():,}")
print(f"Rate:       {df['readmit_30d'].mean() * 100:.2f}%")


# ============================================================
# 2. PATIENT-LEVEL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\n[2/7] Creating locked Train / Validation / Test sets...")

# Fold 0       -> Test
# Fold 1       -> Validation
# Fold 2,3,4   -> Train

train_df = df[df["cv_fold"].isin([2, 3, 4])].copy()
val_df = df[df["cv_fold"] == 1].copy()
test_df = df[df["cv_fold"] == 0].copy()

print(f"Train:      {len(train_df):,} admissions")
print(f"Validation: {len(val_df):,} admissions")
print(f"Test:       {len(test_df):,} admissions")

print(
    "\n[INFO] Validation đã được dùng để chọn model/threshold trước đó."
)
print(
    "[INFO] Trong bước Final Test này Validation KHÔNG được dùng lại."
)


# ============================================================
# 3. ZERO-LEAKAGE ASSERTIONS
# ============================================================

print("\n[3/7] Checking patient overlap...")

train_ids = set(train_df["subject_id"])
val_ids = set(val_df["subject_id"])
test_ids = set(test_df["subject_id"])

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

print("\n[4/7] Preparing model features...")

TARGET = "readmit_30d"


# Các cột tuyệt đối không đưa vào model
NON_FEATURE_COLS = [
    "subject_id",
    "hadm_id",
    "admittime",
    "dischtime",
    "readmit_30d",
    "cv_fold",
]


# Các biến OMR missing >60%
HIGH_MISSING_COLS = [
    "egfr_last",
    "sbp_last",
    "dbp_last",
    "bmi_last",
    "weight_kg_last",
]


drop_cols = [
    c
    for c in NON_FEATURE_COLS + HIGH_MISSING_COLS
    if c in df.columns
]


feature_cols = [
    c
    for c in df.columns
    if c not in drop_cols
]


print(f"Total columns in dataset: {df.shape[1]}")
print(f"Columns excluded:         {len(drop_cols)}")
print(f"Predictors used:          {len(feature_cols)}")


X_train = train_df[feature_cols].copy()
y_train = train_df[TARGET].astype(int).copy()

X_test = test_df[feature_cols].copy()
y_test = test_df[TARGET].astype(int).copy()


assert "subject_id" not in X_train.columns
assert "hadm_id" not in X_train.columns
assert "readmit_30d" not in X_train.columns
assert "cv_fold" not in X_train.columns

print(
    "[PASSED] ID / target / fold columns are excluded from predictors."
)


# ============================================================
# 5. PREPROCESSING
# FIT CHỈ TRÊN TRAIN
# ============================================================

print("\n[5/7] Building preprocessing pipeline...")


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
    c
    for c in feature_cols
    if c not in categorical_cols + structural_cols
]


assert (
    len(categorical_cols)
    + len(structural_cols)
    + len(numeric_cols)
    == len(feature_cols)
), "ERROR: Feature groups không bao phủ hết predictors."


print(f"Categorical features: {len(categorical_cols)}")
print(f"Structural features:  {len(structural_cols)}")
print(f"Numeric features:     {len(numeric_cols)}")


# ------------------------------------------------------------
# Numeric
# Median imputation + StandardScaler
# ------------------------------------------------------------

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ]
)


# ------------------------------------------------------------
# Structural missing
# ------------------------------------------------------------

structural_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value=0
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ]
)


# ------------------------------------------------------------
# Categorical
# ------------------------------------------------------------

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        ),
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_pipeline,
            numeric_cols
        ),
        (
            "struct",
            structural_pipeline,
            structural_cols
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_cols
        ),
    ]
)


print("\nFitting preprocessing on TRAIN only...")


X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
)


print(
    "[PASSED] Preprocessor fitted on Train only."
)


print(
    "Processed Train shape:",
    X_train_processed.shape
)

print(
    "Processed Test shape: ",
    X_test_processed.shape
)


assert (
    X_train_processed.shape[1]
    == X_test_processed.shape[1]
)


def count_nan(matrix):

    if hasattr(matrix, "data"):
        return int(
            np.isnan(matrix.data).sum()
        )

    return int(
        np.isnan(matrix).sum()
    )


assert count_nan(
    X_train_processed
) == 0

assert count_nan(
    X_test_processed
) == 0


print(
    "[PASSED] No missing values remain after preprocessing."
)


# ============================================================
# 6. TRAIN FINAL LOCKED XGBOOST
# ============================================================

print(
    "\n[6/7] Training LOCKED final XGBoost on Train..."
)


print(
    "\nLocked hyperparameters:"
)

for key, value in FINAL_XGB_PARAMS.items():

    print(
        f"  {key}: {value}"
    )


print(
    f"\nLocked threshold: {FINAL_THRESHOLD:.2f}"
)


final_model = XGBClassifier(

    objective="binary:logistic",

    eval_metric="logloss",

    tree_method="hist",

    random_state=RANDOM_STATE,

    n_jobs=-1,

    **FINAL_XGB_PARAMS,
)


final_model.fit(
    X_train_processed,
    y_train
)


print(
    "[PASSED] Locked final XGBoost training completed."
)


# ============================================================
# 7. FINAL TEST
# ============================================================

print(
    "\n[7/7] FINAL TEST EVALUATION..."
)


print(
    "[IMPORTANT] Không được thay đổi model hoặc threshold "
    "dựa trên kết quả Test sau bước này."
)


# Xác suất trên Test
test_prob = final_model.predict_proba(
    X_test_processed
)[:, 1]


# Threshold ĐÃ KHÓA = 0.30
test_pred = (
    test_prob >= FINAL_THRESHOLD
).astype(int)


# Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_pred
).ravel()


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

sensitivity = recall_score(
    y_test,
    test_pred
)


specificity = (
    tn / (tn + fp)
)


precision = precision_score(
    y_test,
    test_pred,
    zero_division=0
)


f1 = f1_score(
    y_test,
    test_pred
)


roc_auc = roc_auc_score(
    y_test,
    test_prob
)


pr_auc = average_precision_score(
    y_test,
    test_prob
)


npv = (
    tn / (tn + fn)
    if (tn + fn) > 0
    else np.nan
)


accuracy = (
    (tp + tn)
    / (tp + tn + fp + fn)
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print(
    "\n========================================"
)

print(
    "FINAL XGBOOST - TEST RESULTS"
)

print(
    "========================================"
)


print(
    f"Threshold:   {FINAL_THRESHOLD:.2f}"
)

print(
    f"Sensitivity: {sensitivity:.4f}"
)

print(
    f"Specificity: {specificity:.4f}"
)

print(
    f"Precision:   {precision:.4f}"
)

print(
    f"NPV:         {npv:.4f}"
)

print(
    f"F1-score:    {f1:.4f}"
)

print(
    f"Accuracy:    {accuracy:.4f}"
)

print(
    f"ROC-AUC:     {roc_auc:.4f}"
)

print(
    f"PR-AUC:      {pr_auc:.4f}"
)


print(
    "\nConfusion Matrix:"
)

print(
    f"TN = {tn:,}"
)

print(
    f"FP = {fp:,}"
)

print(
    f"FN = {fn:,}"
)

print(
    f"TP = {tp:,}"
)


# ============================================================
# SAVE FINAL RESULTS
# ============================================================

final_result = pd.DataFrame(
    [
        {

            "model":
                "Tuned XGBoost - Final Test",

            "threshold":
                FINAL_THRESHOLD,

            "n_test_admissions":
                len(test_df),

            "n_test_patients":
                test_df[
                    "subject_id"
                ].nunique(),

            "test_prevalence":
                y_test.mean(),

            "sensitivity":
                sensitivity,

            "specificity":
                specificity,

            "precision":
                precision,

            "npv":
                npv,

            "f1":
                f1,

            "accuracy":
                accuracy,

            "roc_auc":
                roc_auc,

            "pr_auc":
                pr_auc,

            "tn":
                int(tn),

            "fp":
                int(fp),

            "fn":
                int(fn),

            "tp":
                int(tp),

        }
    ]
)


final_csv = (
    RESULT_DIR
    / "xgboost_final_test_results.csv"
)


final_result.to_csv(
    final_csv,
    index=False
)


print(
    f"\n[SAVED] Final Test results: {final_csv}"
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

try:

    feature_names = (
        preprocessor.get_feature_names_out()
    )


    importance_df = pd.DataFrame(
        {

            "feature":
                feature_names,

            "importance":
                final_model.feature_importances_,

        }
    ).sort_values(
        "importance",
        ascending=False
    )


    importance_csv = (
        RESULT_DIR
        / "xgboost_final_feature_importance.csv"
    )


    importance_df.to_csv(
        importance_csv,
        index=False
    )


    print(
        f"[SAVED] Feature importance: {importance_csv}"
    )


    print(
        "\nTop 20 final XGBoost features:"
    )


    print(
        importance_df.head(
            20
        ).to_string(
            index=False
        )
    )


except Exception as e:

    print(
        f"[WARNING] Could not save feature importance: {e}"
    )


# ============================================================
# CONFUSION MATRIX FIGURE
# ============================================================

cm = np.array(
    [
        [tn, fp],
        [fn, tp]
    ]
)


fig, ax = plt.subplots(
    figsize=(6, 5)
)


ax.imshow(cm)


ax.set_title(
    "Final XGBoost - Test Confusion Matrix\n"
    f"Threshold = {FINAL_THRESHOLD:.2f}"
)


ax.set_xlabel(
    "Predicted label"
)

ax.set_ylabel(
    "True label"
)


ax.set_xticks(
    [0, 1]
)

ax.set_yticks(
    [0, 1]
)


ax.set_xticklabels(
    [
        "No readmission",
        "Readmission"
    ]
)

ax.set_yticklabels(
    [
        "No readmission",
        "Readmission"
    ]
)


for i in range(2):

    for j in range(2):

        ax.text(
            j,
            i,
            f"{cm[i, j]:,}",
            ha="center",
            va="center"
        )


fig.tight_layout()


cm_png = (
    RESULT_DIR
    / "xgboost_final_test_confusion_matrix.png"
)


fig.savefig(
    cm_png,
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


print(
    f"[SAVED] Confusion matrix figure: {cm_png}"
)


# ============================================================
# ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(
    y_test,
    test_prob
)


fig, ax = plt.subplots(
    figsize=(6, 5)
)


ax.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc:.4f}"
)


ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)


ax.set_xlabel(
    "False Positive Rate"
)

ax.set_ylabel(
    "True Positive Rate"
)


ax.set_title(
    "Final XGBoost - Test ROC Curve"
)


ax.legend()


fig.tight_layout()


roc_png = (
    RESULT_DIR
    / "xgboost_final_test_roc_curve.png"
)


fig.savefig(
    roc_png,
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


print(
    f"[SAVED] ROC curve: {roc_png}"
)


# ============================================================
# PRECISION-RECALL CURVE
# ============================================================

pr_precision, pr_recall, _ = (
    precision_recall_curve(
        y_test,
        test_prob
    )
)


fig, ax = plt.subplots(
    figsize=(6, 5)
)


ax.plot(
    pr_recall,
    pr_precision,
    label=f"PR-AUC = {pr_auc:.4f}"
)


ax.axhline(
    y=y_test.mean(),
    linestyle="--",
    label=f"Prevalence = {y_test.mean():.4f}"
)


ax.set_xlabel(
    "Recall"
)

ax.set_ylabel(
    "Precision"
)


ax.set_title(
    "Final XGBoost - Test Precision-Recall Curve"
)


ax.legend()


fig.tight_layout()


pr_png = (
    RESULT_DIR
    / "xgboost_final_test_pr_curve.png"
)


fig.savefig(
    pr_png,
    dpi=300,
    bbox_inches="tight"
)


plt.close(fig)


print(
    f"[SAVED] PR curve: {pr_png}"
)


# ============================================================
# DONE
# ============================================================

print(
    "\n========================================"
)

print(
    "[DONE] FINAL TEST COMPLETED"
)

print(
    "========================================"
)


print(
    "Model hyperparameters and threshold are now locked."
)

print(
    "Do NOT retune or change threshold using Test results."
)

print(
    "Next steps: 95% CI, calibration, SHAP, fairness, error analysis."
)