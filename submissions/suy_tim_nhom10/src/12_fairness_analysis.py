from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

try:
    from xgboost import XGBClassifier
except ImportError as e:
    raise ImportError(
        "\nChưa cài xgboost.\n"
        "Hãy chạy:\n"
        "    python -m pip install xgboost\n"
        "rồi chạy lại file 12_fairness_analysis.py\n"
    ) from e

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG - LOCKED FINAL MODEL
# ============================================================

RANDOM_STATE = 42
FINAL_THRESHOLD = 0.30
MIN_GROUP_N = 100

DATA_FILE = Path(
    r"D:\MIMIC_IV_3_1\processed\hf_model_dataset_final.csv.gz"
)

RESULT_DIR = Path(
    r"D:\MIMIC_IV_3_1\results"
)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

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


# ============================================================
# HELPERS
# ============================================================

def safe_div(num, den):
    return num / den if den > 0 else np.nan


def compute_group_metrics(group_df):
    y = group_df["y_true"].to_numpy()
    p = group_df["prob"].to_numpy()
    pred = group_df["pred"].to_numpy()

    tn, fp, fn, tp = confusion_matrix(
        y,
        pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    precision = safe_div(tp, tp + fp)
    npv = safe_div(tn, tn + fn)
    fpr = safe_div(fp, fp + tn)
    fnr = safe_div(fn, fn + tp)
    selection_rate = np.mean(pred)

    if np.isfinite(precision) and np.isfinite(sensitivity) and (precision + sensitivity) > 0:
        f1 = 2 * precision * sensitivity / (precision + sensitivity)
    else:
        f1 = np.nan

    if len(np.unique(y)) == 2:
        roc_auc = roc_auc_score(y, p)
        pr_auc = average_precision_score(y, p)
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    return {
        "n_admissions": len(group_df),
        "n_patients": group_df["subject_id"].nunique(),
        "prevalence": np.mean(y),
        "selection_rate": selection_rate,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "precision": precision,
        "npv": npv,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def normalize_race(value):
    """
    Gom các nhãn race chi tiết thành nhóm lớn để tránh quá nhiều nhóm nhỏ.
    Không dùng việc gom nhóm này để train model; chỉ dùng cho fairness reporting.
    """
    if pd.isna(value):
        return "Unknown"

    s = str(value).upper().strip()

    if "WHITE" in s:
        return "White"

    if "BLACK" in s or "AFRICAN" in s:
        return "Black/African American"

    if "ASIAN" in s:
        return "Asian"

    if "HISPANIC" in s or "LATINO" in s:
        return "Hispanic/Latino"

    if (
        "UNKNOWN" in s
        or "UNABLE TO OBTAIN" in s
        or "DECLINED" in s
    ):
        return "Unknown"

    return "Other"


def make_gap_table(fairness_df, protected_attribute):
    metrics = [
        "sensitivity",
        "specificity",
        "false_positive_rate",
        "false_negative_rate",
        "precision",
        "npv",
        "f1",
        "roc_auc",
        "pr_auc",
        "selection_rate",
    ]

    rows = []

    valid = fairness_df[
        (fairness_df["attribute"] == protected_attribute)
        & (fairness_df["n_admissions"] >= MIN_GROUP_N)
    ].copy()

    for metric in metrics:
        vals = valid[metric].dropna()

        if len(vals) == 0:
            continue

        max_idx = valid[metric].idxmax()
        min_idx = valid[metric].idxmin()

        rows.append({
            "attribute": protected_attribute,
            "metric": metric,
            "max_group": valid.loc[max_idx, "group"],
            "max_value": valid.loc[max_idx, metric],
            "min_group": valid.loc[min_idx, "group"],
            "min_value": valid.loc[min_idx, metric],
            "absolute_gap": valid.loc[max_idx, metric] - valid.loc[min_idx, metric],
        })

    return rows


# ============================================================
# 1. LOAD DATA
# ============================================================

print("[1/8] Loading dataset...")

df = pd.read_csv(DATA_FILE)

print(f"Admissions: {len(df):,}")
print(f"Patients:   {df['subject_id'].nunique():,}")
print(f"Positive:   {df['readmit_30d'].sum():,}")
print(f"Rate:       {df['readmit_30d'].mean() * 100:.2f}%")


# ============================================================
# 2. LOCKED SPLIT
# ============================================================

print("\n[2/8] Creating locked Train / Validation / Test sets...")

train_df = df[df["cv_fold"].isin([2, 3, 4])].copy()
val_df   = df[df["cv_fold"] == 1].copy()
test_df  = df[df["cv_fold"] == 0].copy()

print(f"Train:      {len(train_df):,}")
print(f"Validation: {len(val_df):,}")
print(f"Test:       {len(test_df):,}")

train_ids = set(train_df["subject_id"])
val_ids   = set(val_df["subject_id"])
test_ids  = set(test_df["subject_id"])

assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

print("[PASSED] No patient overlap across splits.")


# ============================================================
# 3. FEATURE SELECTION
# ============================================================

print("\n[3/8] Preparing predictors...")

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

print(f"Predictors used: {len(feature_cols)}")

X_train = train_df[feature_cols].copy()
y_train = train_df[TARGET].astype(int).copy()

X_test = test_df[feature_cols].copy()
y_test = test_df[TARGET].astype(int).copy()


# ============================================================
# 4. PREPROCESSING
# ============================================================

print("\n[4/8] Building preprocessing pipeline...")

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

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

structural_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value=0
            )
        ),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_pipeline, numeric_cols),
        ("struct", structural_pipeline, structural_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ]
)

print("Fitting preprocessing on Train only...")

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print(f"Processed Train: {X_train_processed.shape}")
print(f"Processed Test:  {X_test_processed.shape}")


# ============================================================
# 5. TRAIN LOCKED FINAL MODEL
# ============================================================

print("\n[5/8] Training locked final XGBoost...")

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

test_prob = final_model.predict_proba(
    X_test_processed
)[:, 1]

test_pred = (
    test_prob >= FINAL_THRESHOLD
).astype(int)

print("[PASSED] Locked final model predictions generated.")
print(f"Locked threshold: {FINAL_THRESHOLD:.2f}")


# ============================================================
# 6. BUILD FAIRNESS EVALUATION TABLE
# ============================================================

print("\n[6/8] Building fairness evaluation table...")

eval_df = pd.DataFrame({
    "subject_id": test_df["subject_id"].to_numpy(),
    "hadm_id": test_df["hadm_id"].to_numpy(),
    "y_true": y_test.to_numpy(),
    "prob": test_prob,
    "pred": test_pred,
    "gender": test_df["gender"].astype(str).to_numpy(),
    "age": pd.to_numeric(test_df["age"], errors="coerce").to_numpy(),
    "race_raw": test_df["race"].astype(str).to_numpy(),
})

eval_df["age_group"] = pd.cut(
    eval_df["age"],
    bins=[-np.inf, 64, 74, 84, np.inf],
    labels=[
        "<65",
        "65-74",
        "75-84",
        ">=85",
    ],
)

eval_df["race_group"] = eval_df[
    "race_raw"
].apply(normalize_race)

print("\nGender counts:")
print(eval_df["gender"].value_counts(dropna=False).to_string())

print("\nAge-group counts:")
print(eval_df["age_group"].value_counts(dropna=False).sort_index().to_string())

print("\nRace-group counts:")
print(eval_df["race_group"].value_counts(dropna=False).to_string())


# ============================================================
# 7. GROUP METRICS
# ============================================================

print("\n[7/8] Computing subgroup metrics...")

fairness_rows = []

group_specs = {
    "gender": "gender",
    "age_group": "age_group",
    "race_group": "race_group",
}

for attribute, column in group_specs.items():

    for group_name, group_df in eval_df.groupby(
        column,
        observed=True
    ):

        metrics = compute_group_metrics(
            group_df
        )

        fairness_rows.append({
            "attribute": attribute,
            "group": str(group_name),
            **metrics,
        })

fairness_df = pd.DataFrame(
    fairness_rows
)

fairness_df["small_group_warning"] = (
    fairness_df["n_admissions"] < MIN_GROUP_N
)

fairness_csv = (
    RESULT_DIR
    / "xgboost_final_test_fairness_by_group.csv"
)

fairness_df.to_csv(
    fairness_csv,
    index=False
)

print(f"[SAVED] Fairness table: {fairness_csv}")


# ============================================================
# PRINT FAIRNESS TABLES
# ============================================================

print("\n========================================")
print("FAIRNESS - GENDER")
print("========================================")

cols_show = [
    "group",
    "n_admissions",
    "prevalence",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "roc_auc",
    "pr_auc",
]

print(
    fairness_df[
        fairness_df["attribute"] == "gender"
    ][cols_show].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n========================================")
print("FAIRNESS - AGE GROUP")
print("========================================")

print(
    fairness_df[
        fairness_df["attribute"] == "age_group"
    ][cols_show].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n========================================")
print("FAIRNESS - RACE GROUP")
print("========================================")

print(
    fairness_df[
        fairness_df["attribute"] == "race_group"
    ][cols_show].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# FAIRNESS GAPS
# ============================================================

gap_rows = []

for attr in group_specs.keys():
    gap_rows.extend(
        make_gap_table(
            fairness_df,
            attr
        )
    )

gap_df = pd.DataFrame(
    gap_rows
)

gap_csv = (
    RESULT_DIR
    / "xgboost_final_test_fairness_gaps.csv"
)

gap_df.to_csv(
    gap_csv,
    index=False
)

print(f"\n[SAVED] Fairness gap table: {gap_csv}")

print("\n========================================")
print("SELECTED FAIRNESS GAPS")
print("========================================")

selected_gap_metrics = [
    "sensitivity",
    "specificity",
    "false_positive_rate",
    "precision",
    "roc_auc",
]

print(
    gap_df[
        gap_df["metric"].isin(
            selected_gap_metrics
        )
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 8. PLOTS
# ============================================================

print("\n[8/8] Creating fairness plots...")

plot_metrics = [
    "sensitivity",
    "specificity",
    "precision",
    "roc_auc",
]

for attribute in group_specs.keys():

    subset = fairness_df[
        fairness_df["attribute"] == attribute
    ].copy()

    for metric in plot_metrics:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        ax.bar(
            subset["group"].astype(str),
            subset[metric]
        )

        ax.set_ylim(
            0,
            1
        )

        ax.set_ylabel(
            metric
        )

        ax.set_xlabel(
            attribute
        )

        ax.set_title(
            f"Final XGBoost - {metric} by {attribute}"
        )

        ax.tick_params(
            axis="x",
            rotation=25
        )

        for i, value in enumerate(
            subset[metric]
        ):
            if pd.notna(value):
                ax.text(
                    i,
                    min(value + 0.02, 0.98),
                    f"{value:.3f}",
                    ha="center"
                )

        fig.tight_layout()

        output_png = (
            RESULT_DIR
            / f"xgboost_fairness_{attribute}_{metric}.png"
        )

        fig.savefig(
            output_png,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

print("[SAVED] Fairness plots created.")


# ============================================================
# OVERALL SUMMARY FOR CONTEXT
# ============================================================

overall = compute_group_metrics(
    eval_df
)

overall_df = pd.DataFrame([
    {
        "attribute": "overall",
        "group": "all_test",
        **overall,
    }
])

overall_csv = (
    RESULT_DIR
    / "xgboost_final_test_fairness_overall.csv"
)

overall_df.to_csv(
    overall_csv,
    index=False
)

print(f"[SAVED] Overall reference metrics: {overall_csv}")


print("\n========================================")
print("[DONE] FAIRNESS ANALYSIS COMPLETED")
print("========================================")

print(
    "Important:\n"
    "- Model và threshold vẫn giữ nguyên.\n"
    "- Đây là subgroup analysis trên Final Test.\n"
    "- Không dùng các chênh lệch này để retune model trên Test.\n"
    "- Nhóm có n_admissions < 100 được đánh dấu small_group_warning.\n"
    "- Chênh lệch metric không tự động đồng nghĩa với bias; "
    "cần xét prevalence, cỡ mẫu và bối cảnh lâm sàng.\n"
    "- Tiếp theo: error analysis FP / FN."
)
