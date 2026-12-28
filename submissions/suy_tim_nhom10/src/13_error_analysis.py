from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

try:
    from xgboost import XGBClassifier
except ImportError as e:
    raise ImportError(
        "\nChưa cài xgboost.\n"
        "Hãy chạy:\n"
        "    python -m pip install xgboost\n"
        "rồi chạy lại file 13_error_analysis.py\n"
    ) from e

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG - LOCKED FINAL MODEL
# ============================================================

RANDOM_STATE = 42
FINAL_THRESHOLD = 0.30
TOP_N = 15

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

def normalize_race(value):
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


def error_label(y_true, y_pred):
    if y_true == 1 and y_pred == 1:
        return "TP"
    if y_true == 0 and y_pred == 1:
        return "FP"
    if y_true == 1 and y_pred == 0:
        return "FN"
    return "TN"


def safe_mean(x):
    x = pd.to_numeric(x, errors="coerce")
    return float(x.mean()) if x.notna().any() else np.nan


def safe_std(x):
    x = pd.to_numeric(x, errors="coerce")
    return float(x.std(ddof=1)) if x.notna().sum() > 1 else np.nan


def standardized_mean_difference(a, b):
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()

    if len(a) < 2 or len(b) < 2:
        return np.nan

    mean_a = a.mean()
    mean_b = b.mean()

    var_a = a.var(ddof=1)
    var_b = b.var(ddof=1)

    pooled_sd = np.sqrt((var_a + var_b) / 2.0)

    if pooled_sd == 0 or not np.isfinite(pooled_sd):
        return np.nan

    return float((mean_a - mean_b) / pooled_sd)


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

print(f"Predictors used: {len(feature_cols)}")

X_train = train_df[feature_cols].copy()
y_train = train_df[TARGET].astype(int).copy()

X_test = test_df[feature_cols].copy()
y_test = test_df[TARGET].astype(int).copy()


# ============================================================
# 4. PREPROCESSING + LOCKED FINAL MODEL
# ============================================================

print("\n[4/8] Rebuilding locked final model...")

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

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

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

print("[PASSED] Locked model predictions generated.")
print(f"Locked threshold: {FINAL_THRESHOLD:.2f}")


# ============================================================
# 5. BUILD ERROR TABLE
# ============================================================

print("\n[5/8] Building TP / FP / FN / TN table...")

eval_df = test_df.copy()

eval_df["y_true"] = y_test.to_numpy()
eval_df["predicted_probability"] = test_prob
eval_df["predicted_class"] = test_pred

eval_df["error_type"] = [
    error_label(y, p)
    for y, p in zip(
        eval_df["y_true"],
        eval_df["predicted_class"]
    )
]

eval_df["age_group"] = pd.cut(
    pd.to_numeric(
        eval_df["age"],
        errors="coerce"
    ),
    bins=[-np.inf, 64, 74, 84, np.inf],
    labels=[
        "<65",
        "65-74",
        "75-84",
        ">=85",
    ],
)

eval_df["race_group"] = eval_df[
    "race"
].apply(normalize_race)

counts = (
    eval_df["error_type"]
    .value_counts()
    .reindex(["TP", "FP", "FN", "TN"])
)

print("\nError counts:")
print(counts.to_string())

counts_df = counts.rename_axis(
    "error_type"
).reset_index(
    name="n_admissions"
)

counts_df["proportion_of_test"] = (
    counts_df["n_admissions"] / len(eval_df)
)

counts_csv = (
    RESULT_DIR
    / "xgboost_error_analysis_counts.csv"
)

counts_df.to_csv(
    counts_csv,
    index=False
)

print(f"[SAVED] Error counts: {counts_csv}")


# ============================================================
# 6. SUBGROUP ERROR ANALYSIS
# ============================================================

print("\n[6/8] Analyzing error rates by subgroup...")

subgroup_rows = []

group_specs = {
    "gender": "gender",
    "age_group": "age_group",
    "race_group": "race_group",
}

for attribute, column in group_specs.items():

    for group_name, g in eval_df.groupby(
        column,
        observed=True
    ):

        positives = g[g["y_true"] == 1]
        negatives = g[g["y_true"] == 0]

        fn = int(
            ((g["y_true"] == 1)
             & (g["predicted_class"] == 0)).sum()
        )

        tp = int(
            ((g["y_true"] == 1)
             & (g["predicted_class"] == 1)).sum()
        )

        fp = int(
            ((g["y_true"] == 0)
             & (g["predicted_class"] == 1)).sum()
        )

        tn = int(
            ((g["y_true"] == 0)
             & (g["predicted_class"] == 0)).sum()
        )

        fnr = (
            fn / len(positives)
            if len(positives) > 0
            else np.nan
        )

        fpr = (
            fp / len(negatives)
            if len(negatives) > 0
            else np.nan
        )

        subgroup_rows.append({
            "attribute": attribute,
            "group": str(group_name),
            "n_admissions": len(g),
            "n_positive": len(positives),
            "n_negative": len(negatives),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "false_negative_rate": fnr,
            "false_positive_rate": fpr,
            "mean_predicted_probability":
                g["predicted_probability"].mean(),
        })

subgroup_df = pd.DataFrame(
    subgroup_rows
)

subgroup_csv = (
    RESULT_DIR
    / "xgboost_error_analysis_subgroups.csv"
)

subgroup_df.to_csv(
    subgroup_csv,
    index=False
)

print(f"[SAVED] Subgroup error analysis: {subgroup_csv}")

print("\n========================================")
print("ERROR RATES BY SUBGROUP")
print("========================================")

print(
    subgroup_df[
        [
            "attribute",
            "group",
            "n_admissions",
            "false_negative_rate",
            "false_positive_rate",
            "mean_predicted_probability",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 7. FEATURE COMPARISON FOR ERRORS
# ============================================================

print("\n[7/8] Comparing features in FP/FN errors...")

comparison_pairs = [
    ("FN", "TP"),
    ("FP", "TN"),
]

numeric_comparison_rows = []

numeric_for_analysis = (
    numeric_cols + structural_cols
)

for feature in numeric_for_analysis:

    values = pd.to_numeric(
        eval_df[feature],
        errors="coerce"
    )

    for group_a, group_b in comparison_pairs:

        mask_a = eval_df["error_type"] == group_a
        mask_b = eval_df["error_type"] == group_b

        a = values[mask_a]
        b = values[mask_b]

        smd = standardized_mean_difference(
            a,
            b
        )

        numeric_comparison_rows.append({
            "comparison": f"{group_a}_vs_{group_b}",
            "feature": feature,
            f"{group_a}_n_nonmissing": int(a.notna().sum()),
            f"{group_b}_n_nonmissing": int(b.notna().sum()),
            f"{group_a}_mean": safe_mean(a),
            f"{group_b}_mean": safe_mean(b),
            f"{group_a}_median":
                float(a.median()) if a.notna().any() else np.nan,
            f"{group_b}_median":
                float(b.median()) if b.notna().any() else np.nan,
            f"{group_a}_missing_rate":
                float(a.isna().mean()),
            f"{group_b}_missing_rate":
                float(b.isna().mean()),
            "standardized_mean_difference": smd,
            "abs_smd": abs(smd) if np.isfinite(smd) else np.nan,
        })

numeric_comparison_df = pd.DataFrame(
    numeric_comparison_rows
).sort_values(
    ["comparison", "abs_smd"],
    ascending=[True, False]
)

numeric_csv = (
    RESULT_DIR
    / "xgboost_error_analysis_numeric_features.csv"
)

numeric_comparison_df.to_csv(
    numeric_csv,
    index=False
)

print(f"[SAVED] Numeric comparison: {numeric_csv}")


# ------------------------------------------------------------
# CATEGORICAL DISTRIBUTIONS
# ------------------------------------------------------------

categorical_rows = []

for feature in categorical_cols:

    series = eval_df[
        feature
    ].fillna("MISSING").astype(str)

    categories = series.unique()

    for category in categories:

        for group_a, group_b in comparison_pairs:

            mask_a = eval_df["error_type"] == group_a
            mask_b = eval_df["error_type"] == group_b

            prop_a = (
                (series[mask_a] == category).mean()
                if mask_a.sum() > 0
                else np.nan
            )

            prop_b = (
                (series[mask_b] == category).mean()
                if mask_b.sum() > 0
                else np.nan
            )

            categorical_rows.append({
                "comparison": f"{group_a}_vs_{group_b}",
                "feature": feature,
                "category": category,
                f"{group_a}_proportion": prop_a,
                f"{group_b}_proportion": prop_b,
                "proportion_difference":
                    prop_a - prop_b,
                "abs_proportion_difference":
                    abs(prop_a - prop_b),
            })

categorical_df = pd.DataFrame(
    categorical_rows
).sort_values(
    ["comparison", "abs_proportion_difference"],
    ascending=[True, False]
)

categorical_csv = (
    RESULT_DIR
    / "xgboost_error_analysis_categorical_features.csv"
)

categorical_df.to_csv(
    categorical_csv,
    index=False
)

print(f"[SAVED] Categorical comparison: {categorical_csv}")


# ============================================================
# PRINT TOP DIFFERENCES
# ============================================================

print("\n========================================")
print("TOP NUMERIC DIFFERENCES - FN vs TP")
print("========================================")

fn_tp = numeric_comparison_df[
    numeric_comparison_df["comparison"] == "FN_vs_TP"
].head(TOP_N)

print(
    fn_tp[
        [
            "feature",
            "FN_median",
            "TP_median",
            "standardized_mean_difference",
            "FN_missing_rate",
            "TP_missing_rate",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n========================================")
print("TOP NUMERIC DIFFERENCES - FP vs TN")
print("========================================")

fp_tn = numeric_comparison_df[
    numeric_comparison_df["comparison"] == "FP_vs_TN"
].head(TOP_N)

print(
    fp_tn[
        [
            "feature",
            "FP_median",
            "TN_median",
            "standardized_mean_difference",
            "FP_missing_rate",
            "TN_missing_rate",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n========================================")
print("TOP CATEGORICAL DIFFERENCES - FN vs TP")
print("========================================")

print(
    categorical_df[
        categorical_df["comparison"] == "FN_vs_TP"
    ].head(TOP_N)[
        [
            "feature",
            "category",
            "FN_proportion",
            "TP_proportion",
            "proportion_difference",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n========================================")
print("TOP CATEGORICAL DIFFERENCES - FP vs TN")
print("========================================")

print(
    categorical_df[
        categorical_df["comparison"] == "FP_vs_TN"
    ].head(TOP_N)[
        [
            "feature",
            "category",
            "FP_proportion",
            "TN_proportion",
            "proportion_difference",
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# 8. PROBABILITY / ERROR SEVERITY ANALYSIS + PLOTS
# ============================================================

print("\n[8/8] Analyzing error severity and creating plots...")

prob_summary = (
    eval_df.groupby(
        "error_type"
    )["predicted_probability"]
    .agg(
        n="count",
        mean="mean",
        median="median",
        q1=lambda x: x.quantile(0.25),
        q3=lambda x: x.quantile(0.75),
        min="min",
        max="max",
    )
    .reindex(["TP", "FP", "FN", "TN"])
    .reset_index()
)

prob_csv = (
    RESULT_DIR
    / "xgboost_error_analysis_probability_summary.csv"
)

prob_summary.to_csv(
    prob_csv,
    index=False
)

print(f"[SAVED] Probability summary: {prob_csv}")

print("\nPredicted probability by error type:")
print(
    prob_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# Near-threshold errors
fn_df = eval_df[
    eval_df["error_type"] == "FN"
].copy()

fp_df = eval_df[
    eval_df["error_type"] == "FP"
].copy()

fn_near = (
    np.abs(
        fn_df["predicted_probability"]
        - FINAL_THRESHOLD
    ) <= 0.05
).mean()

fp_near = (
    np.abs(
        fp_df["predicted_probability"]
        - FINAL_THRESHOLD
    ) <= 0.05
).mean()

severity_df = pd.DataFrame([
    {
        "error_type": "FN",
        "n": len(fn_df),
        "proportion_within_0.05_of_threshold": fn_near,
        "median_probability":
            fn_df["predicted_probability"].median(),
    },
    {
        "error_type": "FP",
        "n": len(fp_df),
        "proportion_within_0.05_of_threshold": fp_near,
        "median_probability":
            fp_df["predicted_probability"].median(),
    },
])

severity_csv = (
    RESULT_DIR
    / "xgboost_error_analysis_error_severity.csv"
)

severity_df.to_csv(
    severity_csv,
    index=False
)

print(f"[SAVED] Error severity: {severity_csv}")

print("\nError severity:")
print(
    severity_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ------------------------------------------------------------
# PLOT: probability distributions by error type
# ------------------------------------------------------------

fig, ax = plt.subplots(
    figsize=(8, 5)
)

for label in ["TP", "FP", "FN", "TN"]:

    vals = eval_df.loc[
        eval_df["error_type"] == label,
        "predicted_probability"
    ]

    ax.hist(
        vals,
        bins=30,
        alpha=0.45,
        label=label
    )

ax.axvline(
    FINAL_THRESHOLD,
    linestyle="--",
    label=f"Threshold = {FINAL_THRESHOLD:.2f}"
)

ax.set_xlabel(
    "Predicted probability"
)

ax.set_ylabel(
    "Admissions"
)

ax.set_title(
    "Final XGBoost - Probability Distribution by Error Type"
)

ax.legend()

fig.tight_layout()

prob_png = (
    RESULT_DIR
    / "xgboost_error_analysis_probability_distribution.png"
)

fig.savefig(
    prob_png,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(f"[SAVED] Probability plot: {prob_png}")


# ------------------------------------------------------------
# PLOT: top numeric differences
# ------------------------------------------------------------

for comparison, table in [
    ("FN_vs_TP", fn_tp),
    ("FP_vs_TN", fp_tn),
]:

    plot_df = table.dropna(
        subset=["standardized_mean_difference"]
    ).copy()

    plot_df = plot_df.iloc[::-1]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.barh(
        plot_df["feature"],
        plot_df["standardized_mean_difference"]
    )

    ax.axvline(
        0,
        linewidth=1
    )

    ax.set_xlabel(
        "Standardized mean difference"
    )

    ax.set_title(
        f"Final XGBoost Error Analysis - {comparison}"
    )

    fig.tight_layout()

    output_png = (
        RESULT_DIR
        / f"xgboost_error_analysis_{comparison}_top_numeric.png"
    )

    fig.savefig(
        output_png,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"[SAVED] {comparison} plot: {output_png}")


print("\n========================================")
print("[DONE] ERROR ANALYSIS COMPLETED")
print("========================================")

print(
    "Interpretation:\n"
    "- FN vs TP: tìm đặc điểm của ca tái nhập viện bị bỏ sót "
    "so với ca tái nhập viện được phát hiện đúng.\n"
    "- FP vs TN: tìm đặc điểm của ca không tái nhập viện bị cảnh báo nhầm "
    "so với ca âm tính được dự đoán đúng.\n"
    "- SMD chỉ mô tả khác biệt giữa nhóm, không chứng minh quan hệ nhân quả.\n"
    "- Model và threshold vẫn giữ nguyên; không dùng Test để retune."
)
