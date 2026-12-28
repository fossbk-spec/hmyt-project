from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG - LOCKED FINAL MODEL
# ============================================================

RANDOM_STATE = 42
FINAL_THRESHOLD = 0.30
N_BOOTSTRAP = 1000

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

# DCA threshold probability range
THRESHOLDS = np.arange(
    0.05,
    0.501,
    0.01
)

# ============================================================
# HELPERS
# ============================================================

def net_benefit_model(y_true, prob, threshold):
    """
    Net Benefit:
        TP/N - FP/N * pt/(1-pt)
    """
    pred = (prob >= threshold).astype(int)

    tp = np.sum(
        (pred == 1)
        & (y_true == 1)
    )

    fp = np.sum(
        (pred == 1)
        & (y_true == 0)
    )

    n = len(y_true)

    if n == 0:
        return np.nan

    odds_threshold = (
        threshold
        / (1.0 - threshold)
    )

    return (
        tp / n
        - fp / n
        * odds_threshold
    )


def net_benefit_all(y_true, threshold):
    """
    Treat-all strategy.
    """
    prevalence = np.mean(
        y_true
    )

    return (
        prevalence
        - (1.0 - prevalence)
        * threshold
        / (1.0 - threshold)
    )


def interventions_avoided_per_100(
    nb_model,
    nb_all,
    threshold
):
    """
    Number of unnecessary interventions avoided
    per 100 patients compared with Treat-all.

    Formula:
        (NB_model - NB_all)
        * (1 - pt) / pt
        * 100
    """
    return (
        (nb_model - nb_all)
        * (1.0 - threshold)
        / threshold
        * 100.0
    )


# ============================================================
# 1. LOAD DATA
# ============================================================

print("[1/8] Loading dataset...")

df = pd.read_csv(
    DATA_FILE
)

print(
    f"Admissions: {len(df):,}"
)
print(
    f"Patients:   {df['subject_id'].nunique():,}"
)
print(
    f"Positive:   {df['readmit_30d'].sum():,}"
)
print(
    f"Rate:       {df['readmit_30d'].mean() * 100:.2f}%"
)


# ============================================================
# 2. LOCKED SPLIT
# ============================================================

print(
    "\n[2/8] Creating locked Train / Validation / Test sets..."
)

train_df = df[
    df["cv_fold"].isin(
        [2, 3, 4]
    )
].copy()

val_df = df[
    df["cv_fold"] == 1
].copy()

test_df = df[
    df["cv_fold"] == 0
].copy()

print(
    f"Train:      {len(train_df):,}"
)
print(
    f"Validation: {len(val_df):,}"
)
print(
    f"Test:       {len(test_df):,}"
)

train_ids = set(
    train_df["subject_id"]
)
val_ids = set(
    val_df["subject_id"]
)
test_ids = set(
    test_df["subject_id"]
)

assert train_ids.isdisjoint(
    val_ids
)

assert train_ids.isdisjoint(
    test_ids
)

assert val_ids.isdisjoint(
    test_ids
)

print(
    "[PASSED] No patient overlap across splits."
)


# ============================================================
# 3. FEATURE SELECTION
# ============================================================

print(
    "\n[3/8] Preparing predictors..."
)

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
    c
    for c in (
        NON_FEATURE_COLS
        + HIGH_MISSING_COLS
    )
    if c in df.columns
]

feature_cols = [
    c
    for c in df.columns
    if c not in drop_cols
]

print(
    f"Predictors used: {len(feature_cols)}"
)

X_train = train_df[
    feature_cols
].copy()

y_train = train_df[
    TARGET
].astype(int).copy()

X_test = test_df[
    feature_cols
].copy()

y_test = test_df[
    TARGET
].astype(int).copy()


# ============================================================
# 4. PREPROCESSING
# ============================================================

print(
    "\n[4/8] Rebuilding original preprocessing..."
)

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
    if c not in (
        categorical_cols
        + structural_cols
    )
]

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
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
        (
            "scaler",
            StandardScaler()
        ),
    ]
)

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

X_train_processed = (
    preprocessor.fit_transform(
        X_train
    )
)

X_test_processed = (
    preprocessor.transform(
        X_test
    )
)

print(
    f"Processed Train: {X_train_processed.shape}"
)
print(
    f"Processed Test:  {X_test_processed.shape}"
)


# ============================================================
# 5. TRAIN LOCKED FINAL MODEL
# ============================================================

print(
    "\n[5/8] Training locked final XGBoost..."
)

model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    **FINAL_XGB_PARAMS,
)

model.fit(
    X_train_processed,
    y_train
)

test_prob = (
    model.predict_proba(
        X_test_processed
    )[:, 1]
)

y_test_np = (
    y_test.to_numpy()
)

print(
    "[PASSED] Final Test probabilities generated."
)
print(
    f"Locked clinical threshold: {FINAL_THRESHOLD:.2f}"
)


# ============================================================
# 6. DECISION CURVE ANALYSIS
# ============================================================

print(
    "\n[6/8] Computing Decision Curve Analysis..."
)

rows = []

for threshold in THRESHOLDS:

    nb_model = net_benefit_model(
        y_test_np,
        test_prob,
        threshold
    )

    nb_all = net_benefit_all(
        y_test_np,
        threshold
    )

    nb_none = 0.0

    avoided = interventions_avoided_per_100(
        nb_model,
        nb_all,
        threshold
    )

    rows.append({
        "threshold_probability":
            threshold,
        "net_benefit_model":
            nb_model,
        "net_benefit_treat_all":
            nb_all,
        "net_benefit_treat_none":
            nb_none,
        "interventions_avoided_per_100_vs_all":
            avoided,
        "model_better_than_all":
            nb_model > nb_all,
        "model_better_than_none":
            nb_model > nb_none,
    })

dca_df = pd.DataFrame(
    rows
)

dca_csv = (
    RESULT_DIR
    / "xgboost_final_test_decision_curve.csv"
)

dca_df.to_csv(
    dca_csv,
    index=False
)

print(
    f"[SAVED] DCA table: {dca_csv}"
)


# ============================================================
# 7. LOCKED THRESHOLD + PATIENT-LEVEL BOOTSTRAP CI
# ============================================================

print(
    "\n[7/8] Estimating Net Benefit at threshold 0.30..."
)

nb_model_030 = net_benefit_model(
    y_test_np,
    test_prob,
    FINAL_THRESHOLD
)

nb_all_030 = net_benefit_all(
    y_test_np,
    FINAL_THRESHOLD
)

nb_none_030 = 0.0

avoided_030 = interventions_avoided_per_100(
    nb_model_030,
    nb_all_030,
    FINAL_THRESHOLD
)

print(
    f"Model Net Benefit:      {nb_model_030:.5f}"
)
print(
    f"Treat-all Net Benefit:  {nb_all_030:.5f}"
)
print(
    f"Treat-none Net Benefit: {nb_none_030:.5f}"
)
print(
    f"Interventions avoided / 100 vs Treat-all: "
    f"{avoided_030:.2f}"
)

# Build Test prediction table
pred_df = pd.DataFrame({
    "subject_id":
        test_df["subject_id"].to_numpy(),
    "y_true":
        y_test_np,
    "prob":
        test_prob,
})

unique_subjects = (
    pred_df["subject_id"]
    .drop_duplicates()
    .to_numpy()
)

rng = np.random.default_rng(
    RANDOM_STATE
)

bootstrap_rows = []

print(
    f"Running {N_BOOTSTRAP} patient-level bootstrap replicates..."
)

grouped = {
    sid: group.index.to_numpy()
    for sid, group in pred_df.groupby(
        "subject_id"
    )
}

for b in range(
    N_BOOTSTRAP
):

    sampled_subjects = rng.choice(
        unique_subjects,
        size=len(
            unique_subjects
        ),
        replace=True
    )

    sampled_indices = np.concatenate(
        [
            grouped[sid]
            for sid in sampled_subjects
        ]
    )

    boot = pred_df.loc[
        sampled_indices
    ]

    y_boot = (
        boot["y_true"]
        .to_numpy()
    )

    p_boot = (
        boot["prob"]
        .to_numpy()
    )

    nb_model = net_benefit_model(
        y_boot,
        p_boot,
        FINAL_THRESHOLD
    )

    nb_all = net_benefit_all(
        y_boot,
        FINAL_THRESHOLD
    )

    avoided = interventions_avoided_per_100(
        nb_model,
        nb_all,
        FINAL_THRESHOLD
    )

    bootstrap_rows.append({
        "bootstrap":
            b + 1,
        "net_benefit_model":
            nb_model,
        "net_benefit_treat_all":
            nb_all,
        "interventions_avoided_per_100_vs_all":
            avoided,
    })

bootstrap_df = pd.DataFrame(
    bootstrap_rows
)

bootstrap_csv = (
    RESULT_DIR
    / "xgboost_final_test_dca_bootstrap.csv"
)

bootstrap_df.to_csv(
    bootstrap_csv,
    index=False
)

def ci95(series):
    return (
        np.percentile(
            series,
            2.5
        ),
        np.percentile(
            series,
            97.5
        ),
    )

nb_low, nb_high = ci95(
    bootstrap_df[
        "net_benefit_model"
    ]
)

all_low, all_high = ci95(
    bootstrap_df[
        "net_benefit_treat_all"
    ]
)

avoided_low, avoided_high = ci95(
    bootstrap_df[
        "interventions_avoided_per_100_vs_all"
    ]
)

summary_df = pd.DataFrame([
    {
        "threshold":
            FINAL_THRESHOLD,
        "test_prevalence":
            np.mean(
                y_test_np
            ),
        "net_benefit_model":
            nb_model_030,
        "net_benefit_model_ci_low":
            nb_low,
        "net_benefit_model_ci_high":
            nb_high,
        "net_benefit_treat_all":
            nb_all_030,
        "net_benefit_treat_all_ci_low":
            all_low,
        "net_benefit_treat_all_ci_high":
            all_high,
        "net_benefit_treat_none":
            0.0,
        "interventions_avoided_per_100_vs_all":
            avoided_030,
        "interventions_avoided_ci_low":
            avoided_low,
        "interventions_avoided_ci_high":
            avoided_high,
        "model_better_than_treat_all":
            nb_model_030 > nb_all_030,
        "model_better_than_treat_none":
            nb_model_030 > 0.0,
    }
])

summary_csv = (
    RESULT_DIR
    / "xgboost_final_test_dca_summary.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False
)

print(
    f"[SAVED] Bootstrap: {bootstrap_csv}"
)
print(
    f"[SAVED] Summary:   {summary_csv}"
)

print(
    "\n========================================"
)
print(
    "DCA SUMMARY AT LOCKED THRESHOLD = 0.30"
)
print(
    "========================================"
)

print(
    f"Model Net Benefit: "
    f"{nb_model_030:.5f} "
    f"[{nb_low:.5f}, {nb_high:.5f}]"
)

print(
    f"Treat-all Net Benefit: "
    f"{nb_all_030:.5f} "
    f"[{all_low:.5f}, {all_high:.5f}]"
)

print(
    f"Treat-none Net Benefit: "
    f"0.00000"
)

print(
    f"Interventions avoided / 100 vs Treat-all: "
    f"{avoided_030:.2f} "
    f"[{avoided_low:.2f}, {avoided_high:.2f}]"
)

print(
    f"Model > Treat-all: "
    f"{nb_model_030 > nb_all_030}"
)

print(
    f"Model > Treat-none: "
    f"{nb_model_030 > 0}"
)


# ============================================================
# 8. PLOT
# ============================================================

print(
    "\n[8/8] Creating Decision Curve plot..."
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

ax.plot(
    dca_df[
        "threshold_probability"
    ],
    dca_df[
        "net_benefit_model"
    ],
    linewidth=2.2,
    label="Final XGBoost"
)

ax.plot(
    dca_df[
        "threshold_probability"
    ],
    dca_df[
        "net_benefit_treat_all"
    ],
    linestyle="--",
    linewidth=1.8,
    label="Treat all"
)

ax.plot(
    dca_df[
        "threshold_probability"
    ],
    dca_df[
        "net_benefit_treat_none"
    ],
    linestyle=":",
    linewidth=1.8,
    label="Treat none"
)

ax.axvline(
    FINAL_THRESHOLD,
    linestyle="--",
    linewidth=1.2,
    label="Locked threshold = 0.30"
)

ax.scatter(
    [FINAL_THRESHOLD],
    [nb_model_030],
    s=60,
    zorder=5
)

ax.set_xlabel(
    "Threshold probability"
)

ax.set_ylabel(
    "Net benefit"
)

ax.set_title(
    "Decision Curve Analysis - Final XGBoost on Test Set"
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

plot_png = (
    RESULT_DIR
    / "xgboost_final_test_decision_curve.png"
)

fig.savefig(
    plot_png,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    f"[SAVED] Plot: {plot_png}"
)

print(
    "\n========================================"
)
print(
    "[DONE] DECISION CURVE ANALYSIS COMPLETED"
)
print(
    "========================================"
)

print(
    "Interpretation rules:\n"
    "- Model có clinical net benefit tại một threshold "
    "nếu đường Model nằm cao hơn cả Treat-all và Treat-none.\n"
    "- Threshold 0.30 đã được khóa từ Validation; "
    "DCA trên Test chỉ dùng để đánh giá utility, không dùng để retune.\n"
    "- DCA chỉ hỗ trợ đánh giá clinical utility giả định; "
    "không thay thế external validation hoặc thử nghiệm triển khai thực tế."
)
