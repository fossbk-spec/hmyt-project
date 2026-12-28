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
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier
except ImportError as e:
    raise ImportError(
        "\nChưa cài xgboost.\n"
        "Hãy chạy:\n"
        "    python -m pip install xgboost\n"
        "sau đó chạy lại file 10_evaluate_ci_calibration.py\n"
    ) from e

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# CONFIG - LOCKED FINAL MODEL
# ============================================================

RANDOM_STATE = 42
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

FINAL_THRESHOLD = 0.30


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_specificity(tn, fp):
    return tn / (tn + fp) if (tn + fp) > 0 else np.nan


def safe_npv(tn, fn):
    return tn / (tn + fn) if (tn + fn) > 0 else np.nan


def safe_precision(tp, fp):
    return tp / (tp + fp) if (tp + fp) > 0 else np.nan


def compute_metrics(y_true, prob, threshold):
    pred = (prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        pred,
        labels=[0, 1]
    ).ravel()

    out = {
        "sensitivity": recall_score(
            y_true, pred, zero_division=0
        ),
        "specificity": safe_specificity(tn, fp),
        "precision": safe_precision(tp, fp),
        "npv": safe_npv(tn, fn),
        "f1": f1_score(
            y_true, pred, zero_division=0
        ),
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "brier": brier_score_loss(y_true, prob),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    return out


def calibration_intercept_slope(y_true, prob):
    """
    Calibration model:
        logit(y) ~ intercept + slope * logit(predicted probability)

    Ideal:
        intercept = 0
        slope = 1
    """

    eps = 1e-6

    p = np.clip(
        np.asarray(prob, dtype=float),
        eps,
        1 - eps
    )

    logit_p = np.log(
        p / (1 - p)
    ).reshape(-1, 1)

    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=2000
    )

    model.fit(
        logit_p,
        np.asarray(y_true, dtype=int)
    )

    intercept = float(
        model.intercept_[0]
    )

    slope = float(
        model.coef_[0][0]
    )

    return intercept, slope


def percentile_ci(values, alpha=0.05):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]

    if len(arr) == 0:
        return np.nan, np.nan

    lower = np.percentile(
        arr,
        100 * alpha / 2
    )

    upper = np.percentile(
        arr,
        100 * (1 - alpha / 2)
    )

    return float(lower), float(upper)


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
        ("num", numeric_pipeline, numeric_cols),
        ("struct", structural_pipeline, structural_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ]
)

print("Fitting preprocessing on Train only...")

X_train_processed = preprocessor.fit_transform(
    X_train
)

X_test_processed = preprocessor.transform(
    X_test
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

print("[PASSED] Final model predictions generated on Test.")


# ============================================================
# 6. POINT ESTIMATES + CALIBRATION
# ============================================================

print("\n[6/8] Computing point estimates and calibration...")

point = compute_metrics(
    y_test.to_numpy(),
    test_prob,
    FINAL_THRESHOLD
)

cal_intercept, cal_slope = calibration_intercept_slope(
    y_test.to_numpy(),
    test_prob
)

point["calibration_intercept"] = cal_intercept
point["calibration_slope"] = cal_slope

print("\n========================================")
print("FINAL TEST - POINT ESTIMATES")
print("========================================")

print(f"Threshold:             {FINAL_THRESHOLD:.2f}")
print(f"Sensitivity:           {point['sensitivity']:.4f}")
print(f"Specificity:           {point['specificity']:.4f}")
print(f"Precision:             {point['precision']:.4f}")
print(f"NPV:                   {point['npv']:.4f}")
print(f"F1-score:              {point['f1']:.4f}")
print(f"Accuracy:              {point['accuracy']:.4f}")
print(f"ROC-AUC:               {point['roc_auc']:.4f}")
print(f"PR-AUC:                {point['pr_auc']:.4f}")
print(f"Brier score:           {point['brier']:.4f}")
print(f"Calibration intercept: {cal_intercept:.4f}")
print(f"Calibration slope:     {cal_slope:.4f}")


# ============================================================
# 7. PATIENT-LEVEL CLUSTER BOOTSTRAP 95% CI
# ============================================================

print(
    f"\n[7/8] Patient-level bootstrap for 95% CI "
    f"({N_BOOTSTRAP} repetitions)..."
)

rng = np.random.default_rng(
    RANDOM_STATE
)

test_eval = pd.DataFrame({
    "subject_id": test_df["subject_id"].to_numpy(),
    "y_true": y_test.to_numpy(),
    "prob": test_prob,
})

unique_patients = test_eval[
    "subject_id"
].drop_duplicates().to_numpy()

patient_groups = {
    pid: grp.index.to_numpy()
    for pid, grp in test_eval.groupby(
        "subject_id",
        sort=False
    )
}

bootstrap_rows = []

completed = 0

for b in range(N_BOOTSTRAP):

    sampled_patients = rng.choice(
        unique_patients,
        size=len(unique_patients),
        replace=True
    )

    sampled_indices = []

    for pid in sampled_patients:
        sampled_indices.extend(
            patient_groups[pid]
        )

    sample = test_eval.loc[
        sampled_indices
    ]

    y_b = sample[
        "y_true"
    ].to_numpy()

    p_b = sample[
        "prob"
    ].to_numpy()

    # AUC chỉ hợp lệ khi bootstrap sample có cả 2 class
    if len(np.unique(y_b)) < 2:
        continue

    try:
        m = compute_metrics(
            y_b,
            p_b,
            FINAL_THRESHOLD
        )

        ci_intercept, ci_slope = calibration_intercept_slope(
            y_b,
            p_b
        )

        m["calibration_intercept"] = ci_intercept
        m["calibration_slope"] = ci_slope

        bootstrap_rows.append(m)
        completed += 1

    except Exception:
        continue

    if (
        (b + 1) % 100 == 0
        or b == 0
        or b == N_BOOTSTRAP - 1
    ):
        print(
            f"Bootstrap progress: {b + 1}/{N_BOOTSTRAP}"
        )

bootstrap_df = pd.DataFrame(
    bootstrap_rows
)

print(
    f"[PASSED] Valid bootstrap repetitions: "
    f"{completed}/{N_BOOTSTRAP}"
)

bootstrap_csv = (
    RESULT_DIR
    / "xgboost_final_test_bootstrap_samples.csv"
)

bootstrap_df.to_csv(
    bootstrap_csv,
    index=False
)

print(
    f"[SAVED] Bootstrap samples: {bootstrap_csv}"
)


# ============================================================
# CREATE CI TABLE
# ============================================================

metric_order = [
    "sensitivity",
    "specificity",
    "precision",
    "npv",
    "f1",
    "accuracy",
    "roc_auc",
    "pr_auc",
    "brier",
    "calibration_intercept",
    "calibration_slope",
]

ci_rows = []

for metric in metric_order:

    low, high = percentile_ci(
        bootstrap_df[metric].to_numpy()
    )

    ci_rows.append({
        "metric": metric,
        "estimate": point[metric],
        "ci_2.5%": low,
        "ci_97.5%": high,
    })

ci_df = pd.DataFrame(
    ci_rows
)

ci_csv = (
    RESULT_DIR
    / "xgboost_final_test_metrics_95ci.csv"
)

ci_df.to_csv(
    ci_csv,
    index=False
)

print(
    f"[SAVED] 95% CI table: {ci_csv}"
)

print("\n========================================")
print("FINAL TEST METRICS WITH 95% CI")
print("========================================")

for _, row in ci_df.iterrows():

    print(
        f"{row['metric']:24s} "
        f"{row['estimate']:.4f} "
        f"[{row['ci_2.5%']:.4f}, "
        f"{row['ci_97.5%']:.4f}]"
    )


# ============================================================
# 8. CALIBRATION CURVE + PLOT
# ============================================================

print("\n[8/8] Creating calibration outputs...")

fraction_of_positives, mean_predicted_value = (
    calibration_curve(
        y_test,
        test_prob,
        n_bins=10,
        strategy="quantile"
    )
)

calibration_df = pd.DataFrame({
    "mean_predicted_probability":
        mean_predicted_value,
    "observed_event_rate":
        fraction_of_positives,
})

calibration_csv = (
    RESULT_DIR
    / "xgboost_final_test_calibration_curve.csv"
)

calibration_df.to_csv(
    calibration_csv,
    index=False
)

print(
    f"[SAVED] Calibration curve data: {calibration_csv}"
)


fig, ax = plt.subplots(
    figsize=(6, 6)
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration"
)

ax.plot(
    mean_predicted_value,
    fraction_of_positives,
    marker="o",
    label="Final XGBoost"
)

ax.set_xlabel(
    "Mean predicted probability"
)

ax.set_ylabel(
    "Observed readmission rate"
)

ax.set_title(
    "Final XGBoost - Test Calibration Curve"
)

ax.legend()

fig.tight_layout()

calibration_png = (
    RESULT_DIR
    / "xgboost_final_test_calibration_curve.png"
)

fig.savefig(
    calibration_png,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    f"[SAVED] Calibration plot: {calibration_png}"
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_df = pd.DataFrame([{
    "model": "Tuned XGBoost - Final Test",
    "threshold": FINAL_THRESHOLD,
    "n_test_admissions": len(test_df),
    "n_test_patients": test_df["subject_id"].nunique(),
    "test_prevalence": y_test.mean(),
    **point,
}])

summary_csv = (
    RESULT_DIR
    / "xgboost_final_test_ci_calibration_summary.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False
)

print(
    f"[SAVED] Summary: {summary_csv}"
)


print("\n========================================")
print("[DONE] 95% CI + CALIBRATION COMPLETED")
print("========================================")

print(
    "Important:\n"
    "- Bootstrap được thực hiện theo subject_id.\n"
    "- Model và threshold không thay đổi.\n"
    "- Không dùng Test để tuning.\n"
    "- Tiếp theo: SHAP, fairness, error analysis."
)
