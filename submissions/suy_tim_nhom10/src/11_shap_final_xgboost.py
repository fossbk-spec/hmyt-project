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
        "rồi chạy lại file 11_shap_final_xgboost.py\n"
    ) from e

try:
    import shap
except ImportError as e:
    raise ImportError(
        "\nChưa cài SHAP.\n"
        "Hãy chạy:\n"
        "    python -m pip install shap\n"
        "rồi chạy lại file 11_shap_final_xgboost.py\n"
    ) from e

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG - LOCKED FINAL MODEL
# ============================================================

RANDOM_STATE = 42
SHAP_SAMPLE_SIZE = 3000
TOP_N = 20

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
# HELPER
# ============================================================

def clean_feature_name(name):
    """
    Làm tên feature dễ đọc hơn khi vẽ hình.
    """
    for prefix in ("num__", "struct__", "cat__"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return name


def to_dense(x):
    if hasattr(x, "toarray"):
        return x.toarray()
    return np.asarray(x)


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

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()
display_feature_names = [
    clean_feature_name(x)
    for x in feature_names
]

print(f"Processed Train: {X_train_processed.shape}")
print(f"Processed Test:  {X_test_processed.shape}")
print(f"Transformed features: {len(feature_names)}")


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

print("[PASSED] Locked final model trained.")
print(f"Locked threshold: {FINAL_THRESHOLD:.2f}")


# ============================================================
# 6. SELECT RANDOM TEST SAMPLE FOR GLOBAL SHAP
# ============================================================

print("\n[6/8] Selecting Test sample for SHAP...")

rng = np.random.default_rng(RANDOM_STATE)

n_shap = min(
    SHAP_SAMPLE_SIZE,
    len(test_df)
)

sample_positions = np.sort(
    rng.choice(
        len(test_df),
        size=n_shap,
        replace=False
    )
)

X_shap = X_test_processed[
    sample_positions
]

X_shap_dense = to_dense(X_shap)

sample_meta = pd.DataFrame({
    "row_position_in_test": sample_positions,
    "subject_id": test_df.iloc[
        sample_positions
    ]["subject_id"].to_numpy(),
    "hadm_id": test_df.iloc[
        sample_positions
    ]["hadm_id"].to_numpy(),
    "y_true": y_test.iloc[
        sample_positions
    ].to_numpy(),
    "predicted_probability": test_prob[
        sample_positions
    ],
    "predicted_class": test_pred[
        sample_positions
    ],
})

sample_meta_csv = (
    RESULT_DIR
    / "xgboost_shap_sample_metadata.csv"
)

sample_meta.to_csv(
    sample_meta_csv,
    index=False
)

print(f"SHAP sample size: {n_shap:,}")
print(f"[SAVED] Sample metadata: {sample_meta_csv}")


# ============================================================
# 7. GLOBAL SHAP
# ============================================================

print("\n[7/8] Computing SHAP values...")

explainer = shap.TreeExplainer(
    final_model
)

shap_values = explainer.shap_values(
    X_shap_dense
)

# Compatibility across SHAP versions
if isinstance(shap_values, list):
    if len(shap_values) == 2:
        shap_values = shap_values[1]
    else:
        shap_values = shap_values[0]

shap_values = np.asarray(shap_values)

print(f"SHAP matrix shape: {shap_values.shape}")

assert shap_values.shape[0] == X_shap_dense.shape[0]
assert shap_values.shape[1] == len(feature_names)

# ------------------------------------------------------------
# GLOBAL IMPORTANCE TABLE
# ------------------------------------------------------------

mean_abs_shap = np.mean(
    np.abs(shap_values),
    axis=0
)

mean_signed_shap = np.mean(
    shap_values,
    axis=0
)

global_df = pd.DataFrame({
    "feature": feature_names,
    "display_feature": display_feature_names,
    "mean_abs_shap": mean_abs_shap,
    "mean_signed_shap": mean_signed_shap,
}).sort_values(
    "mean_abs_shap",
    ascending=False
)

global_csv = (
    RESULT_DIR
    / "xgboost_shap_global_importance.csv"
)

global_df.to_csv(
    global_csv,
    index=False
)

print(f"[SAVED] Global SHAP importance: {global_csv}")

print("\nTop 20 global SHAP features:")
print(
    global_df.head(TOP_N)[
        [
            "display_feature",
            "mean_abs_shap",
            "mean_signed_shap",
        ]
    ].to_string(index=False)
)

# ------------------------------------------------------------
# SHAP BAR PLOT
# ------------------------------------------------------------

plt.figure(figsize=(9, 7))

shap.summary_plot(
    shap_values,
    X_shap_dense,
    feature_names=display_feature_names,
    plot_type="bar",
    max_display=TOP_N,
    show=False,
)

plt.title(
    "Final XGBoost - Global SHAP Importance"
)

plt.tight_layout()

bar_png = (
    RESULT_DIR
    / "xgboost_shap_global_bar.png"
)

plt.savefig(
    bar_png,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"[SAVED] SHAP bar plot: {bar_png}")

# ------------------------------------------------------------
# SHAP BEESWARM
# ------------------------------------------------------------

plt.figure(figsize=(10, 8))

shap.summary_plot(
    shap_values,
    X_shap_dense,
    feature_names=display_feature_names,
    max_display=TOP_N,
    show=False,
)

plt.title(
    "Final XGBoost - SHAP Beeswarm"
)

plt.tight_layout()

beeswarm_png = (
    RESULT_DIR
    / "xgboost_shap_beeswarm.png"
)

plt.savefig(
    beeswarm_png,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"[SAVED] SHAP beeswarm: {beeswarm_png}")


# ============================================================
# 8. LOCAL SHAP FOR REPRESENTATIVE CASES
# ============================================================

print("\n[8/8] Creating local SHAP explanations...")

test_local = pd.DataFrame({
    "position": np.arange(len(test_df)),
    "y_true": y_test.to_numpy(),
    "prob": test_prob,
    "pred": test_pred,
})

case_candidates = {
    "TP": test_local[
        (test_local["y_true"] == 1)
        & (test_local["pred"] == 1)
    ],
    "FP": test_local[
        (test_local["y_true"] == 0)
        & (test_local["pred"] == 1)
    ],
    "FN": test_local[
        (test_local["y_true"] == 1)
        & (test_local["pred"] == 0)
    ],
    "TN": test_local[
        (test_local["y_true"] == 0)
        & (test_local["pred"] == 0)
    ],
}

# Chọn các case dễ diễn giải:
# TP / FP: dự đoán nguy cơ cao nhất
# FN: xác suất gần threshold nhất nhưng vẫn dưới threshold
# TN: dự đoán nguy cơ thấp nhất
selected = {}

if len(case_candidates["TP"]) > 0:
    selected["TP"] = int(
        case_candidates["TP"]
        .sort_values("prob", ascending=False)
        .iloc[0]["position"]
    )

if len(case_candidates["FP"]) > 0:
    selected["FP"] = int(
        case_candidates["FP"]
        .sort_values("prob", ascending=False)
        .iloc[0]["position"]
    )

if len(case_candidates["FN"]) > 0:
    selected["FN"] = int(
        case_candidates["FN"]
        .assign(
            distance=lambda x:
                np.abs(x["prob"] - FINAL_THRESHOLD)
        )
        .sort_values("distance")
        .iloc[0]["position"]
    )

if len(case_candidates["TN"]) > 0:
    selected["TN"] = int(
        case_candidates["TN"]
        .sort_values("prob", ascending=True)
        .iloc[0]["position"]
    )

base_value = explainer.expected_value

if isinstance(base_value, (list, np.ndarray)):
    base_value = np.asarray(base_value).reshape(-1)

    if len(base_value) == 2:
        base_value = float(base_value[1])
    else:
        base_value = float(base_value[0])
else:
    base_value = float(base_value)

local_summary_rows = []

for label, pos in selected.items():

    x_one = X_test_processed[
        pos:pos + 1
    ]

    x_one_dense = to_dense(
        x_one
    )

    sv_one = explainer.shap_values(
        x_one_dense
    )

    if isinstance(sv_one, list):
        if len(sv_one) == 2:
            sv_one = sv_one[1]
        else:
            sv_one = sv_one[0]

    sv_one = np.asarray(
        sv_one
    )[0]

    local_df = pd.DataFrame({
        "feature": feature_names,
        "display_feature": display_feature_names,
        "transformed_value": x_one_dense[0],
        "shap_value": sv_one,
        "abs_shap": np.abs(sv_one),
    }).sort_values(
        "abs_shap",
        ascending=False
    )

    local_csv = (
        RESULT_DIR
        / f"xgboost_shap_local_{label}.csv"
    )

    local_df.to_csv(
        local_csv,
        index=False
    )

    subject_id = test_df.iloc[
        pos
    ]["subject_id"]

    hadm_id = test_df.iloc[
        pos
    ]["hadm_id"]

    y_true_case = int(
        y_test.iloc[pos]
    )

    prob_case = float(
        test_prob[pos]
    )

    pred_case = int(
        test_pred[pos]
    )

    local_summary_rows.append({
        "case": label,
        "subject_id": subject_id,
        "hadm_id": hadm_id,
        "y_true": y_true_case,
        "predicted_probability": prob_case,
        "predicted_class": pred_case,
    })

    explanation = shap.Explanation(
        values=sv_one,
        base_values=base_value,
        data=x_one_dense[0],
        feature_names=display_feature_names,
    )

    shap.plots.waterfall(
        explanation,
        max_display=15,
        show=False
    )

    plt.title(
        f"SHAP {label} case | "
        f"p={prob_case:.3f} | "
        f"threshold={FINAL_THRESHOLD:.2f}"
    )

    plt.tight_layout()

    waterfall_png = (
        RESULT_DIR
        / f"xgboost_shap_waterfall_{label}.png"
    )

    plt.savefig(
        waterfall_png,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"[SAVED] {label}: "
        f"{waterfall_png}"
    )

local_summary_df = pd.DataFrame(
    local_summary_rows
)

local_summary_csv = (
    RESULT_DIR
    / "xgboost_shap_local_cases_summary.csv"
)

local_summary_df.to_csv(
    local_summary_csv,
    index=False
)

print(
    f"[SAVED] Local case summary: "
    f"{local_summary_csv}"
)

print("\n========================================")
print("[DONE] SHAP ANALYSIS COMPLETED")
print("========================================")

print(
    "Generated outputs:\n"
    "- Global mean(|SHAP|) importance table\n"
    "- SHAP bar plot\n"
    "- SHAP beeswarm plot\n"
    "- Local waterfall explanations for TP / FP / FN / TN\n"
    "- Local SHAP contribution CSVs\n"
)

print(
    "Important:\n"
    "- Model and threshold remain locked.\n"
    "- SHAP is used only for interpretation.\n"
    "- Do not use SHAP results to retune the Test model."
)
