"""
Milestone 2 – Step 3: Anti-leakage Pipeline
============================================
Gói Imputer + Scaler + Model vào sklearn.Pipeline.
Imputer/Scaler chỉ fit trên Train, transform Val/Test.
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# ─── Feature type definitions ─────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "Age", "Education",
    "ADAS13", "ADAS11", "FAQTOTAL",
    "Composite_Memory", "Composite_Executive",
    "Composite_Language", "Composite_Visuospatial",
    "Hippocampus_Total", "Ventricles_Total",
    "Entorhinal_Thickness_Avg", "BrainSegVol_to_eTIV_combat",
    "APOE4_Count",
]

CATEGORICAL_FEATURES = ["Sex", "Ethnicity", "Race"]

# Cộng thêm MMSE/CDR khi chạy cấu hình "có leakage" (ablation)
LEAKAGE_NUMERIC = ["MMSCORE", "CDRSB"]


def build_preprocessor(numeric_feats, cat_feats, imputer_strategy="mean"):
    """
    Tạo ColumnTransformer:
      - Numeric  : Impute (mean/knn/mice) → StandardScaler
      - Categorical: Impute(most_frequent) → OrdinalEncoder

    ⚠ Fit CHỈ trên train; transform val/test trong Pipeline.
    """
    if imputer_strategy == "knn":
        num_imputer = KNNImputer(n_neighbors=5)
    else:                      # "mean" hoặc fallback
        num_imputer = SimpleImputer(strategy="mean")

    numeric_pipeline = Pipeline([
        ("imputer", num_imputer),
        ("scaler",  StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline,  numeric_feats),
            ("cat", cat_pipeline,      cat_feats),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_pipeline(model, numeric_feats=NUMERIC_FEATURES,
                   cat_feats=CATEGORICAL_FEATURES,
                   imputer_strategy="mean"):
    """
    Trả về sklearn.Pipeline hoàn chỉnh:
      preprocessor (chỉ fit trên Train) → model

    === CODE SNIPPET CHO SLIDE ===
    pipe = build_pipeline(
        model=LogisticRegression(class_weight='balanced', max_iter=1000),
        imputer_strategy='knn',   # hoặc 'mean'
    )
    pipe.fit(X_train, y_train)    # Imputer/Scaler fit TRÊN TRAIN
    pipe.predict(X_val)           # Transform val/test KHÔNG fit lại
    ==============================
    """
    preprocessor = build_preprocessor(numeric_feats, cat_feats, imputer_strategy)
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   model),
    ])
    return pipe


# ─── Pre-built pipelines ──────────────────────────────────────────────────────
def make_lr_pipeline(imputer_strategy="mean", C=1.0,
                     numeric_feats=NUMERIC_FEATURES,
                     cat_feats=CATEGORICAL_FEATURES):
    return build_pipeline(
        model=LogisticRegression(
            class_weight="balanced", max_iter=2000,
            C=C, solver="lbfgs",
            random_state=42,
        ),
        numeric_feats=numeric_feats,
        cat_feats=cat_feats,
        imputer_strategy=imputer_strategy,
    )


def make_rf_pipeline(imputer_strategy="mean", n_estimators=300,
                     numeric_feats=NUMERIC_FEATURES,
                     cat_feats=CATEGORICAL_FEATURES):
    return build_pipeline(
        model=RandomForestClassifier(
            class_weight="balanced", n_estimators=n_estimators,
            max_depth=None, min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        ),
        numeric_feats=numeric_feats,
        cat_feats=cat_feats,
        imputer_strategy=imputer_strategy,
    )


if __name__ == "__main__":
    # Quick smoke-test
    from m2_feature_selection import load_and_prep, ALL_FEATURES, TARGET_COL, DATA_PATH
    df = load_and_prep(DATA_PATH)
    avail = [c for c in ALL_FEATURES if c in df.columns]
    X = df[avail]
    y = df[TARGET_COL]

    pipe = make_lr_pipeline(imputer_strategy="mean")
    pipe.fit(X, y)
    preds = pipe.predict(X)
    print(f"Smoke test OK – unique preds: {set(preds)}")
    print("\n=== PIPELINE STRUCTURE (cho slide) ===")
    print(pipe)
