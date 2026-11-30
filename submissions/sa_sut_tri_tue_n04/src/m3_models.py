"""
Milestone 3 – Module: Proposed Models & Advanced Imputation Pipelines
====================================================================
Định nghĩa:
1. Advanced Imputers:
   - missForest (IterativeImputer with ExtraTreesRegressor)
   - MICE (IterativeImputer with BayesianRidge)
   - KNNImputer
   - SimpleImputer (Mean / Median)
   - Native NaN routing (không impute trước cho GBDT)

2. Proposed Classifiers:
   - LightGBM Classifier (class_weight='balanced')
   - XGBoost Classifier (class-weighted via sample_weight)
   - Voting / Stacking Ensemble (LGBM + XGB + RF)
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer

import lightgbm as lgb
import xgboost as xgb

SEED = 42

class PassthroughImputer(BaseEstimator, TransformerMixin):
    """Giữ nguyên NaN cho các thuật toán GBDT có cơ chế Native NaN handling."""
    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else len(X[0])
        self.is_fitted_ = True
        return self
    def transform(self, X):
        return X.copy() if hasattr(X, "copy") else np.array(X, copy=True)


def get_imputer(strategy="mice", seed=SEED):
    """
    Trả về bộ Imputer cho biến số:
      - 'mean': SimpleImputer(strategy='mean')
      - 'knn': KNNImputer(n_neighbors=5)
      - 'mice': IterativeImputer(estimator=BayesianRidge(), max_iter=10)
      - 'missforest': IterativeImputer(estimator=ExtraTreesRegressor(), max_iter=5)
      - 'native': PassthroughImputer() - giữ nguyên NaN
    """
    if strategy == "missforest":
        return IterativeImputer(
            estimator=ExtraTreesRegressor(n_estimators=30, max_depth=10, random_state=seed, n_jobs=-1),
            max_iter=5,
            random_state=seed,
            tol=1e-3,
            initial_strategy="mean",
            skip_complete=True
        )
    elif strategy == "mice":
        return IterativeImputer(
            max_iter=10,
            random_state=seed,
            tol=1e-3,
            initial_strategy="mean",
            skip_complete=True
        )
    elif strategy == "knn":
        return KNNImputer(n_neighbors=5)
    elif strategy == "native":
        return PassthroughImputer()
    else:
        return SimpleImputer(strategy="mean")


def build_m3_preprocessor(numeric_cols, categorical_cols, imputer_strategy="missforest", scale_numeric=True):
    """
    Xây dựng ColumnTransformer tiền xử lý:
    - Nhánh số: Imputer -> (Optional StandardScaler)
    - Nhánh phân loại: SimpleImputer(most_frequent) -> OrdinalEncoder
    """
    num_imp = get_imputer(imputer_strategy)
    num_steps = [("imputer", num_imp)]
    if scale_numeric and imputer_strategy != "native":
        num_steps.append(("scaler", StandardScaler()))

    num_pipeline = Pipeline(num_steps)

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric_cols),
            ("cat", cat_pipeline, categorical_cols)
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )
    return preprocessor


from sklearn.preprocessing import StandardScaler, OrdinalEncoder, LabelEncoder
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin

class StringLabelXGBClassifier(ClassifierMixin, BaseEstimator):
    """Wrapper cho XGBoost để tự động encode/decode nhãn chuỗi (CN, MCI, AD)."""
    def __init__(self, n_estimators=200, learning_rate=0.03, max_depth=4, random_state=SEED, eval_metric="mlogloss", tree_method="hist", verbosity=0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.eval_metric = eval_metric
        self.tree_method = tree_method
        self.verbosity = verbosity
        self.model = None
        self.le = None

    def fit(self, X, y, **fit_params):
        self.le = LabelEncoder()
        y_enc = self.le.fit_transform(y)
        self.classes_ = self.le.classes_
        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            random_state=self.random_state,
            eval_metric=self.eval_metric,
            tree_method=self.tree_method,
            verbosity=self.verbosity
        )
        self.model.fit(X, y_enc, **fit_params)
        return self

    def predict(self, X):
        preds = self.model.predict(X)
        return self.le.inverse_transform(preds)

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def get_classifier(model_name="lightgbm", balanced=True, seed=SEED):
    """
    Khởi tạo mô hình phân loại:
    - 'lightgbm': LightGBM Classifier
    - 'xgboost': XGBoost Classifier
    - 'randomforest': RandomForestClassifier
    - 'ensemble': VotingClassifier (LGBM + XGB + RF soft voting)
    """
    cw = "balanced" if balanced else None

    if model_name == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=5,
            num_leaves=24,
            class_weight=cw,
            random_state=seed,
            verbosity=-1
        )
    elif model_name == "xgboost":
        return StringLabelXGBClassifier(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=4,
            random_state=seed,
            eval_metric="mlogloss",
            tree_method="hist",
            verbosity=0
        )
    elif model_name == "randomforest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            class_weight=cw,
            random_state=seed,
            n_jobs=-1
        )
    elif model_name == "ensemble":
        clf_lgb = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, max_depth=5, class_weight=cw, random_state=seed, verbosity=-1)
        clf_rf = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight=cw, random_state=seed, n_jobs=-1)
        clf_xgb = StringLabelXGBClassifier(n_estimators=150, learning_rate=0.03, max_depth=4, random_state=seed, eval_metric="mlogloss", verbosity=0)
        return VotingClassifier(
            estimators=[("lgb", clf_lgb), ("rf", clf_rf), ("xgb", clf_xgb)],
            voting="soft"
        )
    else:
        return LogisticRegression(class_weight=cw, max_iter=2000, random_state=seed)


def build_m3_pipeline(model_name="lightgbm", imputer_strategy="missforest",
                      numeric_cols=None, categorical_cols=None,
                      balanced=True, seed=SEED):
    """Đóng gói Preprocessor và Classifier vào sklearn.pipeline.Pipeline."""
    scale = (model_name in ["logistic_regression", "ensemble"])
    preproc = build_m3_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
        imputer_strategy=imputer_strategy,
        scale_numeric=scale
    )
    clf = get_classifier(model_name=model_name, balanced=balanced, seed=seed)
    return Pipeline([
        ("preprocessor", preproc),
        ("classifier", clf)
    ])
