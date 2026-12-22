"""Khởi tạo các mô hình phân loại Machine Learning cho Thyroid-CDSS."""

from __future__ import annotations

from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from machine_learning.config import RANDOM_STATE, ModelNameType


def create_model(
    model_name: ModelNameType,
    random_state: int = RANDOM_STATE,
) -> BaseEstimator:
    """Khởi tạo mô hình chuẩn hóa với `class_weight='balanced'`."""
    if model_name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
        )
    raise ValueError(
        f"model_name không hợp lệ: {model_name!r}. "
        "Chỉ chấp nhận 'hist_gradient_boosting' hoặc 'random_forest'."
    )
