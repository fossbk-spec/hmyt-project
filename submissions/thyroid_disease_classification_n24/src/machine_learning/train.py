"""Huấn luyện mô hình cuối cùng trên 100% tập phát triển và đánh giá trên held-out test.

Lưu toàn bộ artifacts vào `machine_learning/artifacts/`:
- `th1_hist_gradient_boosting.joblib`
- `th1_random_forest.joblib`
- `th2_hist_gradient_boosting.joblib`
- `th2_random_forest.joblib`
- `model_metadata.json`
- `test_results.json`
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import sklearn
from sklearn.pipeline import Pipeline

from machine_learning.config import (
    ARTIFACTS_DIR,
    CLASSES,
    KNN_K,
    KNN_WEIGHTS,
    N_REPEATS,
    N_SPLITS,
    RANDOM_STATE,
    TEST_DATA_PATH,
    TH1_FEATURES,
    TH2_FEATURES,
    TRAIN_DATA_PATH,
    FeatureSetType,
    ModelNameType,
)
from machine_learning.evaluate import compute_multiclass_metrics, run_repeated_cv
from machine_learning.models import create_model
from machine_learning.preprocessing import StatelessCleaner, ThyroidPreprocessor, read_allhypo_raw


def train_and_evaluate(
    train_path: Path | str = TRAIN_DATA_PATH,
    test_path: Path | str = TEST_DATA_PATH,
    artifacts_dir: Path | str = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Chạy 15-fold CV, huấn luyện final models cho TH1/TH2 và đánh giá trên held-out test."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_train = read_allhypo_raw(train_path, "train")
    raw_test = read_allhypo_raw(test_path, "test")
    train_df, test_df, prep_log = StatelessCleaner.clean_datasets(raw_train, raw_test)

    y_train = train_df["y"].to_numpy()
    y_test = test_df["y"].to_numpy()

    feature_sets: tuple[FeatureSetType, ...] = ("TH1", "TH2")
    model_names: tuple[ModelNameType, ...] = ("hist_gradient_boosting", "random_forest")

    cv_results: dict[str, Any] = {}
    test_results: dict[str, Any] = {}
    saved_artifacts: dict[str, str] = {}

    for fs in feature_sets:
        cv_results[fs] = run_repeated_cv(
            X_train=train_df,
            y_train=y_train,
            feature_set=fs,
            model_names=model_names,
            n_splits=N_SPLITS,
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
        )

        test_results[fs] = {}
        for mname in model_names:
            pipe = Pipeline(
                steps=[
                    ("preprocessor", ThyroidPreprocessor(feature_set=fs)),
                    ("classifier", create_model(mname, random_state=RANDOM_STATE)),
                ]
            )
            pipe.fit(train_df, y_train)

            y_pred = pipe.predict(test_df)
            y_prob = pipe.predict_proba(test_df)
            metrics = compute_multiclass_metrics(y_test, y_pred, y_prob=y_prob)

            artifact_filename = f"{fs.lower()}_{mname}.joblib"
            artifact_path = out_dir / artifact_filename
            joblib.dump(pipe, artifact_path)

            saved_artifacts[f"{fs}_{mname}"] = artifact_filename
            test_results[fs][mname] = {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in metrics.items()
            }

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "random_state": RANDOM_STATE,
        "cv_config": {"n_splits": N_SPLITS, "n_repeats": N_REPEATS, "total_folds": N_SPLITS * N_REPEATS},
        "imputer_config": {"type": "KNNMissingImputer", "k": KNN_K, "weights": KNN_WEIGHTS},
        "classes": list(CLASSES),
        "feature_sets": {
            "TH1": list(TH1_FEATURES),
            "TH2": list(TH2_FEATURES),
        },
        "prep_log": prep_log,
        "artifacts": saved_artifacts,
    }

    results_payload = {
        "metadata": {
            "random_state": RANDOM_STATE,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "classes": list(CLASSES),
        },
        "cv_results_15fold": cv_results,
        "held_out_test_results": test_results,
    }

    (out_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (out_dir / "test_results.json").write_text(
        json.dumps(results_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return results_payload


if __name__ == "__main__":
    res = train_and_evaluate()
    print("=== 15-FOLD CV SUMMARY ===")
    for fs, models_dict in res["cv_results_15fold"].items():
        for mname, info in models_dict.items():
            m = info["metrics"]
            print(
                f"{fs} | {mname:22s} | Macro-F1: {m['macro_f1']['summary']} | "
                f"Macro-Recall: {m['macro_recall']['summary']} | PR-AUC: {m['ovr_pr_auc']['summary']}"
            )
    print("\n=== HELD-OUT TEST SUMMARY ===")
    for fs, models_dict in res["held_out_test_results"].items():
        for mname, m in models_dict.items():
            print(
                f"{fs} | {mname:22s} | Macro-F1: {m['macro_f1']:.2f}% | "
                f"Macro-Recall: {m['macro_recall']:.2f}% | PR-AUC: {m['ovr_pr_auc']:.2f}%"
            )
