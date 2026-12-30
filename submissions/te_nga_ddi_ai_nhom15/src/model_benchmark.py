"""
Benchmark alternative models against logistic regression for fall-risk prediction.

Same features as the final model (age, sex, number of drugs, 15 drug classes), same repeated
stratified CV for every model, so differences are comparable. All models are trained WITHOUT
class weights so their probabilities can be compared for calibration too.

Put next to nhanes_pipeline.py and train_fall_model.py and run (VS Code Run button works).
Optional extras (skipped automatically if not installed):  pip install xgboost interpret
Output: output_nhanes/model_benchmark.csv
"""
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from nhanes_pipeline import build, load
from train_fall_model import FEATURES

REPEATS, FOLDS = 3, 5


def models():
    age_idx = [FEATURES.index("age")]
    rest = [i for i in range(len(FEATURES)) if i not in age_idx]
    m = {
        "Logistic regression (L2) [current]": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)),
        "Logistic regression (L1 / lasso)": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=3000)),
        "Logistic regression + age spline": lambda: make_pipeline(
            ColumnTransformer([("age", SplineTransformer(n_knots=4, degree=3), age_idx),
                               ("rest", "passthrough", rest)]),
            StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)),
        "Random forest": lambda: RandomForestClassifier(
            500, min_samples_leaf=20, max_features="sqrt", random_state=0, n_jobs=-1),
        "Gradient boosting (sklearn HGB)": lambda: HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0, random_state=0),
    }
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = lambda: XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, reg_lambda=2.0, eval_metric="logloss", random_state=0, n_jobs=2)
    except ImportError:
        print("[skip] xgboost not installed")
    try:
        from interpret.glassbox import ExplainableBoostingClassifier
        m["Explainable Boosting Machine (EBM)"] = lambda: ExplainableBoostingClassifier(
            interactions=10, random_state=0, n_jobs=2)
    except ImportError:
        print("[skip] interpret not installed")
    return m


def calib_slope(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    return sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]


def main():
    data = HERE / "nhanes" if (HERE / "nhanes").is_dir() else HERE
    out = HERE / "output_nhanes"
    out.mkdir(exist_ok=True)
    demo, baq, rx, cycles = load(data)
    df, _ = build(demo, baq, rx, cycles)
    X = df[FEATURES].to_numpy(float)
    y = df.fall.to_numpy()

    rows, per_repeat = [], {}
    for name, make in models().items():
        t0 = time.time()
        aucs = []
        oof_all = np.zeros((REPEATS, len(y)))
        for r in range(REPEATS):
            cv = StratifiedKFold(FOLDS, shuffle=True, random_state=r)
            for tr, te in cv.split(X, y):
                oof_all[r, te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y, oof_all[r]))
        p = oof_all.mean(axis=0)
        per_repeat[name] = np.array(aucs)
        rows.append({"model": name, "ROC_AUC": np.mean(aucs), "AUC_sd": np.std(aucs),
                     "PR_AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
                     "calib_slope": calib_slope(y, p), "seconds": time.time() - t0})
        print(f"  done: {name} ({rows[-1]['seconds']:.0f}s)")

    res = pd.DataFrame(rows).set_index("model")
    ref = per_repeat["Logistic regression (L2) [current]"]
    res["AUC_diff_vs_LR"] = [np.mean(per_repeat[m] - ref) for m in res.index]   # paired by CV split
    res = res.sort_values("ROC_AUC", ascending=False)
    pd.set_option("display.width", 160)
    print(f"\n{REPEATS}x{FOLDS}-fold CV, n={len(y)}, falls={y.sum()}  "
          f"(Brier reference = {y.mean()*(1-y.mean()):.4f}; ideal calibration slope = 1)")
    print(res.round(4).to_string())
    res.to_csv(out / "model_benchmark.csv")

    # EBM: which pairwise interactions did it find? (relevant to the drug-combination question)
    if "Explainable Boosting Machine (EBM)" in res.index:
        from interpret.glassbox import ExplainableBoostingClassifier
        ebm = ExplainableBoostingClassifier(interactions=10, random_state=0, n_jobs=2).fit(
            pd.DataFrame(X, columns=FEATURES), y)
        imp = pd.Series(ebm.term_importances(), index=ebm.term_names_).sort_values(ascending=False)
        print("\nEBM term importances (mean |contribution| in log-odds) — top 12:")
        print(imp.head(12).round(4).to_string())
        print("\nPairwise interactions EBM selected:")
        print(imp[[" & " in t for t in imp.index]].round(4).to_string())


if __name__ == "__main__":
    main()
