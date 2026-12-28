"""Re-run the locked XGBoost on the predefined folds; write aggregate scores only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, confusion_matrix
from xgboost import XGBClassifier

GROUPS = {
    "Full model": [],
    "Bỏ Tiền sử nhập viện": ["prior_admissions", "prior_hf_admissions", "prior_admissions_30d", "prior_admissions_90d", "prior_admissions_1y", "has_prior_admission", "days_since_last_discharge"],
    "Bỏ Xét nghiệm": [v + "_last" for v in "creatinine bun sodium potassium hemoglobin wbc platelet glucose bicarbonate chloride calcium".split()],
    "Bỏ Nhân khẩu học": "age gender insurance race marital_status".split(),
    "Bỏ Bệnh đồng mắc": "diabetes ckd copd atrial_fibrillation cad anemia n_diagnoses".split(),
    "Bỏ Nhập/Xuất viện": "los_days admission_type admission_location discharge_location n_diagnoses n_procedures".split(),
    "Bỏ Thuốc": "beta_blocker acei_arb_arni mra loop_diuretic sglt2_inhibitor".split(),
}
EXCLUDED = "subject_id hadm_id admittime dischtime readmit_30d cv_fold egfr_last sbp_last dbp_last bmi_last weight_kg_last".split()
CATEGORIES = "gender admission_type insurance race marital_status admission_location discharge_location".split()
THRESHOLD = 0.30

def run(data, output):
    df = pd.read_csv(data, compression="gzip")
    splits = {key: df[df.cv_fold.isin(folds)] for key, folds in
              {"train": [2, 3, 4], "val": [1], "test": [0]}.items()}
    assert df.groupby("subject_id").cv_fold.nunique().max() == 1
    assert [len(v) for v in splits.values()] == [42045, 14010, 14011]
    rows = []
    for label, removed in GROUPS.items():
        columns = df.drop(columns=EXCLUDED + removed).columns.tolist()
        cats = [c for c in CATEGORIES if c in columns]
        structural = [c for c in ["days_since_last_discharge"] if c in columns]
        numeric = [c for c in columns if c not in cats + structural]
        prep = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("struct", make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler()), structural),
            ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cats),
        ])
        train = splits["train"]
        x = prep.fit_transform(train[columns])
        clf = XGBClassifier(n_estimators=400, learning_rate=.03, max_depth=3,
            min_child_weight=8, subsample=.9, colsample_bytree=.7, reg_alpha=.01,
            reg_lambda=.5, scale_pos_weight=1.5, objective="binary:logistic",
            eval_metric="logloss", tree_method="hist", random_state=42, n_jobs=-1)
        clf.fit(x, train.readmit_30d)
        row = dict(variant=label, removed_columns=",".join(removed),
                   n_raw_predictors=len(columns), n_processed_features=x.shape[1], threshold=THRESHOLD)
        for key in ["val", "test"]:
            part = splits[key]
            y = part.readmit_30d
            prob = clf.predict_proba(prep.transform(part[columns]))[:, 1]
            pred = prob >= THRESHOLD
            tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
            metrics = dict(roc_auc=roc_auc_score(y, prob), pr_auc=average_precision_score(y, prob),
                f1=f1_score(y, pred), sensitivity=tp/(tp+fn), specificity=tn/(tn+fp),
                precision=tp/(tp+fp), tn=tn, fp=fp, fn=fn, tp=tp)
            row.update({f"{key}_{k}": v for k,v in metrics.items()})
        print(label, row["val_pr_auc"], row["test_f1"], flush=True)
        rows.append(row)
    results = pd.DataFrame(rows)
    for key in ["val","test"]:
        for metric in ["roc_auc","pr_auc","f1","sensitivity","specificity","precision"]:
            col = f"{key}_{metric}"
            results["delta_"+col] = results[col] - results.loc[0,col]
    results.to_csv(output,index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("ablation_rerun.csv"))
    args = parser.parse_args()
    run(args.data,args.output)