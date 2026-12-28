"""Additional train/validation-only learning curves for the frozen N12 RF M3.
Does not evaluate test, refit the final model files, or publish case-level data.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEY = ["primaryid", "caseid"]
G = "gerabs_reported_entry_sum"
D = "ddi_reported_entry_pair_count"
RAW = KEY + ["caseversion", "fall_reported", "age_years", "sex", "n_unique_meds"]
NUM = ["age_years", "n_unique_meds", G, D]
FEAT = NUM + ["sex"]

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="results/danh_gia_cuoi/frozen_config.json")
    p.add_argument("--gerabs", default="results/gerabs/05_ML_GHEP_GerABS_2018.csv")
    p.add_argument("--ddi", default="results/ddi/05_ML_GHEP_DDI.csv")
    p.add_argument("--split", default="BASELINE_KET_QUA/split_manifest.csv")
    p.add_argument("--out", default="results/learning_curve")
    a = p.parse_args()
    config = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    require(not config.get("verification_only", True), "Use the official final frozen config.")
    actual = {k: sha(getattr(a, k)) for k in ("gerabs", "ddi", "split")}
    for k, v in actual.items():
        require(v == config["input_hashes"][k], f"Frozen input SHA-256 mismatch: {k}")
    versions = {"sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    for k, v in versions.items():
        require(v == config["versions"][k], f"Version mismatch: {k}: {v}, expected {config['versions'][k]}")
    dtype = {k: "string" for k in KEY + ["sex"]}
    g = pd.read_csv(a.gerabs, usecols=RAW + [G, "gerabs_status"], dtype=dtype)
    d = pd.read_csv(a.ddi, usecols=RAW + [D, "ddi_status"], dtype=dtype)
    for tbl in (g,d):
        require(not tbl[KEY].isna().any().any() and not tbl.duplicated(KEY).any(), "Missing/duplicate IDs")
    req = KEY + ["split","n_reported_drugs","n_unique_meds_canonical","fall_reported_manifest"]
    manifest = pd.read_csv(a.split, usecols=req, dtype={k:"string" for k in KEY})
    require(not manifest[KEY].isna().any().any() and not manifest.caseid.duplicated().any(), "Invalid manifest")
    require(manifest.split.isin(["train","validation","test"]).all(), "Invalid split")
    # Select only the two fixed non-test subsets before joining or scoring.
    manifest = manifest[manifest.split.isin(["train","validation"])].copy()
    df = manifest.merge(g, on=KEY, how="left", validate="one_to_one", indicator=True)
    require(df["_merge"].eq("both").all(), "GerABS coverage mismatch")
    df = df.drop(columns="_merge").merge(d, on=KEY, how="left", validate="one_to_one",
                                        indicator=True,suffixes=("","_ddi"))
    require(df["_merge"].eq("both").all(), "DDI coverage mismatch")
    for c in RAW[2:]:
        x,y = df[c],df[c+"_ddi"]
        require(((x.eq(y)).fillna(False)|(x.isna()&y.isna())).all(), f"Sources differ: {c}")
    for c in ["age_years","n_unique_meds","fall_reported","caseversion",G,D]:
        df[c] = pd.to_numeric(df[c],errors="coerce")
    label = pd.to_numeric(df.fall_reported_manifest,errors="coerce")
    require(label.isin([0,1]).all() and label.eq(df.fall_reported).all(), "Label mismatch")
    counts = pd.to_numeric(df.n_reported_drugs,errors="coerce")
    require((np.isfinite(counts)&counts.gt(0)&counts.mod(1).eq(0)).all(), "Invalid medication count")
    df["n_unique_meds"] = counts
    df["sex"] = df.sex.fillna("UNKNOWN").str.upper().str.strip().where(lambda x:x.isin(["F","M"]),"UNKNOWN")
    eligible = df[G].notna()&df[D].notna()&df.gerabs_status.eq("FULLY_MAPPED_TO_ACB_SCALE")&df.ddi_status.eq("ALL_COMPONENTS_MATCHED_TO_DOWNLOAD")
    require(eligible.all() and (df[[G,D]]>=0).all().all(), "Incomplete cohort")
    require((df.age_years.isna()|df.age_years.between(65,115)).all(), "Age mismatch")
    tr = df[df.split.eq("train")].copy()
    va = df[df.split.eq("validation")].copy()
    require(len(tr)==119927 and len(va)==39975 and int(tr.fall_reported.sum())==3034 and int(va.fall_reported.sum())==1011, "Unexpected final cohort")
    settings = config["settings"]
    require(settings["n_estimators"]==100 and settings["max_depth"]==8 and settings["min_samples_leaf"]==30 and settings["random_state"]==42, "Unexpected RF settings")
    ys=tr.fall_reported.to_numpy(int)
    vy=va.fall_reported.to_numpy(int)
    rows=[]
    # Fixed stratified subsets; no hyperparameter search or test evaluation.
    for frac in [.2,.4,.6,.8,1.0]:
        indices=np.arange(len(tr))
        if frac<1:
            indices,_=train_test_split(indices,train_size=frac,stratify=ys,random_state=42)
            indices=np.sort(indices)
        sub=tr.iloc[indices]
        sy=ys[indices]
        pre=ColumnTransformer([("num",SimpleImputer(strategy="median"),NUM),
                               ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["sex"])])
        model=make_pipeline(pre,RandomForestClassifier(**settings))
        start=time.perf_counter()
        model.fit(sub[FEAT],sy)
        elapsed=time.perf_counter()-start
        for name,part,y in [("train_subset",sub,sy),("validation",va,vy)]:
            pred=model.predict_proba(part[FEAT])[:,1]
            rows.append({"train_fraction":frac,"n_train":len(sub),"split":name,"n_eval":len(y),
                         "fall_n":int(y.sum()),"roc_auc":float(roc_auc_score(y,pred)),
                         "average_precision":float(average_precision_score(y,pred)),
                         "fit_seconds":elapsed})
        print(f"Finished {frac:.0%} of Train ({len(sub)} reports)",flush=True)
    out=Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    results=pd.DataFrame(rows)
    results.to_csv(out/"learning_curve.csv",index=False,encoding="utf-8-sig")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric,label in zip(axes,["roc_auc","average_precision"],["ROC-AUC","Average Precision"]):
        for split,gr in results.groupby("split"):
            ax.plot(gr.n_train,gr[metric],"o-",label=split.replace("_"," "))
        ax.set(xlabel="Training reports",ylabel=label,title=f"M3 RF — {label}")
        ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"learning_curve.png",dpi=180)
    plt.close(fig)
    (out/"metadata.json").write_text(json.dumps({"purpose":"Supplementary learning curve using fixed frozen RF; no test evaluation or selection",
        "input_hashes":actual,"settings":settings,"versions":versions,"seed":42,
        "test_evaluated":False,"sampling":"stratified training subsets; one seed, one fixed validation subset",
        "regularization":"max_depth=8, min_samples_leaf=30","limitations":"No uncertainty bands or external validation; exploratory only."},indent=2),encoding="utf-8")
    print(results.to_string(index=False)); print("Saved:",out)

if __name__=="__main__":
    main()
