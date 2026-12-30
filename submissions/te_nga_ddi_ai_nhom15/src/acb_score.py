"""
Anticholinergic Cognitive Burden (ACB) score from NHANES prescription data, and its link to falls.

Scale: Anticholinergic Cognitive Burden Scale, 2012 update (Boustani et al. 2008; Campbell et al. 2013).
(c) 2008, 2012 Regenstrief Institute, Inc. — use subject to the ACB Scale Terms of Use
(agingbraincare.org). Cite both papers if you use it in your report.

  per drug : 1 = possible anticholinergic, 2 or 3 = definite anticholinergic (3 = may cause delirium)
  per person: ACB = sum of the scores of the DISTINCT ingredients they take
  clinically relevant: total ACB >= 3

Put next to nhanes_pipeline.py and run (VS Code Run button works), or:
    python acb_score.py --data nhanes
Outputs in output_nhanes/: acb_per_person.csv, acb_drug_matches.csv, acb_results.csv
"""
import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nhanes_pipeline import FRID_CLASSES, build, load

ACB = {
    1: ["alimemazine", "alverine", "alprazolam", "aripiprazole", "asenapine", "atenolol", "bupropion",
        "captopril", "cetirizine", "chlorthalidone", "cimetidine", "clidinium", "clorazepate", "codeine",
        "colchicine", "desloratadine", "diazepam", "digoxin", "dipyridamole", "disopyramide", "fentanyl",
        "furosemide", "fluvoxamine", "haloperidol", "hydralazine", "hydrocortisone", "iloperidone",
        "isosorbide", "levocetirizine", "loperamide", "loratadine", "metoprolol", "morphine", "nifedipine",
        "paliperidone", "prednisone", "quinidine", "ranitidine", "risperidone", "theophylline", "trazodone",
        "triamterene", "venlafaxine", "warfarin"],
    2: ["amantadine", "belladonna", "carbamazepine", "cyclobenzaprine", "cyproheptadine", "loxapine",
        "meperidine", "methotrimeprazine", "molindone", "nefopam", "oxcarbazepine", "pimozide"],
    3: ["amitriptyline", "amoxapine", "atropine", "benztropine", "brompheniramine", "carbinoxamine",
        "chlorpheniramine", "chlorpromazine", "clemastine", "clomipramine", "clozapine", "darifenacin",
        "desipramine", "dicyclomine", "dimenhydrinate", "diphenhydramine", "doxepin", "doxylamine",
        "fesoterodine", "flavoxate", "hydroxyzine", "hyoscyamine", "imipramine", "meclizine", "methocarbamol",
        "nortriptyline", "olanzapine", "orphenadrine", "oxybutynin", "paroxetine", "perphenazine",
        "promethazine", "propantheline", "propiverine", "quetiapine", "scopolamine", "solifenacin",
        "thioridazine", "tolterodine", "trifluoperazine", "trihexyphenidyl", "trimipramine", "trospium"],
}
# whole-word patterns: stops "trimipramine" also matching "imipramine"
ACB_PATTERNS = [(re.compile(rf"\b{d}\b"), d, s) for s, drugs in ACB.items() for d in drugs]


def acb_matches(drug_name: str) -> dict[str, int]:
    """{acb_drug: score} for every ACB ingredient in one product name (combos split on ';')."""
    hits = {}
    for ing in str(drug_name).lower().split(";"):
        for pat, d, s in ACB_PATTERNS:
            if pat.search(ing):
                hits[d] = s
    return hits


def person_acb(rx: pd.DataFrame, exclude_vestibular: bool = True):
    rx = rx.copy()
    rx["drug_name"] = rx.drug_name.fillna("").str.strip()
    rx = rx[(rx.drug_name != "") & ~rx.drug_name.isin(["55555", "77777", "99999"])]
    rx["hits"] = rx.drug_name.map(acb_matches)
    e = rx[["SEQN", "drug_name", "hits"]].assign(item=rx.hits.map(lambda h: list(h.items()))).explode("item")
    e = e.dropna(subset=["item"])
    e["acb_drug"], e["acb"] = e.item.str[0], e.item.str[1].astype(int)
    e = e.drop_duplicates(["SEQN", "acb_drug"])                 # same ingredient twice counts once
    if exclude_vestibular:                                      # prescribed FOR dizziness -> reverse causation
        e = e[~e.acb_drug.isin(["meclizine", "dimenhydrinate", "scopolamine"])]
    per = e.groupby("SEQN").agg(acb_total=("acb", "sum"),
                                n_acb_possible=("acb", lambda s: int((s == 1).sum())),
                                n_acb_definite=("acb", lambda s: int((s >= 2).sum())))
    return per, e[["SEQN", "drug_name", "acb_drug", "acb"]]


def main():
    default_data = HERE / "nhanes" if (HERE / "nhanes").is_dir() else HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=default_data)
    ap.add_argument("--out", type=Path, default=HERE / "output_nhanes")
    ap.add_argument("--keep-vestibular", action="store_true",
                    help="count meclizine/dimenhydrinate/scopolamine (prescribed for dizziness) in ACB")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    demo, baq, rx, cycles = load(args.data)
    df, _ = build(demo, baq, rx, cycles)
    per, matches = person_acb(rx[rx.SEQN.isin(df.SEQN)], exclude_vestibular=not args.keep_vestibular)
    df = df.merge(per, left_on="SEQN", right_index=True, how="left")
    df[["acb_total", "n_acb_possible", "n_acb_definite"]] = df[["acb_total", "n_acb_possible",
                                                                "n_acb_definite"]].fillna(0).astype(int)
    df["acb_cat"] = pd.cut(df.acb_total, [-1, 0, 2, 100], labels=["0", "1-2", ">=3"])
    df["acb_ge3"] = (df.acb_total >= 3).astype(int)

    # ---- 1. which drugs drove the score
    top = matches.groupby(["acb_drug", "acb"]).SEQN.nunique().rename("people").reset_index()
    print("[1] Most common ACB drugs in the sample:")
    print(top.sort_values("people", ascending=False).head(15).to_string(index=False))

    # ---- 2. distribution and crude fall rates
    g = df.groupby("acb_cat", observed=True).fall.agg(people="size", falls="sum", fall_rate="mean")
    print("\n[2] ACB category -> fall rate (crude):")
    print(g.round(3).to_string())

    # ---- 3. adjusted associations: per point, and ACB >= 3
    rows = []
    for name, cols in {"ACB per 1-point increase": ["acb_total"],
                       "ACB >= 3 vs < 3": ["acb_ge3"],
                       "per definite anticholinergic (score 2-3)": ["n_acb_definite", "n_acb_possible"]}.items():
        for adj_label, adj in {"age+sex": ["age", "male"], "age+sex+n_drugs": ["age", "male", "n_rx"]}.items():
            X = sm.add_constant(df[adj + cols].astype(float))
            fit = sm.Logit(df.fall, X).fit(disp=0)
            lo, hi = np.exp(fit.conf_int().loc[cols[0]])
            rows.append({"exposure": name, "adjusted_for": adj_label, "OR": np.exp(fit.params[cols[0]]),
                         "CI_low": lo, "CI_high": hi, "p": fit.pvalues[cols[0]]})
    res = pd.DataFrame(rows)
    print("\n[3] Adjusted odds ratios:")
    print(res.round(3).to_string(index=False))

    # ---- 4. does ACB improve the prediction model?
    y = df.fall.to_numpy()
    def cv_auc(cols):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))
        return np.mean([roc_auc_score(y, cross_val_predict(m, df[cols].to_numpy(float), y, method="predict_proba",
                        cv=StratifiedKFold(5, shuffle=True, random_state=s))[:, 1]) for s in range(10)])
    base = ["age", "male", "n_rx"]
    classes = base + list(FRID_CLASSES)
    aucs = {"age+sex+n_drugs": cv_auc(base), "+ ACB total": cv_auc(base + ["acb_total"]),
            "age+sex+n_drugs+classes (final model)": cv_auc(classes),
            "final model + ACB total": cv_auc(classes + ["acb_total"])}
    print("\n[4] Cross-validated ROC-AUC (mean of 10 x 5-fold):")
    for k, v in aucs.items():
        print(f"    {k:40s} {v:.3f}")

    df[["SEQN", "fall", "age", "male", "n_rx", "acb_total", "n_acb_possible", "n_acb_definite",
        "acb_cat"]].to_csv(args.out / "acb_per_person.csv", index=False)
    matches.to_csv(args.out / "acb_drug_matches.csv", index=False)
    res.to_csv(args.out / "acb_results.csv", index=False)
    print(f"\n[out] acb_per_person.csv, acb_drug_matches.csv, acb_results.csv in {args.out}")


if __name__ == "__main__":
    main()
