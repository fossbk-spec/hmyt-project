import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

parser = argparse.ArgumentParser()
parser.add_argument("--gerabs", default="results/gerabs/05_ML_GHEP_GerABS_2018.csv")
parser.add_argument("--ddi", default="results/ddi/05_ML_GHEP_DDI.csv")
parser.add_argument("--rxnorm", default="results/rxnorm_snapshot.csv")
parser.add_argument("--gerabs-meta", default="results/gerabs/07_THONG_KE.json")
parser.add_argument("--ddi-meta", default="results/ddi/07_THONG_KE.json")
parser.add_argument("--components", default=str(
    Path.home() / "Downloads/KET_QUA_TACH_THUOC/04_MOI_HO_SO_MOI_HOAT_CHAT_KHONG_TRUNG.csv"
))
parser.add_argument("--output", default="BASELINE_KET_QUA")
args = parser.parse_args()

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)

KEY = ["primaryid", "caseid"]
BASE = ["age_years", "sex", "n_unique_meds"]
G = "gerabs_2018_total"
D = "ddi_documented_pair_count_full_mapping"

# 1. Kiem tra cac nguon du lieu cung snapshot RxNorm

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

gm = json.loads(Path(args.gerabs_meta).read_text(encoding="utf-8-sig"))
dm = json.loads(Path(args.ddi_meta).read_text(encoding="utf-8-sig"))

assert sha(args.rxnorm) == gm["rxnorm_snapshot_sha256"]
assert sha(args.rxnorm) == dm["rxnorm_snapshot_sha256"]
assert "DDInter" in dm["source"]

# 2. Doc lai ket qua GerABS, DDI va RxNorm cu

g = pd.read_csv(args.gerabs, dtype={k: str for k in KEY}, low_memory=False)
d = pd.read_csv(args.ddi, dtype={k: str for k in KEY}, low_memory=False)

assert g.caseid.is_unique and d.caseid.is_unique
assert g[KEY].notna().all().all()
assert d[KEY].notna().all().all()

common = [
    "caseversion", "fall_reported",
    "fall_related_PT_AUDIT_ONLY"
] + BASE

df = g.merge(
    d, on=KEY, how="outer",
    validate="one_to_one",
    suffixes=("", "_ddi"), indicator=True
)

assert df["_merge"].eq("both").all()

for c in common:
    x, y = df[c], df[c + "_ddi"]
    assert (x.eq(y).fillna(False) | (x.isna() & y.isna())).all()

r = pd.read_csv(args.rxnorm, dtype={"rxnorm_rxcui": str})
a = pd.read_csv(args.components, dtype={k: str for k in KEY})

for t in [r, a]:
    t["key"] = t.ingredient_provisional.str.strip().str.upper()

assert not r.key.duplicated().any()
assert not a.duplicated(KEY + ["key"]).any()

j = a.merge(
    r[["key", "mapping_status", "ingredient_verified", "rxnorm_rxcui"]],
    on="key", how="left", validate="many_to_one"
)

j["ok"] = (
    j.mapping_status.eq("RXNORM_MAPPED")
    & j.ingredient_verified.notna()
    & j.rxnorm_rxcui.notna()
)

j["canonical"] = j.ingredient_verified.str.strip().str.upper().where(j.ok)

rx = j.groupby(KEY).agg(
    rxnorm_ok=("ok", "all"),
    n_active=("canonical", "nunique")
).reset_index()

df = df.merge(rx, on=KEY, how="left", validate="one_to_one")

# 3. Kiem dinh va loc ho so

label = df.fall_related_PT_AUDIT_ONLY.fillna("").str.split("|").map(
    lambda x: any(v.strip().casefold() == "fall" for v in x)
)

conditions = [
    ("Nhan FALL nhat quan",
     df.fall_reported.isin([0, 1]) & label.eq(df.fall_reported.astype(bool))),

    ("Tuoi hop le", df.age_years.between(65, 115)),
    ("Gioi tinh day du", df.sex.isin(["F", "M"])),
    ("Co thuoc", df.n_unique_meds.gt(0)),

    ("RxNorm day du", df.rxnorm_ok.fillna(False) & df.n_active.gt(0)),

    ("GerABS day du",
     df.gerabs_status.eq("FULLY_MAPPED_TO_ACB_SCALE")
     & df[G].notna()
     & df.gerabs_n_pending.eq(0)
     & df.gerabs_n_route_qc.eq(0)),

    ("DDInter day du",
     df.ddi_status.eq("ALL_COMPONENTS_MATCHED_TO_DOWNLOAD")
     & df[D].notna()
     & df.ddi_n_rxnorm_unresolved.eq(0)
     & df.ddi_n_verified_not_in_ddinter.eq(0)),

    ("Kiem tra cheo GerABS va DDI",
     df.n_active.eq(df.gerabs_n_ingredients)
     & df.n_active.eq(df.ddi_n_ddinter_ingredients)
     & df.gerabs_n_ingredients.eq(
         df.gerabs_n_listed + df.gerabs_n_not_listed)
     & df[G].eq(df.gerabs_score1_count
               + 2 * df.gerabs_score2_count
               + 3 * df.gerabs_score3_count)
     & df.ddi_n_pairs_among_matched.eq(
         df.ddi_n_ddinter_ingredients
         * (df.ddi_n_ddinter_ingredients - 1) // 2)
     & df.ddi_n_pairs_among_matched.eq(
         df[D] + df.ddi_n_pairs_not_listed_among_matched)
     & df[D].eq(df.ddi_major_count + df.ddi_moderate_count
               + df.ddi_minor_count + df.ddi_unknown_count))
]

keep = pd.Series(True, index=df.index)
audit = [("Du lieu ban dau", len(df), int(df.fall_reported.sum()))]

for name, condition in conditions:
    keep &= condition.fillna(False).astype(bool)
    audit.append((name, int(keep.sum()), int(df.loc[keep, "fall_reported"].sum())))

df = df.loc[keep].sort_values("caseid").reset_index(drop=True)

# Count reported medication entries, not unique ingredients.
med_path = Path.home() / "Downloads/FAERS_2025_65plus_medications.csv"

med = pd.read_csv(
    med_path,
    usecols=KEY + ["drug_seq"],
    dtype=str
)

assert med[KEY + ["drug_seq"]].notna().all().all()

med_count = (
    med.groupby(KEY)["drug_seq"]
    .nunique()
    .rename("n_reported_drugs")
    .reset_index()
)

df = df.merge(
    med_count, on=KEY, how="left",
    validate="one_to_one"
)

assert df.n_reported_drugs.notna().all()
assert df.n_reported_drugs.gt(0).all()

df["n_unique_meds"] = df.n_reported_drugs.astype(int)

print("\nReported medication count:")
print(df.n_unique_meds.describe())


audit = pd.DataFrame(audit, columns=["Buoc loc", "So ho so", "So FALL"])
audit.to_csv(out / "kiem_dinh_du_lieu.csv", index=False, encoding="utf-8-sig")

print(audit.to_string(index=False))
print("\nThong tin thieu sau khi loc:")
print(df[BASE + [G, D]].isna().sum())

assert df[BASE + [G, D]].notna().all().all()
assert df.fall_reported.nunique() == 2
assert df.fall_reported.value_counts().min() >= 5

# 4. Co dinh cach chia 60-20-20

fold = np.full(len(df), -1)

for i, (_, idx) in enumerate(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    .split(df, df.fall_reported)
):
    fold[idx] = i

df["split"] = np.select(
    [fold < 3, fold == 3],
    ["train", "validation"], default="test"
)

df[KEY + ["split", "n_unique_meds", "n_active", "fall_reported"]].rename(
    columns={
        "n_unique_meds": "n_reported_drugs",
        "n_active": "n_unique_meds_canonical",
        "fall_reported": "fall_reported_manifest"
    }
).to_csv(out / "split_manifest.csv", index=False)

print("\nPhan chia du lieu:")
print(df.groupby("split").fall_reported.agg(["size", "sum", "mean"]))

# 5. Giu nguyen hoi quy Logistic lam Baseline

train = df[df.split == "train"]
val = df[df.split == "validation"]

pre = ColumnTransformer([
    ("num", StandardScaler(), ["age_years", "n_unique_meds"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["sex"])
])

model = Pipeline([
    ("prep", pre),
    ("clf", LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ))
])

model.fit(train[BASE], train.fall_reported)
prob = model.predict_proba(val[BASE])[:, 1]

auc = roc_auc_score(val.fall_reported, prob)
ap = average_precision_score(val.fall_reported, prob)

report = (
    audit.to_string(index=False)
    + "\n\n" + df.groupby("split").fall_reported.agg(["size", "sum", "mean"]).to_string()
    + f"\n\nValidation ROC-AUC: {auc:.5f}"
    + f"\nValidation AP: {ap:.5f}"
    + "\nTest not evaluated."
    + "\nGerABS SHA256: " + sha(args.gerabs)
    + "\nDDI SHA256: " + sha(args.ddi)
)

(out / "bao_cao_baseline.txt").write_text(report, encoding="utf-8")

print(report)