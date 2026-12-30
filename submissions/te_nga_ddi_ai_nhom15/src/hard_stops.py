"""
Hard-stop layer for the fall-risk program: guideline rules that OVERRIDE the model.

Two kinds of hard stop:
  1. INPUT hard stops  -> block the prediction entirely (model would be extrapolating / input invalid)
  2. CLINICAL hard stops -> force HIGH RISK whatever the model says, and require the user to
                            acknowledge (or override with a written reason) before continuing.

Clinical rules are taken from the 2023 AGS Beers Criteria, Table 5 (drug-drug interactions to avoid
in older adults, J Am Geriatr Soc 2023;71:2052-2081). Strong anticholinergics are approximated by
ACB score 3 drugs. Beers targets adults 65+; the rules are applied at all ages here but the output
says so.

Run this file directly to see how often each rule fires on NHANES and what it does to the
model's sensitivity/specificity:  python hard_stops.py
"""
import csv
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from acb_score import ACB, acb_matches
from nhanes_pipeline import ingredient_classes

CNS_ACTIVE = {"opioid", "benzodiazepine", "z_drug_barbiturate", "antipsychotic", "antidepressant",
              "antiepileptic", "muscle_relaxant"}          # Beers: includes skeletal muscle relaxants
GABAPENTINOIDS = ("gabapentin", "pregabalin")
STRONG_ANTICHOLINERGIC = set(ACB[3])
AGE_MIN, AGE_MAX, AGE_TOPCODE = 40, 120, 85


@dataclass
class HardStop:
    rule: str
    kind: str            # "input" (blocks prediction) or "clinical" (forces HIGH RISK)
    message: str
    drugs: list = field(default_factory=list)
    source: str = ""


def check_inputs(age, sex):
    stops = []
    try:
        age = float(age)
    except (TypeError, ValueError):
        return [HardStop("INVALID_AGE", "input", f"age '{age}' is not a number")]
    if not AGE_MIN <= age <= AGE_MAX:
        stops.append(HardStop("AGE_OUT_OF_SCOPE", "input",
                              f"age {age:g} is outside {AGE_MIN}-{AGE_MAX}: the model was trained on adults "
                              f"{AGE_MIN}+ and cannot be used for this patient"))
    if str(sex).strip().upper()[:1] not in ("M", "F"):
        stops.append(HardStop("INVALID_SEX", "input", f"sex '{sex}' must be M or F"))
    return stops


def check_clinical(drugs):
    """Return clinical hard stops for a list of drug names (generic)."""
    drugs = [d.strip() for d in drugs if d and d.strip()]
    stops = []
    per = {d: ingredient_classes(d) for d in drugs}

    cns = [d for d, c in per.items() if c & CNS_ACTIVE]
    if len(cns) >= 3:
        stops.append(HardStop("BEERS_3PLUS_CNS", "clinical",
                              f"{len(cns)} CNS-active drugs (>=3): increased risk of falls and fractures",
                              cns, "AGS Beers 2023, Table 5"))

    opioids = [d for d, c in per.items() if "opioid" in c]
    benzos = [d for d, c in per.items() if "benzodiazepine" in c]
    gaba = [d for d in drugs if any(g in d.lower() for g in GABAPENTINOIDS)]
    if opioids and benzos:
        stops.append(HardStop("OPIOID_BENZODIAZEPINE", "clinical",
                              "opioid + benzodiazepine: risk of overdose / respiratory depression",
                              opioids + benzos, "AGS Beers 2023, Table 5; FDA boxed warning 2016"))
    if opioids and gaba:
        stops.append(HardStop("OPIOID_GABAPENTINOID", "clinical",
                              "opioid + gabapentinoid: risk of severe sedation, respiratory depression, death",
                              opioids + gaba, "AGS Beers 2023, Table 5"))

    strong = [d for d in drugs if set(acb_matches(d)) & STRONG_ANTICHOLINERGIC]
    if len(strong) >= 2:
        stops.append(HardStop("BEERS_2PLUS_ANTICHOLINERGIC", "clinical",
                              f"{len(strong)} strongly anticholinergic drugs (>=2): risk of cognitive decline, "
                              "delirium, falls", strong, "AGS Beers 2023, Table 5 (ACB=3 used as proxy)"))
    return stops


def acknowledge(stops, age, log_path: Path, interactive=True):
    """Hard-stop gate: user must type ACK or 'OVERRIDE: <reason>'. Every decision is logged."""
    decisions = []
    for s in stops:
        if not interactive:
            decisions.append((s, "UNREVIEWED", ""))
            continue
        print(f"\n  ⛔ HARD STOP [{s.rule}] {s.message}")
        print(f"     drugs: {', '.join(s.drugs)} | source: {s.source}")
        if float(age) < 65:
            print("     note: Beers criteria target adults 65+; applied here as a precaution")
        while True:
            ans = input("     Type ACK to acknowledge, or OVERRIDE: <reason> to dismiss: ").strip()
            if ans.upper() == "ACK":
                decisions.append((s, "ACKNOWLEDGED", ""))
                break
            if ans.upper().startswith("OVERRIDE:") and len(ans) > len("OVERRIDE:") + 3:
                decisions.append((s, "OVERRIDDEN", ans.split(":", 1)[1].strip()))
                break
            print("     -> required: ACK, or OVERRIDE: followed by a reason (cannot be skipped)")
    new = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "rule", "drugs", "decision", "reason"])
        for s, dec, reason in decisions:
            w.writerow([datetime.now().isoformat(timespec="seconds"), s.rule, "; ".join(s.drugs), dec, reason])
    return decisions


# --------------------------------------------------------------------------------------------
# Evaluation on NHANES: how often do rules fire, and what do they do to model performance?
# --------------------------------------------------------------------------------------------
def evaluate():
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from nhanes_pipeline import build, load
    from train_fall_model import FEATURES

    data = HERE / "nhanes" if (HERE / "nhanes").is_dir() else HERE
    demo, baq, rx, cycles = load(data)
    df, _ = build(demo, baq, rx, cycles)
    rx = rx[rx.SEQN.isin(df.SEQN)].copy()
    rx["drug_name"] = rx.drug_name.fillna("").str.strip()
    rx = rx[(rx.drug_name != "") & ~rx.drug_name.isin(["55555", "77777", "99999"])]
    lists = rx.groupby("SEQN").drug_name.apply(lambda s: sorted(set(s)))
    fired = {seqn: {s.rule for s in check_clinical(lists.get(seqn, []))} for seqn in df.SEQN}
    rules = ["BEERS_3PLUS_CNS", "OPIOID_BENZODIAZEPINE", "OPIOID_GABAPENTINOID", "BEERS_2PLUS_ANTICHOLINERGIC"]
    for r in rules:
        df[r] = df.SEQN.map(lambda q: int(r in fired[q]))
    df["any_rule"] = df[rules].max(axis=1)

    print("Rule firing on NHANES (fall rate among people who trigger it vs overall "
          f"{df.fall.mean():.1%}):")
    for r in rules + ["any_rule"]:
        sub = df[df[r] == 1]
        print(f"  {r:30s} fires for {len(sub):4d} people ({len(sub)/len(df):.1%}) | fall rate "
              f"{sub.fall.mean() if len(sub) else float('nan'):.1%}")

    X, y = df[FEATURES].to_numpy(float), df.fall.to_numpy()
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))
    oof = np.mean([cross_val_predict(model, X, y, method="predict_proba",
                                     cv=StratifiedKFold(5, shuffle=True, random_state=s))[:, 1]
                   for s in range(5)], axis=0)
    t = joblib.load(HERE / "fall_risk_model.joblib")["threshold"]

    def summary(flag, name):
        tp, fp = (flag & (y == 1)).sum(), (flag & (y == 0)).sum()
        fn, tn = (~flag & (y == 1)).sum(), (~flag & (y == 0)).sum()
        print(f"  {name:28s} sens {tp/(tp+fn):.1%} | spec {tn/(tn+fp):.1%} | PPV {tp/(tp+fp):.1%} | "
              f"flagged {flag.mean():.1%}")

    rule = df.any_rule.to_numpy().astype(bool)
    print(f"\nEffect on classification (model cut-off {t:.3f}):")
    summary(oof >= t, "model only")
    summary(rule, "rules only")
    summary((oof >= t) | rule, "model OR rules (hard stop)")
    caught = rule & (oof < t)
    print(f"\n  rules overrode the model for {caught.sum()} people the model called LOW risk; "
          f"{(caught & (y == 1)).sum()} of them reported falls ({(y[caught]).mean() if caught.sum() else 0:.0%})")


if __name__ == "__main__":
    evaluate()
