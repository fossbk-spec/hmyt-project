"""
Systematic ablation study for the NHANES fall-risk model.

An ablation REMOVES a component, RETRAINS, and measures the drop. Zeroing a feature in an
already-fitted model is not an ablation: the remaining coefficients are still adjusted for it.

Method:
  * every variant is evaluated on IDENTICAL cross-validation folds (paired comparison)
  * out-of-fold probabilities are averaged over REPEATS repeats of 5-fold stratified CV
  * dAUC = AUC(variant) - AUC(full), i.e. the EFFECT OF MAKING THE CHANGE, with one sign
    convention for removals and additions alike: negative = the change costs performance
  * a 95% CI comes from bootstrapping PATIENTS (1,000 resamples) on the paired out-of-fold
    predictions, so it reflects sampling variability in the cohort, not just CV noise
  * the paired bootstrap compares two highly correlated sets of predictions, so its CI can
    exclude 0 for differences far too small to matter. A change is therefore only called
    material when the CI excludes 0 AND |dAUC| exceeds the full model's own noise floor

Put next to nhanes_pipeline.py / train_fall_model.py and run (VS Code Run button works), or:
    python ablation_study.py --data nhanes --repeats 10 --boot 1000
Output: output_nhanes/ablation_study.csv
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nhanes_pipeline import CNS_CLASSES, FRID_CLASSES, add_pairs, build, load
from train_fall_model import FEATURES

NON_CNS = [c for c in FRID_CLASSES if c not in CNS_CLASSES]


def oof(df, cols, y, repeats):
    """Out-of-fold probabilities, averaged over `repeats` repeats of identical 5-fold splits."""
    X = df[cols].to_numpy(float)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))
    per_repeat = []
    for s in range(repeats):
        cv = StratifiedKFold(5, shuffle=True, random_state=s)   # same seed -> same folds for all variants
        per_repeat.append(cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1])
    return np.mean(per_repeat, axis=0), np.array([roc_auc_score(y, p) for p in per_repeat])


def boot_delta(y, p_full, p_var, n_boot, seed=0):
    """Bootstrap patients -> 95% CI for AUC(variant) - AUC(full), paired on the same resample."""
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty(n_boot)
    ok = 0
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():                 # resample with only one class -> skip
            continue
        out[ok] = roc_auc_score(yb, p_var[idx]) - roc_auc_score(yb, p_full[idx])
        ok += 1
    out = out[:ok]
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    default_data = HERE / "nhanes" if (HERE / "nhanes").is_dir() else HERE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=default_data)
    ap.add_argument("--out", type=Path, default=HERE / "output_nhanes")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    demo, baq, rx, cycles = load(args.data)
    df, _ = build(demo, baq, rx, cycles)
    y = df.fall.to_numpy()

    # ---- extra columns only needed by the "addition" variants -------------------------
    pair_cols = add_pairs(df)                                   # unsupervised filter, no label use
    try:
        from acb_score import person_acb
        per, _ = person_acb(rx[rx.SEQN.isin(df.SEQN)])
        df = df.merge(per[["acb_total"]], left_on="SEQN", right_index=True, how="left")
        df["acb_total"] = df.acb_total.fillna(0)
        have_acb = True
    except Exception as e:                                       # acb_score.py missing -> skip that row
        print(f"[warn] ACB variant skipped ({type(e).__name__}: {e})")
        have_acb = False

    CLASSES = list(FRID_CLASSES)
    base = ["age", "male", "n_rx"]

    # ---- the variants. "-" = removal (true ablation), "+" = addition (reverse ablation)
    variants = {
        "FULL MODEL (baseline)":                FEATURES,
        "- age":                                [c for c in FEATURES if c != "age"],
        "- sex":                                [c for c in FEATURES if c != "male"],
        "- drug count (n_rx)":                  [c for c in FEATURES if c != "n_rx"],
        "- age and sex (drugs only)":           ["n_rx"] + CLASSES,
        "- ALL drug classes":                   base,
        "- all CNS-active classes":             base + NON_CNS,
        "- all non-CNS classes":                base + CNS_CLASSES,
    }
    for c in CNS_CLASSES:                                        # one CNS class at a time
        variants[f"- {c}"] = [f for f in FEATURES if f != c]
    variants["+ drug-class pair terms"] = FEATURES + pair_cols
    if have_acb:
        variants["+ ACB total score"] = FEATURES + ["acb_total"]
    variants["+ vestibular suppressants"] = FEATURES + ["vestibular_suppressant"]

    # ---- run -------------------------------------------------------------------------
    print(f"[data] cycles {', '.join(cycles)} | n={len(y)} | events={y.sum()} ({y.mean():.1%})")
    print(f"[cv]   {args.repeats} repeats x 5-fold, identical folds for every variant; "
          f"{args.boot} bootstrap resamples for each CI\n")

    p_full, auc_full_rep = oof(df, FEATURES, y, args.repeats)
    noise = 2 * auc_full_rep.std()
    print(f"[noise floor] full model ROC-AUC {auc_full_rep.mean():.4f} +/- {auc_full_rep.std():.4f} "
          f"across repeats -> 2sd = {noise:.4f}\n")

    rows = []
    for i, (name, cols) in enumerate(variants.items()):
        p, auc_rep = oof(df, cols, y, args.repeats)
        d = auc_rep.mean() - auc_full_rep.mean()        # effect of making the change
        kind = "removal" if name.startswith("-") else ("addition" if name.startswith("+") else "-")
        if name.startswith("FULL"):
            lo = hi = 0.0
            verdict = "reference"
        else:
            lo, hi = boot_delta(y, p_full, p, args.boot, seed=i)
            sig = (lo > 0) or (hi < 0)                  # CI excludes 0
            material = abs(d) >= noise                  # bigger than split-to-split noise
            if sig and material and d < 0:
                verdict = "KEEP: removing costs AUC" if kind == "removal" else "ADDING HURTS"
            elif sig and material and d > 0:
                verdict = "DROP: better without it" if kind == "removal" else "ADDING HELPS"
            elif sig:
                verdict = "significant but negligible"
            else:
                verdict = "within noise"
        rows.append({"variant": name, "kind": kind, "n_feat": len(cols), "ROC_AUC": auc_rep.mean(),
                     "sd_repeats": auc_rep.std(), "dAUC": d, "CI_low": lo, "CI_high": hi,
                     "PR_AUC": average_precision_score(y, p), "Brier": brier_score_loss(y, p),
                     "verdict": verdict})
        print(f"  done {name}")

    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print("\n" + "=" * 118)
    print("ABLATION TABLE   dAUC = AUC(variant) - AUC(full) = effect of making the change")
    print("                 negative => the change costs performance | positive => the change helps")
    print("=" * 118)
    print(res.to_string(index=False, float_format=lambda v: f"{v:+.4f}" if abs(v) < 1 else f"{v:.4f}"))
    res.to_csv(args.out / "ablation_study.csv", index=False)
    print(f"\n[out] {args.out / 'ablation_study.csv'}")
    print(f"Note: sd_repeats is split-to-split noise only (same people every time). The 95% CI on dAUC\n"
          f"      comes from resampling patients and is the one to quote. Because the two prediction\n"
          f"      sets are highly correlated, a CI can exclude 0 for a difference far below the\n"
          f"      {noise:.4f} noise floor -- those rows are marked 'significant but negligible'.")


if __name__ == "__main__":
    main()
