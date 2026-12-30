"""Audit the archived 800-image M4 development OOF; export aggregate evidence only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from evaluate_refuge import evaluate, PUBLISHED_THRESHOLD

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit(p):
    d = pd.read_csv(p)
    replay = evaluate(p)
    y = d.Label.to_numpy(int)
    prob = d.oof_prob.to_numpy(float)
    strata = 2*y + (d.split.to_numpy() == 'val')
    names = d.ImgName.astype(str).to_numpy()
    coverage = np.zeros(len(d), int)
    fold_counts = []
    for k, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, strata)):
        assert not set(tr).intersection(va)
        assert not set(names[tr]).intersection(names[va])
        coverage[va] += 1
        fold_counts.append(dict(fold=k+1, train=len(tr), validation=len(va),
            train_positive=int(y[tr].sum()), validation_positive=int(y[va].sum()),
            image_id_intersection=0))
    assert np.all(coverage == 1)
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(y==label) for label in (0,1)]
    draws = []
    for _ in range(2000):
        ix = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        draws.append([roc_auc_score(y[ix],prob[ix]),average_precision_score(y[ix],prob[ix]),brier_score_loss(y[ix],prob[ix])])
    intervals = {k: np.percentile(np.array(draws)[:,i],[2.5,97.5]).tolist()
        for i,k in enumerate(("roc_auc","average_precision","brier"))}
    bins = np.minimum((prob * 10).astype(int),9)
    reliability = []
    for k in range(10):
        m = bins==k
        if m.any():
            reliability.append(dict(bin=k,left=k/10,right=(k+1)/10,n=int(m.sum()),
                mean_score=float(prob[m].mean()),observed_positive_fraction=float(y[m].mean())))
    ece = sum(x["n"]/len(y)*abs(x["mean_score"]-x["observed_positive_fraction"]) for x in reliability)
    return dict(protocol="Archived original M4 OOF, not F0; 800 development images, no test opened",
        original_csv_sha256=sha(p),n=len(y),positives=int(y.sum()),image_names_unique=len(set(names)),
        folds=fold_counts,holdout_coverage_all_once=True,patient_eye_independence="not established; no patient or eye grouping in archive",
        preprocessing_crops_provenance="upstream crop generation unavailable",
        original_threshold=PUBLISHED_THRESHOLD,score_metrics=dict(roc_auc=replay["hybrid"]["auc"],
            average_precision=replay["hybrid"]["average_precision"], brier=float(brier_score_loss(y,prob)),log_loss=float(log_loss(y,prob)),ece_10_equal_width=float(ece)),
        fixed_oof_score_bootstrap_95ci=intervals,bootstrap_replicates=2000,
        confusion_counts=replay["hybrid"]["counts"],reliability_bins=reliability,
        caveats="Conditional image-level bootstrap of archived OOF scores; not model retraining or independent test, no calibration fitting. Image-ID audit detects exact identifier overlaps only, not patient or pixel duplicates.")

if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("oof_csv",type=Path);q.add_argument("--out",required=True,type=Path)
    a=q.parse_args()
    if a.out.exists(): raise FileExistsError("Choose a new aggregate output file")
    a.out.write_text(json.dumps(audit(a.oof_csv),indent=2,allow_nan=False)+"\n",encoding="utf-8")
