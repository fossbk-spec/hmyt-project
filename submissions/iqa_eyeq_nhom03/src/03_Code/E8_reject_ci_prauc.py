"""E8 - PR-AUC and patient-cluster bootstrap CI for the primary metric (no retraining).

Inputs : e1_test_logits_rerun.npy  E1 FGR-Net test logits (Grad-CAM rerun, 10 Dec 2026; no image data)
         Label_EyeQ_test.csv       https://github.com/HzFu/EyeQ/tree/master/data (commit fbe4618b)
Run    : python E8_reject_ci_prauc.py Label_EyeQ_test.csv
T and tau are NOT fitted here: T = 0.831 (E2) and tau = 0.37 (E5a) were both chosen on validation.
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
T, TAU, SEED, B = 0.831, 0.37, 42, 2000
here = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(here, 'e1_test_logits_rerun.npy'))
df = pd.read_csv(sys.argv[1]); y = df['quality'].values
assert len(df) == len(z) == 16249
q = np.exp((z - z.max(1, keepdims=True)) / T); p = q / q.sum(1, keepdims=True)
argmax = z.argmax(1)
gate = np.where(p[:, 2] >= TAU, 2, np.where(p[:, 0] >= p[:, 1], 0, 1))
_, ix = np.unique(df['image'].str.split('_').str[0].values, return_inverse=True)
n = ix.max() + 1; R = y == 2
per = lambda v: np.bincount(ix, weights=v, minlength=n)
den, h0, h1 = per(R), per(R & (argmax == 2)), per(R & (gate == 2))
rng = np.random.default_rng(SEED); s0, s1, ap = [], [], []
for _ in range(B):
    w = np.bincount(rng.integers(0, n, n), minlength=n)
    s0.append(w @ h0 / (w @ den)); s1.append(w @ h1 / (w @ den))
    ap.append(average_precision_score(R, p[:, 2], sample_weight=w[ix]))
ci = lambda v: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]
out = {'n_images': len(y), 'n_patients': int(n), 'T': T, 'tau': TAU, 'bootstrap': f'{B} patient-level resamples, seed {SEED}',
       'argmax': {'reject_sensitivity': round(float(h0.sum()/den.sum()), 4), 'ci95': ci(s0),
                  'reject_leak': int((R & (argmax != 2)).sum()), 'usable_blocked': int(((y == 1) & (argmax == 2)).sum())},
       'gated': {'reject_sensitivity': round(float(h1.sum()/den.sum()), 4), 'ci95': ci(s1),
                 'reject_leak': int((R & (gate != 2)).sum()), 'usable_blocked': int(((y == 1) & (gate == 2)).sum())},
       'reject_vs_rest': {'pr_auc': round(float(average_precision_score(R, p[:, 2])), 4), 'pr_auc_ci95': ci(ap),
                          'roc_auc': round(float(roc_auc_score(R, p[:, 2])), 4), 'prevalence': round(float(R.mean()), 4)}}
json.dump(out, open(os.path.join(here, 'e8_results.json'), 'w'), indent=2); print(json.dumps(out, indent=2))
