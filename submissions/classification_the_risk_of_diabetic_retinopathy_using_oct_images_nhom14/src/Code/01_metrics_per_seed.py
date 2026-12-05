"""Chỉ số theo từng seed: AUC, CI bootstrap, AP, ngưỡng Youden, độ nhạy/đặc hiệu, ES-AUC, PSD.
  python 01_metrics_per_seed.py --results <thư mục zip> --out <thư mục ra>
"""
import argparse, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
import common

ap = argparse.ArgumentParser(); ap.add_argument('--results', required=True); ap.add_argument('--out', default='out'); ap.add_argument('--B', type=int, default=2000)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
work = os.path.join(a.out, '_unzipped'); common.unpack(a.results, work); D = common.load(work)
rng = np.random.default_rng(0); rows = []
for cfg, v in D.items():
    for s in sorted(v):
        d = v[s]; y, p, yv, pv, gt = d['yt'], d['pt'], d['yv'], d['pv'], d['gt']
        bs = []
        for _ in range(a.B):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(i): bs.append(roc_auc_score(y[i], p[i]))
        f, t, th = roc_curve(yv, pv); thr = th[np.argmax(t - f)]; pred = p >= thr
        tp, tn = (pred & (y == 1)).sum(), (~pred & (y == 0)).sum(); fp, fn = (pred & (y == 0)).sum(), (~pred & (y == 1)).sum()
        se, sp = tp / (tp + fn), tn / (tn + fp)
        r = dict(config=cfg, seed=s, best_epoch=d['best_epoch'], auc_val=roc_auc_score(yv, pv) * 100, auc=roc_auc_score(y, p) * 100,
                 ci_lo=np.percentile(bs, 2.5) * 100, ci_hi=np.percentile(bs, 97.5) * 100, ap=average_precision_score(y, p) * 100,
                 thr=thr, sens=se * 100, spec=sp * 100, bacc=(se + sp) * 50, ppv=tp / max(tp + fp, 1) * 100, npv=tn / max(tn + fn, 1) * 100)
        for j, nm in enumerate(['race', 'male', 'hispanic']):
            es, psd, mx, ag = common.es_psd(gt[:, j], y, p)
            r.update({f'es_{nm}': es, f'psd_{nm}': psd, f'maxpsd_{nm}': mx})
            for g, x in zip(np.unique(gt[:, j]), ag): r[f'auc_{nm}_{g}'] = x
        rows.append(r)
M = pd.DataFrame(rows); M.to_csv(os.path.join(a.out, 'metrics_per_seed.csv'), index=False)
S = M.groupby('config').agg(n=('seed', 'count'), auc=('auc', 'mean'), sd=('auc', 'std'), ap=('ap', 'mean'), es_race=('es_race', 'mean'))
S.to_csv(os.path.join(a.out, 'summary_by_config.csv')); print(S.round(2))
