"""Kiểm định: t ghép cặp theo seed, ANOVA có khối seed, DeLong theo seed, DeLong theo nhóm chủng tộc, Holm, hiệu chuẩn.
  python 02_stats_tests.py --results <thư mục zip> --out <thư mục ra>
"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
import common

ap = argparse.ArgumentParser(); ap.add_argument('--results', required=True); ap.add_argument('--out', default='out'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); work = os.path.join(a.out, '_unzipped'); common.unpack(a.results, work); D = common.load(work)
A = {k: {s: roc_auc_score(v[s]['yt'], v[s]['pt']) * 100 for s in v} for k, v in D.items()}

# 1) bảng AUC, CI theo phân phối t (SD mẫu, n-1)
rows = []
for k, v in A.items():
    x = np.array([v[s] for s in sorted(v)]); n = len(x); h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    rows.append(dict(config=k, n=n, mean=x.mean(), sd=x.std(ddof=1), ci_lo=x.mean() - h, ci_hi=x.mean() + h, **{f's{s}': v[s] for s in sorted(v)}))
pd.DataFrame(rows).to_csv(os.path.join(a.out, 'auc_by_config.csv'), index=False)

# 2) so sánh ghép cặp theo seed
def paired(x, y):
    ss = sorted(set(A[x]) & set(A[y])); d = np.array([A[x][s] - A[y][s] for s in ss]); n = len(d)
    h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return dict(A=x, B=y, n=n, diff=d.mean(), lo=d.mean() - h, hi=d.mean() + h, p_t=stats.ttest_1samp(d, 0).pvalue,
                p_wilcoxon=stats.wilcoxon(d).pvalue if n >= 5 else np.nan)
pairs = [('IN_n05_aug', 'MAE_aug'), ('IN_n05_noaug', 'MAE_aug'), ('IN_n05_noaug', 'IN_n05_aug'), ('MAE_noaug', 'MAE_aug'),
         ('IN_n05_aug', 'IN_old_aug'), ('IN_n05_noaug', 'IN_old_noaug'),
         ('IN_n05_noaug', 'MAE_noaug'), ('IN_n05_aug', 'MAE_noaug')]  # 8 phép thử cho Holm (báo cáo hiển thị 6 hàng đầu)
P = pd.DataFrame([paired(*p) for p in pairs if p[0] in A and p[1] in A]); P['p_holm'] = common.holm(P.p_t)
P.to_csv(os.path.join(a.out, 'paired_seed_tests.csv'), index=False); print(P.round(4))

# 3) ANOVA hai yếu tố (trọng số x tăng cường) có khối seed, seed 0-2, không cần statsmodels
cells = {('IN', 'aug'): 'IN_n05_aug', ('IN', 'noaug'): 'IN_n05_noaug', ('MAE', 'aug'): 'MAE_aug', ('MAE', 'noaug'): 'MAE_noaug'}
if all(c in A for c in cells.values()):
    rr = [(w, g, s, A[c][s]) for (w, g), c in cells.items() for s in (0, 1, 2)]
    df = pd.DataFrame(rr, columns=['w', 'aug', 'seed', 'y']); y = df.y.values
    def X(t):
        w = (df.w == 'IN').astype(float).values; g = (df.aug == 'aug').astype(float).values
        cols = [np.ones(len(df))] + ([w] if 'w' in t else []) + ([g] if 'a' in t else []) + ([w * g] if 'wa' in t else [])
        if 'seed' in t: cols += [(df.seed == s).astype(float).values for s in (1, 2)]
        return np.column_stack(cols)
    def rss(t):
        x = X(t); b = np.linalg.lstsq(x, y, rcond=None)[0]; return ((y - x @ b) ** 2).sum(), x.shape[1]
    rf, pf = rss(['w', 'a', 'wa', 'seed']); dfe = len(y) - pf; ms = rf / dfe
    out = []
    for nm, t, d1 in [('trong_so', ['a', 'wa', 'seed'], 1), ('tang_cuong', ['w', 'wa', 'seed'], 1), ('tuong_tac', ['w', 'a', 'seed'], 1), ('seed', ['w', 'a', 'wa'], 2)]:
        # hiệu ứng chính kiểm trong mô hình cộng (loại II); tương tác kiểm trong mô hình đầy đủ
        if nm in ('trong_so', 'tang_cuong', 'seed'):
            base = ['w', 'a', 'seed']; rb, pb = rss(base); dfb = len(y) - pb; msb = rb / dfb
            drop = {'trong_so': ['a', 'seed'], 'tang_cuong': ['w', 'seed'], 'seed': ['w', 'a']}[nm]
            r0, _ = rss(drop); F = (r0 - rb) / d1 / msb; pv = 1 - stats.f.cdf(F, d1, dfb)
        else:
            r0, _ = rss(['w', 'a', 'seed']); F = (r0 - rf) / d1 / ms; pv = 1 - stats.f.cdf(F, d1, dfe)
        out.append(dict(yeu_to=nm, F=F, p=pv))
    pd.DataFrame(out).to_csv(os.path.join(a.out, 'anova_blocked.csv'), index=False); print(pd.DataFrame(out).round(4))

# 4) DeLong ghép cặp theo seed (+ Holm), và theo nhóm chủng tộc
rows = []
for x, y_ in [('IN_n05_aug', 'MAE_aug'), ('IN_n05_noaug', 'MAE_aug'), ('IN_old_aug', 'IN_n05_aug'), ('IN_old_noaug', 'IN_n05_noaug'), ('MAE_aug', 'MAE_aug_rerun')]:
    if x in D and y_ in D:
        for s in sorted(set(D[x]) & set(D[y_])):
            d, p = common.delong(D[x][s]['yt'], D[x][s]['pt'], D[y_][s]['pt']); rows.append(dict(A=x, B=y_, seed=s, diff_pts=d * 100, p=p))
T = pd.DataFrame(rows)
if len(T): T.loc[T.B != 'MAE_aug_rerun', 'p_holm'] = common.holm(T.loc[T.B != 'MAE_aug_rerun', 'p']); T.to_csv(os.path.join(a.out, 'delong_by_seed.csv'), index=False)
rows = []
if 'IN_n05_aug' in D and 'MAE_aug' in D:
    for g, nm in ((0, 'Asian'), (1, 'Black'), (2, 'White')):
        for s in sorted(set(D['IN_n05_aug']) & set(D['MAE_aug'])):
            m = D['IN_n05_aug'][s]['gt'][:, 0] == g
            d, p = common.delong(D['IN_n05_aug'][s]['yt'][m], D['IN_n05_aug'][s]['pt'][m], D['MAE_aug'][s]['pt'][m]); rows.append(dict(group=nm, seed=s, diff_pts=d * 100, p=p))
    R = pd.DataFrame(rows); R.to_csv(os.path.join(a.out, 'delong_race_subgroups.csv'), index=False)
    print('Holm (5 phép thử nhóm Asian):', common.holm(R[R.group == 'Asian'].p.values).round(3))

# 5) hiệu chuẩn: Brier, ECE, HL trước và sau Platt (học trên validation), TB các seed 0-2
rows = []
for k in ['IN_old_aug', 'IN_n05_aug', 'IN_n05_noaug', 'MAE_aug']:
    if k not in D: continue
    r = {}
    for s in (0, 1, 2):
        d = D[k][s]; yy = d['yt']
        pl = LogisticRegression(C=1e6).fit(common.logit(d['pv']).reshape(-1, 1), d['yv'])
        for nm, q in (('raw', d['pt']), ('platt', pl.predict_proba(common.logit(d['pt']).reshape(-1, 1))[:, 1])):
            h, hp = common.hosmer_lemeshow(yy, q); r.setdefault(nm, []).append((brier_score_loss(yy, q), common.ece(yy, q), h, hp))
    for nm in r:
        m = np.mean(r[nm], 0); rows.append(dict(config=k, calib=nm, brier=m[0], ece=m[1], HL_stat=m[2], HL_p=m[3]))
pd.DataFrame(rows).to_csv(os.path.join(a.out, 'calibration.csv'), index=False); print(pd.DataFrame(rows).round(4))
