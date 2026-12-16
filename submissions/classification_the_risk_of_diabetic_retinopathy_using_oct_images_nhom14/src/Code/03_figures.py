"""Hình chính: đường học, ROC/PR trung bình, AUC theo seed.
  python 03_figures.py --results <thư mục zip> --out <thư mục ra>
(Hình sơ đồ kiến trúc d1-d8 và hình minh họa Chương 2 không nằm trong gói này.)
"""
import argparse, glob, os, re
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score
import common

ap = argparse.ArgumentParser(); ap.add_argument('--results', required=True); ap.add_argument('--out', default='out'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); work = os.path.join(a.out, '_unzipped'); common.unpack(a.results, work); D = common.load(work)
LAB = {'IN_n05_aug': 'ImageNet norm 0,5 (có TC)', 'IN_n05_noaug': 'ImageNet norm 0,5 (không TC)', 'MAE_aug': 'MAE (có TC)', 'IN_old_noaug': 'ImageNet norm sai (không TC)'}
COL = {'IN_n05_aug': '#d62728', 'IN_n05_noaug': '#ff7f0e', 'MAE_aug': '#1f77b4', 'IN_old_noaug': '#7f7f7f'}

def parse_log(f):
    S, cur = {}, None
    for l in open(f, encoding='utf-8'):
        m = re.search(r'\[seed (\d)\] train', l)
        if m: cur = int(m.group(1)); S[cur] = []
        m = re.search(r'ep(\d+) loss=([\d.]+) val_auc=([\d.]+)', l)
        if m and cur is not None: S[cur].append((float(m.group(2)), float(m.group(3))))
    return {s: np.array(v) for s, v in S.items() if v}

# 1) đường học (cần log trong zip: logs/*.log)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for k in LAB:
    logs = glob.glob(os.path.join(work, k, '**', 'logs', '*.log'), recursive=True)
    arrs = [x for f in logs for x in parse_log(f).values() if len(x) == 20]
    if not arrs: continue
    A = np.stack(arrs[:3]) if len(arrs) >= 3 else np.stack(arrs); x = np.arange(A.shape[1])
    for j, axx in enumerate(ax):
        m = A[:, :, j].mean(0); sd = A[:, :, j].std(0, ddof=1) if len(A) > 1 else 0
        axx.plot(x, m, color=COL[k], label=LAB[k]); axx.fill_between(x, m - sd, m + sd, color=COL[k], alpha=.15)
ax[0].set_title('Loss huấn luyện theo epoch'); ax[1].set_title('AUC validation theo epoch'); ax[1].legend(fontsize=8)
for x_ in ax: x_.set_xlabel('Epoch'); x_.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(a.out, 'duong_hoc.png'), dpi=160); plt.close()

# 2) ROC và PR trung bình
fpr = np.linspace(0, 1, 401); rg = np.linspace(0, 1, 401); fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for k in LAB:
    if k not in D: continue
    T, P = [], []
    for s in sorted(D[k]):
        f, t, _ = roc_curve(D[k][s]['yt'], D[k][s]['pt']); T.append(np.interp(fpr, f, t))
        p_, r_, _ = precision_recall_curve(D[k][s]['yt'], D[k][s]['pt']); o = np.argsort(r_); P.append(np.interp(rg, r_[o], p_[o]))
    au = np.mean([roc_auc_score(D[k][s]['yt'], D[k][s]['pt']) for s in D[k]]) * 100
    ax[0].plot(fpr, np.mean(T, 0), color=COL[k], label=f'{LAB[k]} (AUC {au:.2f})'); ax[1].plot(rg, np.mean(P, 0), color=COL[k], label=LAB[k])
ax[0].plot([0, 1], [0, 1], 'k:', lw=.6); ax[0].set_title('ROC trung bình'); ax[1].set_title('Precision–Recall trung bình')
ax[0].set_xlabel('FPR'); ax[0].set_ylabel('TPR'); ax[1].set_xlabel('Recall'); ax[1].set_ylabel('Precision')
for x_ in ax: x_.grid(alpha=.3); x_.legend(fontsize=7.5)
plt.tight_layout(); plt.savefig(os.path.join(a.out, 'roc_pr.png'), dpi=160); plt.close()

# 3) AUC theo seed
fig, ax = plt.subplots(figsize=(9, 4.5)); names = [k for k in ['IN_old_aug', 'IN_old_noaug', 'IN_n05_aug', 'IN_n05_noaug', 'MAE_aug', 'MAE_noaug'] if k in D]
for i, k in enumerate(names):
    v = np.array([roc_auc_score(D[k][s]['yt'], D[k][s]['pt']) * 100 for s in sorted(D[k])]); ax.scatter([i + (s - 2) * .06 for s in sorted(D[k])], v, s=26, zorder=3)
    h = __import__('scipy.stats', fromlist=['t']).t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); ax.errorbar(i + .25, v.mean(), yerr=h, fmt='D', color='k', capsize=4)
ax.axhline(85.22, color='g', ls='--', lw=.8); ax.text(len(names) - .6, 85.3, 'bài gốc 85,22', fontsize=8, ha='right')
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=7, rotation=15); ax.set_ylabel('AUC test (%)'); ax.grid(alpha=.3, axis='y')
plt.tight_layout(); plt.savefig(os.path.join(a.out, 'auc_theo_seed.png'), dpi=160); plt.close(); print('ok ->', a.out)
