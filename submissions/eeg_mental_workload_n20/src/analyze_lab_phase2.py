"""Phase 2 lab recordings (raw EDF files are not committed: the EDF header contains the participant name) (1 participant, 6 trials, 09/12/2026): same feature pipeline as Phase 1.

Assumptions (stated in the report):
- Trial order = recording start time; condition order A-B-B-A-A-B (A = Low 0-back, B = High 2-back).
- Connected inputs: F3, F4, F7, F8, T7, T8 (posterior-temporal pair), A1/A2 = reference. Other inputs
  carry no EEG (identical placeholder signal or floating). Re-referenced to linked ears (A1+A2)/2.
- Main task window 30-170 s of each recording (trial protocol).
"""
import sys, glob, json
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt, welch
from scipy.stats import mannwhitneyu
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, recall_score, precision_score, confusion_matrix
from read_edf import read_edf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# usage: python src/analyze_lab_phase2.py <folder with the 6 EDF files> results/lab_phase2
EDF_DIR, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
CH = ["F3", "F4", "F7", "F8", "T7", "T8"]
BANDS = {"theta": (4, 8), "alpha": (8, 12), "beta": (12, 30)}
COND = {1: 0, 2: 1, 3: 1, 4: 0, 5: 0, 6: 1}  # A-B-B-A-A-B
files = sorted(glob.glob(os.path.join(EDF_DIR, "*.edf")), key=lambda f: open(f, "rb").read(184)[168:184])
assert len(files) == 6, "expected 6 EDF files (one per trial)"

rows, psd_store, info = [], {0: [], 1: []}, []
for trial, f in enumerate(files, 1):
    sig, fs, T, ann, start = read_edf(f, CH + ["A1", "A2"])
    sos = butter(4, [1, 40], btype="band", fs=fs, output="sos")
    b, a = iirnotch(50, 30, fs)
    X = np.array([filtfilt(b, a, sosfiltfilt(sos, sig[c] - sig[c].mean())) for c in CH + ["A1", "A2"]])
    X = X[:6] - X[6:8].mean(0)                       # linked-ears reference
    X = X[:, int(30 * fs):int(170 * fs)]             # main task window
    L, S = int(4 * fs), int(2 * fs)
    starts = list(range(0, X.shape[1] - L + 1, S))
    ptp = np.array([[np.ptp(X[c, s:s + L]) for c in range(6)] for s in starts])
    med = np.median(ptp, axis=0)
    keep = (ptp <= 5 * med).all(axis=1)
    info.append(dict(trial=trial, condition="High" if COND[trial] else "Low", start=start, duration_s=T,
                     epochs_total=len(starts), epochs_kept=int(keep.sum())))
    for e, s in enumerate(starts):
        if not keep[e]:
            continue
        fr, P = welch(X[:, s:s + L], fs=fs, window="hann", nperseg=int(fs), noverlap=int(fs // 2), axis=1)
        tot = np.trapezoid(P[:, (fr >= 1) & (fr <= 30)], fr[(fr >= 1) & (fr <= 30)], axis=1)
        r = {"trial": trial, "y": COND[trial], "epoch": e}
        for bn, (lo, hi) in BANDS.items():
            m = (fr >= lo) & (fr <= hi)
            bp = np.trapezoid(P[:, m], fr[m], axis=1)
            for ci, c in enumerate(CH):
                r[f"abs_{bn}_{c}"] = np.log10(bp[ci]); r[f"rel_{bn}_{c}"] = bp[ci] / tot[ci]
        rows.append(r)
        psd_store[COND[trial]].append(P)
    psd_fr = fr

df = pd.DataFrame(rows)
df.to_csv(f"{OUT}/lab_features_epochs.csv", index=False)
pd.DataFrame(info).to_csv(f"{OUT}/lab_recordings.csv", index=False)
feats = [c for c in df.columns if c.startswith(("abs_", "rel_"))]

# trial-level summary of key features
df["frontal_theta"] = df[["abs_theta_F3", "abs_theta_F4"]].mean(1)
df["posterior_alpha"] = df[["abs_alpha_T7", "abs_alpha_T8"]].mean(1)
df["mean_beta"] = df[[f"abs_beta_{c}" for c in CH]].mean(1)
df["rel_frontal_theta"] = df[["rel_theta_F3", "rel_theta_F4"]].mean(1)
df["rel_posterior_alpha"] = df[["rel_alpha_T7", "rel_alpha_T8"]].mean(1)
key = ["frontal_theta", "posterior_alpha", "mean_beta", "rel_frontal_theta", "rel_posterior_alpha"]
trial_means = df.groupby(["trial", "y"])[key].mean().reset_index()
trial_means.to_csv(f"{OUT}/lab_trial_means.csv", index=False)
comp = []
for k in key:
    lo = trial_means.loc[trial_means.y == 0, k].values; hi = trial_means.loc[trial_means.y == 1, k].values
    p = mannwhitneyu(hi, lo, alternative="two-sided", method="exact").pvalue
    comp.append(dict(feature=k, low_mean=lo.mean(), high_mean=hi.mean(), diff_high_minus_low=hi.mean() - lo.mean(),
                     high_gt_low_all=bool(hi.min() > lo.max()), high_lt_low_all=bool(hi.max() < lo.min()), mannwhitney_p_exact=p))
comp = pd.DataFrame(comp); comp.to_csv(f"{OUT}/lab_low_vs_high_trials.csv", index=False)

# leave-one-trial-out classification (same model as Phase 1 proposed model)
proba = np.zeros(len(df)); pred = np.zeros(len(df), int); folds = []
for t in range(1, 7):
    te = df.trial == t; tr = ~te
    assert set(df.loc[tr, "trial"]).isdisjoint(set(df.loc[te, "trial"]))
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=42))
    m.fit(df.loc[tr, feats], df.loc[tr, "y"])
    proba[te.values] = m.predict_proba(df.loc[te, feats])[:, 1]
    pred[te.values] = (proba[te.values] >= 0.5).astype(int)
    folds.append(dict(test_trial=t, condition="High" if COND[t] else "Low", n_epochs=int(te.sum()),
                      mean_proba_high=float(proba[te.values].mean()), share_pred_high=float(pred[te.values].mean())))
y = df.y.values
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
res = dict(n_epochs=int(len(df)), n_low=int((y == 0).sum()), n_high=int((y == 1).sum()),
           auc=roc_auc_score(y, proba), balanced_accuracy=balanced_accuracy_score(y, pred),
           recall_high=recall_score(y, pred), precision_high=precision_score(y, pred), specificity=tn / (tn + fp),
           tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
           trial_level_auc=roc_auc_score([COND[t] for t in range(1, 7)], [f["mean_proba_high"] for f in folds]))
json.dump(res, open(f"{OUT}/lab_classification.json", "w"), indent=2)
pd.DataFrame(folds).to_csv(f"{OUT}/lab_folds.csv", index=False)

# figures
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9})
P0 = np.array(psd_store[0]); P1 = np.array(psd_store[1])
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), dpi=220, sharey=False)
for ax, idx, title in [(axes[0], [0, 1], "Frontal (F3, F4)"), (axes[1], [4, 5], "Posterior-temporal (T7, T8)")]:
    for P, lab, col in [(P0, "Low (0-back)", "#7F7F7F"), (P1, "High (2-back)", "#C00000")]:
        g = np.exp(np.log(P[:, idx, :]).mean(axis=(0, 1)))
        ax.semilogy(psd_fr, g, color=col, label=lab, lw=1.3)
    for (lo, hi), c in zip(BANDS.values(), ["#EAF4EA", "#FBE9E9", "#EEF0FA"]):
        ax.axvspan(lo, hi, color=c, zorder=0)
    ax.set_xlim(1, 35); ax.set_title(title, fontsize=9); ax.set_xlabel("Frequency (Hz)")
    sel = (psd_fr >= 1) & (psd_fr <= 35)
    vals = np.concatenate([np.exp(np.log(Pq[:, idx, :]).mean(axis=(0, 1)))[sel] for Pq in (P0, P1)])
    ax.set_ylim(vals.min() / 1.6, vals.max() * 1.6)
axes[0].set_ylabel("PSD (µV²/Hz, log)"); axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/lab_psd.png", facecolor="white"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), dpi=220)
for ax, k, title in zip(axes, ["frontal_theta", "posterior_alpha", "mean_beta"],
                        ["Frontal theta (log µV²)", "Posterior-temporal alpha (log µV²)", "Mean beta (log µV²)"]):
    for _, r in trial_means.iterrows():
        ax.bar(int(r.trial), r[k], color="#C00000" if r.y else "#BFBFBF")
    lo_ = trial_means[k].min(); hi_ = trial_means[k].max(); pad = (hi_ - lo_) * 0.6 + 1e-6
    ax.set_ylim(lo_ - pad, hi_ + pad * 0.5); ax.set_xticks(range(1, 7))
    ax.set_xticklabels([f"T{t}\n{'H' if COND[t] else 'L'}" for t in range(1, 7)], fontsize=7)
    ax.set_title(title, fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/lab_trials.png", facecolor="white"); plt.close(fig)

print(pd.DataFrame(info).to_string(index=False))
print(comp.round(4).to_string(index=False))
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}))
print(pd.DataFrame(folds).round(3).to_string(index=False))
