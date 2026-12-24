"""Vẽ các hình dùng trong báo cáo và slide từ file kết quả thật trong results/.

Chạy: python src/ve_hinh_bao_cao.py   (từ thư mục amd_nhom13)
Script chỉ đọc CSV/JSON trong results/, không chứa số liệu nhập tay.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "results" / "hinh_bao_cao"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLOR = {"A0_baseline": "#257de0", "A3_aug_cbam_focal": "#f47230", "A1_aug": "#00b894", "A2_aug_cbam": "#f2a600"}
NAME = {"A0_baseline": "A0: baseline", "A1_aug": "A1: + Aug", "A2_aug_cbam": "A2: + Aug + CBAM",
        "A3_aug_cbam_focal": "A3: đề xuất"}
METRICS = {"Accuracy": "Accuracy", "Balanced_accuracy": "Balanced accuracy", "Precision_AMD": "Precision (AMD)",
           "Sensitivity": "Sensitivity (AMD)", "Specificity": "Specificity", "F1_AMD": "F1 (AMD)",
           "Macro_F1": "Macro-F1", "ROC_AUC": "ROC-AUC", "PR_AUC": "PR-AUC"}
A0, A3 = "A0_baseline", "A3_aug_cbam_focal"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "axes.edgecolor": "#c2c2c2", "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                     "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
nghin = lambda n: f"{n:,}".replace(",", ".")
vn = lambda x, k=3: f"{x:.{k}f}".replace(".", ",")

def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def decimal_comma(axis):
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))

ci = pd.read_csv(RES / "test_metrics_ci95.csv")
hist = pd.read_csv(RES / "training_history.csv")
prob = pd.read_csv(RES / "test_probabilities.csv")
runs = pd.read_csv(RES / "test_metrics_all_seeds.csv")
split = pd.read_csv(RES / "split_summary.csv")
cfg = json.loads((RES / "run_config.json").read_text(encoding="utf-8"))
y = prob["target"].to_numpy()

# 1. Phân bố lớp theo tập
fig, ax = plt.subplots(figsize=(6.4, 3.3))
names = ["Train", "Validation", "Test"]
ax.bar(names, split["Normal"], color=COLOR[A0], width=0.5, label="Normal", edgecolor="white", linewidth=1.5)
ax.bar(names, split["AMD"], bottom=split["Normal"], color=COLOR[A3], width=0.5, label="AMD", edgecolor="white", linewidth=1.5)
for i, r in split.iterrows():
    ax.text(i, r["images"] + 40, f"{nghin(r['Normal'])} Normal + {r['AMD']} AMD\n(AMD {vn(100 * r['AMD'] / r['images'], 1)}%)",
            ha="center", va="bottom", fontsize=9)
ax.set_xlim(-0.65, 2.6); ax.set_ylim(0, split["images"].max() * 1.22); ax.set_ylabel("Số ảnh"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper right")
save(fig, "phan_bo_theo_tap.png")

# 2. Quá trình huấn luyện
def training(keys, name):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
    for a, (col, t) in zip(axes, [("train_loss", "Train loss"), ("val_logloss", "Validation log-loss"), ("val_Macro_F1", "Validation Macro-F1")]):
        for k in keys:
            h = hist[(hist["config"] == k) & (hist["seed"] == cfg["primary_seed"])]
            a.plot(h["epoch"], h[col], color=COLOR[k], lw=2, marker="o", ms=4, label=NAME[k])
            best = h.loc[h["val_Macro_F1"].idxmax()]
            a.plot(best["epoch"], best[col], "o", ms=11, mfc="none", mec=INK, mew=1.4)
        a.set_title(t); a.set_xlabel("Epoch"); a.set_xticks(range(1, 13)); decimal_comma(a.yaxis)
    if len(keys) > 1:
        axes[0].legend(frameon=False)
    fig.text(0.5, -0.04, "Vòng tròn đen: epoch của checkpoint được chọn (Macro-F1 validation cao nhất).", ha="center", color=MUTED, fontsize=9)
    fig.tight_layout(); save(fig, name)
training([A0], "huan_luyen_baseline.png")
training([A0, A3], "huan_luyen_so_sanh.png")

# 3. Chỉ số kèm khoảng tin cậy 95%
def interval(keys, name):
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(METRICS) * (1 if len(keys) == 1 else 1.25) + 0.7))
    for j, k in enumerate(keys):
        off = 0 if len(keys) == 1 else (-0.17 if j == 0 else 0.17)
        d = ci[ci["config"] == k].set_index("metric")
        for i, m in enumerate(METRICS):
            v, lo, hi = d.loc[m, ["value", "ci95_low", "ci95_high"]]
            ax.plot([lo, hi], [i + off] * 2, color=COLOR[k], lw=2.2, solid_capstyle="round")
            ax.plot(v, i + off, "o", ms=8, color=COLOR[k], mec="white", mew=1.5, label=NAME[k] if i == 0 else None)
            ax.text(1.03, i + off, f"{vn(v)} ({vn(lo)}–{vn(hi)})", va="center", fontsize=8.5)
    ax.set_yticks(range(len(METRICS)), METRICS.values()); ax.invert_yaxis(); ax.set_xlim(0, 1.0)
    ax.tick_params(axis="y", labelcolor=INK); ax.grid(axis="y", visible=False); decimal_comma(ax.xaxis)
    ax.set_xlabel("Giá trị trên tập test, thanh ngang là khoảng tin cậy 95%")
    if len(keys) > 1:
        ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, name)
interval([A0], "chi_so_baseline.png")
interval([A0, A3], "so_sanh_ci95.png")

# 4. Ma trận nhầm lẫn
def confusion(keys, name):
    fig, axes = plt.subplots(1, len(keys), figsize=(3.7 * len(keys), 3.3), squeeze=False)
    for a, k in zip(axes[0], keys):
        c = cfg["confusion_seed42"][k]; cm = [[c["TN"], c["FP"]], [c["FN"], c["TP"]]]
        for i in range(2):
            tot = sum(cm[i])
            for j in range(2):
                f = cm[i][j] / tot
                a.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc=plt.cm.Blues(0.08 + 0.75 * f), ec="white", lw=3))
                a.text(j, i, f"{['TN', 'FP', 'FN', 'TP'][2 * i + j]} = {cm[i][j]}\n{vn(100 * f, 1)}%", ha="center", va="center",
                       fontsize=12, color="white" if f > .7 else INK)
        a.set_xlim(-.5, 1.5); a.set_ylim(1.5, -.5); a.grid(False); a.set_xticks([0, 1], ["Normal", "AMD"]); a.set_yticks([0, 1], ["Normal", "AMD"])
        a.set_xlabel("Dự đoán"); a.set_ylabel("Thực tế"); a.tick_params(length=0, labelcolor=INK)
        for s in a.spines.values(): s.set_visible(False)
        if len(keys) > 1: a.set_title(NAME[k])
    fig.tight_layout(); save(fig, name)
confusion([A0], "ma_tran_baseline.png")
confusion([A0, A3], "ma_tran_so_sanh.png")

# 5. ROC và Precision-Recall
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.1))
for k in [A0, "A1_aug", "A2_aug_cbam", A3]:
    p = prob[f"{k}_seed{cfg['primary_seed']}"]
    fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
    lw = 2.4 if k in (A0, A3) else 1.4
    ax[0].plot(fpr, tpr, color=COLOR[k], lw=lw, label=f"{NAME[k]} ({vn(roc_auc_score(y, p))})")
    ax[1].plot(rc, pr, color=COLOR[k], lw=lw, label=f"{NAME[k]} ({vn(average_precision_score(y, p))})")
ax[0].plot([0, 1], [0, 1], "--", color="#c2c2c2"); ax[1].axhline(y.mean(), ls="--", color="#c2c2c2")
ax[1].text(0.02, y.mean() + .015, f"Đoán ngẫu nhiên: {vn(y.mean())}", color=MUTED, fontsize=8.5)
for a, t, xl, yl, loc in [(ax[0], "Đường ROC (AUC trong ngoặc)", "1 − Specificity", "Sensitivity", "lower right"),
                          (ax[1], "Đường Precision–Recall (AUC trong ngoặc)", "Recall", "Precision", "upper right")]:
    a.set_title(t); a.set_xlabel(xl); a.set_ylabel(yl); a.set_xlim(-.01, 1.01); a.set_ylim(0, 1.03)
    decimal_comma(a.xaxis); decimal_comma(a.yaxis); a.legend(frameon=False, fontsize=8.5, loc=loc)
fig.tight_layout(); save(fig, "roc_pr.png")

# 6. Ablation: từng seed và trung bình
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
keys = [A0, "A1_aug", "A2_aug_cbam", A3]
for a, m in zip(axes, ["Sensitivity", "Macro_F1", "PR_AUC"]):
    for i, k in enumerate(keys):
        v = runs.loc[runs["config"] == k, m]
        a.plot(v, [i] * len(v), "o", ms=7, color=COLOR[k], alpha=.55, mec="white")
        a.plot([v.mean()] * 2, [i - .28, i + .28], color=INK, lw=2.4)
        a.text(v.mean(), i - .34, vn(v.mean()), ha="center", va="bottom", fontsize=9)
    a.set_title(METRICS[m]); a.grid(axis="y", visible=False); decimal_comma(a.xaxis); a.margins(x=.12)
axes[0].set_yticks(range(4), [NAME[k] for k in keys]); axes[0].set_ylim(3.5, -.75); axes[0].tick_params(axis="y", labelcolor=INK)
fig.text(0.5, -0.03, "Mỗi chấm là một seed huấn luyện (42, 43, 44); vạch đen là trung bình.", ha="center", color=MUTED, fontsize=9)
fig.tight_layout(); save(fig, "ablation_3_seed.png")
print("Đã lưu", len(list(OUT.glob('*.png'))), "hình vào", OUT.relative_to(ROOT))
