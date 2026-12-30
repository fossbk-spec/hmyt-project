# -*- coding: utf-8 -*-
"""
Sinh các hình để đưa vào slide, từ results.csv do icbhi_train.py tạo ra.
Chạy trên Colab (trong thư mục có results.csv, vd runs_team06_v2):

!python make_figures.py --csv runs_team06_v2/results.csv --out figs
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Bảng màu Okabe-Ito (an toàn cho người mù màu) - 1 màu cố định cho mỗi model, không xoay vòng.
COLORS = {
    "logreg": "#E69F00", "svm": "#56B4E9", "rf": "#009E73",
    "cnn": "#0072B2", "crnn": "#D55E00",
}
MODEL_ORDER = ["logreg", "svm", "rf", "cnn", "crnn"]
MODEL_LABEL = {"logreg": "Logistic Regression", "svm": "SVM", "rf": "Random Forest",
               "cnn": "CNN", "crnn": "CRNN"}
CLASS_COLS = ["rec_Normal", "rec_Crackle", "rec_Wheeze", "rec_Both"]
CLASS_LABEL = ["Normal", "Crackle", "Wheeze", "Both"]


def present_models(df):
    return [m for m in MODEL_ORDER if m in df.model.unique()]


def fig_icbhi_by_fold(df, out):
    """ICBHI Score theo từng fold (4 thiết bị LODO + official), nhóm theo model, có CI 95%."""
    d = df[df.tag.str.contains("spec=1") | ~df.tag.str.contains("spec=")]
    folds = [f for f in ["lodo_AKGC417L", "lodo_Litt3200", "lodo_LittC2SE", "lodo_Meditron", "official"]
             if f in d.fold.unique()]
    models = present_models(d)
    x = np.arange(len(folds))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, m in enumerate(models):
        sub = d[d.model == m].set_index("fold").reindex(folds)
        icbhi = sub.icbhi.values * 100
        err_lo = icbhi - sub.ci_lo.values * 100
        err_hi = sub.ci_hi.values * 100 - icbhi
        ax.bar(x + i * w, icbhi, width=w, label=MODEL_LABEL[m], color=COLORS[m],
               yerr=[err_lo, err_hi], capsize=2, error_kw={"linewidth": 1})
    ax.axhline(50, color="#444444", linestyle="--", linewidth=1, label="Constant 'Normal' (= 50)")
    ax.set_xticks(x + w * (len(models) - 1) / 2)
    ax.set_xticklabels([f.replace("lodo_", "LODO: ") for f in folds], rotation=15, ha="right")
    ax.set_ylabel("ICBHI Score (%)")
    ax.set_ylim(0, 100)
    ax.set_title("ICBHI Score theo thiết bị giữ ra và official split")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_icbhi_by_fold.png"), dpi=200)
    plt.close(fig)


def fig_recall_heatmap(df, out):
    """Recall từng lớp (official split, spec=1 nếu có) - 1 heatmap cho mỗi model."""
    d = df[(df.fold == "official") & (df.tag.str.contains("spec=1") | ~df.tag.str.contains("spec="))]
    models = present_models(d)
    mat = np.array([d[d.model == m][CLASS_COLS].values[0] * 100 for m in models])
    fig, ax = plt.subplots(figsize=(6, 1.2 + 0.5 * len(models)))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASS_LABEL)
    ax.set_yticks(range(len(models))); ax.set_yticklabels([MODEL_LABEL[m] for m in models])
    for i in range(len(models)):
        for j in range(4):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                    color="white" if v > 55 else "black", fontsize=10)
    ax.set_title("Recall theo lớp - official split (%)")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Recall (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_recall_heatmap_official.png"), dpi=200)
    plt.close(fig)


def fig_auc_calibration(df, out):
    """AUC macro OVR và calibration slope (official split, spec=1 nếu có) - 2 panel cạnh nhau."""
    d = df[(df.fold == "official") & (df.tag.str.contains("spec=1") | ~df.tag.str.contains("spec="))]
    models = present_models(d)
    auc = [d[d.model == m].auc_macro_ovr.values[0] for m in models]
    slope = [d[d.model == m].calib_slope_abnormal.values[0] for m in models]
    colors = [COLORS[m] for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(range(len(models)), auc, color=colors)
    axes[0].axhline(0.5, color="#444444", linestyle="--", linewidth=1, label="Ngẫu nhiên (0.5)")
    axes[0].set_xticks(range(len(models))); axes[0].set_xticklabels([MODEL_LABEL[m] for m in models], rotation=20, ha="right")
    axes[0].set_ylabel("AUC macro (one-vs-rest)")
    axes[0].set_ylim(0, 1); axes[0].set_title("AUC - official split"); axes[0].legend(fontsize=8)
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].bar(range(len(models)), slope, color=colors)
    axes[1].axhline(1.0, color="#444444", linestyle="--", linewidth=1, label="Hiệu chỉnh hoàn hảo (slope=1)")
    axes[1].set_xticks(range(len(models))); axes[1].set_xticklabels([MODEL_LABEL[m] for m in models], rotation=20, ha="right")
    axes[1].set_ylabel("Calibration slope (bất thường vs Normal)")
    axes[1].set_title("Calibration slope - official split"); axes[1].legend(fontsize=8)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_auc_calibration.png"), dpi=200)
    plt.close(fig)


def fig_augmentation_ablation(df, out):
    """So sánh CNN/CRNN có/không SpecAugment (spec=1 vs spec=0), ICBHI Score theo fold."""
    sub = df[df.model.isin(["cnn", "crnn"])].copy()
    sub["spec"] = sub.tag.str.extract(r"spec=(\d)").fillna("1")
    if sub.spec.nunique() < 2:
        print("[BỎ QUA fig4] Chưa có đủ dữ liệu spec=0 và spec=1 cho cnn/crnn.")
        return
    folds = [f for f in ["lodo_AKGC417L", "lodo_Litt3200", "lodo_LittC2SE", "lodo_Meditron", "official"]
             if f in sub.fold.unique()]
    models = [m for m in ["cnn", "crnn"] if m in sub.model.unique()]
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4.5), squeeze=False)
    axes = axes[0]
    x = np.arange(len(folds))
    for ax, m in zip(axes, models):
        for spec, color, label in [("1", COLORS[m], "Có SpecAugment"), ("0", "#999999", "Không SpecAugment")]:
            s = sub[(sub.model == m) & (sub.spec == spec)].set_index("fold").reindex(folds)
            ax.plot(x, s.icbhi.values * 100, marker="o", color=color, label=label)
        ax.axhline(50, color="#444444", linestyle="--", linewidth=1)
        ax.set_xticks(x); ax.set_xticklabels([f.replace("lodo_", "LODO: ") for f in folds], rotation=15, ha="right")
        ax.set_ylabel("ICBHI Score (%)"); ax.set_ylim(0, 100)
        ax.set_title(f"{MODEL_LABEL[m]}: có vs không SpecAugment")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig4_augmentation_ablation.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="figs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.csv)

    fig_icbhi_by_fold(df, args.out)
    fig_recall_heatmap(df, args.out)
    fig_auc_calibration(df, args.out)
    fig_augmentation_ablation(df, args.out)
    print(f"Đã lưu hình vào: {os.path.abspath(args.out)}")
    for f in sorted(os.listdir(args.out)):
        print(" -", f)


if __name__ == "__main__":
    main()
