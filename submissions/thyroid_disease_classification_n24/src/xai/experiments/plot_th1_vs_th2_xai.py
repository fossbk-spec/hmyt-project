"""Script tạo biểu đồ XAI (TreeSHAP) so sánh giữa TH1 (25 đặc trưng) và TH2 (21 đặc trưng).

Xuất các file mới vào `xai/outputs/` (không ghi đè bất kỳ kết quả cũ nào):
- `th1_vs_th2_global_shap_comparison.png`
- `th1_vs_th2_beeswarm_primary.png`
- `th1_vs_th2_beeswarm_compensated.png`
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from machine_learning.config import MEASURED_COLS, TEST_DATA_PATH, TRAIN_DATA_PATH
from machine_learning.preprocessing import StatelessCleaner, read_allhypo_raw
from xai.explainer import ThyroidTreeExplainer

OUTPUT_DIR = PROJECT_ROOT / "xai" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_global_comparison(
    g_th1,
    g_th2,
    out_path: Path,
) -> None:
    """Vẽ biểu đồ cột ngang so sánh Global Mean |SHAP| và tỷ trọng (%) giữa TH1 và TH2."""
    # Lấy hợp các đặc trưng có đóng góp đáng kể (top 12 của TH1 + toàn bộ MEASURED_COLS)
    ranked_th1 = [f for f, _ in sorted(g_th1.overall_importance.items(), key=lambda x: x[1], reverse=True)]
    selected: list[str] = []
    for f in ranked_th1:
        if len(selected) < 12 or f in MEASURED_COLS:
            if f not in selected:
                selected.append(f)

    # Sắp xếp tăng dần theo max(TH1, TH2) để thanh lớn nhất nằm trên cùng
    selected.sort(
        key=lambda f: max(g_th1.overall_importance.get(f, 0.0), g_th2.overall_importance.get(f, 0.0))
    )

    y = np.arange(len(selected))
    height = 0.38

    vals_th1 = [g_th1.overall_importance.get(f, 0.0) for f in selected]
    pcts_th1 = [g_th1.relative_percentages.get(f, 0.0) for f in selected]
    vals_th2 = [g_th2.overall_importance.get(f, 0.0) for f in selected]
    pcts_th2 = [g_th2.relative_percentages.get(f, 0.0) for f in selected]

    fig, ax = plt.subplots(figsize=(11, 7.2), dpi=300)

    colors_th1 = ["#d95f02" if f in MEASURED_COLS else "#5c8ab8" for f in selected]
    bars1 = ax.barh(y + height / 2, vals_th1, height, color=colors_th1, edgecolor="#2b3e50", linewidth=0.6, label="TH1 (25 features — includes *_measured)")
    bars2 = ax.barh(y - height / 2, vals_th2, height, color="#286653", edgecolor="#1a4538", linewidth=0.6, label="TH2 (21 features — clinical & lab only)")

    ax.set_yticks(y)
    yticklabels = [f"{f}  [flag]" if f in MEASURED_COLS else f for f in selected]
    ax.set_yticklabels(yticklabels, fontsize=9.5, fontfamily="serif")
    for ticklabel, f in zip(ax.get_yticklabels(), selected):
        if f in MEASURED_COLS:
            ticklabel.set_color("#b24700")
            ticklabel.set_fontweight("bold")

    max_val = max(max(vals_th1), max(vals_th2))
    ax.set_xlim(0, max_val * 1.28)
    ax.set_xlabel("Overall Mean |SHAP| Value (Log-Odds across 3 Classes)", fontsize=10, fontfamily="serif")
    ax.set_title(
        "Global TreeSHAP Feature Importance: TH1 (25 features) vs. TH2 (21 features)\n"
        "Removing 4 *_measured flags (12.50% in TH1) shifts attribution to biological biomarkers",
        fontsize=11,
        fontweight="bold",
        fontfamily="serif",
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.45)

    for i, f in enumerate(selected):
        v1, p1 = vals_th1[i], pcts_th1[i]
        v2, p2 = vals_th2[i], pcts_th2[i]
        ax.text(v1 + 0.02, i + height / 2, f"{v1:.3f} ({p1:.2f}%)", va="center", fontsize=8, fontfamily="serif", color="#1f2d3d")
        if f in MEASURED_COLS:
            ax.text(0.02, i - height / 2, "Removed in TH2", va="center", fontsize=7.8, style="italic", fontfamily="serif", color="#7f8c8d")
        else:
            ax.text(v2 + 0.02, i - height / 2, f"{v2:.3f} ({p2:.2f}%)", va="center", fontsize=8, fontfamily="serif", color="#1a4538")

    # Chú thích màu cam cho 4 cờ *_measured
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#5c8ab8", edgecolor="#2b3e50", label="TH1 (25 features): Clinical / Lab"),
        Patch(facecolor="#d95f02", edgecolor="#2b3e50", label="TH1 only: *_measured flags (12.50% total)"),
        Patch(facecolor="#286653", edgecolor="#1a4538", label="TH2 (21 features, Selected): Clinical / Lab"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.8)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_beeswarm_side_by_side(
    data_by_fs: dict[str, tuple],
    class_name: str,
    class_title: str,
    out_path: Path,
) -> None:
    """Vẽ 2 biểu đồ SHAP Beeswarm (TH1 | TH2) cạnh nhau cho cùng 1 lớp chẩn đoán."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=300)

    for idx, fs in enumerate(("TH1", "TH2")):
        exp, X_trans_df, shap_matrix_3d = data_by_fs[fs]
        c_idx = exp.class_indices[class_name]
        exp_obj = shap.Explanation(
            values=shap_matrix_3d[:, :, c_idx],
            base_values=np.full(len(X_trans_df), exp.expected_values[c_idx]),
            data=X_trans_df.values,
            feature_names=exp.feature_names,
        )
        plt.sca(axes[idx])
        shap.plots.beeswarm(
            exp_obj,
            max_display=10,
            show=False,
            color_bar=(idx == 1),
            plot_size=None,
        )
        subtitle = (
            f"TH1 (25 features) — Class: {class_title}"
            if fs == "TH1"
            else f"TH2 (21 features, Selected) — Class: {class_title}"
        )
        axes[idx].set_title(subtitle, fontsize=10.5, fontweight="bold", fontfamily="serif", pad=8)
        axes[idx].set_xlabel("SHAP value (impact on model output)", fontsize=9.5, fontfamily="serif")

        # Tô màu cam nhãn các biến *_measured bên TH1 để dễ nhận diện
        if fs == "TH1":
            for ticklabel in axes[idx].get_yticklabels():
                if ticklabel.get_text().strip() in MEASURED_COLS:
                    ticklabel.set_color("#b24700")
                    ticklabel.set_fontweight("bold")

    fig.suptitle(
        f"SHAP Summary Beeswarm Comparison: TH1 vs. TH2 (Class: {class_title})",
        fontsize=12.5,
        fontweight="bold",
        fontfamily="serif",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    raw_train = read_allhypo_raw(TRAIN_DATA_PATH, "train")
    raw_test = read_allhypo_raw(TEST_DATA_PATH, "test")
    train_df, _, _ = StatelessCleaner.clean_datasets(raw_train, raw_test)
    X_dev = train_df.drop(columns=["y"])

    data_by_fs = {}
    globals_by_fs = {}
    for fs in ("TH1", "TH2"):
        exp = ThyroidTreeExplainer(feature_set=fs)
        X_trans_df, shap_matrix_3d, global_exp = exp.explain_dataset(X_dev, batch_size=500)
        data_by_fs[fs] = (exp, X_trans_df, shap_matrix_3d)
        globals_by_fs[fs] = global_exp

    out_bar = OUTPUT_DIR / "th1_vs_th2_global_shap_comparison.png"
    out_prim = OUTPUT_DIR / "th1_vs_th2_beeswarm_primary.png"
    out_comp = OUTPUT_DIR / "th1_vs_th2_beeswarm_compensated.png"

    plot_global_comparison(globals_by_fs["TH1"], globals_by_fs["TH2"], out_bar)
    plot_beeswarm_side_by_side(data_by_fs, "primary", "Primary Hypothyroid", out_prim)
    plot_beeswarm_side_by_side(data_by_fs, "compensated", "Compensated Hypothyroid", out_comp)

    print("Created:", out_bar)
    print("Created:", out_prim)
    print("Created:", out_comp)


if __name__ == "__main__":
    main()
