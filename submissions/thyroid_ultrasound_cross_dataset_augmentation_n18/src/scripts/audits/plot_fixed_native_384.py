#!/usr/bin/env python3
"""
Generates 3 publication-quality comparison figures for Fixed Native-Pixel 384x384
Window Crop vs. p_squared 224x224 baseline on ThyroidXL and TN5000.
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor
from scripts.audits.evaluate_fixed_native_384 import fixed_window_bounds, TARGET_SIZE


plt.rcParams.update({
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 8.2,
    "figure.dpi": 160,
})


def load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def render_p224_and_fixed384(
    prep224: UnifiedThyroidPreprocessor,
    raw_img: Image.Image,
    man_row: Dict[str, str],
) -> Tuple[np.ndarray, Tuple[float, float, float, float], np.ndarray, Tuple[float, float, float, float], int]:
    bx0, bx1 = int(man_row["box_x0"]), int(man_row["box_x1"])
    by0, by1 = int(man_row["box_y0"]), int(man_row["box_y1"])
    img_w, img_h = raw_img.size

    # p_squared 224
    p_crop, (pcx0, pcx1, pcy0, pcy1) = prep224.crop_with_context(raw_img, bx0, bx1, by0, by1)
    p_harm = prep224.harmonize_color_space(p_crop)
    p_canvas, (pl, pt, pr, pb) = prep224.resize_and_pad(p_harm)
    p224_arr = np.asarray(p_canvas.convert("L"), dtype=np.float32)
    ps = (224 - pl - pr) / float(pcx1 - pcx0)
    p_box = (
        pl + (bx0 - pcx0) * ps,
        pt + (by0 - pcy0) * ps,
        (bx1 - bx0) * ps,
        (by1 - by0) * ps,
    )

    # fixed_384
    (fx0, fx1, fy0, fy1), ctx_side, is_down = fixed_window_bounds(img_w, img_h, bx0, bx1, by0, by1, 0.15, TARGET_SIZE)
    fw, fh = fx1 - fx0, fy1 - fy0
    f_crop = raw_img.crop((fx0, fy0, fx1, fy1)).convert("L")
    if is_down:
        fs = TARGET_SIZE / float(max(fw, fh))
        rw, rh = max(1, int(round(fw * fs))), max(1, int(round(fh * fs)))
        f_res = f_crop.resize((rw, rh), Image.Resampling.LANCZOS)
    else:
        fs = 1.0
        rw, rh = fw, fh
        f_res = f_crop

    f_canvas = Image.new("L", (TARGET_SIZE, TARGET_SIZE), 0)
    fpl = (TARGET_SIZE - rw) // 2
    fpt = (TARGET_SIZE - rh) // 2
    f_canvas.paste(f_res, (fpl, fpt))
    f384_arr = np.asarray(f_canvas, dtype=np.float32)
    f_box = (
        fpl + (bx0 - fx0) * fs,
        fpt + (by0 - fy0) * fs,
        (bx1 - bx0) * fs,
        (by1 - by0) * fs,
    )

    return p224_arr, p_box, f384_arr, f_box, ctx_side


def fig1_visual_comparison(
    txl_rows: List[Dict[str, str]],
    tn_rows: List[Dict[str, str]],
    txl_man: Dict[str, Dict[str, str]],
    tn_man: Dict[str, Dict[str, str]],
    ws: Path,
    out_path: Path,
) -> None:
    prep224 = UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, crop_mode="square", intensity_mode="none")

    def pick3(rows, targets):
        picks, used = [], set()
        for t in targets:
            best = min((r for r in rows if r["sample_id"] not in used and int(r["needs_zero_pad"]) == 0),
                       key=lambda r: abs(int(r["context_side"]) - t))
            picks.append(best)
            used.add(best["sample_id"])
        return picks

    txl_picks = pick3(txl_rows, [115, 250, 540])
    tn_picks = pick3(tn_rows, [95, 230, 520])
    all_picks = [("ThyroidXL", r) for r in txl_picks] + [("TN5000", r) for r in tn_picks]

    fig, axes = plt.subplots(6, 2, figsize=(9.2, 19.5))
    with zipfile.ZipFile(ws / "data/TN5000_forReview.zip", "r") as zf:
        for i, (ds, mrow) in enumerate(all_picks):
            sid = mrow["sample_id"]
            mr = txl_man[sid] if ds == "ThyroidXL" else tn_man[sid]
            if ds == "ThyroidXL":
                im = Image.open(ws / mr["rel_image_path"]); im.load()
            else:
                im = prep224.load_tn5000_image(zf, mr["rel_image_zip_path"])

            p224, pbox, f384, fbox, ctx_side = render_p224_and_fixed384(prep224, im, mr)
            p_occ = float(mrow["p224_occ_pct"])
            f_occ = float(mrow["fix384_occ_pct"])
            mode_lbl = "1:1 Native (0 resize)" if int(mrow["is_downsampled"]) == 0 else f"Down {float(mrow['down_factor']):.2f}× (Lanczos)"

            ax0, ax1 = axes[i]
            ax0.imshow(p224, cmap="gray", vmin=0, vmax=255)
            ax0.add_patch(patches.Rectangle((pbox[0], pbox[1]), pbox[2], pbox[3], fill=False, edgecolor="#00e5ff", linewidth=1.3, linestyle="--"))
            ax0.set_ylabel(f"{ds}\n{sid}\nctx={ctx_side} px", fontsize=8.5, fontweight="bold")
            ax0.text(0.03, 0.96, f"ROI occ: {p_occ:.1f}%\nScale: {224/ctx_side:.2f}×", transform=ax0.transAxes,
                     va="top", ha="left", fontsize=7.6, color="white", bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.68))

            ax1.imshow(f384, cmap="gray", vmin=0, vmax=255)
            ax1.add_patch(patches.Rectangle((fbox[0], fbox[1]), fbox[2], fbox[3], fill=False, edgecolor="#ffab00", linewidth=1.3, linestyle="--"))
            ax1.text(0.03, 0.96, f"ROI occ: {f_occ:.1f}%\n{mode_lbl}", transform=ax1.transAxes,
                     va="top", ha="left", fontsize=7.6, color="white", bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.68))

            for a in (ax0, ax1):
                a.set_xticks([]); a.set_yticks([])
            if i == 0:
                ax0.set_title("p_squared (224×224 BILINEAR)\nAll nodules scaled to same frame size", fontsize=9.8, fontweight="bold")
                ax1.set_title("Fixed Native-Pixel (384×384)\nTrue proportions & 1:1 texture preserved", fontsize=9.8, fontweight="bold")

    fig.suptitle("Visual Framing Comparison: p_squared (224×224) vs. Fixed Native-Pixel (384×384)", fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig2_proportions_and_tradeoffs(
    txl_rows: List[Dict[str, str]],
    tn_rows: List[Dict[str, str]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8))

    def arr(rows, k): return np.array([float(r[k]) for r in rows], dtype=np.float64)

    # Panel A: Proportion preservation (Orig box diag vs Rendered box diag)
    ax = axes[0, 0]
    rng = np.random.default_rng(42)
    for rows, col, name in ((txl_rows, "#1f77b4", "ThyroidXL"), (tn_rows, "#d95f02", "TN5000")):
        od = arr(rows, "orig_box_diag")
        p2 = arr(rows, "p224_rendered_diag")
        f3 = arr(rows, "fix384_rendered_diag")
        idx = rng.choice(len(od), size=min(1200, len(od)), replace=False)
        ax.scatter(od[idx], f3[idx], s=6, alpha=0.22, color=col, label=f"{name} Fixed-384 (r={np.corrcoef(od,f3)[0,1]:.2f})")
    od_all = arr(txl_rows, "orig_box_diag")
    p2_all = arr(txl_rows, "p224_rendered_diag")
    idx = rng.choice(len(od_all), size=1000, replace=False)
    ax.scatter(od_all[idx], p2_all[idx], s=6, alpha=0.18, color="#64748b", label=f"p_squared-224 (r={np.corrcoef(od_all,p2_all)[0,1]:.2f})")
    ax.plot([0, 450], [0, 450], "k--", linewidth=1.1, alpha=0.6, label="1:1 True Pixel Size")
    ax.set_xlim(30, 750); ax.set_ylim(30, 460)
    ax.set_xlabel("Original nodule bbox diagonal (px)")
    ax.set_ylabel("Rendered nodule bbox diagonal in input (px)")
    ax.set_title("A. Proportion Preservation: Original vs. Rendered Size")
    ax.legend(fontsize=7.6, frameon=True, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: ROI occupancy (% of input frame)
    ax = axes[0, 1]
    bins = np.linspace(0, 75, 38)
    ax.hist(arr(txl_rows, "p224_occ_pct"), bins=bins, density=True, histtype="step", linewidth=1.8, linestyle="--", color="#1f77b4", label=f"TXL p224 (med {np.median(arr(txl_rows,'p224_occ_pct')):.1f}%)")
    ax.hist(arr(txl_rows, "fix384_occ_pct"), bins=bins, density=True, alpha=0.45, color="#1f77b4", label=f"TXL Fixed-384 (med {np.median(arr(txl_rows,'fix384_occ_pct')):.1f}%)")
    ax.hist(arr(tn_rows, "p224_occ_pct"), bins=bins, density=True, histtype="step", linewidth=1.8, linestyle="--", color="#d95f02", label=f"TN5000 p224 (med {np.median(arr(tn_rows,'p224_occ_pct')):.1f}%)")
    ax.hist(arr(tn_rows, "fix384_occ_pct"), bins=bins, density=True, alpha=0.45, color="#d95f02", label=f"TN5000 Fixed-384 (med {np.median(arr(tn_rows,'fix384_occ_pct')):.1f}%)")
    ax.axvline(5.0, color="crimson", linestyle=":", linewidth=1.3, label="5% tiny-ROI threshold")
    ax.set_xlabel("Nodule GT bbox area as % of input frame")
    ax.set_ylabel("Density")
    ax.set_title("B. Trade-off: Nodule Occupancy in Frame")
    ax.legend(fontsize=7.4, frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Near-black pixel fraction (I <= 5) — checks ultrasound border bleed
    ax = axes[1, 0]
    labels = ["TXL\np_sq 224", "TXL\nFixed 384", "TN5000\np_sq 224", "TN5000\nFixed 384"]
    data = [
        arr(txl_rows, "p224_black_pct"),
        arr(txl_rows, "fix384_total_black_pct"),
        arr(tn_rows, "p224_black_pct"),
        arr(tn_rows, "fix384_total_black_pct"),
    ]
    bp = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.5))
    for patch, col in zip(bp["boxes"], ["#93c5fd", "#1f77b4", "#fdba74", "#d95f02"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for idx_b, d in enumerate(data, start=1):
        ax.text(idx_b, np.percentile(d, 75) + 0.8, f"med {np.median(d):.1f}%\nP90 {np.percentile(d,90):.1f}%", ha="center", va="bottom", fontsize=7.3)
    ax.set_ylabel("Near-black pixels (I ≤ 5, % of frame)")
    ax.set_title("C. Trade-off: Ultrasound Border / Black-Region Bleed")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Nodule center offset from frame center due to border clamping
    ax = axes[1, 1]
    bins_o = np.linspace(0, 45, 36)
    txl_off = arr(txl_rows, "center_offset_pct")
    tn_off = arr(tn_rows, "center_offset_pct")
    ax.hist(txl_off, bins=bins_o, density=True, alpha=0.55, color="#1f77b4", label=f"ThyroidXL (med {np.median(txl_off):.1f}%, P90 {np.percentile(txl_off,90):.1f}%)")
    ax.hist(tn_off, bins=bins_o, density=True, alpha=0.55, color="#d95f02", label=f"TN5000 (med {np.median(tn_off):.1f}%, P90 {np.percentile(tn_off,90):.1f}%)")
    ax.set_xlabel("Nodule center offset from 384×384 frame center (% of 384 px)")
    ax.set_ylabel("Density")
    ax.set_title("D. Trade-off: Off-Center Shift from Border Clamping")
    ax.legend(fontsize=7.8, frameon=True)
    ax.grid(alpha=0.25)

    fig.suptitle("Fixed Native-Pixel 384×384 vs. p_squared 224×224: Proportions & Framing Trade-offs", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig3_fidelity_comparison(
    p224_summary: Dict,
    f384_summary: Dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    metrics = ["SSIM\n(×100)", "High-FFT\nRetained %", "Local Var\nRetained %", "Bright Foci\nContrast %"]
    x = np.arange(len(metrics))
    w = 0.25

    for idx, (ds, grp_p, grp_f, title) in enumerate([
        ("ThyroidXL", p224_summary["ThyroidXL"]["by_size_bin"][">448 (>2.0x)"], f384_summary["ThyroidXL"]["gt448"], "ThyroidXL >448 px (Worst-Hit Group, N=1,652)"),
        ("TN5000", p224_summary["TN5000"]["by_size_bin"][">448 (>2.0x)"], f384_summary["TN5000"]["gt448"], "TN5000 >448 px (Worst-Hit Group, N=275)"),
    ]):
        ax = axes[idx]
        v_p224 = [
            100.0 * grp_p["ssim_full"]["median"],
            grp_p["fft_retained_high_pct"]["median"],
            100.0 * grp_p["local_var_rec"]["median"] / grp_p["local_var_orig"]["median"],
            grp_p["bright_contrast_retention_pct"]["median"],
        ]
        v_f384_b = [
            100.0 * grp_f["ssim_full_bilinear"]["median"],
            grp_f["fft_high_bilinear"]["median"],
            grp_f["lvar_rec_pct_bilinear"]["median"],
            grp_f["bright_con_pct_bilinear"]["median"],
        ]
        v_f384_l = [
            100.0 * grp_f["ssim_full_lanczos"]["median"],
            grp_f["fft_high_lanczos"]["median"],
            grp_f["lvar_rec_pct_lanczos"]["median"],
            grp_f["bright_con_pct_lanczos"]["median"],
        ]
        for ci, (vals, col, lbl) in enumerate([
            (v_p224, "#dc2626", "p_squared 224 (BILINEAR)"),
            (v_f384_b, "#2563eb", "Fixed-384 (BILINEAR)"),
            (v_f384_l, "#15803d", "Fixed-384 (LANCZOS)"),
        ]):
            bars = ax.bar(x + (ci - 1) * w, vals, w, color=col, alpha=0.88, label=lbl)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax.axhline(100, color="gray", linestyle="--", linewidth=1.0)
        ax.set_xticks(x); ax.set_xticklabels(metrics)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Median Retention / Score (%)")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8.0, frameon=True, loc="lower right")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Information Preservation on >448 px Nodules (Note: ≤384 px Is 100% Lossless 1:1 Under Fixed-384)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--eval-dir", default="outputs/audits/fixed_native_384_eval")
    parser.add_argument("--p224-dir", default="outputs/audits/p_squared_resize_eval")
    args = parser.parse_args()

    ws = Path(args.workspace).resolve()
    eval_dir = (ws / args.eval_dir).resolve()
    p224_dir = (ws / args.p224_dir).resolve()
    fig_dir = eval_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    txl_rows = load_csv(eval_dir / "thyroidxl_fixed384_metrics.csv")
    tn_rows = load_csv(eval_dir / "tn5000_fixed384_metrics.csv")
    txl_man = {r["sample_id"]: r for r in load_csv(ws / "outputs/extracted/thyroidxl_canonical_manifest.csv")}
    tn_man = {r["sample_id"]: r for r in load_csv(ws / "outputs/extracted/tn5000_canonical_manifest.csv")}
    p224_sum = json.load(open(p224_dir / "summary_metrics.json", encoding="utf-8"))
    f384_sum = json.load(open(eval_dir / "summary_fixed384.json", encoding="utf-8"))

    print("Generating Fig 1: Visual p224 vs fixed384 comparison...")
    fig1_visual_comparison(txl_rows, tn_rows, txl_man, tn_man, ws, fig_dir / "fig1_visual_p224_vs_fixed384.png")
    print("Generating Fig 2: Proportions & framing trade-offs...")
    fig2_proportions_and_tradeoffs(txl_rows, tn_rows, fig_dir / "fig2_proportions_and_tradeoffs.png")
    print("Generating Fig 3: Fidelity comparison on >448 px...")
    fig3_fidelity_comparison(p224_sum, f384_sum, fig_dir / "fig3_fidelity_p224_vs_fixed384.png")
    print(f"All 3 figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
