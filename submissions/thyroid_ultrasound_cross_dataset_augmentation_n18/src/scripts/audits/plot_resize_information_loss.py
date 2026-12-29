#!/usr/bin/env python3
"""
Generates publication-quality figures for the p_squared 224x224 resize
information-loss evaluation on ThyroidXL and TN5000.
"""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor
from scripts.audits.evaluate_resize_information_loss import (
    FREQ_BANDS,
    N_RADIAL_BINS,
    _detect_small_bright_structures,
    _parseval_psd_and_rho,
)


plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 160,
})

SIZE_BINS_ORDER = [
    "<224 (upsampled)",
    "225-336 (1.0-1.5x)",
    "337-448 (1.5-2.0x)",
    ">448 (>2.0x)",
]
SIZE_BIN_LABELS = ["<224\n(up)", "225–336\n(1.0–1.5×)", "337–448\n(1.5–2.0×)", ">448\n(>2.0×)"]


def load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _col_float(rows: List[Dict[str, str]], key: str) -> np.ndarray:
    arr = np.array([float(r[key]) for r in rows], dtype=np.float64)
    return arr


def fig1_similarity_distributions(
    txl_rows: List[Dict[str, str]],
    tn_rows: List[Dict[str, str]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))

    txl_s = _col_float(txl_rows, "side_len")
    tn_s = _col_float(tn_rows, "side_len")

    # Panel A: Crop side length distribution
    ax = axes[0, 0]
    bins = np.linspace(0, 850, 44)
    ax.hist(txl_s, bins=bins, density=True, alpha=0.55, color="#1f77b4", label=f"ThyroidXL (N={len(txl_s):,}, >224: {100*np.mean(txl_s>224):.1f}%)")
    ax.hist(tn_s, bins=bins, density=True, alpha=0.55, color="#d95f02", label=f"TN5000 (N={len(tn_s):,}, >224: {100*np.mean(tn_s>224):.1f}%)")
    ax.axvline(224, color="crimson", linestyle="--", linewidth=1.6, label="Target size = 224 px")
    ax.set_title("A. Original Square Crop Side Length Distribution")
    ax.set_xlabel("Original crop max side length (px)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, fontsize=8)
    ax.grid(alpha=0.25)

    # Helper for binned median + IQR vs side_len
    def plot_metric_vs_size(ax, metric: str, ylabel: str, title: str, ylim=None):
        bin_edges = np.array([60, 120, 180, 224, 280, 336, 400, 480, 600, 900])
        for rows, color, name in ((txl_rows, "#1f77b4", "ThyroidXL"), (tn_rows, "#d95f02", "TN5000")):
            s = _col_float(rows, "side_len")
            v = _col_float(rows, metric)
            valid = np.isfinite(v)
            s, v = s[valid], v[valid]
            # light background scatter (subsampled)
            rng = np.random.default_rng(42)
            idx = rng.choice(len(s), size=min(1200, len(s)), replace=False)
            ax.scatter(s[idx], v[idx], s=5, alpha=0.10, color=color, edgecolors="none")
            xs, meds, p25s, p75s = [], [], [], []
            for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
                m = (s >= lo) & (s < hi)
                if np.sum(m) >= 15:
                    xs.append(float(np.median(s[m])))
                    meds.append(float(np.median(v[m])))
                    p25s.append(float(np.percentile(v[m], 25)))
                    p75s.append(float(np.percentile(v[m], 75)))
            ax.plot(xs, meds, "-o", color=color, linewidth=2.0, markersize=4.5, label=f"{name} median (IQR)")
            ax.fill_between(xs, p25s, p75s, color=color, alpha=0.18)
        ax.axvline(224, color="crimson", linestyle="--", linewidth=1.3)
        ax.set_title(title)
        ax.set_xlabel("Original crop side length (px)")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.set_xlim(40, 820)
        ax.legend(frameon=True, fontsize=8)
        ax.grid(alpha=0.25)

    plot_metric_vs_size(axes[0, 1], "ssim_full", "SSIM (orig vs recon)", "B. Structural Similarity (SSIM) vs Crop Size", ylim=(0.60, 1.01))
    plot_metric_vs_size(axes[1, 0], "psnr_full", "PSNR (dB)", "C. Peak Signal-to-Noise Ratio (PSNR) vs Crop Size", ylim=(24, 52))
    plot_metric_vs_size(axes[1, 1], "mae_full", "MAE (gray levels, 0–255)", "D. Mean Absolute Error (MAE) vs Crop Size", ylim=(0, 12))

    fig.suptitle("Method 1: Image Similarity Across Crop Sizes (p_squared Baseline -> 224×224)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _pick_representative_samples(rows: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Picks 3 square samples: 1 upsampled (~140px), 1 moderate down (~340px), 1 heavy down (~540px)."""
    sq = [r for r in rows if int(r["is_square"]) == 1]
    targets = [145, 340, 540]
    picked = []
    used = set()
    for t in targets:
        best = min(
            (r for r in sq if r["sample_id"] not in used),
            key=lambda r: abs(int(r["side_len"]) - t),
        )
        picked.append(best)
        used.add(best["sample_id"])
    return picked


def _load_crop_triplet(
    prep: UnifiedThyroidPreprocessor,
    manifest_row: Dict[str, str],
    dataset: str,
    ws: Path,
    zf: zipfile.ZipFile | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int, int], np.ndarray | None]:
    bx0, bx1 = int(manifest_row["box_x0"]), int(manifest_row["box_x1"])
    by0, by1 = int(manifest_row["box_y0"]), int(manifest_row["box_y1"])

    mask_crop = None
    if dataset == "ThyroidXL":
        img_path = ws / manifest_row["rel_image_path"]
        raw_img = Image.open(img_path)
        raw_img.load()
        mask_path = img_path.parent.parent / "masks" / img_path.name
        mask_full = Image.open(mask_path) if mask_path.exists() else None
    else:
        assert zf is not None
        raw_img = prep.load_tn5000_image(zf, manifest_row["rel_image_zip_path"])
        mask_full = None

    crop_pil, (cx0, cx1, cy0, cy1) = prep.crop_with_context(raw_img, bx0, bx1, by0, by1)
    gray_pil = crop_pil.convert("L")
    ow, oh = gray_pil.size
    harmonized = prep.harmonize_color_space(crop_pil)
    canvas, (pl, pt, pr, pb) = prep.resize_and_pad(harmonized)
    resized_pil = canvas.crop((pl, pt, 224 - pr, 224 - pb)).convert("L")
    recon_pil = resized_pil.resize((ow, oh), Image.Resampling.BILINEAR)

    if mask_full is not None:
        mask_crop = np.asarray(mask_full.crop((cx0, cy0, cx1, cy1)).convert("L"), dtype=np.uint8)

    rel_box = (max(0, bx0 - cx0), min(ow, bx1 - cx0), max(0, by0 - cy0), min(oh, by1 - cy0))
    return (
        np.asarray(gray_pil, dtype=np.float32),
        np.asarray(resized_pil, dtype=np.float32),
        np.asarray(recon_pil, dtype=np.float32),
        rel_box,
        mask_crop,
    )


def fig2_visual_comparisons(
    txl_metrics: List[Dict[str, str]],
    tn_metrics: List[Dict[str, str]],
    txl_manifest_map: Dict[str, Dict[str, str]],
    tn_manifest_map: Dict[str, Dict[str, str]],
    ws: Path,
    out_path: Path,
) -> None:
    prep = UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, crop_mode="square", intensity_mode="none")
    picks_txl = _pick_representative_samples(txl_metrics)
    picks_tn = _pick_representative_samples(tn_metrics)

    all_picks = [("ThyroidXL", r) for r in picks_txl] + [("TN5000", r) for r in picks_tn]

    fig, axes = plt.subplots(len(all_picks), 4, figsize=(12.2, 16.5))
    col_titles = ["Original Square Crop", "Resized (224×224)", "Reconstructed (Orig Size)", "Abs. Difference |Orig - Recon|"]

    with zipfile.ZipFile(ws / "data/TN5000_forReview.zip", "r") as zf:
        for row_idx, (ds, mrow) in enumerate(all_picks):
            sid = mrow["sample_id"]
            man_row = txl_manifest_map[sid] if ds == "ThyroidXL" else tn_manifest_map[sid]
            orig, res, rec, (bx0, bx1, by0, by1), _ = _load_crop_triplet(prep, man_row, ds, ws, zf)
            diff = np.abs(orig - rec)

            side = int(mrow["side_len"])
            ssim_v = float(mrow["ssim_full"])
            psnr_v = float(mrow["psnr_full"])
            mae_v = float(mrow["mae_full"])

            axes[row_idx, 0].imshow(orig, cmap="gray", vmin=0, vmax=255)
            rect = patches.Rectangle((bx0, by0), bx1 - bx0, by1 - by0, linewidth=1.0, edgecolor="#00e5ff", facecolor="none", linestyle="--")
            axes[row_idx, 0].add_patch(rect)
            axes[row_idx, 0].set_ylabel(f"{ds}\n{sid}\n({side}×{side} px)", fontsize=8.5, fontweight="bold")

            axes[row_idx, 1].imshow(res, cmap="gray", vmin=0, vmax=255)
            axes[row_idx, 2].imshow(rec, cmap="gray", vmin=0, vmax=255)
            im_diff = axes[row_idx, 3].imshow(diff, cmap="inferno", vmin=0, vmax=35)
            axes[row_idx, 3].text(
                0.03, 0.96,
                f"SSIM={ssim_v:.3f}\nPSNR={psnr_v:.1f} dB\nMAE={mae_v:.2f}",
                transform=axes[row_idx, 3].transAxes,
                va="top", ha="left", fontsize=7.8, color="white",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.65),
            )

            for c in range(4):
                axes[row_idx, c].set_xticks([])
                axes[row_idx, c].set_yticks([])
                if row_idx == 0:
                    axes[row_idx, c].set_title(col_titles[c], fontsize=10, fontweight="bold")

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cb = fig.colorbar(im_diff, cax=cbar_ax)
    cb.set_label("Absolute Gray-Level Error (0–35 clipped)", fontsize=9)
    fig.suptitle("Method 1: Visual Comparison — Original, 224×224 Resized, Reconstructed, and Difference Map", fontsize=11.5, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.10, right=0.90, top=0.96, bottom=0.02, wspace=0.06, hspace=0.10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig3_frequency_examples(
    txl_metrics: List[Dict[str, str]],
    tn_metrics: List[Dict[str, str]],
    txl_manifest_map: Dict[str, Dict[str, str]],
    tn_manifest_map: Dict[str, Dict[str, str]],
    ws: Path,
    out_path: Path,
) -> None:
    prep = UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, crop_mode="square", intensity_mode="none")
    # Pick 1 heavy downsampled from ThyroidXL (~520px) and 1 from TN5000 (~480px)
    txl_pick = min((r for r in txl_metrics if int(r["is_square"]) == 1), key=lambda r: abs(int(r["side_len"]) - 520))
    tn_pick = min((r for r in tn_metrics if int(r["is_square"]) == 1), key=lambda r: abs(int(r["side_len"]) - 480))

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2))
    with zipfile.ZipFile(ws / "data/TN5000_forReview.zip", "r") as zf:
        for r_idx, (ds, mrow) in enumerate([("ThyroidXL", txl_pick), ("TN5000", tn_pick)]):
            sid = mrow["sample_id"]
            man_row = txl_manifest_map[sid] if ds == "ThyroidXL" else tn_manifest_map[sid]
            orig, res, _, _, _ = _load_crop_triplet(prep, man_row, ds, ws, zf)
            side = orig.shape[0]
            cutoff = 224.0 / side

            psd_o, rho_o = _parseval_psd_and_rho(orig, 1.0, 1.0)
            psd_r, rho_r = _parseval_psd_and_rho(res, 224.0 / side, 224.0 / side)

            # Shifted 2D log PSD
            log_o = np.log10(np.fft.fftshift(psd_o) + 1e-9)
            log_r = np.log10(np.fft.fftshift(psd_r) + 1e-9)
            vmin, vmax = np.percentile(log_o, 5), np.percentile(log_o, 99.8)

            ax0, ax1, ax2 = axes[r_idx]
            ax0.imshow(log_o, cmap="magma", vmin=vmin, vmax=vmax, extent=[-1, 1, -1, 1], origin="lower")
            circ0 = patches.Circle((0, 0), cutoff, fill=False, edgecolor="#00e5ff", linestyle="--", linewidth=1.4)
            ax0.add_patch(circ0)
            ax0.set_title(f"{ds} ({sid}, {side}×{side})\nOriginal 2D Log PSD")
            ax0.set_xlabel("Normalized $f_x$ (orig Nyquist = 1.0)")
            ax0.set_ylabel("Normalized $f_y$")

            # Place resized 2D spectrum inside [-cutoff, cutoff] on the same [-1, 1] canvas
            ax1.set_facecolor("black")
            ax1.imshow(log_r, cmap="magma", vmin=vmin, vmax=vmax, extent=[-cutoff, cutoff, -cutoff, cutoff], origin="lower")
            circ1 = patches.Circle((0, 0), cutoff, fill=False, edgecolor="#00e5ff", linestyle="--", linewidth=1.4, label=f"224 Nyquist (ρ={cutoff:.2f})")
            ax1.add_patch(circ1)
            ax1.set_xlim(-1, 1)
            ax1.set_ylim(-1, 1)
            ax1.set_title(f"Resized 224×224 2D Log PSD\n(zero energy outside ρ={cutoff:.2f})")
            ax1.set_xlabel("Normalized $f_x$ (orig Nyquist = 1.0)")
            ax1.legend(loc="upper right", fontsize=7.5, frameon=True)

            # 1D radial profile
            edges = np.linspace(0, 1.0, N_RADIAL_BINS + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            po, _ = np.histogram(rho_o[(rho_o > 0) & (rho_o <= 1)], bins=edges, weights=psd_o[(rho_o > 0) & (rho_o <= 1)])
            pr, _ = np.histogram(rho_r[(rho_r > 0) & (rho_r <= 1)], bins=edges, weights=psd_r[(rho_r > 0) & (rho_r <= 1)])
            ax2.semilogy(centers, po + 1e-10, color="#1f77b4", linewidth=2.0, label="Original")
            ax2.semilogy(centers, pr + 1e-10, color="#d95f02", linewidth=2.0, label="Resized 224×224")
            ax2.axvline(cutoff, color="#00acc1", linestyle="--", linewidth=1.3, label=f"224 Nyquist (ρ={cutoff:.2f})")
            ax2.axvspan(0.0, 0.15, color="#4caf50", alpha=0.10)
            ax2.axvspan(0.15, 0.45, color="#ffc107", alpha=0.10)
            ax2.axvspan(0.45, 1.00, color="#f44336", alpha=0.10)
            ax2.set_xlim(0, 1.0)
            ax2.set_xlabel("Normalized radial frequency ρ (orig Nyquist = 1.0)")
            ax2.set_ylabel("Parseval radial energy (log)")
            ax2.set_title(f"1D Radial Spectrum (High-band retained: {float(mrow['fft_retained_high_pct']):.1f}%)")
            ax2.legend(fontsize=7.5, frameon=True)
            ax2.grid(alpha=0.25)

    fig.suptitle("Method 2: 2D & 1D Spatial Frequency Spectra in Consistent Original-Nyquist Coordinates", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig4_frequency_aggregate(
    summary: Dict[str, Any],
    profiles: Dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    edges = np.linspace(0, 1.0, N_RADIAL_BINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    for idx, ds in enumerate(("ThyroidXL", "TN5000")):
        ax = axes[0, idx]
        prof = profiles[ds]["downsampled"]
        po = np.array(prof["orig"])
        pr = np.array(prof["resized"])
        ax.semilogy(centers, po + 1e-10, color="#1f77b4", linewidth=2.2, label="Original crop")
        ax.semilogy(centers, pr + 1e-10, color="#d95f02", linewidth=2.2, label="Resized 224×224")
        ax.axvspan(0.0, 0.15, color="#4caf50", alpha=0.12, label="Low (0–0.15)")
        ax.axvspan(0.15, 0.45, color="#ffc107", alpha=0.12, label="Med (0.15–0.45)")
        ax.axvspan(0.45, 1.00, color="#f44336", alpha=0.12, label="High (0.45–1.00)")
        ax.set_xlim(0, 1.0)
        ax.set_title(f"{ds} — Mean Radial PSD (Downsampled Crops, N={prof['n']:,})")
        ax.set_xlabel("Normalized radial frequency ρ (original Nyquist = 1.0)")
        ax.set_ylabel("Mean normalized radial energy (log)")
        ax.legend(fontsize=7.8, frameon=True, loc="lower left")
        ax.grid(alpha=0.25)

    # Bottom row: Retained energy % by size bin for Low / Med / High
    x = np.arange(len(SIZE_BINS_ORDER))
    w = 0.25
    for idx, ds in enumerate(("ThyroidXL", "TN5000")):
        ax = axes[1, idx]
        by_bin = summary[ds]["by_size_bin"]
        for b_i, (band, col, lbl) in enumerate([
            ("low", "#2ca02c", "Low (0–0.15)"),
            ("med", "#ff9800", "Medium (0.15–0.45)"),
            ("high", "#d62728", "High (0.45–1.00)"),
        ]):
            vals = [by_bin[sb][f"fft_retained_{band}_pct"]["median"] if sb in by_bin else np.nan for sb in SIZE_BINS_ORDER]
            bars = ax.bar(x + (b_i - 1) * w, vals, width=w, color=col, alpha=0.85, label=lbl)
            for bar, val in zip(bars, vals):
                if np.isfinite(val):
                    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.5)
        ax.axhline(100, color="gray", linestyle="--", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(SIZE_BIN_LABELS)
        ax.set_ylim(0, 115)
        ax.set_ylabel("Median retained energy (%)")
        ax.set_title(f"{ds} — Retained Band Energy by Original Crop Size")
        ax.legend(fontsize=8, frameon=True, loc="upper right")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Method 2: Dataset-Level Spatial Frequency Retention (ThyroidXL vs TN5000)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig5_morphological_preservation(summary: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    x = np.arange(len(SIZE_BINS_ORDER))

    # Panel A: Edge gradient ratio (224/orig vs rec/orig) showing scale compression vs smoothing
    ax = axes[0, 0]
    for ds, col, mk in (("ThyroidXL", "#1f77b4", "o"), ("TN5000", "#d95f02", "s")):
        by_bin = summary[ds]["by_size_bin"]
        r_224 = [100.0 * by_bin[sb]["edge_grad_mean_224"]["median"] / by_bin[sb]["edge_grad_mean_orig"]["median"] for sb in SIZE_BINS_ORDER]
        r_rec = [100.0 * by_bin[sb]["edge_grad_mean_rec"]["median"] / by_bin[sb]["edge_grad_mean_orig"]["median"] for sb in SIZE_BINS_ORDER]
        ax.plot(x, r_224, f"-{mk}", color=col, linewidth=2.0, label=f"{ds}: 224×224 grid / Orig")
        ax.plot(x, r_rec, f"--{mk}", color=col, linewidth=1.6, alpha=0.8, label=f"{ds}: Reconstructed / Orig")
    ax.axhline(100, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(SIZE_BIN_LABELS)
    ax.set_ylabel("Edge gradient relative to original (%)")
    ax.set_title("A. Nodule Edge Gradient: Pixel-Scale Shift vs Smoothing")
    ax.legend(fontsize=7.8, frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Small bright structures (tracked contrast retention & visibility survival)
    ax = axes[0, 1]
    for ds, col, mk in (("ThyroidXL", "#1f77b4", "o"), ("TN5000", "#d95f02", "s")):
        by_bin = summary[ds]["by_size_bin"]
        cret = [by_bin[sb]["bright_contrast_retention_pct"]["median"] for sb in SIZE_BINS_ORDER]
        vis = [by_bin[sb]["bright_visibility_rate_pct"]["mean"] for sb in SIZE_BINS_ORDER]
        ax.plot(x, cret, f"-{mk}", color=col, linewidth=2.0, label=f"{ds}: Local contrast retained (%)")
        ax.plot(x, vis, f"--{mk}", color=col, linewidth=1.6, alpha=0.8, label=f"{ds}: Visibility survival (≥20 GL, %)")
    ax.axhline(100, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(SIZE_BIN_LABELS)
    ax.set_ylim(40, 110)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("B. Small Bright Structures: Contrast & Visibility Retention")
    ax.legend(fontsize=7.8, frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Internal echotexture (local variance & local entropy relative to orig)
    ax = axes[1, 0]
    for ds, col, mk in (("ThyroidXL", "#1f77b4", "o"), ("TN5000", "#d95f02", "s")):
        by_bin = summary[ds]["by_size_bin"]
        v_rec = [100.0 * by_bin[sb]["local_var_rec"]["median"] / by_bin[sb]["local_var_orig"]["median"] for sb in SIZE_BINS_ORDER]
        e_rec = [100.0 * by_bin[sb]["local_ent_rec"]["median"] / by_bin[sb]["local_ent_orig"]["median"] for sb in SIZE_BINS_ORDER]
        ax.plot(x, v_rec, f"-{mk}", color=col, linewidth=2.0, label=f"{ds}: Local variance retained (recon %)")
        ax.plot(x, e_rec, f"--{mk}", color=col, linewidth=1.6, alpha=0.8, label=f"{ds}: Local entropy retained (recon %)")
    ax.axhline(100, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(SIZE_BIN_LABELS)
    ax.set_ylim(30, 112)
    ax.set_ylabel("Retained texture vs original (%)")
    ax.set_title("C. Internal Echotexture Retention (Original Pixel Grid)")
    ax.legend(fontsize=7.8, frameon=True)
    ax.grid(alpha=0.25)

    # Panel D: Nodule Shape Preservation (Bbox AR error + ThyroidXL Mask Dice & Circularity)
    ax = axes[1, 1]
    txl_bin = summary["ThyroidXL"]["by_size_bin"]
    tn_bin = summary["TN5000"]["by_size_bin"]
    txl_dice = [100.0 * txl_bin[sb]["mask_dice_rec"]["median"] for sb in SIZE_BINS_ORDER]
    txl_circ = [100.0 * txl_bin[sb]["mask_circ_224"]["median"] / txl_bin[sb]["mask_circ_orig"]["median"] for sb in SIZE_BINS_ORDER]
    txl_ar_pres = [100.0 - txl_bin[sb]["bbox_ar_rel_err_pct"]["median"] for sb in SIZE_BINS_ORDER]
    tn_ar_pres = [100.0 - tn_bin[sb]["bbox_ar_rel_err_pct"]["median"] for sb in SIZE_BINS_ORDER]

    ax.plot(x, txl_ar_pres, "-o", color="#1f77b4", linewidth=2.0, label="ThyroidXL: Bbox AR preservation (%)")
    ax.plot(x, tn_ar_pres, "-s", color="#d95f02", linewidth=2.0, label="TN5000: Bbox AR preservation (%)")
    ax.plot(x, txl_dice, "-^", color="#2ca02c", linewidth=2.0, label="ThyroidXL Mask: Round-trip Dice (%)")
    ax.plot(x, txl_circ, "--D", color="#9467bd", linewidth=1.8, label="ThyroidXL Mask: Circularity (224/Orig %)")
    ax.axhline(100, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(SIZE_BIN_LABELS)
    ax.set_ylim(92, 108)
    ax.set_ylabel("Preservation / Ratio (%)")
    ax.set_title("D. Nodule Shape Preservation (Masks Available on ThyroidXL Only)")
    ax.legend(fontsize=7.8, frameon=True, loc="lower left")
    ax.grid(alpha=0.25)

    fig.suptitle("Method 3: Morphological Feature Preservation Across Crop Sizes", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig6_bright_structures_zoom(
    txl_metrics: List[Dict[str, str]],
    tn_metrics: List[Dict[str, str]],
    txl_manifest_map: Dict[str, Dict[str, str]],
    tn_manifest_map: Dict[str, Dict[str, str]],
    ws: Path,
    out_path: Path,
) -> None:
    """Zoomed ROI case study of heavily downsampled nodules with small bright structures."""
    prep = UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, crop_mode="square", intensity_mode="none")

    def pick_bright_heavy(rows):
        cand = [
            r for r in rows
            if int(r["is_square"]) == 1 and int(r["side_len"]) >= 480
            and float(r["bright_count_orig"]) >= 15
            and np.isfinite(float(r["bright_contrast_retention_pct"]))
        ]
        if not cand:
            cand = [r for r in rows if int(r["side_len"]) >= 450]
        # pick median contrast retention among heavy bright cases
        cand.sort(key=lambda r: float(r["bright_contrast_retention_pct"]) if np.isfinite(float(r["bright_contrast_retention_pct"])) else 999)
        return cand[len(cand) // 3]

    picks = [("ThyroidXL", pick_bright_heavy(txl_metrics)), ("TN5000", pick_bright_heavy(tn_metrics))]

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.2))
    with zipfile.ZipFile(ws / "data/TN5000_forReview.zip", "r") as zf:
        for r_idx, (ds, mrow) in enumerate(picks):
            sid = mrow["sample_id"]
            man_row = txl_manifest_map[sid] if ds == "ThyroidXL" else tn_manifest_map[sid]
            orig, res, rec, (bx0, bx1, by0, by1), _ = _load_crop_triplet(prep, man_row, ds, ws, zf)
            oh, ow = orig.shape
            rh, rw = res.shape
            sx, sy = rw / float(ow), rh / float(oh)

            # Crop to GT bbox for zoomed inspection
            roi_o = orig[by0:by1, bx0:bx1]
            rx0, rx1 = int(round(bx0 * sx)), int(round(bx1 * sx))
            ry0, ry1 = int(round(by0 * sy)), int(round(by1 * sy))
            roi_r = res[ry0:ry1, rx0:rx1]
            roi_rec = rec[by0:by1, bx0:bx1]

            # Detect bright foci inside ROI
            bmask_o = np.ones(roi_o.shape, dtype=bool)
            bmask_r = np.ones(roi_r.shape, dtype=bool)
            bo = _detect_small_bright_structures(np.clip(np.rint(roi_o), 0, 255).astype(np.uint8), bmask_o, ow, min_area_px=2)
            br = _detect_small_bright_structures(np.clip(np.rint(roi_r), 0, 255).astype(np.uint8), bmask_r, rw, min_area_px=1)

            axes[r_idx, 0].imshow(roi_o, cmap="gray", vmin=0, vmax=255)
            for cx, cy in bo["centroids"][:40]:
                axes[r_idx, 0].add_patch(patches.Circle((cx, cy), radius=max(3, ow * 0.01), fill=False, edgecolor="#00e5ff", linewidth=0.9))
            axes[r_idx, 0].set_title(f"{ds} ({sid}, crop {ow}×{oh})\nOriginal ROI — {bo['count']} bright foci")

            axes[r_idx, 1].imshow(roi_r, cmap="gray", vmin=0, vmax=255)
            for cx, cy in br["centroids"][:40]:
                axes[r_idx, 1].add_patch(patches.Circle((cx, cy), radius=2.5, fill=False, edgecolor="#ffab00", linewidth=0.9))
            axes[r_idx, 1].set_title(f"Resized 224×224 ROI ({rx1-rx0}×{ry1-ry0} px)\n{br['count']} bright foci | Contrast ret: {float(mrow['bright_contrast_retention_pct']):.1f}%")

            axes[r_idx, 2].imshow(roi_rec, cmap="gray", vmin=0, vmax=255)
            axes[r_idx, 2].set_title(f"Reconstructed ROI (Bilinear)\nSSIM_ROI={float(mrow['ssim_roi']):.3f}, High-FFT={float(mrow['fft_retained_high_pct']):.1f}%")

            for c in range(3):
                axes[r_idx, c].set_xticks([])
                axes[r_idx, c].set_yticks([])

    fig.suptitle("Method 3 Case Study: Zoomed Nodule ROI & Small Bright Structures Under >2× Downsampling", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures for p_squared resize evaluation.")
    parser.add_argument("--workspace", default=".", help="Repository root")
    parser.add_argument("--eval-dir", default="outputs/audits/p_squared_resize_eval", help="Evaluation output dir")
    args = parser.parse_args()

    ws = Path(args.workspace).resolve()
    eval_dir = (ws / args.eval_dir).resolve()
    fig_dir = eval_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = json.load(open(eval_dir / "summary_metrics.json", "r", encoding="utf-8"))
    profiles = json.load(open(eval_dir / "radial_psd_profiles.json", "r", encoding="utf-8"))
    txl_metrics = load_csv(eval_dir / "thyroidxl_resize_metrics.csv")
    tn_metrics = load_csv(eval_dir / "tn5000_resize_metrics.csv")

    txl_manifest_map = {r["sample_id"]: r for r in load_csv(ws / "outputs/extracted/thyroidxl_canonical_manifest.csv")}
    tn_manifest_map = {r["sample_id"]: r for r in load_csv(ws / "outputs/extracted/tn5000_canonical_manifest.csv")}

    print("Generating Fig 1: Similarity & size distributions...")
    fig1_similarity_distributions(txl_metrics, tn_metrics, fig_dir / "fig1_crop_size_and_similarity_distributions.png")
    print("Generating Fig 2: Visual similarity comparisons...")
    fig2_visual_comparisons(txl_metrics, tn_metrics, txl_manifest_map, tn_manifest_map, ws, fig_dir / "fig2_visual_similarity_comparisons.png")
    print("Generating Fig 3: Spatial frequency spectra examples...")
    fig3_frequency_examples(txl_metrics, tn_metrics, txl_manifest_map, tn_manifest_map, ws, fig_dir / "fig3_spatial_frequency_spectra_examples.png")
    print("Generating Fig 4: Spatial frequency aggregate...")
    fig4_frequency_aggregate(summary, profiles, fig_dir / "fig4_spatial_frequency_aggregate.png")
    print("Generating Fig 5: Morphological preservation...")
    fig5_morphological_preservation(summary, fig_dir / "fig5_morphological_preservation.png")
    print("Generating Fig 6: Bright structures zoomed case study...")
    fig6_bright_structures_zoom(txl_metrics, tn_metrics, txl_manifest_map, tn_manifest_map, ws, fig_dir / "fig6_bright_structures_and_boundary_zoom.png")
    print(f"All 6 figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
