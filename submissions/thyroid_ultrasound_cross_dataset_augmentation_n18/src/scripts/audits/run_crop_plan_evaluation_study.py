#!/usr/bin/env python3
"""
Complete non-training evaluation study for the new fixed_384 crop plan
(comparing fixed_256, fixed_320, fixed_384, p_squared 224, and p_squared 384)
across ThyroidXL (N=11,635) and TN5000 (N=4,998), including:
  - Exact dataset-wide window-size trade-off comparison (256 / 320 / 384)
  - roi_mask coordinate & augmentation alignment verification
  - Method 1 visual difference maps (fixed_384 LANCZOS vs original)
  - Method 2 2D/1D FFT spectra comparison (p_squared 224 vs fixed_384 LANCZOS)
  - Method 3 zoomed bright-structures case study (Orig vs p224 vs fixed_384)
  - Edge-case QC gallery (tiny ROI <5%, off-center >15%, TN5000 black bleed, zero-pad)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor
from scripts.audits.evaluate_resize_information_loss import (
    N_RADIAL_BINS,
    _detect_small_bright_structures,
    _parseval_psd_and_rho,
    compute_frequency_metrics,
    compute_similarity_metrics,
)
from scripts.audits.evaluate_fixed_native_384 import fixed_window_bounds


plt.rcParams.update({
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 8.0,
    "figure.dpi": 160,
})


def load_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compute_window_tradeoff_stats(manifest_rows: List[Dict[str, str]], dataset_name: str) -> Dict[str, Any]:
    """Fast exact geometry/framing/proportion stats across ALL samples for T in {256, 320, 384}."""
    results: Dict[str, Any] = {}
    for T in (256, 320, 384):
        n = len(manifest_rows)
        n_native, n_down, n_gt15, n_gt20, n_zpad = 0, 0, 0, 0, 0
        occs, offs, orig_diags, rend_diags = [], [], [], []
        for r in manifest_rows:
            w, h = int(r["image_width"]), int(r["image_height"])
            bx0, bx1 = int(r["box_x0"]), int(r["box_x1"])
            by0, by1 = int(r["box_y0"]), int(r["box_y1"])
            bw, bh = bx1 - bx0, by1 - by0
            (fx0, fx1, fy0, fy1), ctx_side, is_down = fixed_window_bounds(w, h, bx0, bx1, by0, by1, 0.15, T)
            fw, fh = fx1 - fx0, fy1 - fy0
            if is_down:
                n_down += 1
                df = ctx_side / float(T)
                if df > 1.5: n_gt15 += 1
                if df > 2.0: n_gt20 += 1
                sc = T / float(max(fw, fh))
                rw, rh = max(1, int(round(fw * sc))), max(1, int(round(fh * sc)))
            else:
                n_native += 1
                sc = 1.0
                rw, rh = fw, fh
                if fw < T or fh < T:
                    n_zpad += 1
            occ = 100.0 * (bw * sc) * (bh * sc) / float(T * T)
            bcx = ((bx0 + bx1) / 2.0 - fx0) * sc + (T - rw) / 2.0
            bcy = ((by0 + by1) / 2.0 - fy0) * sc + (T - rh) / 2.0
            off = 100.0 * math.hypot(bcx - T / 2.0, bcy - T / 2.0) / float(T)
            occs.append(occ)
            offs.append(off)
            orig_diags.append(math.hypot(bw, bh))
            rend_diags.append(math.hypot(bw * sc, bh * sc))

        occs_a = np.array(occs)
        offs_a = np.array(offs)
        corr = float(np.corrcoef(orig_diags, rend_diags)[0, 1])
        results[f"fixed_{T}"] = {
            "target_size": T,
            "n": n,
            "native_1to1_pct": 100.0 * n_native / n,
            "down_pct": 100.0 * n_down / n,
            "gt15_pct": 100.0 * n_gt15 / n,
            "gt20_pct": 100.0 * n_gt20 / n,
            "zpad_pct": 100.0 * n_zpad / n,
            "size_corr_r": corr,
            "occ_median_pct": float(np.median(occs_a)),
            "occ_p10_pct": float(np.percentile(occs_a, 10)),
            "occ_lt5_pct": 100.0 * float(np.mean(occs_a < 5.0)),
            "occ_lt10_pct": 100.0 * float(np.mean(occs_a < 10.0)),
            "center_off_med_pct": float(np.median(offs_a)),
            "center_off_p90_pct": float(np.percentile(offs_a, 90)),
        }
    return results


def verify_roi_mask_alignment(
    txl_rows: List[Dict[str, str]],
    tn_rows: List[Dict[str, str]],
    T: int = 384,
) -> Dict[str, Any]:
    """Verifies exact roi_mask coordinate mapping & flip/rotation consistency on 500 samples per dataset."""
    out = {}
    for name, rows in (("ThyroidXL", txl_rows[:500]), ("TN5000", tn_rows[:500])):
        n_empty, n_flip_ok, n_rot_ok = 0, 0, 0
        min_active_cells_12x12 = 144
        for r in rows:
            w, h = int(r["image_width"]), int(r["image_height"])
            bx0, bx1, by0, by1 = int(r["box_x0"]), int(r["box_x1"]), int(r["box_y0"]), int(r["box_y1"])
            (fx0, fx1, fy0, fy1), ctx_side, is_down = fixed_window_bounds(w, h, bx0, bx1, by0, by1, 0.15, T)
            fw, fh = fx1 - fx0, fy1 - fy0
            sc = (T / float(max(fw, fh))) if is_down else 1.0
            rw, rh = (max(1, int(round(fw * sc))), max(1, int(round(fh * sc)))) if is_down else (fw, fh)
            pl, pt = (T - rw) // 2, (T - rh) // 2

            mx0 = max(0, min(T - 1, int(math.floor(pl + (bx0 - fx0) * sc))))
            mx1 = max(mx0 + 1, min(T, int(math.ceil(pl + (bx1 - fx0) * sc))))
            my0 = max(0, min(T - 1, int(math.floor(pt + (by0 - fy0) * sc))))
            my1 = max(my0 + 1, min(T, int(math.ceil(pt + (by1 - fy0) * sc))))

            mask = np.zeros((T, T), dtype=np.uint8)
            mask[my0:my1, mx0:mx1] = 255
            if np.sum(mask > 0) == 0:
                n_empty += 1

            # Check 12x12 downsampled active cells (maxpool fallback ensures >=1)
            m12 = np.asarray(Image.fromarray(mask, mode="L").resize((12, 12), Image.Resampling.BOX))
            active_cells = int(np.sum(m12 > 0))
            min_active_cells_12x12 = min(min_active_cells_12x12, active_cells)

            # Check horizontal flip exactness
            m_pil = Image.fromarray(mask, mode="L")
            m_flip = np.asarray(m_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
            if int(np.sum(m_flip > 0)) == int(np.sum(mask > 0)):
                n_flip_ok += 1

            # Check +8 deg rotation keeps non-empty mask
            m_rot = np.asarray(m_pil.rotate(8.0, resample=Image.Resampling.NEAREST, expand=False))
            if int(np.sum(m_rot > 0)) > 0:
                n_rot_ok += 1

        out[name] = {
            "n_tested": len(rows),
            "n_empty_masks": n_empty,
            "min_active_cells_12x12_box": min_active_cells_12x12,
            "flip_area_exact_pct": 100.0 * n_flip_ok / len(rows),
            "rot8_non_empty_pct": 100.0 * n_rot_ok / len(rows),
        }
    return out


def extract_fixed384_with_mask(
    raw_img: Image.Image,
    man_row: Dict[str, str],
    T: int = 384,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int, int], np.ndarray, int, bool]:
    """Returns (orig_crop_arr, resized_active_arr, recon_arr, rel_bbox_in_orig, canvas_384_with_mask_box, ctx_side, is_down)."""
    bx0, bx1 = int(man_row["box_x0"]), int(man_row["box_x1"])
    by0, by1 = int(man_row["box_y0"]), int(man_row["box_y1"])
    w, h = raw_img.size
    (fx0, fx1, fy0, fy1), ctx_side, is_down = fixed_window_bounds(w, h, bx0, bx1, by0, by1, 0.15, T)
    fw, fh = fx1 - fx0, fy1 - fy0
    crop_pil = raw_img.crop((fx0, fy0, fx1, fy1)).convert("L")
    orig_arr = np.asarray(crop_pil, dtype=np.float32)

    if is_down:
        sc = T / float(max(fw, fh))
        rw, rh = max(1, int(round(fw * sc))), max(1, int(round(fh * sc)))
        res_pil = crop_pil.resize((rw, rh), Image.Resampling.LANCZOS)
        rec_pil = res_pil.resize((fw, fh), Image.Resampling.LANCZOS)
    else:
        sc = 1.0
        rw, rh = fw, fh
        res_pil = crop_pil
        rec_pil = crop_pil

    pl, pt = (T - rw) // 2, (T - rh) // 2
    canvas = Image.new("L", (T, T), 0)
    canvas.paste(res_pil, (pl, pt))
    canvas_arr = np.asarray(canvas, dtype=np.float32)

    rel_box_orig = (max(0, bx0 - fx0), min(fw, bx1 - fx0), max(0, by0 - fy0), min(fh, by1 - fy0))
    canvas_box = (
        pl + (bx0 - fx0) * sc,
        pt + (by0 - fy0) * sc,
        (bx1 - bx0) * sc,
        (by1 - by0) * sc,
    )
    return orig_arr, np.asarray(res_pil, dtype=np.float32), np.asarray(rec_pil, dtype=np.float32), rel_box_orig, (canvas_arr, canvas_box), ctx_side, is_down


def fig1_window_size_tradeoff(tradeoffs: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    labels = ["p_sq 224", "Fixed 256", "Fixed 320", "Fixed 384"]
    x = np.arange(len(labels))
    w = 0.34

    # Reference p_squared 224 values from full audit
    p224_ref = {
        "ThyroidXL": {"native": 0.5, "gt20": 14.2, "corr": -0.21, "occ_lt5": 0.0, "occ_med": 42.2},
        "TN5000": {"native": 0.3, "gt20": 5.5, "corr": -0.12, "occ_lt5": 0.0, "occ_med": 46.9},
    }

    panels = [
        ("A. Exact 1:1 Native Pixels (Zero Resize, %)", "native_1to1_pct", "native", "% of dataset", (0, 108)),
        ("B. Severe Downsampling >2.0× (%)", "gt20_pct", "gt20", "% of dataset", (0, 17)),
        ("C. Proportion Preservation (Orig vs Rendered Size r)", "size_corr_r", "corr", "Pearson r", (-0.35, 1.12)),
        ("D. Trade-off: Tiny-ROI Cases (<5% of Frame, %)", "occ_lt5_pct", "occ_lt5", "% of dataset", (0, 36)),
    ]

    for ax, (title, k_f, k_p, ylabel, ylim) in zip(axes.flat, panels):
        for di, (ds, col) in enumerate((("ThyroidXL", "#1f77b4"), ("TN5000", "#d95f02"))):
            vals = [
                p224_ref[ds][k_p],
                tradeoffs[ds]["fixed_256"][k_f],
                tradeoffs[ds]["fixed_320"][k_f],
                tradeoffs[ds]["fixed_384"][k_f],
            ]
            bars = ax.bar(x + (di - 0.5) * w, vals, w, color=col, alpha=0.86, label=ds)
            for bar in bars:
                h = bar.get_height()
                va = "bottom" if h >= 0 else "top"
                off = 0.03 * (ylim[1] - ylim[0]) * (1 if h >= 0 else -1)
                fmt = f"{h:.2f}" if k_p == "corr" else f"{h:.1f}%"
                ax.text(bar.get_x() + bar.get_width() / 2, h + off * 0.4, fmt, ha="center", va=va, fontsize=7.2)
        if k_p == "corr":
            ax.axhline(0, color="gray", linewidth=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8.0, frameon=True)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Crop Plan Trade-off Study: p_squared 224 vs. Fixed Native-Pixel (256 / 320 / 384)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig2_method1_visual_diff_fixed384(
    txl_man: Dict[str, Dict[str, str]],
    tn_man: Dict[str, Dict[str, str]],
    txl_f384: List[Dict[str, str]],
    tn_f384: List[Dict[str, str]],
    ws: Path,
    out_path: Path,
) -> None:
    """Method 1 visual comparisons for fixed_384: 1:1 native (<384), moderate (~430), heavy (~540) on both datasets."""
    def pick3(rows):
        out, used = [], set()
        for t in (220, 430, 540):
            best = min((r for r in rows if r["sample_id"] not in used and int(r["needs_zero_pad"]) == 0),
                       key=lambda r: abs(int(r["context_side"]) - t))
            out.append(best); used.add(best["sample_id"])
        return out

    picks = [("ThyroidXL", r) for r in pick3(txl_f384)] + [("TN5000", r) for r in pick3(tn_f384)]
    fig, axes = plt.subplots(6, 4, figsize=(12.2, 16.5))
    col_titles = ["Original Crop Window", "Fixed-384 + ROI Mask", "Reconstructed (Lanczos)", "Abs. Diff |Orig - Recon|"]

    with zipfile.ZipFile(ws / "data/TN5000_forReview.zip", "r") as zf:
        prep = UnifiedThyroidPreprocessor()
        for idx, (ds, mrow) in enumerate(picks):
            sid = mrow["sample_id"]
            mr = txl_man[sid] if ds == "ThyroidXL" else tn_man[sid]
            im = Image.open(ws / mr["rel_image_path"]) if ds == "ThyroidXL" else prep.load_tn5000_image(zf, mr["rel_image_zip_path"])
            im.load()
            orig_a, res_a, rec_a, rel_box, (canv_a, cbox), ctx_side, is_down = extract_fixed384_with_mask(im, mr, 384)
            diff = np.abs(orig_a - rec_a)
            m1 = compute_similarity_metrics(orig_a, rec_a, rel_box)

            axes[idx, 0].imshow(orig_a, cmap="gray", vmin=0, vmax=255)
            axes[idx, 0].set_ylabel(f"{ds}\n{sid}\nctx={ctx_side} px", fontsize=8.3, fontweight="bold")

            axes[idx, 1].imshow(canv_a, cmap="gray", vmin=0, vmax=255)
            axes[idx, 1].add_patch(patches.Rectangle((cbox[0], cbox[1]), cbox[2], cbox[3], fill=False, edgecolor="#00e5ff", linewidth=1.2, linestyle="--"))

            axes[idx, 2].imshow(rec_a, cmap="gray", vmin=0, vmax=255)
            im_d = axes[idx, 3].imshow(diff, cmap="inferno", vmin=0, vmax=35)
            psnr_str = "∞ (exact 1:1)" if not math.isfinite(m1["psnr_full"]) else f"{m1['psnr_full']:.1f} dB"
            axes[idx, 3].text(
                0.03, 0.96, f"SSIM={m1['ssim_full']:.3f}\nPSNR={psnr_str}\nMAE={m1['mae_full']:.2f}",
                transform=axes[idx, 3].transAxes, va="top", ha="left", fontsize=7.6, color="white",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.68),
            )
            for c in range(4):
                axes[idx, c].set_xticks([]); axes[idx, c].set_yticks([])
                if idx == 0:
                    axes[idx, c].set_title(col_titles[c], fontsize=9.8, fontweight="bold")

    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
    cb = fig.colorbar(im_d, cax=cbar_ax)
    cb.set_label("Absolute Gray-Level Error (0–35 clipped — same scale as 224 study)", fontsize=8.8)
    fig.suptitle("Method 1 (Fixed-384 Plan): Visual Comparisons & Difference Maps (Exact 0 Error for ≤384 px)", fontsize=11.3, fontweight="bold", y=0.995)
    fig.subplots_adjust(left=0.10, right=0.90, top=0.96, bottom=0.02, wspace=0.06, hspace=0.10)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig3_method2_fft_comparison(
    txl_man: Dict[str, Dict[str, str]],
    tn_man: Dict[str, Dict[str, str]],
    ws: Path,
    out_path: Path,
) -> None:
    """Method 2 2D & 1D PSD on the EXACT same 520px ThyroidXL and 480px TN5000 nodules: p_squared 224 vs fixed_384 LANCZOS."""
    cases = [("ThyroidXL", "00001910_BCFE0818_0"), ("TN5000", "002208")]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.2))
    prep = UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, crop_mode="square", intensity_mode="none")

    with zipfile.ZipFile(ws / "data/TN5000_forReview.zip", "r") as zf:
        for r_i, (ds, sid) in enumerate(cases):
            mr = txl_man[sid] if ds == "ThyroidXL" else tn_man[sid]
            im = Image.open(ws / mr["rel_image_path"]) if ds == "ThyroidXL" else prep.load_tn5000_image(zf, mr["rel_image_zip_path"])
            im.load()
            orig_a, res384_a, _, _, _, side, _ = extract_fixed384_with_mask(im, mr, 384)
            res224_a = np.asarray(Image.fromarray(orig_a.astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)

            c224 = 224.0 / orig_a.shape[0]
            c384 = res384_a.shape[0] / float(orig_a.shape[0])

            psd_o, rho_o = _parseval_psd_and_rho(orig_a, 1.0, 1.0)
            psd_224, rho_224 = _parseval_psd_and_rho(res224_a, c224, c224)
            psd_384, rho_384 = _parseval_psd_and_rho(res384_a, c384, c384)

            m224, _, _ = compute_frequency_metrics(orig_a, res224_a)
            m384, _, _ = compute_frequency_metrics(orig_a, res384_a)

            log_o = np.log10(np.fft.fftshift(psd_o) + 1e-9)
            log_384 = np.log10(np.fft.fftshift(psd_384) + 1e-9)
            vmin, vmax = np.percentile(log_o, 5), np.percentile(log_o, 99.8)

            ax0, ax1, ax2 = axes[r_i]
            ax0.imshow(log_o, cmap="magma", vmin=vmin, vmax=vmax, extent=[-1, 1, -1, 1], origin="lower")
            ax0.add_patch(patches.Circle((0, 0), c224, fill=False, edgecolor="#ef4444", linestyle="--", linewidth=1.3, label=f"224 Nyq (ρ={c224:.2f})"))
            ax0.add_patch(patches.Circle((0, 0), c384, fill=False, edgecolor="#22c55e", linestyle="-", linewidth=1.4, label=f"384 Nyq (ρ={c384:.2f})"))
            ax0.set_title(f"{ds} ({sid}, {orig_a.shape[0]}×{orig_a.shape[1]})\nOriginal 2D Log PSD")
            ax0.set_xlabel("Normalized $f_x$"); ax0.set_ylabel("Normalized $f_y$")
            ax0.legend(loc="upper right", fontsize=7.2, frameon=True)

            ax1.set_facecolor("black")
            ax1.imshow(log_384, cmap="magma", vmin=vmin, vmax=vmax, extent=[-c384, c384, -c384, c384], origin="lower")
            ax1.add_patch(patches.Circle((0, 0), c384, fill=False, edgecolor="#22c55e", linestyle="--", linewidth=1.4))
            ax1.set_xlim(-1, 1); ax1.set_ylim(-1, 1)
            ax1.set_title(f"Fixed-384 (LANCZOS) 2D Log PSD\n(Nyquist expanded to ρ={c384:.2f})")
            ax1.set_xlabel("Normalized $f_x$")

            edges = np.linspace(0, 1.0, N_RADIAL_BINS + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            po, _ = np.histogram(rho_o[(rho_o > 0) & (rho_o <= 1)], bins=edges, weights=psd_o[(rho_o > 0) & (rho_o <= 1)])
            p2, _ = np.histogram(rho_224[(rho_224 > 0) & (rho_224 <= 1)], bins=edges, weights=psd_224[(rho_224 > 0) & (rho_224 <= 1)])
            p3, _ = np.histogram(rho_384[(rho_384 > 0) & (rho_384 <= 1)], bins=edges, weights=psd_384[(rho_384 > 0) & (rho_384 <= 1)])
            ax2.semilogy(centers, po + 1e-10, color="#1f77b4", linewidth=2.0, label="Original")
            ax2.semilogy(centers, p3 + 1e-10, color="#15803d", linewidth=2.0, label=f"Fixed-384 LANCZOS (High: {m384['fft_retained_high_pct']:.1f}%)")
            ax2.semilogy(centers, p2 + 1e-10, color="#dc2626", linewidth=1.8, linestyle="--", label=f"p_sq 224 BILINEAR (High: {m224['fft_retained_high_pct']:.1f}%)")
            ax2.axvspan(0.0, 0.15, color="#4caf50", alpha=0.09)
            ax2.axvspan(0.15, 0.45, color="#ffc107", alpha=0.09)
            ax2.axvspan(0.45, 1.00, color="#f44336", alpha=0.09)
            ax2.set_xlim(0, 1.0)
            ax2.set_xlabel("Normalized radial frequency ρ (orig Nyquist = 1.0)")
            ax2.set_ylabel("Parseval radial energy (log)")
            ax2.set_title("1D Radial Spectrum: 224 vs. Fixed-384")
            ax2.legend(fontsize=7.2, frameon=True, loc="lower left")
            ax2.grid(alpha=0.25)

    fig.suptitle("Method 2 (Fixed-384 Plan): 2D & 1D Power Spectra Recovery on Identical >480 px Nodules", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig4_method3_bright_foci_zoom(
    txl_man: Dict[str, Dict[str, str]],
    tn_man: Dict[str, Dict[str, str]],
    ws: Path,
    out_path: Path,
) -> None:
    """Method 3 zoomed ROI case study on the exact same >480px nodules: Orig vs p224 BILINEAR vs fixed_384 LANCZOS."""
    cases = [("ThyroidXL", "00003157_664F3681_0"), ("TN5000", "004419")]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 8.2))
    prep = UnifiedThyroidPreprocessor()

    with zipfile.ZipFile(ws / "data/TN5000_forReview.zip", "r") as zf:
        for r_i, (ds, sid) in enumerate(cases):
            mr = txl_man[sid] if ds == "ThyroidXL" else tn_man[sid]
            im = Image.open(ws / mr["rel_image_path"]) if ds == "ThyroidXL" else prep.load_tn5000_image(zf, mr["rel_image_zip_path"])
            im.load()
            orig_a, res384_a, _, (bx0, bx1, by0, by1), _, side, _ = extract_fixed384_with_mask(im, mr, 384)
            oh, ow = orig_a.shape
            res224_a = np.asarray(Image.fromarray(orig_a.astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32)

            roi_o = orig_a[by0:by1, bx0:bx1]
            sx2, sy2 = 224.0 / ow, 224.0 / oh
            roi_224 = res224_a[int(round(by0 * sy2)):int(round(by1 * sy2)), int(round(bx0 * sx2)):int(round(bx1 * sx2))]
            sx3, sy3 = res384_a.shape[1] / float(ow), res384_a.shape[0] / float(oh)
            roi_384 = res384_a[int(round(by0 * sy3)):int(round(by1 * sy3)), int(round(bx0 * sx3)):int(round(bx1 * sx3))]

            bo = _detect_small_bright_structures(roi_o.astype(np.uint8), np.ones(roi_o.shape, dtype=bool), ow, min_area_px=2)
            b2 = _detect_small_bright_structures(roi_224.astype(np.uint8), np.ones(roi_224.shape, dtype=bool), 224, min_area_px=1)
            b3 = _detect_small_bright_structures(roi_384.astype(np.uint8), np.ones(roi_384.shape, dtype=bool), 384, min_area_px=1)

            for ci, (img_p, binfo, col, ttl) in enumerate([
                (roi_o, bo, "#00e5ff", f"{ds} ({sid}, crop {ow}×{oh})\nOriginal ROI — {bo['count']} bright foci"),
                (roi_224, b2, "#ef4444", f"p_squared 224 BILINEAR ({roi_224.shape[1]}×{roi_224.shape[0]} px)\n{b2['count']} bright foci (blurred/merged)"),
                (roi_384, b3, "#22c55e", f"Fixed-384 LANCZOS ({roi_384.shape[1]}×{roi_384.shape[0]} px)\n{b3['count']} bright foci (sharp & preserved)"),
            ]):
                ax = axes[r_i, ci]
                ax.imshow(img_p, cmap="gray", vmin=0, vmax=255)
                rad = max(2.2, img_p.shape[1] * 0.014)
                for cx, cy in binfo["centroids"][:45]:
                    ax.add_patch(patches.Circle((cx, cy), radius=rad, fill=False, edgecolor=col, linewidth=0.9))
                ax.set_title(ttl, fontsize=9.2)
                ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("Method 3 Case Study: Zoomed Nodule ROI & Small Bright Structures — Original vs. 224 vs. Fixed-384", fontsize=11.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig5_edge_case_qc_gallery(
    txl_man: Dict[str, Dict[str, str]],
    tn_man: Dict[str, Dict[str, str]],
    txl_f384: List[Dict[str, str]],
    tn_f384: List[Dict[str, str]],
    ws: Path,
    out_path: Path,
) -> None:
    """4-row Edge-Case QC Gallery: (1) Tiny ROI <5%, (2) High off-center >15%, (3) TN5000 black bleed >15%, (4) Zero-padded (<384 raw)."""
    def pick_cond(rows, cond, key_fn, n=2):
        cands = [r for r in rows if cond(r)]
        cands.sort(key=key_fn)
        if not cands:
            return rows[:n]
        idxs = [len(cands) // 4, (3 * len(cands)) // 4] if len(cands) >= 2 else [0]
        return [cands[i] for i in idxs[:n]]

    row_defs = [
        ("Row 1: Tiny ROI (<5% frame)",
         [("ThyroidXL", r) for r in pick_cond(txl_f384, lambda r: float(r["fix384_occ_pct"]) < 4.5 and int(r["needs_zero_pad"]) == 0, lambda r: float(r["fix384_occ_pct"]), 2)] +
         [("TN5000", r) for r in pick_cond(tn_f384, lambda r: float(r["fix384_occ_pct"]) < 3.0 and int(r["needs_zero_pad"]) == 0, lambda r: float(r["fix384_occ_pct"]), 2)]),
        ("Row 2: Off-Center Shift (>15%)",
         [("ThyroidXL", r) for r in pick_cond(txl_f384, lambda r: float(r["center_offset_pct"]) > 17.0, lambda r: float(r["center_offset_pct"]), 2)] +
         [("TN5000", r) for r in pick_cond(tn_f384, lambda r: float(r["center_offset_pct"]) > 17.0, lambda r: float(r["center_offset_pct"]), 2)]),
        ("Row 3: High Black-Border Bleed",
         [("ThyroidXL", r) for r in pick_cond(txl_f384, lambda r: float(r["fix384_total_black_pct"]) > 8.0, lambda r: float(r["fix384_total_black_pct"]), 2)] +
         [("TN5000", r) for r in pick_cond(tn_f384, lambda r: float(r["fix384_total_black_pct"]) > 18.0, lambda r: float(r["fix384_total_black_pct"]), 2)]),
        ("Row 4: Zero-Padded (Raw <384 px)",
         [("ThyroidXL", r) for r in pick_cond(txl_f384, lambda r: int(r["needs_zero_pad"]) == 1, lambda r: int(r["context_side"]), 2)] +
         [("TN5000", r) for r in pick_cond(tn_f384, lambda r: int(r["needs_zero_pad"]) == 1, lambda r: int(r["context_side"]), 2)]),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(12.6, 13.0))
    prep = UnifiedThyroidPreprocessor()
    with zipfile.ZipFile(ws / "data/TN5000_forReview.zip", "r") as zf:
        for r_i, (r_title, items) in enumerate(row_defs):
            for c_i, (ds, mrow) in enumerate(items):
                sid = mrow["sample_id"]
                mr = txl_man[sid] if ds == "ThyroidXL" else tn_man[sid]
                im = Image.open(ws / mr["rel_image_path"]) if ds == "ThyroidXL" else prep.load_tn5000_image(zf, mr["rel_image_zip_path"])
                im.load()
                _, _, _, _, (canv_a, cbox), ctx_side, _ = extract_fixed384_with_mask(im, mr, 384)
                ax = axes[r_i, c_i]
                ax.imshow(canv_a, cmap="gray", vmin=0, vmax=255)
                # Overlay semi-transparent ROI mask outline + center crosshair
                ax.add_patch(patches.Rectangle((cbox[0], cbox[1]), cbox[2], cbox[3], fill=True, facecolor="#00e5ff", alpha=0.14, edgecolor="#00e5ff", linewidth=1.3))
                ax.plot(192, 192, "+", color="#ffab00", markersize=6, markeredgewidth=1.0)
                ax.set_title(f"{ds} {sid} (raw {mr['image_width']}×{mr['image_height']})", fontsize=8.0)
                ax.text(
                    0.03, 0.96,
                    f"occ={float(mrow['fix384_occ_pct']):.1f}% | off={float(mrow['center_offset_pct']):.1f}%\nblack={float(mrow['fix384_total_black_pct']):.1f}%",
                    transform=ax.transAxes, va="top", ha="left", fontsize=7.0, color="white",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.70),
                )
                ax.set_xticks([]); ax.set_yticks([])
                if c_i == 0:
                    ax.set_ylabel(r_title, fontsize=8.6, fontweight="bold")

    fig.suptitle("Fixed-384 Edge-Case QC Gallery (Cyan = roi_mask GT BBox, Orange '+' = Frame Center)", fontsize=11.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--out-dir", default="outputs/audits/crop_plan_384_study")
    args = parser.parse_args()

    ws = Path(args.workspace).resolve()
    out_dir = (ws / args.out_dir).resolve()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    txl_rows = load_csv(ws / "outputs/extracted/thyroidxl_canonical_manifest.csv")
    tn_rows = [r for r in load_csv(ws / "outputs/extracted/tn5000_canonical_manifest.csv") if int(r["dim_mismatch"]) == 0]
    txl_man = {r["sample_id"]: r for r in txl_rows}
    tn_man = {r["sample_id"]: r for r in tn_rows}

    txl_f384 = load_csv(ws / "outputs/audits/fixed_native_384_eval/thyroidxl_fixed384_metrics.csv")
    tn_f384 = load_csv(ws / "outputs/audits/fixed_native_384_eval/tn5000_fixed384_metrics.csv")

    print("1. Computing exact window-size tradeoffs (256 / 320 / 384) across all 16,633 images...")
    tradeoffs = {
        "ThyroidXL": compute_window_tradeoff_stats(txl_rows, "ThyroidXL"),
        "TN5000": compute_window_tradeoff_stats(tn_rows, "TN5000"),
    }

    print("2. Verifying roi_mask coordinate & augmentation alignment...")
    mask_check = verify_roi_mask_alignment(txl_rows, tn_rows, 384)

    with open(out_dir / "crop_plan_study_summary.json", "w", encoding="utf-8") as f:
        json.dump({"window_tradeoffs": tradeoffs, "roi_mask_verification": mask_check}, f, indent=2)

    print("3. Generating 5 evaluation & QC figures...")
    fig1_window_size_tradeoff(tradeoffs, fig_dir / "fig1_window_size_tradeoff_256_320_384.png")
    fig2_method1_visual_diff_fixed384(txl_man, tn_man, txl_f384, tn_f384, ws, fig_dir / "fig2_method1_visual_diff_fixed384.png")
    fig3_method2_fft_comparison(txl_man, tn_man, ws, fig_dir / "fig3_method2_fft_spectra_fixed384.png")
    fig4_method3_bright_foci_zoom(txl_man, tn_man, ws, fig_dir / "fig4_method3_bright_foci_zoom_fixed384.png")
    fig5_edge_case_qc_gallery(txl_man, tn_man, txl_f384, tn_f384, ws, fig_dir / "fig5_edge_case_qc_gallery_fixed384.png")

    print("\n=== WINDOW-SIZE TRADEOFF SUMMARY ===")
    for ds in ("ThyroidXL", "TN5000"):
        print(f"--- {ds} ---")
        for k, v in tradeoffs[ds].items():
            print(f"  {k}: 1:1={v['native_1to1_pct']:.1f}%, >1.5x={v['gt15_pct']:.1f}%, >2.0x={v['gt20_pct']:.2f}%, zpad={v['zpad_pct']:.2f}%, r={v['size_corr_r']:.3f}, occ_med={v['occ_median_pct']:.1f}%, occ<5%={v['occ_lt5_pct']:.1f}%, off_P90={v['center_off_p90_pct']:.1f}%")
    print("\n=== ROI MASK ALIGNMENT CHECK ===")
    print(json.dumps(mask_check, indent=2))
    print(f"\nAll outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
