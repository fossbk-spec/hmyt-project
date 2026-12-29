#!/usr/bin/env python3
"""
Builds a publication-quality 6-page A4 executive summary PDF of the p_squared
224x224 resize information-loss evaluation on ThyroidXL and TN5000.
"""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg


NAVY = "#1B365D"
SLATE = "#334155"
MUTED = "#64748B"
LIGHT_BG = "#F1F5F9"
BORDER = "#CBD5E1"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
GREEN = "#15803D"
BLUE = "#2563EB"
WHITE = "#FFFFFF"

PAGE_W, PAGE_H = 8.27, 11.69  # A4 portrait in inches


def new_page(page_num: int, total_pages: int, section_title: str) -> Tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(PAGE_W, PAGE_H), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Top header bar
    ax.add_patch(patches.Rectangle((0, 94.5), 100, 5.5, facecolor=NAVY, edgecolor="none"))
    ax.text(4.2, 97.3, section_title, color=WHITE, fontsize=10.6, fontweight="bold", va="center")
    ax.text(95.8, 97.3, "p_squared Audit  |  ThyroidXL & TN5000", color="#CBD5E1", fontsize=7.4, va="center", ha="right")

    # Footer
    ax.plot([4.2, 95.8], [3.6, 3.6], color=BORDER, linewidth=0.7)
    ax.text(4.2, 2.1, "Non-Training Evaluation of Spatial, Spectral & Morphological Information Loss", color=MUTED, fontsize=7.3, va="center")
    ax.text(95.8, 2.1, f"Page {page_num} of {total_pages}", color=MUTED, fontsize=7.3, va="center", ha="right")
    return fig, ax


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str = LIGHT_BG,
    edgecolor: str = BORDER,
    lw: float = 0.8,
    accent_color: str | None = None,
) -> None:
    ax.add_patch(
        patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.3,rounding_size=0.8",
            facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
        )
    )
    if accent_color:
        ax.add_patch(patches.Rectangle((x - 0.3, y - 0.3), 1.0, h + 0.6, facecolor=accent_color, edgecolor="none"))


def draw_wrapped_bullets(
    ax: plt.Axes,
    x: float,
    y_start: float,
    bullets: List[str],
    wrap_chars: int = 104,
    fontsize: float = 7.1,
    line_step: float = 1.48,
    para_gap: float = 0.45,
    color: str = SLATE,
) -> float:
    y = y_start
    for b in bullets:
        wrapped = textwrap.wrap(b, width=wrap_chars, subsequent_indent="  ")
        for line in wrapped:
            ax.text(x, y, line, color=color, fontsize=fontsize, va="top")
            y -= line_step
        y -= para_gap
    return y


def draw_table(
    ax: plt.Axes,
    x: float,
    y_top: float,
    col_widths: List[float],
    headers: List[str],
    rows: List[List[str]],
    row_h: float = 2.35,
    header_h: float = 2.8,
    fontsize: float = 7.0,
    bold_rows: set[int] | None = None,
) -> float:
    bold_rows = bold_rows or set()
    total_w = sum(col_widths)

    y = y_top - header_h
    ax.add_patch(patches.Rectangle((x, y), total_w, header_h, facecolor=NAVY, edgecolor="none"))
    cx = x
    for idx, (hdr, cw) in enumerate(zip(headers, col_widths)):
        ha = "left" if idx == 0 else "right"
        tx = cx + 0.8 if idx == 0 else cx + cw - 0.8
        ax.text(tx, y + header_h / 2, hdr, color=WHITE, fontsize=fontsize, fontweight="bold", va="center", ha=ha)
        cx += cw

    for r_i, row in enumerate(rows):
        y -= row_h
        bg = "#F8FAFC" if r_i % 2 == 1 else WHITE
        if r_i in bold_rows:
            bg = "#EFF6FF"
        ax.add_patch(patches.Rectangle((x, y), total_w, row_h, facecolor=bg, edgecolor=BORDER, linewidth=0.4))
        cx = x
        fw = "bold" if r_i in bold_rows else "normal"
        for idx, (val, cw) in enumerate(zip(row, col_widths)):
            ha = "left" if idx == 0 else "right"
            tx = cx + 0.8 if idx == 0 else cx + cw - 0.8
            color = NAVY if r_i in bold_rows else SLATE
            ax.text(tx, y + row_h / 2, val, color=color, fontsize=fontsize, fontweight=fw, va="center", ha=ha)
            cx += cw

    return y


def add_image_panel(
    fig: plt.Figure,
    img_path: Path,
    left: float,
    bottom: float,
    width: float,
    height: float,
) -> None:
    img = mpimg.imread(str(img_path))
    sub_ax = fig.add_axes([left / 100.0, bottom / 100.0, width / 100.0, height / 100.0])
    sub_ax.imshow(img)
    sub_ax.axis("off")


def build_pdf(fig_dir: Path, out_pdf: Path) -> None:
    total_pages = 6
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(out_pdf) as pdf:
        # ===================================================================
        # PAGE 1: Executive Summary & Evaluation Scope
        # ===================================================================
        fig, ax = new_page(1, total_pages, "1. Executive Summary & Evaluation Scope")

        ax.text(4.2, 91.4, "Does Resizing Thyroid Ultrasound Crops to 224×224 Lose Fine Detail?", color=NAVY, fontsize=13.2, fontweight="bold")
        ax.text(4.2, 88.9, "Non-training evaluation of the p_squared baseline across ThyroidXL (N = 11,635) and TN5000 (N = 4,998 clean; 999 primary test)", color=MUTED, fontsize=8.0)

        # Pipeline strip
        draw_box(ax, 4.5, 81.6, 91.0, 5.8, facecolor="#EFF6FF", edgecolor="#93C5FD", accent_color=BLUE)
        ax.text(6.2, 86.2, "Evaluated Baseline Pipeline (p_squared):", color=NAVY, fontsize=8.2, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 84.3,
            ["Raw Ultrasound + GT BBox → +15% Context Margin → Real-Pixel Square Crop (shifted inward near edges) → BT.601 Grayscale (3ch) → Bilinear Resize to 224×224 → ImageNet Normalize*"],
            wrap_chars=106, fontsize=7.1, line_step=1.45, para_gap=0.0,
        )

        # Executive Verdict Box
        draw_box(ax, 4.5, 65.2, 91.0, 15.0, facecolor="#FEF2F2", edgecolor="#FECACA", accent_color=CORAL)
        ax.text(6.2, 79.2, "Core Verdict", color=CORAL, fontsize=9.2, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 77.2,
            [
                "• Macro nodule geometry is NOT distorted: uniform square scaling keeps bounding-box aspect ratio error to 0.35% and ThyroidXL mask round-trip Dice ≥ 0.9998.",
                "• Fine spatial detail IS substantially lost on moderate-to-large crops (>336 px / >1.5×) and severely lost at >448 px (>2.0×): high-frequency energy collapses to 1.3%–1.7%, internal 5×5 local variance drops 52%–55%, edge gradient drops 34%–40%, and small bright-foci counts fall 43%–46%.",
                "• Original pixel-scale information is lost on EVERY crop, creating an asymmetric scale shift between ThyroidXL (57% downsampled) and TN5000 (71% upsampled).",
                "• Clinical caveat: Non-training metrics quantify physical information loss; they do not by themselves separate diagnostic cues from high-frequency speckle noise.",
            ],
            wrap_chars=126, fontsize=6.9, line_step=1.28, para_gap=0.22,
        )

        # 4 KPI Cards
        kpis = [
            ("16,633", "Total Crops Evaluated", "11,635 ThyroidXL (w/ masks)\n4,998 TN5000 (bbox only)", NAVY),
            ("0.35%", "Median Aspect Ratio Err", "Mask Dice ≥ 0.9998\nZero geometric distortion", GREEN),
            ("1.3% / 1.7%", "High-FFT Retained (>2×)", "ThyroidXL / TN5000 (>448 px)\nNyquist cutoff removes band", CORAL),
            ("-46% / -43%", "Bright Foci Count (>2×)", "Contrast drops 16.5%–19.2%\nLocal var drops 52%–55%", AMBER),
        ]
        card_w = 21.45
        gap = 1.73
        for i, (big, title, sub, col) in enumerate(kpis):
            cx = 4.5 + i * (card_w + gap)
            draw_box(ax, cx, 52.6, card_w, 11.2, facecolor=WHITE, edgecolor=BORDER, lw=0.9)
            ax.add_patch(patches.Rectangle((cx - 0.3, 62.8), card_w + 0.6, 1.2, facecolor=col, edgecolor="none"))
            ax.text(cx + card_w / 2, 60.0, big, color=col, fontsize=12.8, fontweight="bold", ha="center", va="center")
            ax.text(cx + card_w / 2, 57.1, title, color=NAVY, fontsize=7.7, fontweight="bold", ha="center", va="center")
            ax.text(cx + card_w / 2, 54.4, sub, color=MUTED, fontsize=6.6, ha="center", va="center", linespacing=1.28)

        # Dataset Crop-Size Distribution Table
        ax.text(4.5, 49.6, "Dataset Crop-Size Regimes Under p_squared (Critical Cross-Dataset Asymmetry)", color=NAVY, fontsize=9.5, fontweight="bold")
        headers = ["Dataset / Cohort", "N", "<224 (Up)", "=224", "225–336 (1–1.5×)", "337–448 (1.5–2×)", ">448 (>2×)", "Median (IQR)"]
        widths = [20.5, 7.0, 11.2, 5.0, 12.8, 12.5, 11.0, 11.6]
        rows = [
            ["ThyroidXL (all splits)", "11,635", "4,940 (42.5%)", "62", "3,388 (29.1%)", "1,593 (13.7%)", "1,652 (14.2%)", "247 (180–354)"],
            ["TN5000 (all clean)", "4,998", "3,549 (71.0%)", "13", "835 (16.7%)", "326 (6.5%)", "275 (5.5%)", "163 (117–240)"],
            ["TN5000 (primary test)", "999", "702 (70.3%)", "1", "171 (17.1%)", "65 (6.5%)", "60 (6.0%)", "169 (119–245)"],
        ]
        draw_table(ax, 4.2, 48.5, widths, headers, rows, row_h=2.55, header_h=2.75, fontsize=6.9, bold_rows={0})

        # Why this matters callout
        draw_box(ax, 4.5, 21.4, 91.0, 15.0, facecolor=LIGHT_BG, edgecolor=BORDER, accent_color=TEAL)
        ax.text(6.2, 35.4, "Why Crop-Size Asymmetry Matters for Generalization (ThyroidXL → TN5000)", color=NAVY, fontsize=8.7, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 33.3,
            [
                "1. Opposite scaling directions: 57.0% of ThyroidXL crops are downsampled (>224 px), whereas 71.0% of TN5000 crops are upsampled (<224 px).",
                "2. Systematic texture & edge scale shift: A fixed 224×224 CNN sees compressed tissue on downsampled crops and stretched tissue on upsampled crops, causing per-pixel edge gradient and 5×5 local variance to swing from -38%/-55% (<224 px) to +40%/+84% (>448 px).",
                "3. Non-square border clamping: 8.1% of ThyroidXL (945) and 3.6% of TN5000 (178) exceed an image dimension and receive symmetric zero-padding.",
                "4. Consistent evaluation domain: *ImageNet normalization is an exact invertible affine map; all metrics are evaluated on active grayscale [0, 255] pixels.",
            ],
            wrap_chars=126, fontsize=6.9, line_step=1.28, para_gap=0.22,
        )

        # Method summary roadmap at bottom
        ax.text(4.5, 18.4, "Three-Method Non-Training Evaluation Framework", color=NAVY, fontsize=9.3, fontweight="bold")
        m_boxes = [
            ("Method 1: Image Similarity", "SSIM, PSNR (dB), and MAE between\noriginal crop and bilinear-reconstructed\ncrop (full crop & tight nodule ROI).", BLUE),
            ("Method 2: Spatial Frequency", "Parseval-normalized 2D FFT mapped to\noriginal-Nyquist radial coords ρ∈(0,1];\nLow / Med / High band retention %.", TEAL),
            ("Method 3: Morphology", "Nodule boundary, small bright structures\n(top-hat foci, not confirmed calcifications),\ninternal echotexture, and shape.", AMBER),
        ]
        mw = 29.2
        for i, (mt, md, mc) in enumerate(m_boxes):
            mx = 4.5 + i * (mw + 1.7)
            draw_box(ax, mx, 5.2, mw, 11.8, facecolor=WHITE, edgecolor=BORDER)
            ax.add_patch(patches.Rectangle((mx - 0.3, 15.9), mw + 0.6, 1.2, facecolor=mc, edgecolor="none"))
            ax.text(mx + 1.0, 14.0, mt, color=NAVY, fontsize=7.9, fontweight="bold")
            ax.text(mx + 1.0, 9.4, md, color=SLATE, fontsize=7.0, va="center", linespacing=1.38)

        pdf.savefig(fig)
        plt.close(fig)

        # ===================================================================
        # PAGE 2: Method 1 — Image Similarity Analysis
        # ===================================================================
        fig, ax = new_page(2, total_pages, "2. Method 1 — Image Similarity (SSIM, PSNR, MAE)")

        ax.text(4.2, 91.6, "Aggregate Reconstruction Fidelity (Original Crop vs. Bilinear Downsampled → Reconstructed)", color=NAVY, fontsize=9.8, fontweight="bold")
        headers = ["Dataset / Size Stratum", "N", "SSIM Full", "PSNR Full (dB)", "MAE Full", "SSIM ROI", "PSNR ROI (dB)"]
        widths = [29.6, 8.0, 10.2, 12.0, 9.8, 10.0, 12.0]
        rows = [
            ["ThyroidXL — Upsampled (<224 px)", "4,940", "0.986", "42.51", "1.45", "0.986", "42.80"],
            ["ThyroidXL — Downsampled (>224 px)", "6,633", "0.953", "36.91", "2.75", "0.953", "37.73"],
            ["   ↳ 225–336 px (1.0–1.5×)", "3,388", "0.974", "39.54", "2.03", "0.973", "40.16"],
            ["   ↳ 337–448 px (1.5–2.0×)", "1,593", "0.931", "35.28", "3.30", "0.932", "36.20"],
            ["   ↳ >448 px (>2.0×)", "1,652", "0.841", "31.98", "4.84", "0.850", "32.78"],
            ["TN5000 — Upsampled (<224 px)", "3,549", "0.990", "43.65", "1.10", "0.990", "44.38"],
            ["TN5000 — Downsampled (>224 px)", "1,436", "0.976", "39.03", "1.77", "0.976", "40.12"],
            ["   ↳ 225–336 px (1.0–1.5×)", "835", "0.984", "41.10", "1.36", "0.984", "42.19"],
            ["   ↳ 337–448 px (1.5–2.0×)", "326", "0.961", "37.21", "2.18", "0.961", "38.72"],
            ["   ↳ >448 px (>2.0×)", "275", "0.916", "32.47", "3.38", "0.918", "34.98"],
        ]
        draw_table(ax, 4.2, 90.4, widths, headers, rows, row_h=2.2, header_h=2.7, fontsize=7.0, bold_rows={1, 4, 6, 9})

        add_image_panel(fig, fig_dir / "fig1_crop_size_and_similarity_distributions.png", left=4.0, bottom=19.2, width=92.0, height=44.5)

        draw_box(ax, 4.5, 5.2, 91.0, 13.0, facecolor=LIGHT_BG, edgecolor=BORDER, accent_color=NAVY)
        ax.text(6.2, 17.2, "Key Takeaways & Limitations of Similarity Metrics (Values Above Are Medians)", color=NAVY, fontsize=8.5, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 15.1,
            [
                "• Monotonic degradation: Once side_len > 224 px, SSIM drops from 0.98 → 0.84 (ThyroidXL) / 0.92 (TN5000) and PSNR falls ~10 dB (42.5 → 32.0 dB).",
                "• Reconstruction cannot recover lost detail: Upscaling 224×224 back to original size measures irreversible downsampling + bilinear smoothing error.",
                "• SSIM limitation: Averages over 11×11 windows — high whole-image SSIM (0.93+) can mask complete erasure of tiny 2–4 px punctate bright foci.",
                "• PSNR / MAE limitations: Weight uniform cystic fluid equally with spiculated margins or bright foci; cannot separate speckle from pathology.",
            ],
            wrap_chars=124, fontsize=6.95, line_step=1.38, para_gap=0.30,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ===================================================================
        # PAGE 3: Method 2 — Spatial Frequency Analysis
        # ===================================================================
        fig, ax = new_page(3, total_pages, "3. Method 2 — Spatial Frequency Analysis (2D FFT)")

        ax.text(4.2, 91.6, "Retained Spectral Energy (Median %) in Consistent Original-Nyquist Coordinates ρ ∈ (0, 1.0]", color=NAVY, fontsize=9.8, fontweight="bold")
        headers = ["Dataset / Size Stratum", "N", "Total Ret.", "Low (0–0.15]", "Med (0.15–0.45]", "High (0.45–1]", "Share (O→224)"]
        widths = [26.8, 7.2, 9.5, 11.2, 12.6, 11.8, 12.5]
        rows = [
            ["ThyroidXL — Upsampled (<224 px)", "4,940", "98.4%", "99.6%", "90.0%", "60.3%", "0.95% → 0.58%"],
            ["ThyroidXL — Downsampled (>224 px)", "6,633", "97.3%", "99.3%", "80.0%", "32.5%", "0.72% → 0.25%"],
            ["   ↳ 225–336 px (1.0–1.5×)", "3,388", "97.8%", "99.5%", "86.0%", "47.5%", "0.83% → 0.40%"],
            ["   ↳ 337–448 px (1.5–2.0×)", "1,593", "96.7%", "99.1%", "74.6%", "23.2%", "0.67% → 0.16%"],
            ["   ↳ >448 px (>2.0×)", "1,652", "96.2%", "98.9%", "56.1%", "1.3%", "0.53% → 0.02%"],
            ["TN5000 — Upsampled (<224 px)", "3,549", "98.5%", "99.7%", "90.6%", "60.2%", "1.01% → 0.62%"],
            ["TN5000 — Downsampled (>224 px)", "1,436", "97.8%", "99.4%", "82.7%", "38.0%", "0.56% → 0.22%"],
            ["   ↳ 225–336 px (1.0–1.5×)", "835", "98.3%", "99.6%", "86.7%", "49.7%", "0.63% → 0.32%"],
            ["   ↳ 337–448 px (1.5–2.0×)", "326", "97.2%", "99.2%", "75.0%", "24.5%", "0.51% → 0.13%"],
            ["   ↳ >448 px (>2.0×)", "275", "96.3%", "98.8%", "59.4%", "1.7%", "0.41% → 0.02%"],
        ]
        draw_table(ax, 4.2, 90.4, widths, headers, rows, row_h=2.18, header_h=2.7, fontsize=6.9, bold_rows={1, 4, 6, 9})

        add_image_panel(fig, fig_dir / "fig4_spatial_frequency_aggregate.png", left=4.0, bottom=20.0, width=92.0, height=43.8)

        draw_box(ax, 4.5, 5.2, 91.0, 14.0, facecolor=LIGHT_BG, edgecolor=BORDER, accent_color=TEAL)
        ax.text(6.2, 18.2, "Spectral Band Definitions & Interpretation (Avoids Comparing Mismatched FFT Grids)", color=NAVY, fontsize=8.5, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 16.1,
            [
                "• Method: 2D Hann-windowed, DC-removed, Parseval-normalized PSD (grid-size invariant) mapped to normalized radial frequency ρ (original Nyquist = 1.0).",
                "• Band roles: Low (0–0.15, λ ≥ 13.3 px) = gross shape & echogenicity (99% retained); Med (0.15–0.45, 4.4–13.3 px) = margins & macro-texture (56%–87%); High (0.45–1.00, 2.0–4.4 px) = fine edge transitions, bright foci & speckle (collapses to 1.3%–1.7% at >2× where 224 Nyquist ρ_max = 224/S < 0.5).",
                "• Bilinear roll-off: Even upsampled (<224 px) crops retain only ~60% of high-band energy due to bilinear's sinc² low-pass filter.",
                "• Important caveat: High-band energy is only 0.5%–1.0% of total variance and mixes fine pathology with speckle; loss ≠ automatic clinical degradation.",
            ],
            wrap_chars=124, fontsize=6.9, line_step=1.34, para_gap=0.28,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ===================================================================
        # PAGE 4: Method 3 — Morphological Impact on the Nodule
        # ===================================================================
        fig, ax = new_page(4, total_pages, "4. Method 3 — Nodule Impact: Preserved vs. Missed")

        add_image_panel(fig, fig_dir / "fig5_morphological_preservation.png", left=4.0, bottom=48.2, width=92.0, height=44.5)

        col_w = 44.6
        # Left: What is preserved
        draw_box(ax, 4.5, 18.8, col_w, 28.0, facecolor="#F0FDF4", edgecolor="#BBF7D0", accent_color=GREEN)
        ax.text(6.2, 45.6, "What Resizing to 224×224 PRESERVES", color=GREEN, fontsize=9.0, fontweight="bold", va="top")
        pres_items = [
            ("1. Nodule Aspect Ratio & Macro Shape",
             "Bbox aspect ratio error is 0.35% (pixel rounding). ThyroidXL mask round-trip Dice ≥ 0.9998 (IoU ≥ 0.9996) and circularity stays within ±2.4% even at >2×."),
            ("2. Macroscopic Boundary Continuity",
             "ThyroidXL contour continuity stays stable (0.536→0.579) because smoothing suppresses interior speckle faster than the main nodule-parenchyma boundary."),
            ("3. Overall Echogenicity & Gross Structure",
             "Low-frequency band (0–0.15) retains 98.8%–99.7% of energy across all crop sizes on both datasets."),
            ("4. Isolated High-Contrast Foci (at 1.0–1.5×)",
             "For 225–336 px crops, tracked local contrast of bright foci stays at 97.6%–99.6% with minimal count loss."),
        ]
        py = 42.6
        for title, body in pres_items:
            ax.text(6.2, py, title, color=NAVY, fontsize=7.6, fontweight="bold", va="top")
            py = draw_wrapped_bullets(ax, 6.2, py - 1.55, [body], wrap_chars=58, fontsize=6.85, line_step=1.32, para_gap=0.55)

        # Right: What is being missed / distorted
        draw_box(ax, 50.9, 18.8, col_w, 28.0, facecolor="#FEF2F2", edgecolor="#FECACA", accent_color=CORAL)
        ax.text(52.6, 45.6, "What Resizing to 224×224 MISSES / DISTORTS", color=CORAL, fontsize=9.0, fontweight="bold", va="top")
        miss_items = [
            ("1. Small Bright Structures (at >1.5× / >2.0×)",
             "Detected top-hat bright components drop 43%–46% at >448 px (89→48 ThyroidXL; 81→46 TN5000); local contrast falls 16.5%–19.2%. Closely spaced foci blur or merge.*"),
            ("2. Fine Internal Echotexture (Micro-Texture)",
             "On the original pixel grid at >448 px, 5×5 local variance drops 52%–55%, adjacent contrast drops 63%–68%, and 7×7 local entropy drops 21%–24%."),
            ("3. Sharp Margin Transitions (Fine Boundary Blur)",
             "On the original grid at >448 px, ROI edge gradient drops 34%–40% and ThyroidXL mask boundary sharpness drops 37%."),
            ("4. Original Pixel-Scale Information (All Crops)",
             "On the 224×224 CNN grid, fixed kernels see +80%–84% higher 5×5 variance on >448 px crops vs -38% to -55% on <224 px — inverting texture scale across datasets."),
        ]
        my = 42.6
        for title, body in miss_items:
            ax.text(52.6, my, title, color=NAVY, fontsize=7.6, fontweight="bold", va="top")
            my = draw_wrapped_bullets(ax, 52.6, my - 1.55, [body], wrap_chars=58, fontsize=6.85, line_step=1.32, para_gap=0.55)

        draw_box(ax, 4.5, 5.2, 91.0, 12.2, facecolor=LIGHT_BG, edgecolor=BORDER, accent_color=AMBER)
        ax.text(6.2, 16.4, "Methodological & Annotation Boundaries", color=NAVY, fontsize=8.4, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 14.3,
            [
                "• *Bright structures ≠ confirmed microcalcifications: Automatically detected top-hat bright components measure visible punctate hyperechoic foci and bright speckle peaks; clinical confirmation of microcalcifications requires radiologist or pathology labels.",
                "• Mask availability asymmetry: ThyroidXL provides 11,635 pixel masks (enabling true contour sharpness, continuity, circularity, Dice/IoU). TN5000 provides bounding boxes only, so mask circularity, Dice/IoU, and contour-aligned boundary continuity cannot be reliably calculated on TN5000.",
            ],
            wrap_chars=106, fontsize=6.95, line_step=1.38, para_gap=0.35,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ===================================================================
        # PAGE 5: Visual Case Studies
        # ===================================================================
        fig, ax = new_page(5, total_pages, "5. Visual Evidence — Nodule Loss Under >2× Downsampling")

        ax.text(4.2, 91.6, "A. Zoomed Nodule ROI Case Study: Small Bright Structures & Texture Blurring (>480 px → 224×224)", color=NAVY, fontsize=9.6, fontweight="bold")
        add_image_panel(fig, fig_dir / "fig6_bright_structures_and_boundary_zoom.png", left=4.0, bottom=49.5, width=92.0, height=41.0)

        ax.text(4.2, 46.8, "B. 2D & 1D Spatial Frequency Spectra: Physical Nyquist Truncation at ρ = 224 / S", color=NAVY, fontsize=9.6, fontweight="bold")
        add_image_panel(fig, fig_dir / "fig3_spatial_frequency_spectra_examples.png", left=4.0, bottom=5.0, width=92.0, height=40.8)

        pdf.savefig(fig)
        plt.close(fig)

        # ===================================================================
        # PAGE 6: Ranked Next Steps & Action Plan
        # ===================================================================
        fig, ax = new_page(6, total_pages, "6. Recommended Next Steps (Ranked by Priority)")

        ax.text(4.2, 91.5, "Prioritized Action Plan to Address Fine-Detail & Pixel-Scale Loss", color=NAVY, fontsize=12.6, fontweight="bold")
        ax.text(4.2, 89.1, "Ordered from lowest-effort / highest-signal validation steps to architectural upgrades (lock all selections on ThyroidXL validation).", color=MUTED, fontsize=8.0)

        steps = [
            (
                "RANK #1", "MOST RECOMMENDED  |  Zero Architecture Change  |  Lowest Cost", GREEN, "#F0FDF4", "#BBF7D0",
                "1-Seed Controlled Screening: LANCZOS/BICUBIC Interpolation + Size-Stratified Validation AUC",
                [
                    "• First verify whether fine-detail loss actually hurts diagnostic AUC (high-frequency loss removes both fine detail and ultrasound speckle).",
                    "• Replace PIL.Image.Resampling.BILINEAR with LANCZOS (or BICUBIC) in scripts/preprocessing/preprocess.py — zero extra compute, sharper margins & foci.",
                    "• Stratify ThyroidXL validation AUC by crop size (<224, 225–336, >336 px): if >336 px AUC rises clearly, fine detail is diagnostically critical.",
                ],
                14.5,
            ),
            (
                "RANK #2", "BEST SINGLE RESOLUTION FIX  |  Fully Compatible with ResNet-18", BLUE, "#EFF6FF", "#BFDBFE",
                "Increase Input Resolution to 320×320 or 384×384 (ResNet-18 Pretrained at 224 Works Cleanly)",
                [
                    "• ResNet-18 compatibility: Fully convolutional up to AdaptiveAvgPool2d(1); both 320 (10×10 map, 2.0× compute) and 384 (12×12 map, 2.9× compute) align with stride 32.",
                    "• Data coverage: 384×384 eliminates downsampling for ~80% of ThyroidXL (P75=354 px) and >90% of TN5000 (P90=360 px); halves >448 px downsampling.",
                    "• Watchouts: Train & evaluate at the same resolution; keep batch_size=32 if VRAM permits; monitor TN5000 transfer since 71% of TN5000 gets upsampled more.",
                ],
                15.3,
            ),
            (
                "RANK #3", "FAST NON-TRAINING PRE-CHECK  |  No GPU Required", TEAL, "#F0FDFA", "#99F6E4",
                "Quantify Recovery Before Training (224 LANCZOS vs. 320/384 BILINEAR & LANCZOS)",
                [
                    "• Re-run evaluate_resize_information_loss.py with target_size ∈ {224, 320, 384} and resampling ∈ {BILINEAR, BICUBIC, LANCZOS}.",
                    "• Directly measures how much high-frequency energy, bright-foci contrast, and local variance each setting recovers before spending GPU hours.",
                ],
                11.6,
            ),
            (
                "RANK #4", "BEST ARCHITECTURAL FIX  |  Solves Both Detail Loss & Scale Shift", AMBER, "#FFFBEB", "#FDE68A",
                "Global + Native-Resolution Local Patch Dual-Branch Architecture (Multi-Scale Fusion)",
                [
                    "• Global branch (224×224): Captures macro shape, margin continuity & 15% context (already >99% preserved at 224×224).",
                    "• Local branch (224×224 at 1:1 original pixels): Crops unresized high-detail patch(es) from nodule interior/margin (or MIL pooling over tiles for >224 px).",
                    "• Preserves native-pixel punctate foci and micro-echotexture without inflating compute on small nodules or over-upsampling TN5000.",
                ],
                14.5,
            ),
            (
                "RANK #5", "CROSS-DATASET SCALE HARMONIZATION  |  Validate Carefully on TN5000", SLATE, "#F8FAFC", "#CBD5E1",
                "Fixed Native-Scale Canvas or Scale-Aware Metadata Conditioning",
                [
                    "• Option A: Crop a fixed native-pixel window (e.g., 384×384) without upsampling small nodules, keeping texture scale identical across ThyroidXL and TN5000.",
                    "• Option B: Concatenate log(side_len / 224) into the classifier head — only after confirming it does not exploit hospital-specific benign/malignant size bias.",
                ],
                12.2,
            ),
        ]

        y_cur = 87.3
        for rank, badge, col, bg, border_c, title, bullets, h_box in steps:
            y_bot = y_cur - h_box
            draw_box(ax, 4.5, y_bot, 91.0, h_box, facecolor=bg, edgecolor=border_c, lw=0.9, accent_color=col)
            ax.add_patch(patches.FancyBboxPatch((6.2, y_cur - 2.4), 9.4, 1.8, boxstyle="round,pad=0.15,rounding_size=0.4", facecolor=col, edgecolor="none"))
            ax.text(10.9, y_cur - 1.5, rank, color=WHITE, fontsize=7.2, fontweight="bold", ha="center", va="center")
            ax.text(16.8, y_cur - 1.5, badge, color=col, fontsize=7.1, fontweight="bold", va="center")
            ax.text(6.2, y_cur - 3.6, title, color=NAVY, fontsize=8.1, fontweight="bold", va="top")
            draw_wrapped_bullets(ax, 6.2, y_cur - 5.4, bullets, wrap_chars=105, fontsize=6.9, line_step=1.34, para_gap=0.28)
            y_cur = y_bot - 1.4

        # Protocol reminder footer box
        draw_box(ax, 4.5, 4.8, 91.0, 5.8, facecolor=LIGHT_BG, edgecolor=BORDER, accent_color=NAVY)
        ax.text(6.2, 9.8, "Protocol Discipline Reminder", color=NAVY, fontsize=8.0, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 8.0,
            ["Select resolution, interpolation kernel, checkpoint, and Youden's J threshold strictly on ThyroidXL validation before evaluating ThyroidXL internal test or TN5000 external test. Full reproducible CSVs, JSON summaries, and 6 figures are in outputs/audits/p_squared_resize_eval/."],
            wrap_chars=106, fontsize=6.9, line_step=1.32, para_gap=0.0,
        )

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Successfully built 6-page PDF: {out_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 6-page executive summary PDF for p_squared resize audit.")
    parser.add_argument("--fig-dir", default="outputs/audits/p_squared_resize_eval/figures", help="Figures directory")
    parser.add_argument("--out-pdf", default="deliverables/p_squared_224_resize_evaluation_summary.pdf", help="Output PDF path")
    args = parser.parse_args()
    build_pdf(Path(args.fig_dir), Path(args.out_pdf))


if __name__ == "__main__":
    main()
