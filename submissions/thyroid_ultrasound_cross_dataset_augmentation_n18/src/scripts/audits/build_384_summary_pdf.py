#!/usr/bin/env python3
"""
Builds a crisp 3-page A4 executive PDF summarizing the 384x384 evaluation results,
empirical comparison vs 224x224 (BILINEAR & LANCZOS), pixel-scale impact on TN5000,
ResNet-18 compatibility, and key actionable takeaways.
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
import numpy as np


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

    ax.add_patch(patches.Rectangle((0, 94.5), 100, 5.5, facecolor=NAVY, edgecolor="none"))
    ax.text(4.2, 97.3, section_title, color=WHITE, fontsize=10.6, fontweight="bold", va="center")
    ax.text(95.8, 97.3, "384×384 Evaluation  |  ThyroidXL & TN5000", color="#CBD5E1", fontsize=7.4, va="center", ha="right")

    ax.plot([4.2, 95.8], [3.6, 3.6], color=BORDER, linewidth=0.7)
    ax.text(4.2, 2.1, "p_squared Resolution & Interpolation Analysis (224 vs. 320 vs. 384)", color=MUTED, fontsize=7.3, va="center")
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
    wrap_chars: int = 122,
    fontsize: float = 7.0,
    line_step: float = 1.32,
    para_gap: float = 0.28,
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
    row_h: float = 2.45,
    header_h: float = 2.8,
    fontsize: float = 7.0,
    bold_rows: set[int] | None = None,
    highlight_rows: set[int] | None = None,
) -> float:
    bold_rows = bold_rows or set()
    highlight_rows = highlight_rows or set()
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
        if r_i in highlight_rows:
            bg = "#F0FDF4"
        ax.add_patch(patches.Rectangle((x, y), total_w, row_h, facecolor=bg, edgecolor=BORDER, linewidth=0.4))
        cx = x
        fw = "bold" if (r_i in bold_rows or r_i in highlight_rows) else "normal"
        for idx, (val, cw) in enumerate(zip(row, col_widths)):
            ha = "left" if idx == 0 else "right"
            tx = cx + 0.8 if idx == 0 else cx + cw - 0.8
            color = GREEN if r_i in highlight_rows else (NAVY if r_i in bold_rows else SLATE)
            ax.text(tx, y + row_h / 2, val, color=color, fontsize=fontsize, fontweight=fw, va="center", ha=ha)
            cx += cw

    return y


def build_pdf(out_pdf: Path) -> None:
    total_pages = 3
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(out_pdf) as pdf:
        # ===================================================================
        # PAGE 1: Executive Verdict & Exact Dataset Coverage
        # ===================================================================
        fig, ax = new_page(1, total_pages, "1. Executive Summary & 384×384 Coverage Analysis")

        ax.text(4.2, 91.4, "How Much Does 384×384 Solve the Resizing Problem?", color=NAVY, fontsize=13.5, fontweight="bold")
        ax.text(4.2, 88.9, "Exact dataset coverage (ThyroidXL N = 11,635; TN5000 N = 4,998) & empirical benchmark (224 vs. 384, BILINEAR vs. LANCZOS)", color=MUTED, fontsize=8.0)

        # Core Verdict Box
        draw_box(ax, 4.5, 73.6, 91.0, 13.8, facecolor="#F0FDF4", edgecolor="#BBF7D0", accent_color=GREEN)
        ax.text(6.2, 86.4, "Core Verdict", color=GREEN, fontsize=9.4, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 84.3,
            [
                "• 384×384 eliminates virtually ALL severe (>2.0×) downsampling: ThyroidXL drops from 14.2% (1,652 crops) → 0.03% (4 crops), and TN5000 drops from 5.5% (275 crops) → 0.02% (1 crop).",
                "• Paired with LANCZOS resampling, 384×384 recovers ~90%–99% of fine spatial detail: even on the worst-hit >448 px crops, SSIM jumps from 0.882 → 0.995, High-FFT jumps from 8.8% → 89.2%, and bright-foci contrast & local variance reach ~100%.",
                "• Surprise zero-cost win: Even at 224×224, switching BILINEAR → LANCZOS alone recovers more than half of the similarity, texture, and bright-foci contrast loss at 0× extra compute.",
                "• Trade-off: 384×384 costs 2.94× compute and increases TN5000 upsampling (91.2% upsampled, median 2.49×), though the relative ThyroidXL-to-TN5000 scale ratio remains unchanged at 1.52×.",
            ],
            wrap_chars=124, fontsize=6.95, line_step=1.30, para_gap=0.22,
        )

        # 4 KPI Cards
        kpis = [
            ("0.03% / 0.02%", "Severe (>2×) at 384", "Down from 14.2% / 5.5%\n(4 TXL & 1 TN5000 crops)", GREEN),
            ("0.995", "SSIM (>448 px, 384L)", "Up from 0.882 (224B)\nPSNR: 33.1 → 46.8 dB", BLUE),
            ("89.2%", "High-FFT (>448, 384L)", "Up from 8.8% (224B)\n99.1% on 225–448 px", TEAL),
            ("1.52×", "TXL / TN5000 Ratio", "Invariant to target size T\n(247 px / 163 px)", AMBER),
        ]
        card_w = 21.45
        gap = 1.73
        for i, (big, title, sub, col) in enumerate(kpis):
            cx = 4.5 + i * (card_w + gap)
            draw_box(ax, cx, 60.4, card_w, 11.4, facecolor=WHITE, edgecolor=BORDER, lw=0.9)
            ax.add_patch(patches.Rectangle((cx - 0.3, 70.7), card_w + 0.6, 1.25, facecolor=col, edgecolor="none"))
            ax.text(cx + card_w / 2, 67.9, big, color=col, fontsize=12.6, fontweight="bold", ha="center", va="center")
            ax.text(cx + card_w / 2, 65.0, title, color=NAVY, fontsize=7.6, fontweight="bold", ha="center", va="center")
            ax.text(cx + card_w / 2, 62.2, sub, color=MUTED, fontsize=6.6, ha="center", va="center", linespacing=1.28)

        # Exact Dataset Coverage Table
        ax.text(4.5, 57.2, "Exact Dataset Downsampling & Upsampling Coverage Across Target Sizes", color=NAVY, fontsize=9.6, fontweight="bold")
        headers = ["Dataset / Target", "Down (>T)", "Mod+ (>1.5×)", "Severe (>2×)", "Up (<T)", "Med Up", "Max Down"]
        widths = [22.4, 14.2, 13.0, 12.6, 12.6, 8.4, 8.4]
        rows = [
            ["ThyroidXL — 224 (baseline)", "57.0% (6,633)", "27.9% (3,245)", "14.2% (1,652)", "42.5%", "1.31×", "4.39×"],
            ["ThyroidXL — 320", "30.6% (3,559)", "11.6% (1,351)", "3.0% (351)", "69.2%", "1.58×", "3.07×"],
            ["ThyroidXL — 384", "20.9% (2,435)", "5.7% (669)", "0.03% (4)", "79.0%", "1.79×", "2.56×"],
            ["TN5000 — 224 (baseline)", "28.7% (1,436)", "12.0% (601)", "5.5% (275)", "71.0%", "1.65×", "3.64×"],
            ["TN5000 — 320", "13.5% (674)", "4.3% (216)", "0.9% (44)", "86.4%", "2.12×", "2.55×"],
            ["TN5000 — 384", "8.8% (439)", "1.7% (86)", "0.02% (1)", "91.2%", "2.49×", "2.12×"],
        ]
        draw_table(ax, 4.2, 56.0, widths, headers, rows, row_h=2.45, header_h=2.8, fontsize=6.9, bold_rows={0, 3}, highlight_rows={2, 5})

        # Embedded Bar Chart: Downsampling Reduction (224 -> 320 -> 384)
        ax_c1 = fig.add_axes([0.075, 0.08, 0.40, 0.255])
        ax_c2 = fig.add_axes([0.555, 0.08, 0.40, 0.255])
        cats = ["Any Down\n(>T)", "Moderate+\n(>1.5×)", "Severe\n(>2.0×)"]
        x = np.arange(len(cats))
        w = 0.26

        for sub_ax, ds_name, vals_224, vals_320, vals_384 in [
            (ax_c1, "ThyroidXL (N=11,635)", [57.0, 27.9, 14.2], [30.6, 11.6, 3.0], [20.9, 5.7, 0.03]),
            (ax_c2, "TN5000 (N=4,998)", [28.7, 12.0, 5.5], [13.5, 4.3, 0.9], [8.8, 1.7, 0.02]),
        ]:
            b1 = sub_ax.bar(x - w, vals_224, w, color="#DC2626", alpha=0.85, label="224×224")
            b2 = sub_ax.bar(x, vals_320, w, color="#D97706", alpha=0.85, label="320×320")
            b3 = sub_ax.bar(x + w, vals_384, w, color="#15803D", alpha=0.85, label="384×384")
            for bars in (b1, b2, b3):
                for bar in bars:
                    h = bar.get_height()
                    lbl = f"{h:.1f}%" if h >= 0.1 else "0.0%"
                    sub_ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, lbl, ha="center", va="bottom", fontsize=6.4)
            sub_ax.set_xticks(x)
            sub_ax.set_xticklabels(cats, fontsize=7.5)
            sub_ax.set_ylim(0, 68 if ds_name.startswith("Thyroid") else 36)
            sub_ax.set_ylabel("% of dataset", fontsize=7.5)
            sub_ax.set_title(f"{ds_name}: Downsampling Exposure", fontsize=8.5, fontweight="bold", color=NAVY)
            sub_ax.legend(fontsize=6.8, frameon=True)
            sub_ax.grid(axis="y", alpha=0.25)

        pdf.savefig(fig)
        plt.close(fig)

        # ===================================================================
        # PAGE 2: Empirical Feature Recovery (224 vs 384, BILINEAR vs LANCZOS)
        # ===================================================================
        fig, ax = new_page(2, total_pages, "2. Empirical Feature Recovery (224 vs. 384)")

        # Table A: >448 px
        ax.text(4.2, 91.6, "A. Severe Downsampling Group: ThyroidXL >448 px (n = 60, Medians)", color=NAVY, fontsize=9.5, fontweight="bold")
        headers = ["Setting (Compute Cost)", "SSIM", "PSNR (dB)", "High-FFT %", "Local Var %", "Bright Cnt %", "Bright Con %"]
        widths = [25.6, 9.2, 11.4, 11.4, 11.4, 11.3, 11.3]
        rows_hvy = [
            ["224 BILINEAR (1.0× — current)", "0.882", "33.1", "8.8%", "49.7%", "69.8%", "86.1%"],
            ["224 LANCZOS  (1.0× — free fix)", "0.955", "38.0", "20.5%", "89.5%", "84.6%", "97.4%"],
            ["384 BILINEAR (2.9× compute)", "0.968", "38.9", "46.4%", "73.4%", "95.3%", "95.4%"],
            ["384 LANCZOS  (2.9× compute)", "0.995", "46.8", "89.2%", "100.5%", "105.1%", "100.6%"],
        ]
        draw_table(ax, 4.2, 90.4, widths, headers, rows_hvy, row_h=2.45, header_h=2.75, fontsize=7.0, bold_rows={1}, highlight_rows={3})

        # Table B: 225-448 px
        ax.text(4.2, 76.5, "B. Moderate Downsampling Group: ThyroidXL 225–448 px (n = 60, Medians)", color=NAVY, fontsize=9.5, fontweight="bold")
        rows_mod = [
            ["224 BILINEAR (1.0× — current)", "0.960", "37.7", "34.6%", "68.8%", "90.5%", "95.8%"],
            ["224 LANCZOS  (1.0× — free fix)", "0.992", "45.2", "74.6%", "99.6%", "101.1%", "102.8%"],
            ["384 BILINEAR (2.9× compute)", "0.986", "42.1", "60.0%", "82.0%", "109.8%", "98.8%"],
            ["384 LANCZOS  (2.9× compute)", "0.999", "52.9", "99.1%", "100.9%", "115.1%", "102.7%"],
        ]
        draw_table(ax, 4.2, 75.3, widths, headers, rows_mod, row_h=2.45, header_h=2.75, fontsize=7.0, bold_rows={1}, highlight_rows={3})

        # Embedded 2-panel Recovery Bar Chart
        ax_r1 = fig.add_axes([0.075, 0.255, 0.40, 0.31])
        ax_r2 = fig.add_axes([0.555, 0.255, 0.40, 0.31])
        metrics_lbl = ["SSIM\n(×100)", "High-FFT\nRetained", "Local Var\nRetained", "Bright Foci\nContrast"]
        xm = np.arange(len(metrics_lbl))
        wm = 0.19

        configs = [
            ("224 BILINEAR", "#DC2626", [88.2, 8.8, 49.7, 86.1], [96.0, 34.6, 68.8, 95.8]),
            ("224 LANCZOS", "#D97706", [95.5, 20.5, 89.5, 97.4], [99.2, 74.6, 99.6, 102.8]),
            ("384 BILINEAR", "#2563EB", [96.8, 46.4, 73.4, 95.4], [98.6, 60.0, 82.0, 98.8]),
            ("384 LANCZOS", "#15803D", [99.5, 89.2, 100.5, 100.6], [99.9, 99.1, 100.9, 102.7]),
        ]

        for sub_ax, title, idx_v in [
            (ax_r1, "ThyroidXL >448 px (Worst-Hit Group)", 2),
            (ax_r2, "ThyroidXL 225–448 px (Moderate Group)", 3),
        ]:
            for ci, (cname, ccol, vh, vm) in enumerate(configs):
                vals = vh if idx_v == 2 else vm
                bars = sub_ax.bar(xm + (ci - 1.5) * wm, vals, wm, color=ccol, alpha=0.88, label=cname)
                for bar in bars:
                    h = bar.get_height()
                    sub_ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=5.8)
            sub_ax.axhline(100, color="gray", linestyle="--", linewidth=0.9)
            sub_ax.set_xticks(xm)
            sub_ax.set_xticklabels(metrics_lbl, fontsize=7.2)
            sub_ax.set_ylim(0, 118)
            sub_ax.set_ylabel("Retention / Score (%)", fontsize=7.5)
            sub_ax.set_title(title, fontsize=8.5, fontweight="bold", color=NAVY)
            sub_ax.legend(fontsize=6.4, frameon=True, loc="lower right")
            sub_ax.grid(axis="y", alpha=0.25)

        # Key Findings Callout
        draw_box(ax, 4.5, 5.2, 91.0, 15.2, facecolor=LIGHT_BG, edgecolor=BORDER, accent_color=BLUE)
        ax.text(6.2, 19.4, "Key Empirical Takeaways from the 224 vs. 384 Benchmark", color=NAVY, fontsize=8.7, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 17.3,
            [
                "1. 384 LANCZOS is effectively lossless: On 225–448 px crops it retains 99.1% High-FFT and 0.999 SSIM; even on >448 px crops it retains 89.2% High-FFT, 0.995 SSIM, and ~100% local variance and bright-foci contrast.",
                "2. Resolution alone (384 BILINEAR) leaves detail on the table: Because bilinear's sinc² roll-off attenuates frequencies even below the new Nyquist cutoff, 384 BILINEAR retains only 46.4% High-FFT on >448 px crops vs. 89.2% for 384 LANCZOS.",
                "3. 224 LANCZOS is a huge free win: At zero extra GPU cost, switching BILINEAR → LANCZOS boosts >448 px SSIM from 0.882 → 0.955, LocalVar from 49.7% → 89.5%, and bright-foci contrast from 86.1% → 97.4%.",
                "4. Best interpolation policy: Use LANCZOS for downsampling (side > T) to preserve fine edges/foci, and BICUBIC for upsampling (side < T) to avoid faint Lanczos halo ringing on heavily upsampled (>2.5×) ultrasound images.",
            ],
            wrap_chars=124, fontsize=6.9, line_step=1.30, para_gap=0.25,
        )

        pdf.savefig(fig)
        plt.close(fig)

        # ===================================================================
        # PAGE 3: Pixel-Scale Impact, ResNet-18 Fit & Decision Guide
        # ===================================================================
        fig, ax = new_page(3, total_pages, "3. Pixel-Scale Impact, ResNet-18 Fit & Key Takeaways")

        # Two-column Solves vs Trade-offs
        col_w = 44.6
        draw_box(ax, 4.5, 62.5, col_w, 29.2, facecolor="#F0FDF4", edgecolor="#BBF7D0", accent_color=GREEN)
        ax.text(6.2, 90.6, "What 384×384 SOLVES", color=GREEN, fontsize=9.2, fontweight="bold", va="top")
        solves = [
            ("1. Virtually Eliminates Severe Downsampling",
             ">2.0× downsampling drops to 0.03% (ThyroidXL) and 0.02% (TN5000). Over 79% of ThyroidXL and 91% of TN5000 are no longer downsampled at all."),
            ("2. Recovers High-Frequency & Bright-Foci Detail",
             "With LANCZOS, >448 px High-FFT jumps from 8.8% → 89.2%, local texture variance from 49.7% → 100.5%, and bright-foci contrast from 86.1% → 100.6%."),
            ("3. Puts Both Datasets in the Same Scaling Regime",
             "At 224, ThyroidXL (57% down) and TN5000 (71% up) sit in opposite regimes. At 384, both are mostly upsampled (79% TXL / 91% TN5000), exposing the model to upsampled textures during training."),
            ("4. Clean Stride-32 Fit for Pretrained ResNet-18",
             "ResNet-18 is fully convolutional up to AdaptiveAvgPool2d(1); 384 / 32 = 12 gives an exact 12×12 final feature map with zero layer changes."),
        ]
        sy = 87.8
        for t, b in solves:
            ax.text(6.2, sy, t, color=NAVY, fontsize=7.6, fontweight="bold", va="top")
            sy = draw_wrapped_bullets(ax, 6.2, sy - 1.5, [b], wrap_chars=58, fontsize=6.8, line_step=1.28, para_gap=0.45)

        draw_box(ax, 50.9, 62.5, col_w, 29.2, facecolor="#FFFBEB", edgecolor="#FDE68A", accent_color=AMBER)
        ax.text(52.6, 90.6, "What 384×384 Does NOT Solve (Trade-offs)", color=AMBER, fontsize=9.2, fontweight="bold", va="top")
        tradeoffs = [
            ("1. Cross-Dataset Scale Ratio Stays Fixed at 1.52×",
             "Because (T / 163) / (T / 247) = 247 / 163 = 1.52×, T cancels out. Relative pixel-scale mismatch between ThyroidXL and TN5000 is unchanged."),
            ("2. Heavy Upsampling on Small TN5000 Nodules",
             "91.2% of TN5000 is upsampled (median 2.49×; tiny 100 px crops reach 3.84×). ResNet-18's conv1 (7×7) spans only ~1.8×1.8 original pixels on 100 px crops."),
            ("3. Risk of Overfitting to High-Res ThyroidXL Cues",
             "If ResNet-18 learns fine high-frequency cues visible in large ThyroidXL nodules (>250 px) that are absent in 100–160 px TN5000 crops, zero-shot transfer could stall."),
            ("4. 2.94× Higher GPU Compute & VRAM",
             "384² / 224² = 2.94× compute. Keep batch_size = 32 if VRAM permits (to keep BatchNorm stable), and always train & evaluate at the same resolution."),
        ]
        ty = 87.8
        for t, b in tradeoffs:
            ax.text(52.6, ty, t, color=NAVY, fontsize=7.6, fontweight="bold", va="top")
            ty = draw_wrapped_bullets(ax, 52.6, ty - 1.5, [b], wrap_chars=58, fontsize=6.8, line_step=1.28, para_gap=0.45)

        # ResNet-18 Resolution Comparison Table
        ax.text(4.5, 59.0, "ResNet-18 Practical Comparison: 224 vs. 320 vs. 384", color=NAVY, fontsize=9.5, fontweight="bold")
        headers = ["Input Size", "Layer4", "Compute", "TXL >1.5× Down", "TN5000 Med Up", "Best Role"]
        widths = [11.0, 8.5, 9.0, 14.5, 13.0, 35.6]
        rows_rn = [
            ["224 × 224", "7 × 7", "1.00×", "27.9%", "1.65×", "Fast baseline; test LANCZOS here first (0× cost)"],
            ["320 × 320", "10 × 10", "2.04×", "11.6%", "2.12×", "Balanced middle ground; gentler TN5000 upsampling"],
            ["384 × 384", "12 × 12", "2.94×", "5.7% (0% >2×)", "2.49×", "Near-lossless detail recovery (with LANCZOS)"],
        ]
        draw_table(ax, 4.2, 57.8, widths, headers, rows_rn, row_h=2.7, header_h=2.9, fontsize=6.7, bold_rows={1}, highlight_rows={2})

        # Concrete Validation Protocol & Decision Matrix
        draw_box(ax, 4.5, 22.8, 91.0, 22.0, facecolor="#EFF6FF", edgecolor="#BFDBFE", accent_color=BLUE)
        ax.text(6.2, 43.8, "Recommended Decision Protocol (Test on ThyroidXL Validation First — Do Not Touch TN5000)", color=NAVY, fontsize=8.8, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 41.6,
            [
                "Step 1 — Run a fast 1-seed screening on ThyroidXL validation comparing 4 configs: (a) 224 BILINEAR (baseline), (b) 224 LANCZOS/BICUBIC, (c) 320 LANCZOS/BICUBIC, and (d) 384 LANCZOS/BICUBIC (using LANCZOS for downsampling, BICUBIC for upsampling).",
                "Step 2 — Stratify ThyroidXL validation AUC into 3 crop-size buckets to isolate BOTH fine-detail gain AND upsampling risk:",
                "   • <160 px (mimics TN5000's median 163 px — directly measures whether 2.5×+ upsampling hurts small nodules!)",
                "   • 160–336 px (mid-size nodules)   |   • >336 px (tests whether recovering fine detail actually boosts malignancy discrimination).",
                "Step 3 — Apply clear decision rules before committing to a 5-seed run:",
                "   • If >336 px AUC rises AND <160 px AUC stays flat at 384 → Adopt 384×384 (LANCZOS down / BICUBIC up) as the new baseline.",
                "   • If >336 px AUC rises BUT <160 px AUC drops at 384 → Use 320×320, or add mild downscale-then-upscale blur augmentation during training so the model stays robust to small upsampled nodules.",
                "   • If 224 LANCZOS matches 384 AUC across all buckets → Keep 224 LANCZOS (same accuracy at 1/3 the compute cost!).",
            ],
            wrap_chars=124, fontsize=6.9, line_step=1.32, para_gap=0.25,
        )

        # Final Bottom Line Box
        draw_box(ax, 4.5, 5.2, 91.0, 15.8, facecolor=LIGHT_BG, edgecolor=BORDER, accent_color=NAVY)
        ax.text(6.2, 20.0, "Final Key Takeaways", color=NAVY, fontsize=8.8, fontweight="bold", va="top")
        draw_wrapped_bullets(
            ax, 6.2, 17.8,
            [
                "• 384×384 + LANCZOS solves ~90%–99% of the fine-detail downsampling loss caused by 224×224 BILINEAR — without requiring any architectural change to ResNet-18.",
                "• Switching BILINEAR → LANCZOS (down) / BICUBIC (up) is an immediate, zero-compute upgrade that should be tested even at 224×224.",
                "• TN5000 upsampling (median 2.49× at 384) is manageable because the relative ThyroidXL/TN5000 scale ratio remains 1.52× and 79% of ThyroidXL is also upsampled at 384 — verify directly via the <160 px ThyroidXL validation slice.",
                "• Only pursue multi-branch Global + Native-Resolution Local architectures if 384×384 still underperforms on >336 px nodules or hurts <160 px / TN5000 transfer.",
            ],
            wrap_chars=124, fontsize=6.95, line_step=1.32, para_gap=0.28,
        )

        pdf.savefig(fig)
        plt.close(fig)

    print(f"Successfully built 3-page PDF: {out_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3-page 384x384 evaluation summary PDF.")
    parser.add_argument("--out-pdf", default="deliverables/p_squared_384_comparison_and_takeaways.pdf", help="Output PDF path")
    args = parser.parse_args()
    build_pdf(Path(args.out_pdf))


if __name__ == "__main__":
    main()
