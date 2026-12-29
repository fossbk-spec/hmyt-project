#!/usr/bin/env python3
"""
Non-training evaluation of information loss caused by resizing thyroid ultrasound
images to 224x224 under the p_squared baseline:
  raw image + GT bbox -> +15% context each side -> square crop (real pixels,
  shifted inward near edges) -> BT.601 grayscale (replicated 3ch) -> uniform
  bilinear resize to 224x224 -> ImageNet normalize.

Implements:
  Method 1: Image similarity analysis (SSIM, PSNR, MAE)
  Method 2: Spatial frequency analysis (Parseval-normalized 2D FFT in consistent
            original-Nyquist radial coordinates; low/med/high band retention)
  Method 3: Morphological feature preservation (nodule boundary, small bright
            structures, internal echotexture, nodule shape)

Evaluates both ThyroidXL (with GT segmentation masks) and TN5000 (GT bboxes only).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor


# ---------------------------------------------------------------------------
# Constants & Frequency Band Definitions (normalized to original Nyquist = 1.0)
# ---------------------------------------------------------------------------
N_RADIAL_BINS = 64
FREQ_BANDS = {
    "low": (0.0, 0.15),     # Gross morphology & overall echogenicity (lambda >= 13.3 orig px)
    "med": (0.15, 0.45),    # Margins, coarse septations, macro-texture (4.4 - 13.3 orig px)
    "high": (0.45, 1.00),   # Fine edges, punctate bright foci, micro-texture/speckle (2.0 - 4.4 orig px)
}


# ---------------------------------------------------------------------------
# Method 1: Image Similarity Metrics (consistent grayscale float32 [0, 255])
# ---------------------------------------------------------------------------
def compute_ssim(img1: np.ndarray, img2: np.ndarray, data_range: float = 255.0) -> float:
    """Wang et al. (2004) SSIM with 11x11 Gaussian window (sigma=1.5)."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ksize = (11, 11)
    sigma = 1.5
    mu1 = cv2.GaussianBlur(img1, ksize, sigma, borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.GaussianBlur(img2, ksize, sigma, borderType=cv2.BORDER_REFLECT)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, ksize, sigma, borderType=cv2.BORDER_REFLECT) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, ksize, sigma, borderType=cv2.BORDER_REFLECT) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, ksize, sigma, borderType=cv2.BORDER_REFLECT) - mu1_mu2

    sigma1_sq = np.maximum(sigma1_sq, 0.0)
    sigma2_sq = np.maximum(sigma2_sq, 0.0)

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map))


def compute_similarity_metrics(
    orig: np.ndarray,
    recon: np.ndarray,
    bbox_rel: Optional[Tuple[int, int, int, int]] = None,
) -> Dict[str, float]:
    """Computes SSIM, PSNR (dB), and MAE on full crop and optionally inside GT bbox."""
    diff = orig - recon
    mae_full = float(np.mean(np.abs(diff)))
    mse_full = float(np.mean(diff * diff))
    psnr_full = float("inf") if mse_full <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / mse_full))
    ssim_full = compute_ssim(orig, recon, 255.0)

    out = {
        "ssim_full": ssim_full,
        "psnr_full": psnr_full,
        "mae_full": mae_full,
    }

    if bbox_rel is not None:
        x0, x1, y0, y1 = bbox_rel
        sub_o = orig[y0:y1, x0:x1]
        sub_r = recon[y0:y1, x0:x1]
        if sub_o.shape[0] >= 11 and sub_o.shape[1] >= 11:
            sub_diff = sub_o - sub_r
            sub_mae = float(np.mean(np.abs(sub_diff)))
            sub_mse = float(np.mean(sub_diff * sub_diff))
            sub_psnr = float("inf") if sub_mse <= 1e-12 else float(10.0 * math.log10((255.0 ** 2) / sub_mse))
            sub_ssim = compute_ssim(sub_o, sub_r, 255.0)
        else:
            sub_ssim, sub_psnr, sub_mae = ssim_full, psnr_full, mae_full
        out["ssim_roi"] = sub_ssim
        out["psnr_roi"] = sub_psnr
        out["mae_roi"] = sub_mae

    return out


# ---------------------------------------------------------------------------
# Method 2: Spatial Frequency Analysis (Consistent Original-Nyquist Frame)
# ---------------------------------------------------------------------------
def _parseval_psd_and_rho(
    img: np.ndarray,
    scale_y_to_orig: float = 1.0,
    scale_x_to_orig: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes Parseval-normalized 2D power spectrum (total sum == weighted variance,
    grid-size invariant) and radial frequency rho in original-Nyquist units
    (rho = 1.0 corresponds to 0.5 cycles / original pixel).
    """
    h, w = img.shape
    wy = np.hanning(h).astype(np.float64)
    wx = np.hanning(w).astype(np.float64)
    win = np.outer(wy, wx)
    win_energy = float(np.sum(win * win))
    if win_energy <= 1e-12:
        return np.zeros((h, w), dtype=np.float64), np.zeros((h, w), dtype=np.float64)

    centered = img.astype(np.float64) - float(np.mean(img))
    windowed = centered * win
    fft2 = np.fft.fft2(windowed)
    # Parseval: sum(|F|^2) / (H*W) == sum(windowed^2). Dividing by win_energy gives weighted variance.
    psd = (np.abs(fft2) ** 2) / (float(h * w) * win_energy)

    fy = (np.fft.fftfreq(h) / 0.5) * scale_y_to_orig
    fx = (np.fft.fftfreq(w) / 0.5) * scale_x_to_orig
    rho = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    return psd, rho


def compute_frequency_metrics(
    orig: np.ndarray,
    resized: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Compares 2D power spectra of orig (H, W) and resized (h_r, w_r) in the
    consistent original-Nyquist radial frequency coordinate rho in (0, 1.0].
    Never compares raw FFT coefficients across mismatched dimensions.
    """
    h_o, w_o = orig.shape
    h_r, w_r = resized.shape

    psd_o, rho_o = _parseval_psd_and_rho(orig, 1.0, 1.0)
    psd_r, rho_r = _parseval_psd_and_rho(resized, h_r / float(h_o), w_r / float(w_o))

    # Band energies strictly inside inscribed Nyquist disk (0 < rho <= 1.0)
    res: Dict[str, float] = {}
    tot_o = float(np.sum(psd_o[(rho_o > 0.0) & (rho_o <= 1.0)]))
    tot_r = float(np.sum(psd_r[(rho_r > 0.0) & (rho_r <= 1.0)]))
    res["fft_energy_total_orig"] = tot_o
    res["fft_energy_total_224"] = tot_r
    res["fft_retained_total_pct"] = (100.0 * tot_r / tot_o) if tot_o > 1e-12 else float("nan")

    for name, (lo, hi) in FREQ_BANDS.items():
        mask_o = (rho_o > lo) & (rho_o <= hi)
        mask_r = (rho_r > lo) & (rho_r <= hi)
        eo = float(np.sum(psd_o[mask_o]))
        er = float(np.sum(psd_r[mask_r]))
        res[f"fft_energy_{name}_orig"] = eo
        res[f"fft_energy_{name}_224"] = er
        res[f"fft_share_{name}_orig_pct"] = (100.0 * eo / tot_o) if tot_o > 1e-12 else float("nan")
        res[f"fft_share_{name}_224_pct"] = (100.0 * er / tot_r) if tot_r > 1e-12 else float("nan")
        res[f"fft_retained_{name}_pct"] = (100.0 * er / eo) if eo > 1e-12 else float("nan")

    # 1D radial energy profile (64 uniform bins in [0, 1.0], normalized by total orig energy)
    edges = np.linspace(0.0, 1.0, N_RADIAL_BINS + 1)
    prof_o, _ = np.histogram(rho_o[(rho_o > 0.0) & (rho_o <= 1.0)], bins=edges, weights=psd_o[(rho_o > 0.0) & (rho_o <= 1.0)])
    prof_r, _ = np.histogram(rho_r[(rho_r > 0.0) & (rho_r <= 1.0)], bins=edges, weights=psd_r[(rho_r > 0.0) & (rho_r <= 1.0)])
    if tot_o > 1e-12:
        prof_o = prof_o / tot_o
        prof_r = prof_r / tot_o

    return res, prof_o.astype(np.float64), prof_r.astype(np.float64)


# ---------------------------------------------------------------------------
# Method 3: Morphological Feature Preservation
# ---------------------------------------------------------------------------
def _sobel_mag(img: np.ndarray) -> np.ndarray:
    """Normalized Sobel gradient magnitude (gray levels per pixel)."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return np.sqrt(gx * gx + gy * gy)


def _local_variance_mean(img: np.ndarray, roi_mask: np.ndarray, ksize: int = 5) -> float:
    """Mean local variance inside roi_mask using a ksize x ksize window."""
    mean = cv2.boxFilter(img, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
    mean_sq = cv2.boxFilter(img * img, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    vals = var[roi_mask]
    return float(np.mean(vals)) if vals.size > 0 else float("nan")


def _local_entropy_mean(img: np.ndarray, roi_mask: np.ndarray, ksize: int = 7, n_bins: int = 32) -> float:
    """
    Mean local Shannon entropy (bits, max = log2(n_bins) = 5.0) inside roi_mask
    using exact box-filter histograms over n_bins quantized intensity levels.
    """
    q = np.clip((img * (n_bins / 256.0)).astype(np.int32), 0, n_bins - 1)
    ent = np.zeros(img.shape, dtype=np.float32)
    for b in range(n_bins):
        plane = (q == b).astype(np.float32)
        p = cv2.boxFilter(plane, cv2.CV_32F, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
        pos = p > 1e-7
        ent[pos] -= p[pos] * np.log2(p[pos])
    vals = ent[roi_mask]
    return float(np.mean(vals)) if vals.size > 0 else float("nan")


def _glcm_proxy_texture(img: np.ndarray, roi_mask: np.ndarray) -> Tuple[float, float]:
    """
    Adjacent-pixel contrast E[(I_p - I_q)^2] and homogeneity E[1 / (1 + |I_p - I_q|)]
    averaged over horizontal and vertical 1-px neighbor pairs inside roi_mask.
    """
    mh = roi_mask[:, :-1] & roi_mask[:, 1:]
    mv = roi_mask[:-1, :] & roi_mask[1:, :]
    dh = np.abs(img[:, 1:] - img[:, :-1])[mh]
    dv = np.abs(img[1:, :] - img[:-1, :])[mv]
    diffs = np.concatenate([dh, dv]) if (dh.size + dv.size) > 0 else np.array([], dtype=np.float32)
    if diffs.size == 0:
        return float("nan"), float("nan")
    contrast = float(np.mean(diffs * diffs))
    homogeneity = float(np.mean(1.0 / (1.0 + diffs)))
    return contrast, homogeneity


def _detect_small_bright_structures(
    img_u8: np.ndarray,
    roi_mask: np.ndarray,
    side_ref: int,
    min_area_px: int = 2,
) -> Dict[str, Any]:
    """
    Detects small bright punctate structures (NOT claimed as confirmed
    microcalcifications) via white top-hat filtering + adaptive local contrast.
    """
    roi_area = int(np.sum(roi_mask))
    if roi_area < 16:
        return {"count": 0, "mean_area_px": float("nan"), "mean_area_pct": float("nan"), "mean_contrast": float("nan"), "centroids": []}

    # Structuring element scaled proportionally (~2.5% of crop side, radius in [2, 11] px)
    r = max(2, min(11, int(round(0.025 * side_ref))))
    ksize = 2 * r + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    tophat = cv2.morphologyEx(img_u8, cv2.MORPH_TOPHAT, kernel).astype(np.float32)

    th_roi = tophat[roi_mask]
    thresh = max(25.0, float(np.mean(th_roi) + 2.5 * np.std(th_roi)))
    bw = ((tophat >= thresh) & roi_mask).astype(np.uint8)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    max_area_px = max(min_area_px + 1, int(round(0.01 * roi_area)))

    kept_areas: List[int] = []
    kept_contrasts: List[float] = []
    kept_centroids: List[Tuple[float, float]] = []

    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if min_area_px <= area <= max_area_px:
            comp_vals = tophat[labels == lbl]
            kept_areas.append(area)
            kept_contrasts.append(float(np.max(comp_vals)))
            kept_centroids.append((float(centroids[lbl, 0]), float(centroids[lbl, 1])))

    if not kept_areas:
        return {"count": 0, "mean_area_px": float("nan"), "mean_area_pct": float("nan"), "mean_contrast": float("nan"), "centroids": []}

    mean_area = float(np.mean(kept_areas))
    return {
        "count": len(kept_areas),
        "mean_area_px": mean_area,
        "mean_area_pct": 100.0 * mean_area / float(roi_area),
        "mean_contrast": float(np.mean(kept_contrasts)),
        "centroids": kept_centroids,
    }


def _measure_point_local_contrast(
    img: np.ndarray,
    cx: float,
    cy: float,
    r_inner: int,
    r_outer: int,
) -> float:
    """Measures peak intensity in inner disk minus median intensity in surrounding annulus."""
    h, w = img.shape
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - r_outer), min(w, ix + r_outer + 1)
    y0, y1 = max(0, iy - r_outer), min(h, iy + r_outer + 1)
    if x1 <= x0 or y1 <= y0:
        return float("nan")
    patch = img[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - ix) ** 2 + (yy - iy) ** 2
    inner = patch[dist2 <= r_inner * r_inner]
    ring = patch[(dist2 > r_inner * r_inner) & (dist2 <= r_outer * r_outer)]
    if inner.size == 0 or ring.size == 0:
        return float("nan")
    return float(np.max(inner) - np.median(ring))


def _mask_shape_stats(mask_bin: np.ndarray) -> Dict[str, float]:
    """Computes mask aspect ratio and circularity (4*pi*Area / Perimeter^2)."""
    area = float(np.sum(mask_bin > 0))
    if area < 4.0:
        return {"mask_ar": float("nan"), "mask_circ": float("nan")}
    ys, xs = np.where(mask_bin > 0)
    bw = float(xs.max() - xs.min() + 1)
    bh = float(ys.max() - ys.min() + 1)
    ar = bw / bh if bh > 0 else float("nan")

    contours, _ = cv2.findContours(mask_bin.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perim = float(sum(cv2.arcLength(c, True) for c in contours))
    circ = (4.0 * math.pi * area / (perim * perim)) if perim > 1e-6 else float("nan")
    circ = min(circ, 1.0) if math.isfinite(circ) else circ
    return {"mask_ar": ar, "mask_circ": circ}


def _mask_boundary_metrics(img: np.ndarray, grad: np.ndarray, mask_bin: np.ndarray) -> Tuple[float, float]:
    """
    Computes:
      - boundary_sharpness: mean Sobel gradient magnitude along true mask contour band
      - boundary_continuity: fraction of contour pixels with gradient >= median ROI gradient
    """
    k3 = np.ones((3, 3), dtype=np.uint8)
    m_u8 = (mask_bin > 0).astype(np.uint8)
    dil = cv2.dilate(m_u8, k3, iterations=1)
    ero = cv2.erode(m_u8, k3, iterations=1)
    contour = (dil - ero) > 0
    if not np.any(contour):
        return float("nan"), float("nan")

    c_grads = grad[contour]
    sharpness = float(np.mean(c_grads))
    roi_grads = grad[m_u8 > 0]
    med_grad = float(np.median(roi_grads)) if roi_grads.size > 0 else 0.0
    continuity = float(np.mean(c_grads >= med_grad))
    return sharpness, continuity


def compute_morphological_metrics(
    orig: np.ndarray,
    resized: np.ndarray,
    recon: np.ndarray,
    bbox_rel: Tuple[int, int, int, int],
    mask_orig: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Computes Method 3 morphological preservation metrics before and after resizing."""
    h_o, w_o = orig.shape
    h_r, w_r = resized.shape
    sx = w_r / float(w_o)
    sy = h_r / float(h_o)

    bx0, bx1, by0, by1 = bbox_rel
    rx0 = max(0, min(w_r - 1, int(round(bx0 * sx))))
    rx1 = max(rx0 + 1, min(w_r, int(round(bx1 * sx))))
    ry0 = max(0, min(h_r - 1, int(round(by0 * sy))))
    ry1 = max(ry0 + 1, min(h_r, int(round(by1 * sy))))

    bbox_mask_o = np.zeros((h_o, w_o), dtype=bool)
    bbox_mask_o[by0:by1, bx0:bx1] = True
    bbox_mask_r = np.zeros((h_r, w_r), dtype=bool)
    bbox_mask_r[ry0:ry1, rx0:rx1] = True

    # 1. Edge gradient (Sobel magnitude) inside bbox
    grad_o = _sobel_mag(orig)
    grad_r = _sobel_mag(resized)
    grad_rec = _sobel_mag(recon)

    g_o_vals = grad_o[bbox_mask_o]
    g_r_vals = grad_r[bbox_mask_r]
    g_rec_vals = grad_rec[bbox_mask_o]

    edge_mean_o = float(np.mean(g_o_vals)) if g_o_vals.size else float("nan")
    edge_mean_r = float(np.mean(g_r_vals)) if g_r_vals.size else float("nan")
    edge_mean_rec = float(np.mean(g_rec_vals)) if g_rec_vals.size else float("nan")
    edge_p90_o = float(np.percentile(g_o_vals, 90)) if g_o_vals.size else float("nan")
    edge_p90_r = float(np.percentile(g_r_vals, 90)) if g_r_vals.size else float("nan")
    edge_p90_rec = float(np.percentile(g_rec_vals, 90)) if g_rec_vals.size else float("nan")

    # 2. Small bright structures (inside GT mask if available, else GT bbox; also always on bbox for cross-dataset comparability)
    orig_u8 = np.clip(np.rint(orig), 0, 255).astype(np.uint8)
    res_u8 = np.clip(np.rint(resized), 0, 255).astype(np.uint8)
    bright_o = _detect_small_bright_structures(orig_u8, bbox_mask_o, max(h_o, w_o), min_area_px=2)
    bright_r = _detect_small_bright_structures(res_u8, bbox_mask_r, max(h_r, w_r), min_area_px=1)

    # Track visibility & local contrast of original bright components at mapped 224 coordinates
    if bright_o["centroids"]:
        r_in_o = max(1, int(round(0.008 * max(h_o, w_o))))
        r_out_o = max(r_in_o + 2, int(round(0.025 * max(h_o, w_o))))
        r_in_r = max(1, int(round(0.008 * max(h_r, w_r))))
        r_out_r = max(r_in_r + 2, int(round(0.025 * max(h_r, w_r))))

        c_o_list, c_r_list = [], []
        for cx, cy in bright_o["centroids"]:
            co = _measure_point_local_contrast(orig, cx, cy, r_in_o, r_out_o)
            cr = _measure_point_local_contrast(resized, cx * sx, cy * sy, r_in_r, r_out_r)
            if math.isfinite(co) and math.isfinite(cr) and co > 1e-3:
                c_o_list.append(co)
                c_r_list.append(cr)
        if c_o_list:
            bright_tracked_contrast_orig = float(np.mean(c_o_list))
            bright_tracked_contrast_224 = float(np.mean(c_r_list))
            bright_contrast_retention_pct = 100.0 * bright_tracked_contrast_224 / bright_tracked_contrast_orig
            bright_visibility_rate_pct = 100.0 * float(np.mean(np.array(c_r_list) >= 20.0))
        else:
            bright_tracked_contrast_orig = float("nan")
            bright_tracked_contrast_224 = float("nan")
            bright_contrast_retention_pct = float("nan")
            bright_visibility_rate_pct = float("nan")
    else:
        bright_tracked_contrast_orig = float("nan")
        bright_tracked_contrast_224 = float("nan")
        bright_contrast_retention_pct = float("nan")
        bright_visibility_rate_pct = float("nan")

    # 3. Internal echotexture inside bbox
    lvar_o = _local_variance_mean(orig, bbox_mask_o, ksize=5)
    lvar_r = _local_variance_mean(resized, bbox_mask_r, ksize=5)
    lvar_rec = _local_variance_mean(recon, bbox_mask_o, ksize=5)

    lent_o = _local_entropy_mean(orig, bbox_mask_o, ksize=7, n_bins=32)
    lent_r = _local_entropy_mean(resized, bbox_mask_r, ksize=7, n_bins=32)
    lent_rec = _local_entropy_mean(recon, bbox_mask_o, ksize=7, n_bins=32)

    tcon_o, thom_o = _glcm_proxy_texture(orig, bbox_mask_o)
    tcon_r, thom_r = _glcm_proxy_texture(resized, bbox_mask_r)
    tcon_rec, thom_rec = _glcm_proxy_texture(recon, bbox_mask_o)

    # 4. Nodule shape (bbox aspect ratio for all; mask circularity, AR, Dice/IoU, boundary sharpness/continuity when mask available)
    bbox_ar_o = float(bx1 - bx0) / float(max(1, by1 - by0))
    bbox_ar_r = float(rx1 - rx0) / float(max(1, ry1 - ry0))
    bbox_ar_rel_err_pct = 100.0 * abs(bbox_ar_r - bbox_ar_o) / max(bbox_ar_o, 1e-6)

    out: Dict[str, float] = {
        "edge_grad_mean_orig": edge_mean_o,
        "edge_grad_mean_224": edge_mean_r,
        "edge_grad_mean_rec": edge_mean_rec,
        "edge_grad_p90_orig": edge_p90_o,
        "edge_grad_p90_224": edge_p90_r,
        "edge_grad_p90_rec": edge_p90_rec,
        "bright_count_orig": float(bright_o["count"]),
        "bright_count_224": float(bright_r["count"]),
        "bright_area_px_orig": bright_o["mean_area_px"],
        "bright_area_px_224": bright_r["mean_area_px"],
        "bright_area_pct_orig": bright_o["mean_area_pct"],
        "bright_area_pct_224": bright_r["mean_area_pct"],
        "bright_tophat_contrast_orig": bright_o["mean_contrast"],
        "bright_tophat_contrast_224": bright_r["mean_contrast"],
        "bright_tracked_contrast_orig": bright_tracked_contrast_orig,
        "bright_tracked_contrast_224": bright_tracked_contrast_224,
        "bright_contrast_retention_pct": bright_contrast_retention_pct,
        "bright_visibility_rate_pct": bright_visibility_rate_pct,
        "local_var_orig": lvar_o,
        "local_var_224": lvar_r,
        "local_var_rec": lvar_rec,
        "local_ent_orig": lent_o,
        "local_ent_224": lent_r,
        "local_ent_rec": lent_rec,
        "tex_contrast_orig": tcon_o,
        "tex_contrast_224": tcon_r,
        "tex_contrast_rec": tcon_rec,
        "tex_homog_orig": thom_o,
        "tex_homog_224": thom_r,
        "tex_homog_rec": thom_rec,
        "bbox_ar_orig": bbox_ar_o,
        "bbox_ar_224": bbox_ar_r,
        "bbox_ar_rel_err_pct": bbox_ar_rel_err_pct,
        "mask_boundary_sharpness_orig": float("nan"),
        "mask_boundary_sharpness_224": float("nan"),
        "mask_boundary_sharpness_rec": float("nan"),
        "mask_boundary_continuity_orig": float("nan"),
        "mask_boundary_continuity_224": float("nan"),
        "mask_boundary_continuity_rec": float("nan"),
        "mask_ar_orig": float("nan"),
        "mask_ar_224": float("nan"),
        "mask_circ_orig": float("nan"),
        "mask_circ_224": float("nan"),
        "mask_dice_rec": float("nan"),
        "mask_iou_rec": float("nan"),
    }

    if mask_orig is not None:
        m_o = (mask_orig > 127).astype(np.uint8)
        m_r_pil = Image.fromarray(m_o * 255, mode="L").resize((w_r, h_r), Image.Resampling.BILINEAR)
        m_r = (np.asarray(m_r_pil) >= 128).astype(np.uint8)
        m_rec_pil = m_r_pil.resize((w_o, h_o), Image.Resampling.BILINEAR)
        m_rec = (np.asarray(m_rec_pil) >= 128).astype(np.uint8)

        sh_o, cont_o = _mask_boundary_metrics(orig, grad_o, m_o)
        sh_r, cont_r = _mask_boundary_metrics(resized, grad_r, m_r)
        sh_rec, cont_rec = _mask_boundary_metrics(recon, grad_rec, m_o)

        st_o = _mask_shape_stats(m_o)
        st_r = _mask_shape_stats(m_r)

        inter = float(np.sum((m_o > 0) & (m_rec > 0)))
        union = float(np.sum((m_o > 0) | (m_rec > 0)))
        sum_ab = float(np.sum(m_o > 0) + np.sum(m_rec > 0))
        dice = (2.0 * inter / sum_ab) if sum_ab > 0 else float("nan")
        iou = (inter / union) if union > 0 else float("nan")

        out.update({
            "mask_boundary_sharpness_orig": sh_o,
            "mask_boundary_sharpness_224": sh_r,
            "mask_boundary_sharpness_rec": sh_rec,
            "mask_boundary_continuity_orig": cont_o,
            "mask_boundary_continuity_224": cont_r,
            "mask_boundary_continuity_rec": cont_rec,
            "mask_ar_orig": st_o["mask_ar"],
            "mask_ar_224": st_r["mask_ar"],
            "mask_circ_orig": st_o["mask_circ"],
            "mask_circ_224": st_r["mask_circ"],
            "mask_dice_rec": dice,
            "mask_iou_rec": iou,
        })

    return out


# ---------------------------------------------------------------------------
# Sample Evaluation Pipeline
# ---------------------------------------------------------------------------
def evaluate_single_sample(
    prep: UnifiedThyroidPreprocessor,
    raw_img: Image.Image,
    row: Dict[str, str],
    dataset_name: str,
    mask_full: Optional[Image.Image] = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Runs the exact p_squared crop & resize and evaluates Methods 1, 2, and 3."""
    bx0, bx1 = int(row["box_x0"]), int(row["box_x1"])
    by0, by1 = int(row["box_y0"]), int(row["box_y1"])

    crop_pil, (cx0, cx1, cy0, cy1) = prep.crop_with_context(raw_img, bx0, bx1, by0, by1)
    gray_pil = crop_pil.convert("L")
    orig_w, orig_h = gray_pil.size
    side_len = max(orig_w, orig_h)
    is_square = int(orig_w == orig_h)

    # Exact pipeline: harmonized 3ch -> intensity none -> resize_and_pad (BILINEAR)
    harmonized = prep.harmonize_color_space(crop_pil)
    canvas, (pad_l, pad_t, pad_r, pad_b) = prep.resize_and_pad(harmonized)
    # Extract active unpadded grayscale region from 224x224 canvas
    active_w = 224 - pad_l - pad_r
    active_h = 224 - pad_t - pad_b
    resized_pil = canvas.crop((pad_l, pad_t, pad_l + active_w, pad_t + active_h)).convert("L")

    # Reconstruct back to (orig_w, orig_h) using same BILINEAR resampling
    recon_pil = resized_pil.resize((orig_w, orig_h), Image.Resampling.BILINEAR)

    orig_arr = np.asarray(gray_pil, dtype=np.float32)
    resized_arr = np.asarray(resized_pil, dtype=np.float32)
    recon_arr = np.asarray(recon_pil, dtype=np.float32)

    # Bbox coordinates relative to square crop
    rel_bx0 = max(0, bx0 - cx0)
    rel_bx1 = min(orig_w, bx1 - cx0)
    rel_by0 = max(0, by0 - cy0)
    rel_by1 = min(orig_h, by1 - cy0)
    bbox_rel = (rel_bx0, rel_bx1, rel_by0, rel_by1)

    mask_crop_arr: Optional[np.ndarray] = None
    if mask_full is not None:
        mask_crop_pil = mask_full.crop((cx0, cy0, cx1, cy1)).convert("L")
        mask_crop_arr = np.asarray(mask_crop_pil, dtype=np.uint8)

    if side_len > 224:
        direction = "downsampled"
    elif side_len < 224:
        direction = "upsampled"
    else:
        direction = "exact_224"

    scale_factor = side_len / 224.0
    if side_len < 224:
        size_bin = "<224 (upsampled)"
    elif side_len == 224:
        size_bin = "=224 (exact)"
    elif side_len <= 336:
        size_bin = "225-336 (1.0-1.5x)"
    elif side_len <= 448:
        size_bin = "337-448 (1.5-2.0x)"
    else:
        size_bin = ">448 (>2.0x)"

    m1 = compute_similarity_metrics(orig_arr, recon_arr, bbox_rel)
    m2, prof_o, prof_r = compute_frequency_metrics(orig_arr, resized_arr)
    m3 = compute_morphological_metrics(orig_arr, resized_arr, recon_arr, bbox_rel, mask_crop_arr)

    rec: Dict[str, Any] = {
        "dataset": dataset_name,
        "sample_id": row["sample_id"],
        "partition": row.get("derived_partition", row.get("partition", "")),
        "primary_eval": int(row.get("primary_eval", 1)),
        "label": int(row["label"]),
        "orig_w": orig_w,
        "orig_h": orig_h,
        "side_len": side_len,
        "scale_factor": scale_factor,
        "is_square": is_square,
        "direction": direction,
        "size_bin": size_bin,
        "box_w": bx1 - bx0,
        "box_h": by1 - by0,
    }
    rec.update(m1)
    rec.update(m2)
    rec.update(m3)
    return rec, prof_o, prof_r


# ---------------------------------------------------------------------------
# Worker functions for parallel processing
# ---------------------------------------------------------------------------
def _worker_thyroidxl_chunk(
    args: Tuple[List[Dict[str, str]], str]
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, int]]:
    rows, root_dir = args
    root = Path(root_dir)
    prep = UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, crop_mode="square", intensity_mode="none")

    records: List[Dict[str, Any]] = []
    sum_prof_o: Dict[str, np.ndarray] = {}
    sum_prof_r: Dict[str, np.ndarray] = {}
    counts: Dict[str, int] = {}

    for row in rows:
        img_path = root / row["rel_image_path"]
        mask_path = img_path.parent.parent / "masks" / img_path.name
        with Image.open(img_path) as im:
            im.load()
            if mask_path.exists():
                with Image.open(mask_path) as mk:
                    mk.load()
                    rec, po, pr = evaluate_single_sample(prep, im, row, "ThyroidXL", mk)
            else:
                rec, po, pr = evaluate_single_sample(prep, im, row, "ThyroidXL", None)

        records.append(rec)
        for key in ("all", rec["direction"], rec["size_bin"]):
            if key not in sum_prof_o:
                sum_prof_o[key] = np.zeros(N_RADIAL_BINS, dtype=np.float64)
                sum_prof_r[key] = np.zeros(N_RADIAL_BINS, dtype=np.float64)
                counts[key] = 0
            sum_prof_o[key] += po
            sum_prof_r[key] += pr
            counts[key] += 1

    return records, sum_prof_o, sum_prof_r, counts


def _worker_tn5000_chunk(
    args: Tuple[List[Dict[str, str]], str]
) -> Tuple[List[Dict[str, Any]], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, int]]:
    rows, zip_path = args
    prep = UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, crop_mode="square", intensity_mode="none")

    records: List[Dict[str, Any]] = []
    sum_prof_o: Dict[str, np.ndarray] = {}
    sum_prof_r: Dict[str, np.ndarray] = {}
    counts: Dict[str, int] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for row in rows:
            im = prep.load_tn5000_image(zf, row["rel_image_zip_path"])
            rec, po, pr = evaluate_single_sample(prep, im, row, "TN5000", None)
            records.append(rec)
            keys = ["all", rec["direction"], rec["size_bin"]]
            if row["partition"] == "test" and int(row["primary_eval"]) == 1:
                keys.append("primary_test")
                if rec["direction"] == "downsampled":
                    keys.append("primary_test_downsampled")
            for key in keys:
                if key not in sum_prof_o:
                    sum_prof_o[key] = np.zeros(N_RADIAL_BINS, dtype=np.float64)
                    sum_prof_r[key] = np.zeros(N_RADIAL_BINS, dtype=np.float64)
                    counts[key] = 0
                sum_prof_o[key] += po
                sum_prof_r[key] += pr
                counts[key] += 1

    return records, sum_prof_o, sum_prof_r, counts


def _chunk_list(items: List[Any], n_chunks: int) -> List[List[Any]]:
    k, m = divmod(len(items), n_chunks)
    return [items[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n_chunks) if items[i * k + min(i, m):(i + 1) * k + min(i + 1, m)]]


def run_parallel(
    rows: List[Dict[str, str]],
    worker_fn,
    extra_arg: str,
    workers: int,
    label: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, List[float]]]]:
    t0 = time.time()
    n_chunks = max(1, min(len(rows), workers * 4))
    chunks = _chunk_list(rows, n_chunks)

    all_records: List[Dict[str, Any]] = []
    tot_po: Dict[str, np.ndarray] = {}
    tot_pr: Dict[str, np.ndarray] = {}
    tot_n: Dict[str, int] = {}

    if workers <= 1 or len(chunks) == 1:
        for ch in chunks:
            recs, po, pr, cnt = worker_fn((ch, extra_arg))
            all_records.extend(recs)
            for k in cnt:
                tot_po[k] = tot_po.get(k, np.zeros(N_RADIAL_BINS)) + po[k]
                tot_pr[k] = tot_pr.get(k, np.zeros(N_RADIAL_BINS)) + pr[k]
                tot_n[k] = tot_n.get(k, 0) + cnt[k]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(worker_fn, (ch, extra_arg)) for ch in chunks]
            done = 0
            for fut in as_completed(futs):
                recs, po, pr, cnt = fut.result()
                all_records.extend(recs)
                for k in cnt:
                    tot_po[k] = tot_po.get(k, np.zeros(N_RADIAL_BINS)) + po[k]
                    tot_pr[k] = tot_pr.get(k, np.zeros(N_RADIAL_BINS)) + pr[k]
                    tot_n[k] = tot_n.get(k, 0) + cnt[k]
                done += len(recs)
                if done % 2000 < len(recs) or done == len(rows):
                    print(f"[{label}] {done}/{len(rows)} processed ({time.time() - t0:.1f}s)", flush=True)

    profiles = {}
    for k, n in tot_n.items():
        if n > 0:
            profiles[k] = {
                "n": n,
                "orig": (tot_po[k] / n).tolist(),
                "resized": (tot_pr[k] / n).tolist(),
            }
    print(f"[{label}] Finished {len(all_records)} samples in {time.time() - t0:.1f}s", flush=True)
    return all_records, profiles


# ---------------------------------------------------------------------------
# Summary Aggregation
# ---------------------------------------------------------------------------
SUMMARY_METRICS = [
    "side_len", "scale_factor",
    "ssim_full", "psnr_full", "mae_full",
    "ssim_roi", "psnr_roi", "mae_roi",
    "fft_retained_total_pct", "fft_retained_low_pct", "fft_retained_med_pct", "fft_retained_high_pct",
    "fft_share_low_orig_pct", "fft_share_med_orig_pct", "fft_share_high_orig_pct",
    "fft_share_low_224_pct", "fft_share_med_224_pct", "fft_share_high_224_pct",
    "edge_grad_mean_orig", "edge_grad_mean_224", "edge_grad_mean_rec",
    "edge_grad_p90_orig", "edge_grad_p90_224", "edge_grad_p90_rec",
    "bright_count_orig", "bright_count_224",
    "bright_area_px_orig", "bright_area_px_224",
    "bright_area_pct_orig", "bright_area_pct_224",
    "bright_tracked_contrast_orig", "bright_tracked_contrast_224",
    "bright_contrast_retention_pct", "bright_visibility_rate_pct",
    "local_var_orig", "local_var_224", "local_var_rec",
    "local_ent_orig", "local_ent_224", "local_ent_rec",
    "tex_contrast_orig", "tex_contrast_224", "tex_contrast_rec",
    "tex_homog_orig", "tex_homog_224", "tex_homog_rec",
    "bbox_ar_orig", "bbox_ar_224", "bbox_ar_rel_err_pct",
    "mask_boundary_sharpness_orig", "mask_boundary_sharpness_224", "mask_boundary_sharpness_rec",
    "mask_boundary_continuity_orig", "mask_boundary_continuity_224", "mask_boundary_continuity_rec",
    "mask_ar_orig", "mask_ar_224", "mask_circ_orig", "mask_circ_224",
    "mask_dice_rec", "mask_iou_rec",
]


def summarize_group(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(records)}
    if not records:
        return out
    out["n_non_square"] = sum(1 for r in records if r["is_square"] == 0)
    out["n_with_bright_orig"] = sum(1 for r in records if r["bright_count_orig"] >= 1)
    out["n_with_bright_224"] = sum(1 for r in records if r["bright_count_224"] >= 1)

    for m in SUMMARY_METRICS:
        vals = np.array([r[m] for r in records], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            out[m] = {"n_valid": 0}
        else:
            out[m] = {
                "n_valid": int(finite.size),
                "mean": float(np.mean(finite)),
                "std": float(np.std(finite)),
                "median": float(np.median(finite)),
                "p10": float(np.percentile(finite, 10)),
                "p25": float(np.percentile(finite, 25)),
                "p75": float(np.percentile(finite, 75)),
                "p90": float(np.percentile(finite, 90)),
            }
    return out


def build_summary(records: List[Dict[str, Any]], dataset_name: str) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "dataset": dataset_name,
        "all": summarize_group(records),
        "by_direction": {},
        "by_size_bin": {},
        "by_label_downsampled": {},
    }
    for d in ("downsampled", "exact_224", "upsampled"):
        sub = [r for r in records if r["direction"] == d]
        if sub:
            summary["by_direction"][d] = summarize_group(sub)
    for b in ("<224 (upsampled)", "=224 (exact)", "225-336 (1.0-1.5x)", "337-448 (1.5-2.0x)", ">448 (>2.0x)"):
        sub = [r for r in records if r["size_bin"] == b]
        if sub:
            summary["by_size_bin"][b] = summarize_group(sub)
    for lbl, name in ((0, "benign"), (1, "malignant")):
        sub = [r for r in records if r["direction"] == "downsampled" and r["label"] == lbl]
        if sub:
            summary["by_label_downsampled"][name] = summarize_group(sub)

    if dataset_name == "TN5000":
        prim = [r for r in records if r["partition"] == "test" and r["primary_eval"] == 1]
        summary["primary_test_all"] = summarize_group(prim)
        summary["primary_test_downsampled"] = summarize_group([r for r in prim if r["direction"] == "downsampled"])
    return summary


def write_csv(path: Path, records: List[Dict[str, Any]]) -> None:
    if not records:
        return
    fieldnames = list(records[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Non-training p_squared 224x224 resize information loss evaluation.")
    parser.add_argument("--workspace", default=".", help="Repository root directory")
    parser.add_argument("--output-dir", default="outputs/audits/p_squared_resize_eval", help="Output directory")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) - 1)), help="Parallel workers")
    parser.add_argument("--limit", type=int, default=0, help="Optional per-dataset sample limit for quick smoke tests")
    args = parser.parse_args()

    ws = Path(args.workspace).resolve()
    out_dir = (ws / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load ThyroidXL manifest
    txl_manifest = ws / "outputs/extracted/thyroidxl_canonical_manifest.csv"
    with open(txl_manifest, "r", encoding="utf-8") as f:
        txl_rows = list(csv.DictReader(f))

    # Load TN5000 manifest (exclude dim_mismatch != 0, i.e., 002589 and 004092)
    tn_manifest = ws / "outputs/extracted/tn5000_canonical_manifest.csv"
    with open(tn_manifest, "r", encoding="utf-8") as f:
        tn_rows_all = list(csv.DictReader(f))
    tn_rows = [r for r in tn_rows_all if int(r["dim_mismatch"]) == 0]

    if args.limit > 0:
        txl_rows = txl_rows[:args.limit]
        tn_rows = tn_rows[:args.limit]

    print(f"Running p_squared resize evaluation (workers={args.workers}): ThyroidXL={len(txl_rows)}, TN5000={len(tn_rows)}")

    txl_records, txl_profiles = run_parallel(txl_rows, _worker_thyroidxl_chunk, str(ws), args.workers, "ThyroidXL")
    tn_records, tn_profiles = run_parallel(
        tn_rows, _worker_tn5000_chunk, str(ws / "data/TN5000_forReview.zip"), args.workers, "TN5000"
    )

    write_csv(out_dir / "thyroidxl_resize_metrics.csv", txl_records)
    write_csv(out_dir / "tn5000_resize_metrics.csv", tn_records)

    summary = {
        "config": {
            "baseline": "p_squared (raw + GT bbox -> +15% context -> real-pixel square crop shifted inward -> BT.601 grayscale -> BILINEAR resize to 224x224)",
            "target_size": 224,
            "context_padding": 0.15,
            "crop_mode": "square",
            "interpolation": "PIL.Image.Resampling.BILINEAR",
            "freq_bands_norm_nyquist": FREQ_BANDS,
            "n_radial_bins": N_RADIAL_BINS,
            "tn5000_excluded_dim_mismatch": [r["sample_id"] for r in tn_rows_all if int(r["dim_mismatch"]) != 0],
        },
        "ThyroidXL": build_summary(txl_records, "ThyroidXL"),
        "TN5000": build_summary(tn_records, "TN5000"),
    }

    with open(out_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / "radial_psd_profiles.json", "w", encoding="utf-8") as f:
        json.dump({"ThyroidXL": txl_profiles, "TN5000": tn_profiles, "n_bins": N_RADIAL_BINS}, f, indent=2)

    print(f"Saved results to {out_dir}")


if __name__ == "__main__":
    main()
