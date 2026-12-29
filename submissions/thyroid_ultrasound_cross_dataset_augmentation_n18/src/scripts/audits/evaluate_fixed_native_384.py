#!/usr/bin/env python3
"""
Non-training evaluation of the Fixed Native-Pixel 384x384 Window Crop policy
vs. the p_squared 224x224 baseline on ThyroidXL (N=11,635) and TN5000 (N=4,998).

Policy (fixed_384):
  1. Compute +15% context box around GT bbox; let context_side = max(crop_w, crop_h).
  2. If context_side <= 384:
       Extract a 384x384 real-pixel window centered on the nodule (shifted inward
       near image borders; zero-padded only if raw image < 384 along an axis).
       -> ZERO resizing (exact 1:1 native pixels!).
  3. If context_side > 384:
       Extract real-pixel square crop of side context_side (shifted inward near
       borders), then downsample uniformly to 384x384 (evaluated with both
       LANCZOS and BILINEAR).

Measures:
  - Methods 1, 2, 3 (SSIM, PSNR, MAE, Low/Med/High FFT, Edge, Bright Foci,
    Texture, Shape) on all 16,633 images (exact 100% preservation on <=384 px
    native crops; full computation on all >384 px downsampled crops).
  - Proportion & Framing Trade-offs on ALL 16,633 images:
      * Rendered nodule size correlation with original nodule size
      * Nodule ROI occupancy (% of input frame) vs p_squared_224
      * Near-black border/background pixel fraction (I <= 5) vs p_squared_224
      * Nodule center shift from frame center due to border clamping
      * Zero-padding rate (raw image < 384)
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

import numpy as np
from PIL import Image

from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor
from scripts.audits.evaluate_resize_information_loss import (
    compute_frequency_metrics,
    compute_morphological_metrics,
    compute_similarity_metrics,
)


TARGET_SIZE = 384


def fixed_window_bounds(
    img_w: int,
    img_h: int,
    bx0: int,
    bx1: int,
    by0: int,
    by1: int,
    context_padding: float = 0.15,
    target_size: int = TARGET_SIZE,
) -> Tuple[Tuple[int, int, int, int], int, bool]:
    """
    Returns (crop_bounds (x0, x1, y0, y1), context_side, is_downsampled).
    If context_side <= target_size: requests a target_size x target_size native
    window centered on the context box, shifted inward near borders.
    If context_side > target_size: requests a context_side x context_side square
    window (identical to p_squared), to be downsampled to target_size.
    """
    bw = bx1 - bx0
    bh = by1 - by0
    cx0 = max(0, int(math.floor(bx0 - context_padding * bw)))
    cx1 = min(img_w, int(math.ceil(bx1 + context_padding * bw)))
    cy0 = max(0, int(math.floor(by0 - context_padding * bh)))
    cy1 = min(img_h, int(math.ceil(by1 + context_padding * bh)))

    context_side = max(cx1 - cx0, cy1 - cy0)
    is_downsampled = context_side > target_size
    desired_side = context_side if is_downsampled else target_size

    tw = min(desired_side, img_w)
    th = min(desired_side, img_h)
    centre_x = (cx0 + cx1) / 2.0
    centre_y = (cy0 + cy1) / 2.0

    sx0 = int(math.floor(centre_x - tw / 2.0))
    sy0 = int(math.floor(centre_y - th / 2.0))
    sx0 = min(max(sx0, 0), img_w - tw)
    sy0 = min(max(sy0, 0), img_h - th)

    return (sx0, sx0 + tw, sy0, sy0 + th), context_side, is_downsampled


def evaluate_fixed384_sample(
    prep224: UnifiedThyroidPreprocessor,
    raw_img: Image.Image,
    row: Dict[str, str],
    dataset_name: str,
    mask_full: Optional[Image.Image] = None,
) -> Dict[str, Any]:
    bx0, bx1 = int(row["box_x0"]), int(row["box_x1"])
    by0, by1 = int(row["box_y0"]), int(row["box_y1"])
    img_w, img_h = raw_img.size
    box_w, box_h = bx1 - bx0, by1 - by0
    orig_box_diag = math.hypot(box_w, box_h)

    # --- 1. Reference p_squared 224 framing stats ---
    p224_crop, (p_cx0, p_cx1, p_cy0, p_cy1) = prep224.crop_with_context(raw_img, bx0, bx1, by0, by1)
    p224_gray = np.asarray(p224_crop.convert("L"), dtype=np.uint8)
    p224_side = max(p_cx1 - p_cx0, p_cy1 - p_cy0)
    p224_scale = 224.0 / float(p224_side)
    p224_occ_pct = 100.0 * (box_w * p224_scale) * (box_h * p224_scale) / (224.0 * 224.0)
    p224_rendered_diag = orig_box_diag * p224_scale
    p224_black_pct = 100.0 * float(np.mean(p224_gray <= 5))

    # --- 2. Fixed Native-Pixel 384x384 Window Crop ---
    (fx0, fx1, fy0, fy1), context_side, is_down = fixed_window_bounds(
        img_w, img_h, bx0, bx1, by0, by1, 0.15, TARGET_SIZE
    )
    fw, fh = fx1 - fx0, fy1 - fy0
    needs_zero_pad = int((not is_down) and (fw < TARGET_SIZE or fh < TARGET_SIZE))
    is_non_square = int(fw != fh)

    fix_crop_pil = raw_img.crop((fx0, fy0, fx1, fy1)).convert("L")
    fix_arr = np.asarray(fix_crop_pil, dtype=np.float32)

    if is_down:
        scale_384 = TARGET_SIZE / float(max(fw, fh))
        rw = max(1, int(round(fw * scale_384)))
        rh = max(1, int(round(fh * scale_384)))
    else:
        scale_384 = 1.0
        rw, rh = fw, fh

    # Framing / proportion metrics in 384x384 canvas
    fix_occ_pct = 100.0 * (box_w * scale_384) * (box_h * scale_384) / (float(TARGET_SIZE) ** 2)
    fix_rendered_diag = orig_box_diag * scale_384
    # Center offset from canvas center (in % of 384)
    box_cx_in_crop = ((bx0 + bx1) / 2.0 - fx0) * scale_384 + (TARGET_SIZE - rw) / 2.0
    box_cy_in_crop = ((by0 + by1) / 2.0 - fy0) * scale_384 + (TARGET_SIZE - rh) / 2.0
    center_offset_pct = 100.0 * math.hypot(box_cx_in_crop - TARGET_SIZE / 2.0, box_cy_in_crop - TARGET_SIZE / 2.0) / float(TARGET_SIZE)

    # Near-black pixel fraction inside the real crop (excludes zero-pad, measures ultrasound border bleed)
    fix_black_pct = 100.0 * float(np.mean(fix_arr <= 5.0))
    # Total black fraction including any zero-padding if raw image < 384
    n_pad_px = (TARGET_SIZE * TARGET_SIZE) - (rw * rh)
    fix_total_black_pct = 100.0 * (float(np.sum(fix_arr <= 5.0)) * (rw * rh / float(fw * fh)) + n_pad_px) / float(TARGET_SIZE * TARGET_SIZE)

    rec: Dict[str, Any] = {
        "dataset": dataset_name,
        "sample_id": row["sample_id"],
        "partition": row.get("derived_partition", row.get("partition", "")),
        "primary_eval": int(row.get("primary_eval", 1)),
        "label": int(row["label"]),
        "context_side": context_side,
        "orig_box_diag": orig_box_diag,
        "is_downsampled": int(is_down),
        "down_factor": (context_side / float(TARGET_SIZE)) if is_down else 1.0,
        "needs_zero_pad": needs_zero_pad,
        "is_non_square": is_non_square,
        "p224_occ_pct": p224_occ_pct,
        "fix384_occ_pct": fix_occ_pct,
        "p224_rendered_diag": p224_rendered_diag,
        "fix384_rendered_diag": fix_rendered_diag,
        "p224_black_pct": p224_black_pct,
        "fix384_black_pct": fix_black_pct,
        "fix384_total_black_pct": fix_total_black_pct,
        "center_offset_pct": center_offset_pct,
    }

    if not is_down:
        # Exact 1:1 native pixels -> ZERO information loss!
        for tag in ("lanczos", "bilinear"):
            rec.update({
                f"ssim_full_{tag}": 1.0,
                f"psnr_full_{tag}": float("inf"),
                f"mae_full_{tag}": 0.0,
                f"ssim_roi_{tag}": 1.0,
                f"fft_low_{tag}": 100.0,
                f"fft_med_{tag}": 100.0,
                f"fft_high_{tag}": 100.0,
                f"edge_rec_pct_{tag}": 100.0,
                f"edge_grid_pct_{tag}": 100.0,
                f"lvar_rec_pct_{tag}": 100.0,
                f"lvar_grid_pct_{tag}": 100.0,
                f"lent_rec_pct_{tag}": 100.0,
                f"bright_cnt_pct_{tag}": 100.0,
                f"bright_con_pct_{tag}": 100.0,
                f"bbox_ar_err_{tag}": 0.0,
                f"mask_dice_{tag}": 1.0 if mask_full is not None else float("nan"),
            })
        return rec

    # Downsampled (>384 px): compute full Methods 1, 2, 3 for both LANCZOS and BILINEAR
    bbox_rel = (max(0, bx0 - fx0), min(fw, bx1 - fx0), max(0, by0 - fy0), min(fh, by1 - fy0))
    mask_crop_arr = None
    if mask_full is not None:
        mask_crop_arr = np.asarray(mask_full.crop((fx0, fy0, fx1, fy1)).convert("L"), dtype=np.uint8)

    for tag, rmode in (("lanczos", Image.Resampling.LANCZOS), ("bilinear", Image.Resampling.BILINEAR)):
        res_pil = fix_crop_pil.resize((rw, rh), rmode)
        rec_pil = res_pil.resize((fw, fh), rmode)
        res_a = np.asarray(res_pil, dtype=np.float32)
        rec_a = np.asarray(rec_pil, dtype=np.float32)

        m1 = compute_similarity_metrics(fix_arr, rec_a, bbox_rel)
        m2, _, _ = compute_frequency_metrics(fix_arr, res_a)
        m3 = compute_morphological_metrics(fix_arr, res_a, rec_a, bbox_rel, mask_crop_arr)

        e_o = m3["edge_grad_mean_orig"]
        lv_o = m3["local_var_orig"]
        le_o = m3["local_ent_orig"]
        bc_o = m3["bright_count_orig"]

        rec.update({
            f"ssim_full_{tag}": m1["ssim_full"],
            f"psnr_full_{tag}": m1["psnr_full"],
            f"mae_full_{tag}": m1["mae_full"],
            f"ssim_roi_{tag}": m1["ssim_roi"],
            f"fft_low_{tag}": m2["fft_retained_low_pct"],
            f"fft_med_{tag}": m2["fft_retained_med_pct"],
            f"fft_high_{tag}": m2["fft_retained_high_pct"],
            f"edge_rec_pct_{tag}": (100.0 * m3["edge_grad_mean_rec"] / e_o) if e_o > 1e-6 else float("nan"),
            f"edge_grid_pct_{tag}": (100.0 * m3["edge_grad_mean_224"] / e_o) if e_o > 1e-6 else float("nan"),
            f"lvar_rec_pct_{tag}": (100.0 * m3["local_var_rec"] / lv_o) if lv_o > 1e-6 else float("nan"),
            f"lvar_grid_pct_{tag}": (100.0 * m3["local_var_224"] / lv_o) if lv_o > 1e-6 else float("nan"),
            f"lent_rec_pct_{tag}": (100.0 * m3["local_ent_rec"] / le_o) if le_o > 1e-6 else float("nan"),
            f"bright_cnt_pct_{tag}": (100.0 * m3["bright_count_224"] / bc_o) if bc_o > 0 else float("nan"),
            f"bright_con_pct_{tag}": m3["bright_contrast_retention_pct"],
            f"bbox_ar_err_{tag}": m3["bbox_ar_rel_err_pct"],
            f"mask_dice_{tag}": m3["mask_dice_rec"],
        })

    return rec


def _worker_txl(args: Tuple[List[Dict[str, str]], str]) -> List[Dict[str, Any]]:
    rows, root_dir = args
    root = Path(root_dir)
    prep224 = UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, crop_mode="square", intensity_mode="none")
    out = []
    for r in rows:
        img_p = root / r["rel_image_path"]
        mask_p = img_p.parent.parent / "masks" / img_p.name
        with Image.open(img_p) as im:
            im.load()
            if mask_p.exists():
                with Image.open(mask_p) as mk:
                    mk.load()
                    out.append(evaluate_fixed384_sample(prep224, im, r, "ThyroidXL", mk))
            else:
                out.append(evaluate_fixed384_sample(prep224, im, r, "ThyroidXL", None))
    return out


def _worker_tn(args: Tuple[List[Dict[str, str]], str]) -> List[Dict[str, Any]]:
    rows, zip_path = args
    prep224 = UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, crop_mode="square", intensity_mode="none")
    out = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for r in rows:
            im = prep224.load_tn5000_image(zf, r["rel_image_zip_path"])
            out.append(evaluate_fixed384_sample(prep224, im, r, "TN5000", None))
    return out


def _chunks(lst: List[Any], n: int) -> List[List[Any]]:
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n) if lst[i * k + min(i, m):(i + 1) * k + min(i + 1, m)]]


def run_parallel(rows: List[Dict[str, str]], fn, arg: str, workers: int, label: str) -> List[Dict[str, Any]]:
    t0 = time.time()
    ch = _chunks(rows, max(1, min(len(rows), workers * 4)))
    all_recs: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(fn, (c, arg)) for c in ch]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            all_recs.extend(res)
            done += len(res)
            if done % 2500 < len(res) or done == len(rows):
                print(f"[{label}] {done}/{len(rows)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"[{label}] Done {len(all_recs)} in {time.time() - t0:.1f}s", flush=True)
    return all_recs


def summarize_subset(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not recs:
        return {"n": 0}
    out: Dict[str, Any] = {
        "n": len(recs),
        "n_native_1to1": sum(1 for r in recs if r["is_downsampled"] == 0),
        "n_downsampled": sum(1 for r in recs if r["is_downsampled"] == 1),
        "n_zero_pad": sum(1 for r in recs if r["needs_zero_pad"] == 1),
        "pct_occ_lt_5": 100.0 * sum(1 for r in recs if r["fix384_occ_pct"] < 5.0) / len(recs),
        "pct_occ_lt_10": 100.0 * sum(1 for r in recs if r["fix384_occ_pct"] < 10.0) / len(recs),
    }

    # Proportion preservation: Pearson correlation between original box_diag and rendered box_diag
    orig_d = np.array([r["orig_box_diag"] for r in recs], dtype=np.float64)
    p224_d = np.array([r["p224_rendered_diag"] for r in recs], dtype=np.float64)
    f384_d = np.array([r["fix384_rendered_diag"] for r in recs], dtype=np.float64)
    if len(recs) > 2 and np.std(orig_d) > 1e-6:
        out["corr_orig_vs_p224_diag"] = float(np.corrcoef(orig_d, p224_d)[0, 1])
        out["corr_orig_vs_fix384_diag"] = float(np.corrcoef(orig_d, f384_d)[0, 1])

    keys = [
        "p224_occ_pct", "fix384_occ_pct", "p224_black_pct", "fix384_black_pct", "fix384_total_black_pct",
        "center_offset_pct", "down_factor",
        "ssim_full_lanczos", "psnr_full_lanczos", "mae_full_lanczos", "fft_low_lanczos", "fft_med_lanczos", "fft_high_lanczos",
        "edge_rec_pct_lanczos", "edge_grid_pct_lanczos", "lvar_rec_pct_lanczos", "lvar_grid_pct_lanczos",
        "lent_rec_pct_lanczos", "bright_cnt_pct_lanczos", "bright_con_pct_lanczos", "bbox_ar_err_lanczos", "mask_dice_lanczos",
        "ssim_full_bilinear", "psnr_full_bilinear", "mae_full_bilinear", "fft_high_bilinear",
        "edge_rec_pct_bilinear", "lvar_rec_pct_bilinear", "bright_cnt_pct_bilinear", "bright_con_pct_bilinear",
    ]
    for k in keys:
        vals = np.array([r[k] for r in recs], dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        if fin.size == 0:
            out[k] = {"n_valid": 0}
        else:
            out[k] = {
                "n_valid": int(fin.size),
                "mean": float(np.mean(fin)),
                "median": float(np.median(fin)),
                "p10": float(np.percentile(fin, 10)),
                "p25": float(np.percentile(fin, 25)),
                "p75": float(np.percentile(fin, 75)),
                "p90": float(np.percentile(fin, 90)),
            }
    return out


def write_csv(path: Path, recs: List[Dict[str, Any]]) -> None:
    if not recs:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Fixed Native-Pixel 384x384 Window Crop on ThyroidXL and TN5000.")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--output-dir", default="outputs/audits/fixed_native_384_eval")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    ws = Path(args.workspace).resolve()
    out_dir = (ws / args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    txl_rows = list(csv.DictReader(open(ws / "outputs/extracted/thyroidxl_canonical_manifest.csv", encoding="utf-8")))
    tn_rows = [r for r in csv.DictReader(open(ws / "outputs/extracted/tn5000_canonical_manifest.csv", encoding="utf-8")) if int(r["dim_mismatch"]) == 0]

    txl_recs = run_parallel(txl_rows, _worker_txl, str(ws), args.workers, "ThyroidXL")
    tn_recs = run_parallel(tn_rows, _worker_tn, str(ws / "data/TN5000_forReview.zip"), args.workers, "TN5000")

    write_csv(out_dir / "thyroidxl_fixed384_metrics.csv", txl_recs)
    write_csv(out_dir / "tn5000_fixed384_metrics.csv", tn_recs)

    summary = {}
    for name, recs in (("ThyroidXL", txl_recs), ("TN5000", tn_recs)):
        summary[name] = {
            "all": summarize_subset(recs),
            "native_1to1": summarize_subset([r for r in recs if r["is_downsampled"] == 0]),
            "downsampled_gt384": summarize_subset([r for r in recs if r["is_downsampled"] == 1]),
            "gt448": summarize_subset([r for r in recs if r["context_side"] > 448]),
            "small_lt160": summarize_subset([r for r in recs if r["context_side"] < 160]),
        }
        if name == "TN5000":
            prim = [r for r in recs if r["partition"] == "test" and r["primary_eval"] == 1]
            summary[name]["primary_test"] = summarize_subset(prim)

    with open(out_dir / "summary_fixed384.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved fixed_384 evaluation to {out_dir}")


if __name__ == "__main__":
    main()
