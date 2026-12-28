#!/usr/bin/env python3
"""
scripts/preprocessing/verify_cross_dataset_preprocess.py
Numerical and Visual QC Verification of Unified Cross-Dataset Preprocessing.
Evaluates samples from both ThyroidXL and TN5000.
"""

import csv
import argparse
import json
import zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor, IMAGENET_MEAN, IMAGENET_STD
from scripts.training.experiment_config import PREPROCESS_PROFILES

WORKSPACE = Path(__file__).resolve().parents[2]
THYROIDXL_CSV = WORKSPACE / "outputs" / "extracted" / "thyroidxl_canonical_manifest.csv"
TN5000_CSV = WORKSPACE / "outputs" / "extracted" / "tn5000_canonical_manifest.csv"
TN5000_ZIP = WORKSPACE / "data" / "TN5000_forReview.zip"
OUTPUT_DIR = WORKSPACE / "outputs"
DEFAULT_NYUL_LANDMARKS = WORKSPACE / "outputs" / "preprocessing" / "nyul_landmarks.json"
SCREENING_PROFILES = ("p_base", "p_percentile", "p_nyul")
PANEL_LABEL_HEIGHT = 22


def build_preprocessor(profile, nyul_landmarks=None):
    profile_config = PREPROCESS_PROFILES[profile].copy()
    if profile == "p_nyul":
        if nyul_landmarks is None:
            raise ValueError("Frozen ThyroidXL-train Nyul landmarks are required for p_nyul.")
        profile_config["nyul_landmarks"] = nyul_landmarks
    return UnifiedThyroidPreprocessor(target_size=224, context_padding=0.15, **profile_config)


def load_nyul_landmarks(path):
    with path.open("r", encoding="utf-8") as file_handle:
        payload = json.load(file_handle)
    if not isinstance(payload, dict) or payload.get("fit_partition") != "ThyroidXL train":
        raise ValueError("Nyul landmarks must be fitted on the ThyroidXL train partition.")
    if not isinstance(payload.get("landmarks"), list):
        raise ValueError("Nyul landmark file must contain a 'landmarks' list.")
    return payload["landmarks"]


def make_labeled_panel(label, image):
    image = image.convert("RGB")
    text_bounds = ImageDraw.Draw(image).textbbox((0, 0), label)
    panel_width = max(image.width, text_bounds[2] + 12)
    panel = Image.new("RGB", (panel_width, image.height + PANEL_LABEL_HEIGHT), (40, 40, 40))
    draw = ImageDraw.Draw(panel)
    draw.text((6, 3), label, fill=(255, 255, 255))
    panel.paste(image, ((panel_width - image.width) // 2, PANEL_LABEL_HEIGHT))
    return panel


def save_gallery(profile, comparison_tiles):
    max_w = max(tile.width for _, tile in comparison_tiles)
    header_height = 30
    row_title_height = 20
    row_height = row_title_height + comparison_tiles[0][1].height + 8
    gallery = Image.new(
        "RGB",
        (max_w, header_height + len(comparison_tiles) * row_height),
        (25, 25, 25),
    )
    draw = ImageDraw.Draw(gallery)
    draw.text(
        (6, 6),
        f"Profile: {profile} | Each row is one sample; panel captions identify each image stage.",
        fill=(255, 255, 255),
    )
    for row_index, (title, tile) in enumerate(comparison_tiles):
        y_offset = header_height + row_index * row_height
        draw.text((6, y_offset + 2), title, fill=(255, 255, 255))
        gallery.paste(tile, (0, y_offset + row_title_height))

    filename = (
        "cross_dataset_preprocess_qc.png"
        if profile == "p_base"
        else f"cross_dataset_preprocess_qc_{profile}.png"
    )
    out_qc_img = OUTPUT_DIR / filename
    gallery.save(out_qc_img)
    print(f"[OUTPUT] {profile} visual QC saved to: {out_qc_img}")


def sample_rows(rows, count, rng):
    count = min(count, len(rows))
    if count == len(rows):
        return rows
    indices = rng.choice(len(rows), size=count, replace=False)
    return [rows[int(index)] for index in indices]


def pooled_histogram(pixel_values, bins=64):
    histogram, edges = np.histogram(
        np.concatenate(pixel_values),
        bins=bins,
        range=(0.0, 255.0),
        density=False,
    )
    return histogram.astype(np.float64) / max(histogram.sum(), 1), edges


def jensen_shannon_distance(histogram_a, histogram_b):
    epsilon = 1e-12
    pa = np.asarray(histogram_a, dtype=np.float64) + epsilon
    pb = np.asarray(histogram_b, dtype=np.float64) + epsilon
    pa /= pa.sum()
    pb /= pb.sum()
    midpoint = 0.5 * (pa + pb)
    js = 0.5 * np.sum(pa * np.log(pa / midpoint)) + 0.5 * np.sum(pb * np.log(pb / midpoint))
    return float(np.sqrt(max(js, 0.0)))


def earth_movers_distance(histogram_a, histogram_b, edges):
    pa = np.asarray(histogram_a, dtype=np.float64)
    pb = np.asarray(histogram_b, dtype=np.float64)
    pa /= max(pa.sum(), 1.0)
    pb /= max(pb.sum(), 1.0)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    return float(np.sum(np.abs(np.cumsum(pa) - np.cumsum(pb)) * np.diff(edges)))


def save_domain_metrics_plot(summary_rows, output_path):
    import matplotlib.pyplot as plt

    profiles = [row["profile"] for row in summary_rows]
    thyroidxl_mean = [row["thyroidxl_pooled_mean"] for row in summary_rows]
    tn5000_mean = [row["tn5000_pooled_mean"] for row in summary_rows]
    thyroidxl_std = [row["thyroidxl_pooled_std"] for row in summary_rows]
    tn5000_std = [row["tn5000_pooled_std"] for row in summary_rows]
    mean_gaps = [row["pooled_mean_gap"] for row in summary_rows]
    js_distances = [row["histogram_js_distance"] for row in summary_rows]

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    x_positions = np.arange(len(profiles))
    width = 0.36

    axes[0, 0].bar(x_positions - width / 2, thyroidxl_mean, width, label="ThyroidXL")
    axes[0, 0].bar(x_positions + width / 2, tn5000_mean, width, label="TN5000")
    axes[0, 0].set_title("Pooled mean intensity")
    axes[0, 0].set_xticks(x_positions, profiles, rotation=20)
    axes[0, 0].legend()
    axes[0, 0].grid(axis="y", alpha=0.25)

    axes[0, 1].bar(x_positions - width / 2, thyroidxl_std, width, label="ThyroidXL")
    axes[0, 1].bar(x_positions + width / 2, tn5000_std, width, label="TN5000")
    axes[0, 1].set_title("Pooled standard deviation")
    axes[0, 1].set_xticks(x_positions, profiles, rotation=20)
    axes[0, 1].legend()
    axes[0, 1].grid(axis="y", alpha=0.25)

    axes[1, 0].bar(profiles, mean_gaps, color="#d95f02")
    axes[1, 0].set_title("Absolute cross-dataset mean gap")
    axes[1, 0].set_xticks(x_positions, profiles, rotation=20)
    axes[1, 0].grid(axis="y", alpha=0.25)

    axes[1, 1].bar(profiles, js_distances, color="#7570b3")
    axes[1, 1].set_title("Histogram Jensen-Shannon distance")
    axes[1, 1].set_xticks(x_positions, profiles, rotation=20)
    axes[1, 1].grid(axis="y", alpha=0.25)

    figure.suptitle("Cross-dataset intensity-domain shift before and after preprocessing")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_histogram_plot(histograms, output_path):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(histograms), figsize=(6 * len(histograms), 4.5), squeeze=False)
    axes = axes.ravel()
    for axis, (profile, payload) in zip(axes, histograms.items()):
        edges = payload["edges"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        axis.plot(centers, payload["thyroidxl"], label="ThyroidXL", linewidth=1.8)
        axis.plot(centers, payload["tn5000"], label="TN5000", linewidth=1.8)
        axis.set_title(profile)
        axis.set_xlabel("Grayscale intensity")
        axis.set_ylabel("Pixel fraction")
        axis.legend()
        axis.grid(alpha=0.20)

    figure.suptitle("Pooled 64-bin ROI intensity histograms")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def run_domain_metrics(nyul_landmarks, sample_count, seed):
    rng = np.random.default_rng(seed)

    with open(THYROIDXL_CSV, "r", encoding="utf-8") as file_handle:
        thyroidxl_rows = list(csv.DictReader(file_handle))
    thyroidxl_rows = [
        row for row in thyroidxl_rows
        if row["derived_partition"] == "train"
    ]

    with open(TN5000_CSV, "r", encoding="utf-8") as file_handle:
        tn5000_rows = list(csv.DictReader(file_handle))
    tn5000_rows = [
        row for row in tn5000_rows
        if row["partition"] == "test" and row["primary_eval"] == "1"
    ]

    thyroidxl_rows = sample_rows(thyroidxl_rows, sample_count, rng)
    tn5000_rows = sample_rows(tn5000_rows, sample_count, rng)

    summary_rows = []
    histograms = {}
    with zipfile.ZipFile(TN5000_ZIP, "r") as zip_ref:
        for profile in SCREENING_PROFILES:
            preprocessor = build_preprocessor(profile, nyul_landmarks)
            dataset_pixels = {"ThyroidXL": [], "TN5000": []}
            dataset_image_means = {"ThyroidXL": [], "TN5000": []}
            dataset_image_stds = {"ThyroidXL": [], "TN5000": []}

            loaded_rows = (
                ("ThyroidXL", thyroidxl_rows),
                ("TN5000", tn5000_rows),
            )
            for dataset_name, rows in loaded_rows:
                for row in rows:
                    box = tuple(int(row[key]) for key in ("box_x0", "box_x1", "box_y0", "box_y1"))
                    if dataset_name == "ThyroidXL":
                        image = preprocessor.load_thyroidxl_image(row["rel_image_path"], WORKSPACE)
                    else:
                        image = preprocessor.load_tn5000_image(zip_ref, row["rel_image_zip_path"])

                    crop, _ = preprocessor.crop_with_context(image, *box)
                    harmonized = preprocessor.harmonize_color_space(crop)
                    standardized = preprocessor.standardize_intensity(harmonized)
                    grayscale = np.asarray(standardized.convert("L"), dtype=np.float32)
                    dataset_pixels[dataset_name].append(grayscale.ravel())
                    dataset_image_means[dataset_name].append(float(np.mean(grayscale)))
                    dataset_image_stds[dataset_name].append(float(np.std(grayscale)))

            thyroidxl_histogram, edges = pooled_histogram(dataset_pixels["ThyroidXL"])
            tn5000_histogram, _ = pooled_histogram(dataset_pixels["TN5000"])
            thyroidxl_values = np.concatenate(dataset_pixels["ThyroidXL"])
            tn5000_values = np.concatenate(dataset_pixels["TN5000"])
            row = {
                "profile": profile,
                "seed": seed,
                "thyroidxl_sample_count": len(thyroidxl_rows),
                "tn5000_sample_count": len(tn5000_rows),
                "thyroidxl_pooled_mean": float(np.mean(thyroidxl_values)),
                "tn5000_pooled_mean": float(np.mean(tn5000_values)),
                "thyroidxl_pooled_std": float(np.std(thyroidxl_values)),
                "tn5000_pooled_std": float(np.std(tn5000_values)),
                "thyroidxl_mean_of_image_means": float(np.mean(dataset_image_means["ThyroidXL"])),
                "tn5000_mean_of_image_means": float(np.mean(dataset_image_means["TN5000"])),
                "thyroidxl_mean_of_image_stds": float(np.mean(dataset_image_stds["ThyroidXL"])),
                "tn5000_mean_of_image_stds": float(np.mean(dataset_image_stds["TN5000"])),
                "pooled_mean_gap": abs(float(np.mean(thyroidxl_values) - np.mean(tn5000_values))),
                "histogram_js_distance": jensen_shannon_distance(thyroidxl_histogram, tn5000_histogram),
                "histogram_emd": earth_movers_distance(thyroidxl_histogram, tn5000_histogram, edges),
            }
            summary_rows.append(row)
            histograms[profile] = {
                "thyroidxl": thyroidxl_histogram,
                "tn5000": tn5000_histogram,
                "edges": edges,
            }

    metrics_csv = OUTPUT_DIR / "cross_dataset_preprocess_domain_metrics.csv"
    metrics_json = OUTPUT_DIR / "cross_dataset_preprocess_domain_metrics.json"
    metrics_plot = OUTPUT_DIR / "cross_dataset_preprocess_domain_metrics.png"
    histogram_plot = OUTPUT_DIR / "cross_dataset_preprocess_histograms.png"

    with metrics_csv.open("w", newline="", encoding="utf-8") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    with metrics_json.open("w", encoding="utf-8") as file_handle:
        json.dump(
            {
                "seed": seed,
                "sample_count_per_dataset": sample_count,
                "thyroidxl_split": "train",
                "tn5000_split": "test primary_eval=1",
                "histogram_bins": 64,
                "profiles": summary_rows,
            },
            file_handle,
            indent=2,
        )
        file_handle.write("\n")

    save_domain_metrics_plot(summary_rows, metrics_plot)
    save_histogram_plot(histograms, histogram_plot)
    print(f"[OUTPUT] Domain metrics CSV: {metrics_csv}")
    print(f"[OUTPUT] Domain metrics JSON: {metrics_json}")
    print(f"[OUTPUT] Domain metrics plot: {metrics_plot}")
    print(f"[OUTPUT] Histogram plot: {histogram_plot}")
    print("\nPROFILE SUMMARY")
    print("profile | thyroidxl mean | tn5000 mean | mean_gap | mean_std_gap | JS distance")
    for row in summary_rows:
        mean_std_gap = abs(row["thyroidxl_pooled_std"] - row["tn5000_pooled_std"])
        print(
            f"{row['profile']:<12} | "
            f"{row['thyroidxl_pooled_mean']:>14.4f} | "
            f"{row['tn5000_pooled_mean']:>11.4f} | "
            f"{row['pooled_mean_gap']:>8.4f} | "
            f"{mean_std_gap:>11.4f} | "
            f"{row['histogram_js_distance']:>11.4f}"
        )


def run_verification(nyul_landmarks_path=DEFAULT_NYUL_LANDMARKS, sample_count=1000, seed=2026):
    print("=" * 70)
    print("RUNNING CROSS-DATASET PREPROCESSING PROFILE VERIFICATION")
    print("=" * 70)

    nyul_landmarks = None
    if not nyul_landmarks_path.is_file():
        raise FileNotFoundError(
            f"Frozen Nyul landmarks not found: {nyul_landmarks_path}. "
            "Fit them from the ThyroidXL training partition first."
        )
    nyul_landmarks = load_nyul_landmarks(nyul_landmarks_path)
    run_domain_metrics(nyul_landmarks, sample_count=sample_count, seed=seed)

    # 1. Load samples from ThyroidXL
    with open(THYROIDXL_CSV, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
    thyroidxl_samples = [reader[i] for i in [0, 500, 2000, 8000, 10000]]

    # 2. Load samples from TN5000
    with open(TN5000_CSV, "r", encoding="utf-8") as f:
        reader_tn = list(csv.DictReader(f))
    tn5000_samples = [reader_tn[i] for i in [0, 100, 1000, 3000, 4500]]

    all_tests = [("ThyroidXL", s) for s in thyroidxl_samples] + [("TN5000", s) for s in tn5000_samples]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TN5000_ZIP, "r") as zip_ref:
        for profile in SCREENING_PROFILES:
            preprocessor = build_preprocessor(profile, nyul_landmarks)
            comparison_tiles = []

            print(f"\nProfile: {profile}")
            print(f"{'Dataset':<10} | {'Sample ID':<22} | {'Orig Crop':<12} | {'New Size':<10} | {'Tensor Shape':<14} | {'Norm Mean':<10} | {'Norm Std':<10} | {'Status'}")
            print("-" * 110)

            for ds_name, row in all_tests:
                sample_id = row["sample_id"]
                box_x0 = int(row["box_x0"])
                box_x1 = int(row["box_x1"])
                box_y0 = int(row["box_y0"])
                box_y1 = int(row["box_y1"])

                if ds_name == "ThyroidXL":
                    img = preprocessor.load_thyroidxl_image(row["rel_image_path"], WORKSPACE)
                else:
                    img = preprocessor.load_tn5000_image(zip_ref, row["rel_image_zip_path"])

                norm_tensor, raw_crop, canvas = preprocessor.preprocess_sample(
                    img, box_x0, box_x1, box_y0, box_y1
                )

                assert norm_tensor.shape == (3, 224, 224), f"Bad shape: {norm_tensor.shape}"
                assert norm_tensor.dtype == np.float32, f"Bad dtype: {norm_tensor.dtype}"

                crop_w, crop_h = raw_crop.size
                orig_ar = crop_w / crop_h
                canvas_arr = np.array(canvas)
                assert np.array_equal(canvas_arr[:, :, 0], canvas_arr[:, :, 1]), "R != G in canvas"
                assert np.array_equal(canvas_arr[:, :, 0], canvas_arr[:, :, 2]), "R != B in canvas"

                non_zero = np.where(canvas_arr[:, :, 0] > 0)
                if len(non_zero[0]) > 0:
                    content_h = np.max(non_zero[0]) - np.min(non_zero[0]) + 1
                    content_w = np.max(non_zero[1]) - np.min(non_zero[1]) + 1
                    content_ar = content_w / content_h
                    ar_diff = abs(orig_ar - content_ar)
                    assert ar_diff < 0.05, f"Aspect ratio altered! Orig: {orig_ar:.3f}, Canvas: {content_ar:.3f}"
                else:
                    content_w, content_h = 224, 224

                t_mean = float(np.mean(norm_tensor))
                t_std = float(np.std(norm_tensor))
                print(f"{ds_name:<10} | {sample_id:<22} | {crop_w}x{crop_h:<9} | {content_w}x{content_h:<8} | {str(norm_tensor.shape):<14} | {t_mean:+.4f}    | {t_std:.4f}    | PASS")

                annotated_orig = img.convert("RGB")
                draw = ImageDraw.Draw(annotated_orig)
                draw.rectangle([box_x0, box_y0, box_x1, box_y1], outline="red", width=2)
                scale_orig = 224.0 / annotated_orig.height
                annotated_thumb = annotated_orig.resize((int(annotated_orig.width * scale_orig), 224))
                scale_crop = 224.0 / raw_crop.height
                crop_thumb = raw_crop.convert("RGB").resize((int(raw_crop.width * scale_crop), 224))

                panels = (
                    make_labeled_panel("Original image (ROI in red)", annotated_thumb),
                    make_labeled_panel("ROI crop + 15% context", crop_thumb),
                    make_labeled_panel(f"Processed input ({profile})", canvas),
                )
                panel_gap = 10
                tile_w = sum(panel.width for panel in panels) + panel_gap * (len(panels) - 1)
                tile_h = max(panel.height for panel in panels)
                tile = Image.new("RGB", (tile_w, tile_h), (40, 40, 40))
                x_offset = 0
                for panel in panels:
                    tile.paste(panel, (x_offset, 0))
                    x_offset += panel.width + panel_gap
                comparison_tiles.append((f"{ds_name} | Sample ID: {sample_id}", tile))

            save_gallery(profile, comparison_tiles)

            print(f"[SUCCESS] All {len(all_tests)} {profile} verification checks PASSED.")

    print("=" * 70)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nyul-landmarks",
        type=Path,
        default=DEFAULT_NYUL_LANDMARKS,
        help="Frozen landmarks fitted from the ThyroidXL training partition.",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=1000,
        help="Number of deterministic samples from each dataset for numerical domain metrics.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Seed used to draw ThyroidXL and TN5000 metric samples.",
    )
    args = parser.parse_args()
    if args.sample_count < 1:
        parser.error("--sample-count must be at least 1")
    run_verification(args.nyul_landmarks, args.sample_count, args.seed)
