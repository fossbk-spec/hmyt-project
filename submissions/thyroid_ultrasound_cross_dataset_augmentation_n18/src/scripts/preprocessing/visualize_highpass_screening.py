#!/usr/bin/env python3
"""Create a validation-only image gallery and per-ROI diagnostics for HP sigma 3/5/7."""

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw

from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor
from scripts.training.experiment_config import PREPROCESS_PROFILES


WORKSPACE = Path(__file__).resolve().parents[2]
MANIFEST = WORKSPACE / "outputs" / "extracted" / "thyroidxl_canonical_manifest.csv"


def load_partition_samples(
    manifest_path: Path,
    partition: str,
) -> List[Dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as file_handle:
        rows = [
            row
            for row in csv.DictReader(file_handle)
            if row["derived_partition"] == partition
        ]
    if not rows:
        raise ValueError(
            f"No ThyroidXL {partition} samples found in {manifest_path}."
        )
    return sorted(rows, key=lambda row: row["sample_id"])


def profile_names(sigmas: List[int]) -> tuple[str, ...]:
    if not sigmas or len(set(sigmas)) != len(sigmas):
        raise ValueError("Provide one or more distinct high-pass sigma values.")
    names = tuple(f"p_hp_sigma{sigma}" for sigma in sigmas)
    missing = [name for name in names if name not in PREPROCESS_PROFILES]
    if missing:
        raise ValueError(f"Unsupported high-pass profile(s): {', '.join(missing)}")
    return ("p_base",) + names


def select_gallery_samples(
    samples: List[Dict[str, str]],
    per_class: int,
) -> List[Dict[str, str]]:
    selected = []
    for label in ("0", "1"):
        class_samples = [row for row in samples if row["label"] == label]
        if not class_samples:
            raise ValueError(f"No validation samples found for label {label}.")
        indices = np.linspace(
            0,
            len(class_samples) - 1,
            num=min(per_class, len(class_samples)),
            dtype=int,
        )
        selected.extend(class_samples[index] for index in indices)
    return selected


def laplacian_variance(values: np.ndarray) -> float:
    padded = np.pad(values.astype(np.float32), 1, mode="edge")
    laplacian = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    return float(np.var(laplacian))


def make_model_input(
    crop: Image.Image,
    profile: str,
) -> Image.Image:
    preprocessor = UnifiedThyroidPreprocessor(**PREPROCESS_PROFILES[profile])
    if profile == "p_base":
        standardized = preprocessor.standardize_intensity(crop)
    else:
        residual, scale = preprocessor.gaussian_highpass_residual(crop)
        standardized = preprocessor.encode_gaussian_highpass_residual(
            residual,
            scale,
        )
    canvas, _ = preprocessor.resize_and_pad(standardized)
    return canvas


def write_diagnostics(
    samples: List[Dict[str, str]],
    output_path: Path,
    profiles: tuple[str, ...],
) -> None:
    fieldnames = (
        "sample_id",
        "label",
        "profile",
        "sigma",
        "residual_scale_p99_abs",
        "residual_std",
        "saturated_fraction",
        "encoded_mean",
        "encoded_std",
        "laplacian_variance",
    )
    with output_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in samples:
            with Image.open(WORKSPACE / row["rel_image_path"]) as image:
                preprocessor = UnifiedThyroidPreprocessor()
                crop, _ = preprocessor.crop_with_context(
                    image,
                    int(row["box_x0"]),
                    int(row["box_x1"]),
                    int(row["box_y0"]),
                    int(row["box_y1"]),
                )
                crop = preprocessor.harmonize_color_space(crop)

            for profile in profiles:
                profile_preprocessor = UnifiedThyroidPreprocessor(
                    **PREPROCESS_PROFILES[profile]
                )
                if profile == "p_base":
                    standardized = profile_preprocessor.standardize_intensity(crop)
                else:
                    residual, residual_scale = (
                        profile_preprocessor.gaussian_highpass_residual(crop)
                    )
                    standardized = (
                        profile_preprocessor.encode_gaussian_highpass_residual(
                            residual,
                            residual_scale,
                        )
                    )
                encoded = np.asarray(standardized.convert("L"), dtype=np.float32)
                if profile == "p_base":
                    residual_scale = 0.0
                    residual_std = 0.0
                    sigma = ""
                else:
                    residual_std = float(np.std(residual))
                    sigma = profile_preprocessor.highpass_sigma

                writer.writerow({
                    "sample_id": row["sample_id"],
                    "label": row["label"],
                    "profile": profile,
                    "sigma": sigma,
                    "residual_scale_p99_abs": f"{residual_scale:.6f}",
                    "residual_std": f"{residual_std:.6f}",
                    "saturated_fraction": f"{np.mean((encoded == 0) | (encoded == 255)):.6f}",
                    "encoded_mean": f"{float(encoded.mean()):.6f}",
                    "encoded_std": f"{float(encoded.std()):.6f}",
                    "laplacian_variance": f"{laplacian_variance(encoded):.6f}",
                })


def write_gallery(
    samples: List[Dict[str, str]],
    output_path: Path,
    profiles: tuple[str, ...],
) -> None:
    tile_size = 192
    row_height = tile_size + 38
    left_margin = 170
    columns = len(profiles)
    gallery = Image.new(
        "RGB",
        (left_margin + columns * tile_size, 50 + len(samples) * row_height),
        "white",
    )
    draw = ImageDraw.Draw(gallery)
    titles = tuple(
        "Raw ROI" if profile == "p_base"
        else f"HP sigma={PREPROCESS_PROFILES[profile]['highpass_sigma']:g}"
        for profile in profiles
    )
    for column, title in enumerate(titles):
        draw.text((left_margin + column * tile_size + 4, 12), title, fill="black")

    for index, row in enumerate(samples):
        y = 50 + index * row_height
        draw.text(
            (5, y + 8),
            f"{row['sample_id']}\nlabel={row['label']}",
            fill="black",
        )
        with Image.open(WORKSPACE / row["rel_image_path"]) as image:
            cropper = UnifiedThyroidPreprocessor()
            crop, _ = cropper.crop_with_context(
                image,
                int(row["box_x0"]),
                int(row["box_x1"]),
                int(row["box_y0"]),
                int(row["box_y1"]),
            )
            crop = cropper.harmonize_color_space(crop)

        raw_canvas, _ = cropper.resize_and_pad(crop)
        gallery.paste(raw_canvas.resize((tile_size, tile_size)), (left_margin, y))
        for column, profile in enumerate(profiles[1:], start=1):
            canvas = make_model_input(crop, profile)
            gallery.paste(
                canvas.resize((tile_size, tile_size)),
                (left_margin + column * tile_size, y),
            )

    gallery.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=str(MANIFEST),
        help="Canonical ThyroidXL manifest; only derived_partition=validation is read.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/preprocessing/highpass_sigma_screening",
        help="Workspace-relative output directory.",
    )
    parser.add_argument(
        "--partition",
        choices=("train", "validation"),
        default="validation",
        help="ThyroidXL derived partition to analyze; test is intentionally excluded.",
    )
    parser.add_argument(
        "--sigmas",
        nargs="+",
        type=int,
        default=[3, 5, 7],
        help="High-pass sigma values; each must have a configured p_hp_sigmaN profile.",
    )
    parser.add_argument(
        "--gallery-per-class",
        type=int,
        default=6,
        help="Number of deterministic validation ROIs per class to show in the gallery.",
    )
    args = parser.parse_args()
    if args.gallery_per_class < 1:
        parser.error("--gallery-per-class must be positive.")
    output_dir = Path(args.output_dir)
    if output_dir.is_absolute() or ".." in output_dir.parts:
        parser.error("--output-dir must be workspace-relative and cannot contain '..'.")
    output_dir = WORKSPACE / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    profiles = profile_names(args.sigmas)
    samples = load_partition_samples(Path(args.manifest), args.partition)
    gallery_samples = select_gallery_samples(samples, args.gallery_per_class)
    write_diagnostics(
        samples,
        output_dir / f"{args.partition}_highpass_diagnostics.csv",
        profiles,
    )
    write_gallery(
        gallery_samples,
        output_dir / f"{args.partition}_highpass_gallery.png",
        profiles,
    )
    print(f"Partition: {args.partition}")
    print(f"Profiles: {', '.join(profiles)}")
    print(f"Samples analyzed: {len(samples)}")
    print(f"Gallery samples: {len(gallery_samples)}")
    print(f"Diagnostics: {output_dir / f'{args.partition}_highpass_diagnostics.csv'}")
    print(f"Gallery: {output_dir / f'{args.partition}_highpass_gallery.png'}")


if __name__ == "__main__":
    main()
