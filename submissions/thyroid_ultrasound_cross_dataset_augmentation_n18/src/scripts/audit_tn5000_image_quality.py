#!/usr/bin/env python3
"""Compute full-image quality metrics and train/test distribution charts for TN5000."""

from __future__ import annotations

import csv
import io
import math
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "TN5000_forReview.zip"
OUTPUT_DIR = ROOT / "outputs" / "tn5000_image_quality_audit"
SPLITS = ("train", "test")
METRICS = ("mean", "std", "blur_var", "black_frac", "white_frac", "color_frac")
COLORS = {"train": (47, 111, 176), "test": (229, 138, 58)}
METRIC_TITLES = {
    "mean": "Mean grayscale intensity",
    "std": "Grayscale intensity standard deviation",
    "blur_var": "Laplacian variance (blur proxy)",
    "black_frac": "Near-black pixel fraction",
    "white_frac": "Near-white pixel fraction",
    "color_frac": "Colored pixel fraction",
}


def image_metrics(image_data: bytes) -> dict[str, float]:
    with Image.open(io.BytesIO(image_data)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        gray = np.asarray(image.convert("L"), dtype=np.uint8)

    gray_float = gray.astype(np.float32)
    center = gray_float[1:-1, 1:-1]
    laplacian = (
        4 * center
        - gray_float[:-2, 1:-1]
        - gray_float[2:, 1:-1]
        - gray_float[1:-1, :-2]
        - gray_float[1:-1, 2:]
    )
    channel_range = rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2).astype(np.int16)

    return {
        "mean": float(gray_float.mean()),
        "std": float(gray_float.std()),
        "blur_var": float(laplacian.var()),
        "black_frac": float(np.mean(gray <= 5)),
        "white_frac": float(np.mean(gray >= 250)),
        "color_frac": float(np.mean(channel_range > 10)),
    }


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    filename = "segoeuib.ttf" if bold else "segoeui.ttf"
    windir = os.environ.get("WINDIR", "")
    font_path = Path(windir) / "Fonts" / filename if windir else Path(filename)
    try:
        return ImageFont.truetype(str(font_path), size=size)
    except OSError:
        return ImageFont.load_default()


def _plot_distribution(metric: str, values: dict[str, np.ndarray], out_path: Path) -> None:
    width, height = 1600, 1000
    left, right, top, bottom = 150, 1520, 130, 800
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font(38, bold=True)
    body_font = _font(24)
    small_font = _font(20)

    draw.text((left, 34), METRIC_TITLES[metric], fill=(24, 39, 57), font=title_font)
    draw.text(
        (left, 88),
        "TN5000 full-resolution source images; train vs official test",
        fill=(82, 97, 116),
        font=body_font,
    )

    all_values = np.concatenate([values[split] for split in SPLITS])
    log_axis = metric == "blur_var"
    if log_axis:
        plotted = {split: np.log10(np.maximum(values[split], 1e-12)) for split in SPLITS}
        low = min(float(v.min()) for v in plotted.values())
        high = max(float(v.max()) for v in plotted.values())
        padding = max((high - low) * 0.02, 0.05)
        x_min, x_max = low - padding, high + padding
        bins = np.linspace(x_min, x_max, 46)
        x_label = "Laplacian variance (log scale; ticks show original value)"
    else:
        plotted = values
        if metric in {"black_frac", "white_frac", "color_frac"}:
            x_min, x_max = 0.0, 1.0
        else:
            x_min, x_max = 0.0, 255.0
        bins = np.linspace(x_min, x_max, 46)
        x_label = "Fraction of pixels" if metric.endswith("_frac") else "Grayscale intensity (0-255)"

    def x_pixel(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * (right - left)

    max_density = 0.0
    histograms: dict[str, np.ndarray] = {}
    for split in SPLITS:
        counts, _ = np.histogram(plotted[split], bins=bins)
        proportions = counts / len(values[split])
        histograms[split] = proportions
        max_density = max(max_density, float(proportions.max()))
    y_max = max_density * 1.12 if max_density else 1.0

    def y_pixel(value: float) -> float:
        return bottom - value / y_max * (bottom - top)

    for tick in np.linspace(0, y_max, 6):
        y = y_pixel(float(tick))
        draw.line((left, y, right, y), fill=(226, 232, 239), width=2)
        draw.text((left - 105, y - 14), f"{tick:.2f}", fill=(82, 97, 116), font=small_font)

    for split in SPLITS:
        proportions = histograms[split]
        centers = (bins[:-1] + bins[1:]) / 2
        points = [
            (x_pixel(float(x)), y_pixel(float(y)))
            for x, y in zip(centers, proportions)
        ]
        draw.line(points, fill=COLORS[split], width=5, joint="curve")

    draw.line((left, top, left, bottom), fill=(58, 72, 89), width=3)
    draw.line((left, bottom, right, bottom), fill=(58, 72, 89), width=3)

    if log_axis:
        powers = range(math.floor(x_min), math.ceil(x_max) + 1)
        for power in powers:
            value = 10.0**power
            x = x_pixel(float(power))
            if left <= x <= right:
                draw.line((x, bottom, x, bottom + 8), fill=(58, 72, 89), width=2)
                draw.text((x - 30, bottom + 14), f"{value:g}", fill=(82, 97, 116), font=small_font)
    else:
        ticks = [0, 0.25, 0.5, 0.75, 1] if metric.endswith("_frac") else [0, 50, 100, 150, 200, 255]
        for tick in ticks:
            x = x_pixel(float(tick))
            draw.line((x, bottom, x, bottom + 8), fill=(58, 72, 89), width=2)
            label = f"{tick:.2f}" if metric.endswith("_frac") else str(tick)
            draw.text((x - 25, bottom + 14), label, fill=(82, 97, 116), font=small_font)

    draw.text((left, bottom + 58), x_label, fill=(24, 39, 57), font=body_font)
    y_label = Image.new("RGBA", (360, 42), (255, 255, 255, 0))
    ImageDraw.Draw(y_label).text(
        (0, 0), "Share of images per bin", fill=(24, 39, 57), font=body_font
    )
    y_label = y_label.rotate(90, expand=True)
    image.paste(y_label, (12, (top + bottom - y_label.height) // 2), y_label)

    legend_y = 150
    for index, split in enumerate(SPLITS):
        x = right - 370 + index * 190
        draw.line((x, legend_y, x + 48, legend_y), fill=COLORS[split], width=6)
        draw.text((x + 60, legend_y - 17), f"{split.title()} (n={len(values[split]):,})", fill=(24, 39, 57), font=body_font)

    image.save(out_path)


def main() -> None:
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"TN5000 archive not found: {ARCHIVE}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ARCHIVE) as archive:
        members = archive.namelist()
        images = {
            PurePosixPath(name).stem.casefold(): name
            for name in members
            if PurePosixPath(name).suffix.casefold() in {".jpg", ".jpeg", ".png", ".bmp"}
        }
        split_ids: dict[str, list[str]] = {}
        for split in SPLITS:
            split_file = next(
                (name for name in members if name.casefold().endswith(f"imagesets/main/{split}.txt")),
                None,
            )
            if split_file is None:
                raise RuntimeError(f"Official {split} split list not found in TN5000 archive")
            ids = [line.strip() for line in archive.read(split_file).decode("utf-8").splitlines() if line.strip()]
            if len(ids) != len(set(ids)):
                raise RuntimeError(f"Duplicate IDs in official {split} split list")
            split_ids[split] = ids

        overlap = set(split_ids["train"]) & set(split_ids["test"])
        if overlap:
            raise RuntimeError(f"TN5000 train/test split overlap: {sorted(overlap)[:5]}")

        rows: list[dict[str, str | float]] = []
        values = {split: {metric: [] for metric in METRICS} for split in SPLITS}
        for split in SPLITS:
            for sample_id in split_ids[split]:
                member = images.get(sample_id.casefold())
                if member is None:
                    raise RuntimeError(f"Image for TN5000 ID {sample_id} not found in archive")
                metrics = image_metrics(archive.read(member))
                row: dict[str, str | float] = {"sample_id": sample_id, "split": split}
                row.update(metrics)
                rows.append(row)
                for metric in METRICS:
                    values[split][metric].append(metrics[metric])

    with (OUTPUT_DIR / "tn5000_image_quality_metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["sample_id", "split", *METRICS])
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for split in SPLITS:
        for metric in METRICS:
            data = np.asarray(values[split][metric], dtype=np.float64)
            summary_rows.append(
                {
                    "split": split,
                    "metric": metric,
                    "n": len(data),
                    "mean": float(data.mean()),
                    "std": float(data.std()),
                    "min": float(data.min()),
                    "q25": float(np.quantile(data, 0.25)),
                    "median": float(np.median(data)),
                    "q75": float(np.quantile(data, 0.75)),
                    "max": float(data.max()),
                }
            )
    with (OUTPUT_DIR / "tn5000_image_quality_summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    for metric in METRICS:
        arrays = {
            split: np.asarray(values[split][metric], dtype=np.float64)
            for split in SPLITS
        }
        _plot_distribution(metric, arrays, OUTPUT_DIR / f"{metric}_distribution.png")

    print(f"Processed train={len(split_ids['train'])}, test={len(split_ids['test'])} images")
    print(f"Saved 6 charts, per-image metrics, and summary to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
