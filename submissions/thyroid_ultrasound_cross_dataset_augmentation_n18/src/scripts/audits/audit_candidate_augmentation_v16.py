"""Repeat the v1.5 candidate with fresh seeds on the same ThyroidXL partition.

This is a model-free QC audit. It reads the source archive and manifest, writes
CSV summaries, and never extracts or modifies source images. The fresh seeds
assess draw-to-draw variability; they are not independent data validation.
Dependencies: NumPy and Pillow.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data" / "thyroidxl.zip"
MANIFEST = ROOT / "outputs" / "extracted" / "thyroidxl_manifest_split.csv"
OUT_DIR = ROOT / "outputs" / "extracted"
DETAIL_PATH = OUT_DIR / "thyroidxl_candidate_augmentation_v16_qc_detail.csv"
SUMMARY_PATH = OUT_DIR / "thyroidxl_candidate_augmentation_v16_qc_summary.csv"

SEEDS = (47, 48, 49, 50, 51)
CONDITIONS = ("000", "100", "010", "001", "110", "101", "011", "111")
FEATURES = ("crop_mean", "crop_std", "crop_p95_p05")
CONTRAST_RANGE = (0.9925, 1.0075)
BRIGHTNESS_RANGE = (-2.0, 2.0)
NOISE_SIGMA = 0.005


def keyed_rng(seed: int, sample_id: str, operation: str) -> np.random.Generator:
    token = f"{seed}|{sample_id}|{operation}".encode("utf-8")
    value = int.from_bytes(hashlib.sha256(token).digest()[:8], "little")
    return np.random.default_rng(value)


def reflect101(indices: np.ndarray, length: int) -> np.ndarray:
    if length <= 1:
        return np.zeros_like(indices)
    period = 2 * length - 2
    folded = np.mod(indices, period)
    return np.where(folded < length, folded, period - folded)


def rotate_bilinear_reflect101(
    image: np.ndarray, valid: np.ndarray, angle_degrees: float
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate around the crop center with bilinear reflect101 image borders."""
    height, width = image.shape
    radians = math.radians(angle_degrees)
    alpha = math.cos(radians)
    beta = math.sin(radians)
    center_x = (width - 1) / 2.0
    center_y = (height - 1) / 2.0

    dest_y, dest_x = np.indices((height, width), dtype=np.float32)
    source_x = alpha * (dest_x - center_x) - beta * (dest_y - center_y) + center_x
    source_y = beta * (dest_x - center_x) + alpha * (dest_y - center_y) + center_y

    x0 = np.floor(source_x).astype(np.int32)
    y0 = np.floor(source_y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    dx = source_x - x0
    dy = source_y - y0

    xa0 = reflect101(x0, width)
    xa1 = reflect101(x1, width)
    ya0 = reflect101(y0, height)
    ya1 = reflect101(y1, height)

    top = image[ya0, xa0] * (1.0 - dx) + image[ya0, xa1] * dx
    bottom = image[ya1, xa0] * (1.0 - dx) + image[ya1, xa1] * dx
    rotated = top * (1.0 - dy) + bottom * dy

    # Nearest-neighbor mask with constant-zero border, matching the protocol.
    nearest_x = np.floor(source_x + 0.5).astype(np.int32)
    nearest_y = np.floor(source_y + 0.5).astype(np.int32)
    inside = (
        (nearest_x >= 0)
        & (nearest_x < width)
        & (nearest_y >= 0)
        & (nearest_y < height)
    )
    rotated_valid = inside & valid[
        np.clip(nearest_y, 0, height - 1), np.clip(nearest_x, 0, width - 1)
    ]
    return rotated.astype(np.float32), rotated_valid


def luminance_crop(image_bytes: bytes, label_text: str) -> tuple[np.ndarray, int]:
    with Image.open(io.BytesIO(image_bytes)) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32)
    height, width = rgb.shape[:2]

    rows = [line.split() for line in label_text.splitlines() if line.strip()]
    if len(rows) != 1 or len(rows[0]) < 5:
        raise ValueError(f"Expected one YOLO box, found {len(rows)}")
    class_id = int(rows[0][0])
    center_x, center_y, box_w, box_h = map(float, rows[0][1:5])
    if not all(math.isfinite(v) for v in (center_x, center_y, box_w, box_h)):
        raise ValueError("Nonfinite YOLO coordinates")
    if box_w <= 0 or box_h <= 0:
        raise ValueError("Nonpositive YOLO box area")

    left = (center_x - box_w / 2.0) * width
    right = (center_x + box_w / 2.0) * width
    top = (center_y - box_h / 2.0) * height
    bottom = (center_y + box_h / 2.0) * height
    x0 = math.floor(left)
    x1 = math.ceil(right)
    y0 = math.floor(top)
    y1 = math.ceil(bottom)
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 <= x0 or y1 <= y0:
        raise ValueError("YOLO box is outside image bounds or empty")

    pad_x = 0.15 * (x1 - x0)
    pad_y = 0.15 * (y1 - y0)
    crop_x0 = max(0, math.floor(x0 - pad_x))
    crop_x1 = min(width, math.ceil(x1 + pad_x))
    crop_y0 = max(0, math.floor(y0 - pad_y))
    crop_y1 = min(height, math.ceil(y1 + pad_y))

    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    crop = np.rint(gray[crop_y0:crop_y1, crop_x0:crop_x1]).astype(np.float32)
    return crop, class_id


def feature_values(image: np.ndarray, valid: np.ndarray) -> tuple[float, float, float]:
    values = image[valid].astype(np.float32)
    if values.size == 0:
        raise ValueError("Empty valid-pixel mask after geometry")
    p05, p95 = np.percentile(values, [5, 95])
    return float(values.mean()), float(values.std()), float(p95 - p05)


def sat_ratio(image: np.ndarray, valid: np.ndarray) -> float:
    values = np.rint(np.clip(image[valid], 0, 255)).astype(np.uint8)
    return float(np.mean((values == 0) | (values == 255)))


def pooled_sd(class0: np.ndarray, class1: np.ndarray) -> float:
    if class0.size + class1.size <= 2:
        return float("nan")
    numerator = (class0.size - 1) * class0.var(ddof=1) + (class1.size - 1) * class1.var(ddof=1)
    return float(math.sqrt(numerator / (class0.size + class1.size - 2)))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["partition"] == "train"]
    if not rows:
        raise RuntimeError("No rows found for partition=train")

    patient_ids = [row["patient_id"] for row in rows]
    labels = np.asarray([int(row["label_id"]) for row in rows], dtype=np.int8)
    patient_indices: dict[str, list[int]] = defaultdict(list)
    patient_label: dict[str, int] = {}
    for index, row in enumerate(rows):
        patient_indices[row["patient_id"]].append(index)
        label_id = int(row["label_id"])
        if row["patient_id"] in patient_label and patient_label[row["patient_id"]] != label_id:
            raise ValueError(f"Patient has inconsistent labels: {row['patient_id']}")
        patient_label[row["patient_id"]] = label_id

    n_samples = len(rows)
    original_features = np.empty((n_samples, len(FEATURES)), dtype=np.float64)
    class_counts = {0: int(np.sum(labels == 0)), 1: int(np.sum(labels == 1))}
    patient_ids_sorted = sorted(patient_indices)
    patient_rows = [np.asarray(patient_indices[p_id], dtype=np.int32) for p_id in patient_ids_sorted]
    patient_classes = np.asarray([patient_label[p_id] for p_id in patient_ids_sorted], dtype=np.int8)
    metric_arrays = {
        (seed, condition): {
            "aug_features": np.empty((n_samples, len(FEATURES)), dtype=np.float32),
            "oob": np.zeros(n_samples, dtype=np.float32),
            "delta_sat": np.zeros(n_samples, dtype=np.float32),
        }
        for seed in SEEDS
        for condition in CONDITIONS
    }

    summary_rows: list[dict[str, object]] = []
    with zipfile.ZipFile(ARCHIVE, "r") as archive, DETAIL_PATH.open(
        "w", encoding="utf-8", newline=""
    ) as detail_handle:
        detail_fields = [
            "sample_id", "patient_id", "label_id", "seed", "condition",
            "angle_deg", "contrast", "brightness", "sigma", "valid_pixels",
            "oob_ratio", "delta_sat_ratio", "orig_crop_mean", "aug_crop_mean",
            "orig_crop_std", "aug_crop_std", "orig_crop_p95_p05", "aug_crop_p95_p05",
        ]
        detail_writer = csv.DictWriter(detail_handle, fieldnames=detail_fields)
        detail_writer.writeheader()

        for index, row in enumerate(rows):
            source_split = "train" if "/train/" in row["image_path"].replace("\\", "/") else "test"
            sample_id = row["sample_id"]
            image_name = f"ThyroidXL/{source_split}/images/{sample_id}.png"
            label_name = f"ThyroidXL/{source_split}/labels/{sample_id}.txt"
            crop, label_id = luminance_crop(archive.read(image_name), archive.read(label_name).decode("utf-8"))
            if label_id != int(row["label_id"]):
                raise ValueError(f"YOLO/manifest class mismatch for {sample_id}")
            valid0 = np.ones(crop.shape, dtype=bool)
            original_features[index] = feature_values(crop, valid0)

            for seed in SEEDS:
                angle_rng = keyed_rng(seed, sample_id, "geometry_angle")
                contrast_rng = keyed_rng(seed, sample_id, "intensity_contrast")
                brightness_rng = keyed_rng(seed, sample_id, "intensity_brightness")
                noise_rng = keyed_rng(seed, sample_id, "speckle")

                # QC activates operations conditional on application (p=1 here);
                # training itself retains the protocol probabilities p=0.5.
                flipped = np.fliplr(crop).copy()
                angle = float(angle_rng.uniform(-8.0, 8.0))
                geometric, geometric_valid = rotate_bilinear_reflect101(
                    flipped, np.ones(flipped.shape, dtype=bool), angle
                )
                contrast = float(contrast_rng.uniform(*CONTRAST_RANGE))
                brightness = float(brightness_rng.uniform(*BRIGHTNESS_RANGE))
                noise = noise_rng.normal(0.0, NOISE_SIGMA, size=crop.shape).astype(np.float32)

                for condition in CONDITIONS:
                    use_geometry, use_intensity, use_speckle = (bit == "1" for bit in condition)
                    base = geometric if use_geometry else crop
                    valid = geometric_valid if use_geometry else valid0
                    pre_photo_sat = sat_ratio(base, valid)
                    transformed = base.astype(np.float32, copy=True)
                    if use_intensity:
                        transformed = (transformed - 127.5) * contrast + 127.5 + brightness
                    if use_speckle:
                        transformed[valid] = transformed[valid] * (1.0 + noise[valid])

                    raw = transformed[valid]
                    oob_ratio = float(np.mean((raw < 0.0) | (raw > 255.0)))
                    clipped = np.rint(np.clip(transformed, 0.0, 255.0)).astype(np.uint8)
                    post_sat = sat_ratio(clipped, valid)
                    delta_sat = post_sat - pre_photo_sat
                    augmented_features = np.asarray(feature_values(clipped, valid), dtype=np.float64)
                    metric = metric_arrays[(seed, condition)]
                    metric["aug_features"][index] = augmented_features
                    metric["oob"][index] = oob_ratio
                    metric["delta_sat"][index] = delta_sat
                    orig_features = original_features[index]
                    detail_writer.writerow({
                        "sample_id": sample_id,
                        "patient_id": patient_ids[index],
                        "label_id": int(labels[index]),
                        "seed": seed,
                        "condition": condition,
                        "angle_deg": f"{angle:.6f}" if condition[0] == "1" else "",
                        "contrast": f"{contrast:.6f}" if condition[1] == "1" else "",
                        "brightness": f"{brightness:.6f}" if condition[1] == "1" else "",
                        "sigma": f"{NOISE_SIGMA:.4f}" if condition[2] == "1" else "",
                        "valid_pixels": int(np.count_nonzero(valid)),
                        "oob_ratio": f"{oob_ratio:.8f}",
                        "delta_sat_ratio": f"{delta_sat:.8f}",
                        "orig_crop_mean": f"{orig_features[0]:.6f}",
                        "aug_crop_mean": f"{augmented_features[0]:.6f}",
                        "orig_crop_std": f"{orig_features[1]:.6f}",
                        "aug_crop_std": f"{augmented_features[1]:.6f}",
                        "orig_crop_p95_p05": f"{orig_features[2]:.6f}",
                        "aug_crop_p95_p05": f"{augmented_features[2]:.6f}",
                    })

            if (index + 1) % 500 == 0:
                print(f"Processed {index + 1}/{n_samples} training crops", flush=True)

        # Per-image detail rows and compact numeric arrays are both retained.

    for seed in SEEDS:
        for condition in CONDITIONS:
            metric = metric_arrays[(seed, condition)]
            oob = metric["oob"]
            delta_sat = metric["delta_sat"]
            aug_values = metric["aug_features"]
            patient_orig = np.asarray(
                [np.median(original_features[indexes], axis=0) for indexes in patient_rows],
                dtype=np.float64,
            )
            patient_aug = np.asarray(
                [np.median(aug_values[indexes], axis=0) for indexes in patient_rows],
                dtype=np.float64,
            )
            patient_shift = np.abs(patient_aug - patient_orig)

            for f_index, feature in enumerate(FEATURES):
                original0 = patient_orig[patient_classes == 0, f_index]
                original1 = patient_orig[patient_classes == 1, f_index]
                original_signed_gap = float(np.median(original0) - np.median(original1))
                augmented0 = patient_aug[patient_classes == 0, f_index]
                augmented1 = patient_aug[patient_classes == 1, f_index]
                augmented_signed_gap = float(np.median(augmented0) - np.median(augmented1))
                gap = abs(original_signed_gap)
                gap_drift = abs(augmented_signed_gap - original_signed_gap)
                sd = pooled_sd(original0, original1)
                median_shift = float(np.median(patient_shift[:, f_index]))
                if math.isfinite(sd) and sd > 0 and gap < 0.10 * sd:
                    gate_value = gap_drift / sd
                    gate_name = "standardized_gap_drift"
                    class_gate_pass = gate_value < 0.15
                elif gap > 0:
                    gate_value = gap_drift / gap
                    gate_name = "relative_gap_drift"
                    class_gate_pass = gate_value < 0.20
                else:
                    gate_value = float("nan")
                    gate_name = "undefined"
                    class_gate_pass = False

                p95_oob = float(np.percentile(oob, 95))
                frac_oob_gt_2pct = float(np.mean(oob > 0.02))
                p95_abs_delta_sat = float(np.percentile(np.abs(delta_sat), 95))
                frac_delta_sat_gt_2pp = float(np.mean(np.abs(delta_sat) > 0.02))
                summary_rows.append({
                    "seed": seed,
                    "condition": condition,
                    "feature": feature,
                    "sample_count": n_samples,
                    "patient_count": len(patient_ids_sorted),
                    "class0_patients": int(np.sum(patient_classes == 0)),
                    "class1_patients": int(np.sum(patient_classes == 1)),
                    "P95_OOB_ratio": p95_oob,
                    "fraction_OOB_gt_2pct": frac_oob_gt_2pct,
                    "P95_abs_Delta_Sat_ratio": p95_abs_delta_sat,
                    "fraction_abs_Delta_Sat_gt_2pp": frac_delta_sat_gt_2pp,
                    "class_gap": gap,
                    "original_signed_class_gap": original_signed_gap,
                    "augmented_signed_class_gap": augmented_signed_gap,
                    "absolute_class_gap_change": gap_drift,
                    "pooled_SD": sd,
                    "median_patient_shift": median_shift,
                    "class_gate_name": gate_name,
                    "class_gate_value": gate_value,
                    "OOB_gate_pass": p95_oob < 0.01 and frac_oob_gt_2pct <= 0.05,
                    "saturation_gate_pass": p95_abs_delta_sat < 0.01 and frac_delta_sat_gt_2pp <= 0.05,
                    "class_gap_gate_pass": class_gate_pass,
                })

    with SUMMARY_PATH.open("w", encoding="utf-8", newline="") as handle:
        fields = list(summary_rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Training images: {n_samples}")
    print(f"Training patients: {len(patient_indices)}")
    print(f"Manifest class counts: benign={class_counts[0]}, malignant={class_counts[1]}")
    print(f"Fresh-seed repeatability audit: seeds={SEEDS}, contrast={CONTRAST_RANGE}, brightness={BRIGHTNESS_RANGE}, sigma={NOISE_SIGMA}")
    print(f"Detail: {DETAIL_PATH}")
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
