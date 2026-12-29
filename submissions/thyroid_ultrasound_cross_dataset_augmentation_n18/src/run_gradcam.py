from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np
import torch
import torch.nn.functional as torch_functional
from torch.utils.data import DataLoader, Subset
from PIL import Image, ImageDraw


ROOT = Path(os.environ.get("THYROIDXL_ROOT", Path(__file__).resolve().parent))
OUTPUT_ROOT = ROOT / "outputs" / "gradcam_20261212"
TARGETS = (
    ("p_base", "C0_none", 42, 8),
    ("p_base", "C7_all", 3, 15),
    ("p_square", "C0_none", 123, 6),
    ("p_square", "C7_all", 42, 5),
    ("p_square_hp20", "C0_none", 42, 6),
    ("p_square_hp20", "C7_all", 4, 3),
    ("p_percentile", "C0_none", 7, 42),
    ("p_percentile", "C7_all", 9, 46),
    ("p_nyul", "C0_none", 13, 39),
    ("p_nyul", "C7_all", 13, 39),
)
DATASETS = ("thyroidxl_test", "tn5000_primary")
PREDICTION_KEYS = {
    "thyroidxl_test": "internal_test_predictions_path",
    "tn5000_primary": "external_tn5000_primary_predictions_path",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Refusing to write a headerless CSV: {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def project_path(value: str | Path) -> Path:
    path = Path(str(value).replace("\\", os.sep).replace("/", os.sep))
    return path if path.is_absolute() else ROOT / path


def find_run(profile: str, condition: str, seed: int) -> tuple[Path, dict]:
    matches = []
    for summary_path in (ROOT / "outputs" / "models").rglob("summary_metrics.json"):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        hyperparameters = summary.get("hyperparameters", {})
        if (
            hyperparameters.get("preprocess_profile") == profile
            and summary.get("condition") == condition
            and int(summary.get("seed", -1)) == seed
        ):
            matches.append((summary_path, summary))
    if len(matches) != 1:
        raise ValueError(
            f"Expected one summary for {(profile, condition, seed)}, found {len(matches)}"
        )
    return matches[0]


def verify_hash(actual: bytes, expected: str, description: str) -> None:
    raw_hash = hashlib.sha256(actual).hexdigest()
    crlf_hash = hashlib.sha256(
        actual.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    ).hexdigest()
    if expected not in (raw_hash, crlf_hash):
        raise ValueError(
            f"SHA256 mismatch for {description}: expected {expected}, "
            f"got raw={raw_hash}, CRLF-normalized={crlf_hash}"
        )


def verify_run_sources(summary: dict, source_root: Path) -> None:
    for source_path, expected in summary["code_sha256"].items():
        relative = source_path.replace("\\", "/").split("thyroidxl_research/", 1)[-1]
        candidate = source_root.joinpath(*relative.split("/"))
        if not candidate.is_file():
            raise FileNotFoundError(f"Source file missing from snapshot: {candidate}")
        verify_hash(candidate.read_bytes(), expected, relative)
    for input_path, expected in summary.get("input_sha256", {}).items():
        candidate = project_path(input_path)
        if not candidate.is_file():
            raise FileNotFoundError(f"Input artifact missing: {candidate}")
        verify_hash(candidate.read_bytes(), expected, str(candidate))


def load_local_modules(source_root: Path):
    source_root = source_root.resolve()
    if not (source_root / "scripts").is_dir():
        raise FileNotFoundError(f"Source snapshot lacks scripts/: {source_root}")
    sys.path.insert(0, str(source_root))
    from scripts.data_loading.dataset import TN5000Dataset, ThyroidXLDataset
    from scripts.modeling.model import ThyroidResNet18
    from scripts.preprocessing.preprocess import UnifiedThyroidPreprocessor
    from scripts.training.experiment_config import PREPROCESS_PROFILES
    from scripts.training.train import run_evaluation_epoch

    return (
        TN5000Dataset,
        ThyroidXLDataset,
        ThyroidResNet18,
        UnifiedThyroidPreprocessor,
        PREPROCESS_PROFILES,
        run_evaluation_epoch,
    )


def make_preprocessor(profile: str, preprocessor_class, profiles: dict):
    options = dict(profiles[profile])
    if profile == "p_nyul":
        landmarks_path = ROOT / "outputs" / "preprocessing" / "nyul_landmarks_seed11_15.json"
        options["nyul_landmarks"] = json.loads(
            landmarks_path.read_text(encoding="utf-8")
        )["landmarks"]
    return preprocessor_class(**options)


def make_dataset(name: str, preprocessor, thyroid_class, tn_class):
    manifest = ROOT / "outputs" / "extracted"
    if name == "thyroidxl_test":
        return thyroid_class(
            manifest_path=str(manifest / "thyroidxl_canonical_manifest.csv"),
            workspace_dir=str(ROOT),
            split="test",
            augmentor=None,
            preprocessor=preprocessor,
            cache_crops=False,
        )
    return tn_class(
        manifest_path=str(manifest / "tn5000_canonical_manifest.csv"),
        zip_path=str(ROOT / "data" / "TN5000_forReview.zip"),
        split="test",
        primary_only=True,
        preprocessor=preprocessor,
        cache_crops=False,
    )


def load_raw_image(name: str, row: dict, dataset, preprocessor):
    if name == "thyroidxl_test":
        return preprocessor.load_thyroidxl_image(
            row["rel_image_path"], str(ROOT)
        )
    return preprocessor.load_tn5000_image(
        dataset.zip_ref, row["rel_image_zip_path"]
    )


def get_test_rows(name: str) -> list[dict[str, str]]:
    manifest = ROOT / "outputs" / "extracted"
    if name == "thyroidxl_test":
        return [
            row
            for row in read_csv(manifest / "thyroidxl_canonical_manifest.csv")
            if row["derived_partition"] == "test"
        ]
    return [
        row
        for row in read_csv(manifest / "tn5000_canonical_manifest.csv")
        if row["partition"] == "test" and int(row["primary_eval"]) == 1
    ]


def validate_dataset_mapping(
    name: str, dataset, summary: dict
) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    expected_manifest = get_test_rows(name)
    dataset_ids = [str(row["sample_id"]) for row in dataset.samples]
    manifest_ids = [row["sample_id"] for row in expected_manifest]
    if dataset_ids != manifest_ids:
        raise ValueError(f"{name}: dataset sample order differs from canonical manifest")

    prediction_path = project_path(summary[PREDICTION_KEYS[name]])
    prediction_rows = read_csv(prediction_path)
    prediction_ids = [row["sample_id"] for row in prediction_rows]
    if prediction_ids != dataset_ids:
        raise ValueError(f"{name}: saved prediction IDs/order differ from dataset")
    expected_by_id = {row["sample_id"]: row for row in expected_manifest}
    for row in prediction_rows:
        canonical = expected_by_id[row["sample_id"]]
        if int(float(row["label"])) != int(float(canonical["label"])):
            raise ValueError(f"{name}: label mismatch for {row['sample_id']}")
    return prediction_rows, expected_by_id


def prepare_sample(
    name: str,
    dataset,
    index: int,
    preprocessor,
    item: dict,
) -> tuple[Image.Image, tuple[int, int, int, int], tuple[int, int, int, int], np.ndarray]:
    row = dataset.samples[index]
    raw = load_raw_image(name, row, dataset, preprocessor)
    box = tuple(
        int(row[key]) for key in ("box_x0", "box_x1", "box_y0", "box_y1")
    )
    crop, crop_bounds = preprocessor.crop_with_context(raw, *box)
    crop = preprocessor.harmonize_color_space(crop)
    crop = preprocessor.standardize_intensity(crop)
    canvas, padding = preprocessor.resize_and_pad(crop)
    processed = preprocessor.normalize(canvas)
    dataset_tensor = np.asarray(item["image"], dtype=np.float32)
    if processed.shape != dataset_tensor.shape or not np.allclose(
        processed, dataset_tensor, rtol=0.0, atol=1e-6
    ):
        raise ValueError(f"Manual preprocessing differs from dataset for {row['sample_id']}")
    return raw, crop_bounds, padding, processed


def make_gradcam(model, inputs: torch.Tensor, target_layer) -> tuple[np.ndarray, np.ndarray]:
    captured: dict[str, torch.Tensor] = {}

    def save_activation(_module, _inputs, output):
        captured["activation"] = output

    handle = target_layer.register_forward_hook(save_activation)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(inputs).reshape(-1)
            activation = captured["activation"]
            gradients = torch.autograd.grad(logits.sum(), activation)[0]
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cams = torch.relu((weights * activation).sum(dim=1, keepdim=True))
            cams = torch_functional.interpolate(
                cams, size=(224, 224), mode="bilinear", align_corners=False
            )[:, 0]
        maximum = cams.flatten(1).amax(dim=1).view(-1, 1, 1)
        cams = torch.where(maximum > 0, cams / maximum.clamp_min(1e-12), cams)
        return (
            cams.detach().cpu().numpy().astype(np.float32),
            torch.sigmoid(logits.detach()).cpu().numpy().astype(np.float64),
        )
    finally:
        handle.remove()


def jet_rgb(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * values - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * values - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * values - 1.0), 0.0, 1.0)
    return np.rint(np.stack((red, green, blue), axis=-1) * 255).astype(np.uint8)


def map_cam_to_crop(
    cam: np.ndarray,
    crop_size: tuple[int, int],
    padding: tuple[int, int, int, int],
) -> np.ndarray:
    pad_left, pad_top, pad_right, pad_bottom = padding
    height, width = cam.shape
    right = width - pad_right if pad_right else width
    bottom = height - pad_bottom if pad_bottom else height
    content = cam[pad_top:bottom, pad_left:right]
    if content.size == 0:
        raise ValueError("Grad-CAM valid content is empty after removing letterbox padding")
    crop_width, crop_height = crop_size
    cam_image = Image.fromarray(content.astype(np.float32), mode="F")
    mapped = cam_image.resize(
        (crop_width, crop_height), resample=Image.Resampling.BILINEAR
    )
    return np.asarray(mapped, dtype=np.float32)


def render_overlay(
    raw: Image.Image,
    cam_crop: np.ndarray,
    crop_bounds: tuple[int, int, int, int],
    box: tuple[int, int, int, int],
    output_path: Path,
) -> None:
    crop_x0, crop_x1, crop_y0, crop_y1 = crop_bounds
    full = np.asarray(raw.convert("RGB"), dtype=np.float32).copy()
    crop_rgb = full[crop_y0:crop_y1, crop_x0:crop_x1]
    if crop_rgb.shape[:2] != cam_crop.shape:
        raise ValueError("Mapped heatmap and source crop dimensions disagree")
    heat_rgb = jet_rgb(cam_crop).astype(np.float32)
    alpha = (0.45 * np.clip(cam_crop, 0.0, 1.0))[..., None]
    full[crop_y0:crop_y1, crop_x0:crop_x1] = (
        crop_rgb * (1.0 - alpha) + heat_rgb * alpha
    )
    output = Image.fromarray(np.clip(np.rint(full), 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(output)
    x0, x1, y0, y1 = box
    line_width = max(2, round(min(output.size) / 400))
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=(0, 255, 0), width=line_width)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.save(output_path, format="JPEG", quality=92, optimize=True)


def safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


def run_one(
    profile: str,
    condition: str,
    seed: int,
    expected_epoch: int,
    source_root: Path,
    batch_size: int,
) -> None:
    (
        TN5000Dataset,
        ThyroidXLDataset,
        ThyroidResNet18,
        UnifiedThyroidPreprocessor,
        PREPROCESS_PROFILES,
        run_evaluation_epoch,
    ) = load_local_modules(source_root)
    summary_path, summary = find_run(profile, condition, seed)
    if int(summary["best_epoch"]) != expected_epoch:
        raise ValueError(f"Unexpected best epoch for {profile}/{condition}/{seed}")
    verify_run_sources(summary, source_root)

    checkpoint_path = project_path(summary["checkpoint_path"])
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if checkpoint_sha != summary["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint SHA mismatch: {checkpoint_path}")
    manifest_path = ROOT / "outputs" / "extracted" / "thyroidxl_canonical_manifest.csv"
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_sha != summary["manifest_hash"]:
        raise ValueError("Canonical ThyroidXL manifest SHA differs from run metadata")

    preprocessor = make_preprocessor(
        profile, UnifiedThyroidPreprocessor, PREPROCESS_PROFILES
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ThyroidResNet18(pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    target_layer = model.backbone.layer4[-1]
    threshold = float(summary["locked_threshold"])

    for dataset_name in DATASETS:
        dataset = make_dataset(
            dataset_name, preprocessor, ThyroidXLDataset, TN5000Dataset
        )
        try:
            reference_rows, canonical_by_id = validate_dataset_mapping(
                dataset_name, dataset, summary
            )
            reference_probabilities = np.asarray(
                [float(row["probability"]) for row in reference_rows],
                dtype=np.float64,
            )
            reference_labels = np.asarray(
                [int(float(row["label"])) for row in reference_rows],
                dtype=np.int64,
            )
            evaluation_loader = DataLoader(
                dataset,
                batch_size=int(summary["hyperparameters"]["batch_size"]),
                shuffle=False,
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
            )
            evaluated_labels, evaluated_probabilities, evaluated_ids = run_evaluation_epoch(
                model, evaluation_loader, device
            )
            if list(evaluated_ids) != [row["sample_id"] for row in reference_rows]:
                raise ValueError(f"{dataset_name}: official evaluator changed sample order")
            if not np.array_equal(
                np.asarray(evaluated_labels, dtype=np.int64), reference_labels
            ):
                raise ValueError(f"{dataset_name}: official evaluator labels mismatch")
            probability_differences = np.abs(
                np.asarray(evaluated_probabilities, dtype=np.float64)
                - reference_probabilities
            )
            max_probability_difference = float(np.max(probability_differences))
            if not np.allclose(
                evaluated_probabilities,
                reference_probabilities,
                rtol=1e-5,
                atol=1e-6,
            ):
                raise ValueError(
                    f"{dataset_name}: official evaluator probabilities differ from "
                    f"saved predictions; max_abs_diff={max_probability_difference:.8g}"
                )
            output_rows = []
            run_overlay_root = (
                OUTPUT_ROOT
                / "overlays"
                / dataset_name
                / profile
                / condition
                / f"seed_{seed}"
            )

            for start in range(0, len(dataset), batch_size):
                stop = min(start + batch_size, len(dataset))
                items = [dataset[index] for index in range(start, stop)]
                inputs = torch.as_tensor(
                    np.stack([np.asarray(item["image"], dtype=np.float32) for item in items]),
                    dtype=torch.float32,
                    device=device,
                )
                cams, _gradcam_probabilities = make_gradcam(
                    model, inputs, target_layer
                )

                for offset, item in enumerate(items):
                    index = start + offset
                    row = dataset.samples[index]
                    sample_id = str(row["sample_id"])
                    label = int(float(row["label"]))
                    if label != reference_labels[index]:
                        raise ValueError(f"Label mismatch for {sample_id}")
                    probability = float(evaluated_probabilities[index])
                    prediction = int(probability >= threshold)
                    correctness = "correct" if prediction == label else "incorrect"
                    label_group = "malignant" if label == 1 else "benign"
                    box = tuple(
                        int(row[key])
                        for key in ("box_x0", "box_x1", "box_y0", "box_y1")
                    )
                    raw, crop_bounds, padding, processed = prepare_sample(
                        dataset_name, dataset, index, preprocessor, item
                    )
                    if np.max(np.abs(processed - np.asarray(item["image"]))) > 1e-6:
                        raise ValueError(f"Input reproducibility check failed for {sample_id}")
                    crop_width = crop_bounds[1] - crop_bounds[0]
                    crop_height = crop_bounds[3] - crop_bounds[2]
                    cam_crop = map_cam_to_crop(
                        cams[offset], (crop_width, crop_height), padding
                    )
                    roi_x0 = box[0] - crop_bounds[0]
                    roi_x1 = box[1] - crop_bounds[0]
                    roi_y0 = box[2] - crop_bounds[2]
                    roi_y1 = box[3] - crop_bounds[2]
                    if not (
                        0 <= roi_x0 < roi_x1 <= crop_width
                        and 0 <= roi_y0 < roi_y1 <= crop_height
                    ):
                        raise ValueError(f"ROI is not contained in model crop: {sample_id}")
                    total_mass = float(cam_crop.sum(dtype=np.float64))
                    inside_mass = float(
                        cam_crop[roi_y0:roi_y1, roi_x0:roi_x1].sum(dtype=np.float64)
                    )
                    ratio = inside_mass / total_mass if total_mass > 0 else math.nan

                    relative_image = Path(
                        dataset_name,
                        profile,
                        condition,
                        f"seed_{seed}",
                        label_group,
                        correctness,
                        f"{safe_component(sample_id)}.jpg",
                    )
                    overlay_path = run_overlay_root / relative_image.relative_to(
                        Path(dataset_name, profile, condition, f"seed_{seed}")
                    )
                    render_overlay(raw, cam_crop, crop_bounds, box, overlay_path)

                    output_rows.append(
                        {
                            "dataset": dataset_name,
                            "preprocess": profile,
                            "augmentation": condition,
                            "seed": seed,
                            "sample_id": sample_id,
                            "label": label,
                            "label_group": label_group,
                            "prediction": prediction,
                            "probability": probability,
                            "locked_validation_threshold": threshold,
                            "correctness": correctness,
                            "ROI_attention_ratio": ratio,
                            "outside_ROI_attention_ratio": (
                                1.0 - ratio if math.isfinite(ratio) else math.nan
                            ),
                            "bbox_x0": box[0],
                            "bbox_x1": box[1],
                            "bbox_y0": box[2],
                            "bbox_y1": box[3],
                            "target_layer": "backbone.layer4[-1]",
                            "overlay_path": str(overlay_path.relative_to(OUTPUT_ROOT)),
                        }
                    )

            run_csv = (
                OUTPUT_ROOT
                / "runs"
                / dataset_name
                / profile
                / condition
                / f"seed_{seed}.csv"
            )
            write_csv(run_csv, output_rows)
            meta_path = run_csv.with_suffix(".json")
            meta_path.write_text(
                json.dumps(
                    {
                        "profile": profile,
                        "augmentation": condition,
                        "seed": seed,
                        "best_epoch": expected_epoch,
                        "checkpoint_path": str(checkpoint_path),
                        "checkpoint_sha256": checkpoint_sha,
                        "code_revision": summary.get("code_revision"),
                        "n": len(output_rows),
                        "dataset": dataset_name,
                        "locked_threshold_source": "validation summary",
                        "max_abs_probability_difference_vs_saved_csv": max_probability_difference,
                        "device": str(device),
                        "target_layer": "backbone.layer4[-1]",
                        "ROI_attention_formula": (
                            "sum(positive Grad-CAM in original ROI bbox) / "
                            "sum(positive Grad-CAM in context crop after removing letterbox padding)"
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"COMPLETED {dataset_name} {profile}/{condition}/seed_{seed}: "
                f"n={len(output_rows)} max_prob_diff={max_probability_difference:.3g}",
                flush=True,
            )
        finally:
            close = getattr(dataset, "close", None)
            if callable(close):
                close()
            elif getattr(dataset, "zip_ref", None) is not None:
                dataset.zip_ref.close()

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_smoke_one(
    profile: str,
    condition: str,
    seed: int,
    expected_epoch: int,
    source_root: Path,
) -> None:
    (
        TN5000Dataset,
        ThyroidXLDataset,
        ThyroidResNet18,
        UnifiedThyroidPreprocessor,
        PREPROCESS_PROFILES,
        run_evaluation_epoch,
    ) = load_local_modules(source_root)
    _summary_path, summary = find_run(profile, condition, seed)
    if int(summary["best_epoch"]) != expected_epoch:
        raise ValueError(f"Unexpected best epoch for {profile}/{condition}/{seed}")
    verify_run_sources(summary, source_root)
    preprocessor = make_preprocessor(
        profile, UnifiedThyroidPreprocessor, PREPROCESS_PROFILES
    )
    checkpoint_path = project_path(summary["checkpoint_path"])
    model = ThyroidResNet18(pretrained=False).eval()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    target_layer = model.backbone.layer4[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    for dataset_name in DATASETS:
        dataset = make_dataset(
            dataset_name, preprocessor, ThyroidXLDataset, TN5000Dataset
        )
        try:
            references, _canonical = validate_dataset_mapping(
                dataset_name, dataset, summary
            )
            evaluation_batch_size = int(summary["hyperparameters"]["batch_size"])
            evaluation_subset = Subset(
                dataset, range(min(evaluation_batch_size, len(dataset)))
            )
            evaluation_loader = DataLoader(
                evaluation_subset,
                batch_size=evaluation_batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=torch.cuda.is_available(),
            )
            evaluated_labels, evaluated_probabilities, evaluated_ids = run_evaluation_epoch(
                model, evaluation_loader, device
            )
            expected_rows = references[: len(evaluated_ids)]
            if list(evaluated_ids) != [row["sample_id"] for row in expected_rows]:
                raise ValueError(f"{dataset_name}: smoke evaluation sample order mismatch")
            expected_probabilities = np.asarray(
                [float(row["probability"]) for row in expected_rows],
                dtype=np.float64,
            )
            if not np.allclose(
                evaluated_probabilities,
                expected_probabilities,
                rtol=1e-5,
                atol=1e-6,
            ):
                raise ValueError(
                    f"Smoke evaluation differs from saved predictions for "
                    f"{profile}/{condition}/{seed} {dataset_name}"
                )
            item = dataset[0]
            raw, crop_bounds, padding, processed = prepare_sample(
                dataset_name, dataset, 0, preprocessor, item
            )
            inputs = torch.as_tensor(processed[None], dtype=torch.float32, device=device)
            cams, _gradcam_probabilities = make_gradcam(
                model, inputs, target_layer
            )
            expected_probability = float(expected_probabilities[0])
            difference = abs(float(evaluated_probabilities[0]) - expected_probability)
            crop_width = crop_bounds[1] - crop_bounds[0]
            crop_height = crop_bounds[3] - crop_bounds[2]
            mapped_cam = map_cam_to_crop(
                cams[0], (crop_width, crop_height), padding
            )
            if mapped_cam.shape != (crop_height, crop_width) or not np.isfinite(mapped_cam).all():
                raise ValueError(f"Invalid smoke CAM for {profile}/{condition}/{seed}")
            print(
                f"SMOKE_OK {profile}/{condition}/seed_{seed} {dataset_name} "
                f"p={evaluated_probabilities[0]:.6f} abs_diff={difference:.3g} "
                f"source={source_root}",
                flush=True,
            )
        finally:
            close = getattr(dataset, "close", None)
            if callable(close):
                close()
            elif getattr(dataset, "zip_ref", None) is not None:
                dataset.zip_ref.close()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def aggregate_results() -> None:
    run_csvs = sorted((OUTPUT_ROOT / "runs").rglob("seed_*.csv"))
    all_rows = []
    for path in run_csvs:
        all_rows.extend(read_csv(path))
    if len(all_rows) != len(TARGETS) * (2094 + 999):
        raise ValueError(f"Unexpected number of per-image rows: {len(all_rows)}")
    write_csv(OUTPUT_ROOT / "per_image_gradcam.csv", all_rows)

    groups: dict[tuple[str, str, str, int], list[dict[str, str]]] = defaultdict(list)
    for row in all_rows:
        groups[
            (row["dataset"], row["preprocess"], row["augmentation"], int(row["seed"]))
        ].append(row)
    summaries = []
    for (dataset, profile, condition, seed), rows in sorted(groups.items()):
        ratios = [
            float(row["ROI_attention_ratio"])
            for row in rows
            if row["ROI_attention_ratio"] not in ("nan", "NaN", "")
        ]
        summaries.append(
            {
                "dataset": dataset,
                "preprocess": profile,
                "augmentation": condition,
                "seed": seed,
                "n": len(rows),
                "n_valid_CAM": len(ratios),
                "mean_ROI_attention_ratio": fmean(ratios) if ratios else math.nan,
                "sd_ROI_attention_ratio": pstdev(ratios) if len(ratios) > 1 else math.nan,
                "mean_outside_ROI_attention_ratio": (
                    1.0 - fmean(ratios) if ratios else math.nan
                ),
                "benign_n": sum(row["label_group"] == "benign" for row in rows),
                "malignant_n": sum(row["label_group"] == "malignant" for row in rows),
                "correct_n": sum(row["correctness"] == "correct" for row in rows),
                "incorrect_n": sum(row["correctness"] == "incorrect" for row in rows),
            }
        )
    write_csv(OUTPUT_ROOT / "summary_by_config_dataset.csv", summaries)

    summary_lookup = {
        (
            row["dataset"],
            row["preprocess"],
            row["augmentation"],
            int(row["seed"]),
        ): row
        for row in summaries
    }
    comparison = []
    for profile, condition, seed, _epoch in TARGETS:
        internal = summary_lookup[
            ("thyroidxl_test", profile, condition, seed)
        ]
        external = summary_lookup[
            ("tn5000_primary", profile, condition, seed)
        ]
        internal_mean = float(internal["mean_ROI_attention_ratio"])
        external_mean = float(external["mean_ROI_attention_ratio"])
        comparison.append(
            {
                "preprocess": profile,
                "augmentation": condition,
                "seed": seed,
                "thyroidxl_test_mean_ROI_attention_ratio": internal_mean,
                "tn5000_primary_mean_ROI_attention_ratio": external_mean,
                "TN5000_minus_ThyroidXL": external_mean - internal_mean,
            }
        )
    write_csv(OUTPUT_ROOT / "cross_dataset_comparison.csv", comparison)

    mapping_rows = []
    for dataset_name in DATASETS:
        for index, row in enumerate(get_test_rows(dataset_name)):
            mapping_rows.append(
                {
                    "dataset": dataset_name,
                    "sample_index": index,
                    "sample_id": row["sample_id"],
                    "label": int(float(row["label"])),
                }
            )
    write_csv(OUTPUT_ROOT / "sample_mapping.csv", mapping_rows)
    zero_cam_rows = [
        {
            "dataset": row["dataset"],
            "preprocess": row["preprocess"],
            "augmentation": row["augmentation"],
            "seed": row["seed"],
            "sample_id": row["sample_id"],
            "issue": "zero_CAM_mass_ratio_undefined",
        }
        for row in all_rows
        if row["ROI_attention_ratio"] in ("nan", "NaN", "")
    ]
    write_csv(
        OUTPUT_ROOT / "processing_issues.csv",
        zero_cam_rows
        or [
            {
                "dataset": "",
                "preprocess": "",
                "augmentation": "",
                "seed": "",
                "sample_id": "",
                "issue": "none",
            }
        ],
    )

    report = [
        "# Grad-CAM — 10 khóa checkpoint",
        "",
        "Tất cả kết quả là post-hoc; không train/fine-tune, không chọn checkpoint và không chỉnh tham số bằng test.",
        "Target là logit malignant duy nhất tại `backbone.layer4[-1]` của ResNet18; inference dùng `eval()`.",
        "Prediction/correctness dùng locked threshold trong summary, được chọn từ validation.",
        "Preprocessing đầu vào được gọi qua `ThyroidXLDataset`/`TN5000Dataset` và xác minh tensor tái tạo trùng với output dataset.",
        "ROI attention ratio = tổng CAM dương trong bbox gốc / tổng CAM dương trong context crop; letterbox padding bị loại khỏi mẫu số. Outside ROI = 1 − ratio trong crop, không bao gồm vùng ảnh gốc ngoài crop mà model không nhận.",
        "Heatmap được ánh xạ từ 224×224 về context crop rồi overlay trên ảnh gốc; bbox ROI vẽ màu xanh.",
        "C0/C7 không tạo khác biệt ở test vì augmentor chỉ áp dụng cho split train.",
        f"Grad-CAM có tổng mass bằng 0 (ratio không xác định): {len(zero_cam_rows)} ảnh; chi tiết trong `processing_issues.csv`.",
        "",
        "Files: `per_image_gradcam.csv`, `summary_by_config_dataset.csv`, `cross_dataset_comparison.csv`, `sample_mapping.csv`, `processing_issues.csv`.",
        "Ảnh nằm trong `overlays/<dataset>/<profile>/<augmentation>/seed_<seed>/<label>/<correctness>/`.",
    ]
    (OUTPUT_ROOT / "README.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(f"AGGREGATED rows={len(all_rows)} output={OUTPUT_ROOT}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--smoke-all", action="store_true")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--smoke-single", action="store_true")
    parser.add_argument("--profile")
    parser.add_argument("--condition")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--source-base", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    if args.smoke_single:
        required = (args.profile, args.condition, args.seed, args.epoch, args.source_root)
        if any(value is None for value in required):
            parser.error("--smoke-single requires profile, condition, seed, epoch, and source-root")
        run_smoke_one(
            args.profile,
            args.condition,
            args.seed,
            args.epoch,
            args.source_root,
        )
        return

    if args.single:
        required = (args.profile, args.condition, args.seed, args.epoch, args.source_root)
        if any(value is None for value in required):
            parser.error("--single requires profile, condition, seed, epoch, and source-root")
        run_one(
            args.profile,
            args.condition,
            args.seed,
            args.epoch,
            args.source_root,
            args.batch_size,
        )
        return

    if args.source_base is None or not (args.all or args.smoke_all):
        parser.error("--all or --smoke-all requires --source-base")
    source_for_profile = {
        "p_base": args.source_base / "p_base",
        "p_square": args.source_base / "square",
        "p_square_hp20": args.source_base / "square",
        "p_percentile": args.source_base / "percentile_nyul",
        "p_nyul": args.source_base / "percentile_nyul",
    }

    if args.smoke_all:
        for profile, condition, seed, epoch in TARGETS:
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--smoke-single",
                "--profile",
                profile,
                "--condition",
                condition,
                "--seed",
                str(seed),
                "--epoch",
                str(epoch),
                "--source-root",
                str(source_for_profile[profile]),
            ]
            subprocess.run(command, cwd=str(ROOT), check=True)
        print("ALL_SMOKE_CHECKS_PASSED", flush=True)
        return

    if not args.all:
        parser.error("Choose --all or --smoke-all")
    if OUTPUT_ROOT.exists():
        existing_outputs = [
            path
            for path in OUTPUT_ROOT.rglob("*")
            if path.is_file() and path.resolve() != Path(__file__).resolve()
        ]
        if existing_outputs:
            raise FileExistsError(
                f"Refusing to overwrite existing outputs in {OUTPUT_ROOT}: "
                f"{existing_outputs[0]}"
            )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    source_manifest = {
        "p_base": "97934ce633febde5314f955fae94ce13783f0ce7",
        "p_square_and_hp20": "e4de2aa0ffd0da9100f28d2e7f4f96be58e8da8c + metadata-hash-verified source files",
        "p_percentile_and_nyul": "295d74eeb46f017562506bdd097a45bc255a4013",
    }
    (OUTPUT_ROOT / "source_snapshot_mapping.json").write_text(
        json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8"
    )

    for profile, condition, seed, epoch in TARGETS:
        source_root = source_for_profile[profile]
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--single",
            "--profile",
            profile,
            "--condition",
            condition,
            "--seed",
            str(seed),
            "--epoch",
            str(epoch),
            "--source-root",
            str(source_root),
            "--batch-size",
            str(args.batch_size),
        ]
        print(f"START {profile}/{condition}/seed_{seed}", flush=True)
        subprocess.run(command, cwd=str(ROOT), check=True)
    aggregate_results()


if __name__ == "__main__":
    main()
