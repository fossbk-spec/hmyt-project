#!/usr/bin/env python3
"""Fit frozen Nyul landmarks using only ThyroidXL training-partition crops."""

import argparse
import csv
import json
from pathlib import Path
from typing import List

from PIL import Image

from scripts.preprocessing.preprocess import (
    NYUL_PERCENTILES,
    UnifiedThyroidPreprocessor,
)
from scripts.training.provenance import sha256_file


WORKSPACE = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = WORKSPACE / "outputs" / "extracted" / "thyroidxl_canonical_manifest.csv"
DEFAULT_OUTPUT = WORKSPACE / "outputs" / "preprocessing" / "nyul_landmarks.json"


def fit_landmarks(manifest_path: Path, workspace: Path) -> List[float]:
    preprocessor = UnifiedThyroidPreprocessor()
    with manifest_path.open("r", encoding="utf-8", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        required_fields = {"derived_partition", "rel_image_path", "box_x0", "box_x1", "box_y0", "box_y1"}
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(f"Manifest is missing required fields: {sorted(required_fields)}")

    def training_crops():
        with manifest_path.open("r", encoding="utf-8", newline="") as file_handle:
            for row in csv.DictReader(file_handle):
                if row["derived_partition"] != "train":
                    continue
                image_path = workspace / row["rel_image_path"]
                with Image.open(image_path) as image:
                    crop, _ = preprocessor.crop_with_context(
                        image,
                        int(row["box_x0"]),
                        int(row["box_x1"]),
                        int(row["box_y0"]),
                        int(row["box_y1"]),
                    )
                yield preprocessor.harmonize_color_space(crop)

    return list(preprocessor.fit_nyul_landmarks(training_crops()))


def training_sample_count(manifest_path: Path) -> int:
    with manifest_path.open("r", encoding="utf-8", newline="") as file_handle:
        return sum(
            1
            for row in csv.DictReader(file_handle)
            if row["derived_partition"] == "train"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.manifest.is_file():
        if args.manifest == DEFAULT_MANIFEST:
            from scripts.data_loading.build_canonical_manifests import ensure_thyroidxl_manifest

            ensure_thyroidxl_manifest()
        else:
            parser.error(f"ThyroidXL canonical manifest not found: {args.manifest}")

    landmarks = fit_landmarks(args.manifest, args.workspace)
    payload = {
        "landmarks": landmarks,
        "percentiles": list(NYUL_PERCENTILES),
        "fit_partition": "ThyroidXL train",
        "fit_sample_count": training_sample_count(args.manifest),
        "manifest_sha256": sha256_file(args.manifest),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, indent=2)
        file_handle.write("\n")
    print(f"Saved frozen Nyul landmarks to {args.output}")


if __name__ == "__main__":
    main()
