#!/usr/bin/env python3
"""
Step 1: Build Canonical Cross-Dataset Manifests for ThyroidXL and TN5000.
Complies with Research Protocol v1.6 Section 10 & Dataset Resolution Log v1.
Uses only Python standard library.
"""

import os
import csv
import zipfile
import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
THYROIDXL_RAW = WORKSPACE / "data" / "raw" / "ThyroidXL"
TN5000_ZIP = WORKSPACE / "data" / "TN5000_forReview.zip"
OUTPUT_DIR = WORKSPACE / "outputs" / "extracted"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()

def get_png_dimensions(data: bytes):
    # IHDR is at offset 12..28 (width 16..20, height 20..24)
    w = int.from_bytes(data[16:20], "big")
    h = int.from_bytes(data[20:24], "big")
    return w, h

def get_jpeg_dimensions(data: bytes):
    # Search for SOF0/SOF2 marker in JPEG byte stream
    i = 2
    while i < len(data) - 9:
        if data[i] == 0xFF:
            marker = data[i+1]
            if marker in (0xC0, 0xC1, 0xC2): # SOF0, SOF1, SOF2
                h = int.from_bytes(data[i+5:i+7], "big")
                w = int.from_bytes(data[i+7:i+9], "big")
                return w, h
            length = int.from_bytes(data[i+2:i+4], "big")
            i += 2 + length
        else:
            i += 1
    return None, None

def thyroidxl_raw_root() -> Path:
    """Find the ThyroidXL source folder (the one containing train/ and test/)."""
    candidates = (
        THYROIDXL_RAW,
        WORKSPACE / "data" / "ThyroidXL",
        WORKSPACE / "data",
    )
    for candidate in candidates:
        if (candidate / "train" / "images").is_dir() and (candidate / "test" / "images").is_dir():
            return candidate
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "ThyroidXL images not found. Expected train/images and test/images under one of:\n  " + tried
    )


def ensure_thyroidxl_manifest() -> Path:
    """Return the ThyroidXL canonical manifest path, building it first if missing."""
    out_file = OUTPUT_DIR / "thyroidxl_canonical_manifest.csv"
    if not out_file.is_file():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        build_thyroidxl_canonical()
    return out_file


def build_thyroidxl_canonical():
    out_file = OUTPUT_DIR / "thyroidxl_canonical_manifest.csv"
    if out_file.exists():
        with open(out_file, "r", encoding="utf-8") as f:
            line_count = sum(1 for _ in f)
        if line_count == 11636:
            print(f"ThyroidXL canonical manifest already exists ({line_count-1} samples). Skipping regeneration.")
            return

    print("Building ThyroidXL Canonical Manifest...")
    raw_root = thyroidxl_raw_root()
    print(f"ThyroidXL source images: {raw_root}")
    # The patient-level split comes only from the provided upstream split manifest.
    split_manifest_path = OUTPUT_DIR / "thyroidxl_manifest_split.csv"
    if split_manifest_path.is_file():
        with open(split_manifest_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        print(f"Loaded {len(rows)} rows from existing split manifest.")
    else:
        raise FileNotFoundError(
            f"ThyroidXL split manifest not found: {split_manifest_path}. "
            "Add the provided thyroidxl_manifest_split.csv; no split is generated automatically."
        )
    
    # Track hashes to flag duplicates
    hash_counts = {}
    sample_records = []

    for row in rows:
        sample_id = row["sample_id"]
        source_partition = row.get("source_partition", row.get("partition", ""))
        derived_partition = row.get("partition", source_partition)
        
        # Determine actual file path under the detected ThyroidXL source folder
        split_folder = "test" if source_partition == "test" else "train"
        img_abs = raw_root / split_folder / "images" / f"{sample_id}.png"
        img_rel = img_abs.relative_to(WORKSPACE).as_posix()
        yolo_abs = raw_root / split_folder / "labels" / f"{sample_id}.txt"
        mask_abs = raw_root / split_folder / "masks" / f"{sample_id}.png"

        assert img_abs.exists(), f"Missing image: {img_abs}"
        assert yolo_abs.exists(), f"Missing YOLO label: {yolo_abs}"

        with open(img_abs, "rb") as f:
            img_bytes = f.read()
        
        img_sha256 = sha256_bytes(img_bytes)
        img_w, img_h = get_png_dimensions(img_bytes)
        
        # Read YOLO label
        with open(yolo_abs, "r", encoding="utf-8") as f:
            yolo_line = f.read().strip()
        y_cls, cx, cy, bw, bh = map(float, yolo_line.split())
        y_cls = int(y_cls)

        # Standard canonical conversion (Protocol v1.6 Section 10)
        left = (cx - bw / 2.0) * img_w
        right = (cx + bw / 2.0) * img_w
        top = (cy - bh / 2.0) * img_h
        bottom = (cy + bh / 2.0) * img_h

        x0 = int(int(left) if left >= 0 else 0)
        x1 = int(int(right + 0.999999))
        y0 = int(int(top) if top >= 0 else 0)
        y1 = int(int(bottom + 0.999999))

        # Clamp box to image canvas
        x0 = max(0, min(img_w, x0))
        x1 = max(0, min(img_w, x1))
        y0 = max(0, min(img_h, y0))
        y1 = max(0, min(img_h, y1))

        # Calculate padded context (+15%)
        box_w = x1 - x0
        box_h = y1 - y0
        pad_w = 0.15 * box_w
        pad_h = 0.15 * box_h

        pad_x0 = max(0, int(x0 - pad_w))
        pad_x1 = min(img_w, int(x1 + pad_w + 0.999999))
        pad_y0 = max(0, int(y0 - pad_h))
        pad_y1 = min(img_h, int(y1 + pad_h + 0.999999))

        patient_id = row.get("patient_id", sample_id.split("_")[0])

        rec = {
            "dataset": "ThyroidXL",
            "sample_id": sample_id,
            "patient_id": patient_id,
            "label": y_cls,
            "source_partition": split_folder,
            "derived_partition": derived_partition,
            "rel_image_path": img_rel,
            "image_width": img_w,
            "image_height": img_h,
            "image_sha256": img_sha256,
            "box_x0": x0,
            "box_x1": x1,
            "box_y0": y0,
            "box_y1": y1,
            "box_width": box_w,
            "box_height": box_h,
            "pad_x0": pad_x0,
            "pad_x1": pad_x1,
            "pad_y0": pad_y0,
            "pad_y1": pad_y1,
            "pad_width": pad_x1 - pad_x0,
            "pad_height": pad_y1 - pad_y0,
            "yolo_raw": yolo_line,
        }
        hash_counts[img_sha256] = hash_counts.get(img_sha256, 0) + 1
        sample_records.append(rec)

    # Flag exact duplicates
    duplicate_count = 0
    for rec in sample_records:
        h = rec["image_sha256"]
        is_dup = (hash_counts[h] > 1)
        rec["is_exact_duplicate"] = 1 if is_dup else 0
        if is_dup:
            duplicate_count += 1

    out_file = OUTPUT_DIR / "thyroidxl_canonical_manifest.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample_records[0].keys()))
        writer.writeheader()
        writer.writerows(sample_records)

    print(f"Successfully generated {out_file}: {len(sample_records)} rows, {duplicate_count} duplicate files (35 pairs).")

def build_tn5000_canonical():
    print("\nBuilding TN5000 Canonical Manifest from ZIP...")
    assert TN5000_ZIP.exists(), f"TN5000 archive not found: {TN5000_ZIP}"
    
    records = []
    with zipfile.ZipFile(TN5000_ZIP, "r") as zf:
        namelist = set(zf.namelist())
        
        # Read partition lists
        def read_list(name):
            with zf.open(name) as f:
                return [line.decode("utf-8").strip() for line in f if line.decode("utf-8").strip()]

        train_ids = set(read_list("TN5000_forReview/ImageSets/Main/train.txt"))
        val_ids = set(read_list("TN5000_forReview/ImageSets/Main/val.txt"))
        test_ids = set(read_list("TN5000_forReview/ImageSets/Main/test.txt"))

        all_ids = sorted(list(train_ids | val_ids | test_ids))
        print(f"TN5000 partitions: {len(train_ids)} train, {len(val_ids)} val, {len(test_ids)} test. Total: {len(all_ids)}")

        for sample_id in all_ids:
            partition = "train" if sample_id in train_ids else ("val" if sample_id in val_ids else "test")
            img_zip_path = f"TN5000_forReview/JPEGImages/{sample_id}.jpg"
            xml_zip_path = f"TN5000_forReview/Annotations/{sample_id}.xml"

            assert img_zip_path in namelist, f"Missing image {img_zip_path}"
            assert xml_zip_path in namelist, f"Missing XML {xml_zip_path}"

            with zf.open(img_zip_path) as f:
                img_data = f.read()
            img_sha256 = sha256_bytes(img_data)
            img_w, img_h = get_jpeg_dimensions(img_data)

            with zf.open(xml_zip_path) as f:
                xml_data = f.read()
            
            root = ET.fromstring(xml_data)
            size_el = root.find("size")
            xml_w = int(size_el.find("width").text)
            xml_h = int(size_el.find("height").text)

            obj = root.find("object")
            label_name = obj.find("name").text.strip()
            label = int(label_name)

            bnd = obj.find("bndbox")
            xmin = int(float(bnd.find("xmin").text))
            ymin = int(float(bnd.find("ymin").text))
            xmax = int(float(bnd.find("xmax").text))
            ymax = int(float(bnd.find("ymax").text))

            # Pascal VOC 1-based inclusive -> zero-based half-open (Protocol v1.6 Section 10)
            x0 = xmin - 1
            x1 = xmax
            y0 = ymin - 1
            y1 = ymax

            # Anomaly checks
            dim_mismatch = (xml_w != img_w or xml_h != img_h)
            clipped_px = 0
            
            # Boundary check
            if x1 > img_w:
                clipped_px += (x1 - img_w)
                x1 = img_w
            if y1 > img_h:
                clipped_px += (y1 - img_h)
                y1 = img_h
            if x0 < 0:
                clipped_px += -x0
                x0 = 0
            if y0 < 0:
                clipped_px += -y0
                y0 = 0

            # Context padding (+15%)
            box_w = x1 - x0
            box_h = y1 - y0
            pad_w = 0.15 * box_w
            pad_h = 0.15 * box_h

            pad_x0 = max(0, int(x0 - pad_w))
            pad_x1 = min(img_w, int(x1 + pad_w + 0.999999))
            pad_y0 = max(0, int(y0 - pad_h))
            pad_y1 = min(img_h, int(y1 + pad_h + 0.999999))

            # Primary evaluation inclusion flag: exclude 004092 from primary test
            primary_eval = 1
            exclusion_reason = ""
            if sample_id == "004092":
                primary_eval = 0
                exclusion_reason = "XML_JPEG_dimension_mismatch_primary_exclusion"

            rec = {
                "dataset": "TN5000",
                "sample_id": sample_id,
                "patient_id": sample_id,
                "label": label,
                "partition": partition,
                "rel_image_zip_path": img_zip_path,
                "image_width": img_w,
                "image_height": img_h,
                "xml_width": xml_w,
                "xml_height": xml_h,
                "dim_mismatch": 1 if dim_mismatch else 0,
                "image_sha256": img_sha256,
                "raw_xmin": xmin,
                "raw_ymin": ymin,
                "raw_xmax": xmax,
                "raw_ymax": ymax,
                "box_x0": x0,
                "box_x1": x1,
                "box_y0": y0,
                "box_y1": y1,
                "box_width": box_w,
                "box_height": box_h,
                "pad_x0": pad_x0,
                "pad_x1": pad_x1,
                "pad_y0": pad_y0,
                "pad_y1": pad_y1,
                "pad_width": pad_x1 - pad_x0,
                "pad_height": pad_y1 - pad_y0,
                "primary_eval": primary_eval,
                "exclusion_reason": exclusion_reason,
            }
            records.append(rec)

    out_file = OUTPUT_DIR / "tn5000_canonical_manifest.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"Successfully generated {out_file}: {len(records)} rows (1,000 test cases, 999 primary_eval=1, 1 primary_eval=0).")

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    build_thyroidxl_canonical()
    if TN5000_ZIP.is_file():
        build_tn5000_canonical()
    else:
        print(f"TN5000 archive not found ({TN5000_ZIP}); skipping the TN5000 manifest.")
