"""Read-only structural and annotation audit of the frozen TN5000 ZIP archive."""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

from PIL import Image, __version__ as PILLOW_VERSION


ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "data" / "TN5000_forReview.zip"
OUT_DIR = ROOT / "outputs" / "extracted"
DETAIL_CSV = OUT_DIR / "tn5000_image_audit.csv"
SUMMARY_JSON = OUT_DIR / "tn5000_data_audit_summary.json"
REPORT_MD = ROOT / "reports" / "tn5000_data_audit.md"
REPORT_HTML = ROOT / "reports" / "tn5000_audit_eda.html"
EXPECTED_OFFICIAL_MD5 = "0ec07ce543f45bce651f7266da9f3a13"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT_RE = re.compile(r"(?:^|/)ImageSets/Main/(trainval|train|val|test)\.txt$", re.I)
PUBLISHED_SIZE_COUNTS = {
    "718x500": 3974,
    "818x628": 649,
    "498x429": 206,
    "439x368": 124,
    "919x646": 24,
    "501x458": 9,
    "466x349": 6,
    "677x432": 5,
    "492x391": 3,
}
PUBLISHED_LABEL_COUNTS = {"0": 1428, "1": 3572}


def hash_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def entry_stem(name: str) -> str:
    return PurePosixPath(name).stem.casefold()


def parse_xml(data: bytes) -> dict[str, object]:
    root = ET.fromstring(data)
    size_node = root.find("size")
    if size_node is None:
        raise ValueError("missing <size>")
    width = int(size_node.findtext("width", ""))
    height = int(size_node.findtext("height", ""))
    objects = root.findall("object")
    labels: list[str] = []
    boxes: list[tuple[int, int, int, int]] = []
    for obj in objects:
        labels.append((obj.findtext("name") or "").strip())
        box_node = obj.find("bndbox")
        if box_node is None:
            raise ValueError("object missing <bndbox>")
        boxes.append(tuple(int(box_node.findtext(k, "")) for k in ("xmin", "ymin", "xmax", "ymax")))
    return {"xml_width": width, "xml_height": height, "labels": labels, "boxes": boxes}


def markdown_report(summary: dict[str, object]) -> str:
    size_lines = "\n".join(
        f"| {size} | {count} | {PUBLISHED_SIZE_COUNTS.get(size, 0)} |"
        for size, count in sorted(summary["image_size_counts"].items())
    )
    split_lines = "\n".join(
        f"| {split} | {values['total']} | {values['benign']} | {values['malignant']} |"
        for split, values in summary["split_label_counts"].items()
    )
    anomalies = summary["annotation_anomalies"]
    anomaly_lines = "\n".join(
        f"| `{item['image_id']}` | {item['split']} | {item['xml_size']} | {item['jpeg_size']} | {item['label']} | {item['issue']} |"
        for item in anomalies
    ) or "| None | — | — | — | — | No flagged cases |"
    label_delta = {
        label: summary["xml_label_counts"].get(label, 0) - count
        for label, count in PUBLISHED_LABEL_COUNTS.items()
    }
    size_differences = {
        size: summary["image_size_counts"].get(size, 0) - count
        for size, count in PUBLISHED_SIZE_COUNTS.items()
        if summary["image_size_counts"].get(size, 0) != count
    }
    size_difference_text = "; ".join(f"{size}: {delta:+d}" for size, delta in size_differences.items()) or "none"
    if summary["archive_checks_pass"] and summary["annotation_review_required"]:
        status = "STRUCTURE PASS; ANNOTATION REVIEW REQUIRED"
    elif summary["archive_checks_pass"]:
        status = "PASS"
    else:
        status = "STRUCTURE REVIEW REQUIRED"
    return f"""# TN5000 archive data audit

**Audit date:** {summary['audit_date_utc']}  
**Status:** {status}  
**Archive:** `data/TN5000_forReview.zip`  
**Mode:** read-only; no extraction or source-file modification

**Dashboard biểu đồ:** [Mở báo cáo trực quan](tn5000_audit_eda.html)

## Dataset overview

TN5000 is a 5,000-image B-mode thyroid ultrasound dataset with VOC-compatible XML annotations. The dataset paper describes biopsy-confirmed benign and malignant nodules and an image-level 7:1:2 split (3,500 / 500 / 1,000). See the [dataset paper](https://www.nature.com/articles/s41597-025-05757-4) and [Figshare release v1](https://doi.org/10.6084/m9.figshare.28455641.v1).

The local XML labels count {summary['xml_label_counts'].get('0', 0):,} benign (0) and {summary['xml_label_counts'].get('1', 0):,} malignant (1), versus the paper's {PUBLISHED_LABEL_COUNTS['0']:,} benign and {PUBLISHED_LABEL_COUNTS['1']:,} malignant (local-minus-paper: {label_delta['0']:+d} benign, {label_delta['1']:+d} malignant).

## Archive and structure checks

- ZIP CRC check: `{summary['zip_crc_check']}`.
- Archive size: {summary['archive_size_bytes']:,} bytes.
- Local MD5: `{summary['md5']}`; expected official MD5: `{summary['expected_official_md5']}`; match: **{summary['official_md5_match']}**.
- Local SHA-256: `{summary['sha256']}`.
- Physical entries: {summary['image_count']:,} image files, {summary['xml_count']:,} XML files, and {summary['split_list_count']} split-list files (three official partitions plus the `trainval` convenience list).
- Every XML parsed: {summary['xml_parse_ok']:,}/{summary['xml_count']:,}; one-object annotations: {summary['xml_one_object_count']:,}/{summary['xml_count']:,}.
- Unique image basenames: {summary['unique_image_basenames']:,}; unique XML basenames: {summary['unique_xml_basenames']:,}; basename pairs: {summary['paired_image_xml_count']:,}.
- Duplicate image basenames: {summary['duplicate_image_basenames']}; duplicate XML basenames: {summary['duplicate_xml_basenames']}.
- Official train/val/test lists: {summary['split_id_count']:,} IDs; duplicate IDs across/within these partition lists: {summary['duplicate_split_ids']}; missing image matches: {summary['split_ids_without_image']}; images absent from the official lists: {summary['images_without_split']}.
- `trainval.txt`: {summary['trainval_id_count']:,} IDs; unique: {summary['trainval_unique_id_count']:,}; exact set match to train ∪ val: {summary['trainval_matches_train_plus_val']}.
- Fully decoded JPEGs: {summary['decoded_image_count']:,}/{summary['image_count']:,}; decode failures: {summary['image_decode_failures']}.

## Split counts in the local archive

| Split | Total | Benign (0) | Malignant (1) |
|---|---:|---:|---:|
{split_lines}

## Image dimensions

| Width × height | Local count | Paper count |
|---|---:|---:|
{size_lines}

Resolution-count differences from the paper: {size_difference_text}. Other published resolution categories match. The archived file itself matches the official Figshare MD5 when `official_md5_match` is true.

## Annotation audit

| Image ID | Split | XML dimensions | JPEG dimensions | Label | Finding |
|---|---|---|---|---|---|
{anomaly_lines}

The archive has {summary['xml_dimension_mismatch_count']} XML/JPEG dimension mismatch(es), {summary['physical_box_out_of_bounds_count']} box(es) outside decoded JPEG bounds, and {summary['xml_box_out_of_bounds_count']} box(es) outside their declared XML dimensions. Structural checks cannot determine whether a disputed box should be interpreted using raw or scaled coordinates.

**External-test consequence:** `004092` is in the official test split and labeled malignant. If unresolved by source documentation or qualified review, omit it from the primary test, resulting in n=999 (269 benign / 730 malignant), and report raw-coordinate versus dimension-scaled crop sensitivity separately. Do not use that sensitivity analysis to select a checkpoint or threshold. `002589` and `003813` are train-list cases; `003813` exceeds the decoded image width by one pixel.

## Independence and limits

The official split is image-level, and the release archive has no patient-ID table for independently verifying patient-level separation. This audit checks archive integrity, counts, labels, splits, dimensions, and box structure; it does not establish clinical annotation correctness, patient-level independence, or model performance. No model was trained.

## Machine-readable outputs

- `reports/tn5000_audit_eda.html` (dashboard biểu đồ)
- `outputs/extracted/tn5000_data_audit_summary.json`
- `outputs/extracted/tn5000_image_audit.csv`
- Reusable audit code: `scripts/audits/audit_tn5000_archive.py`
"""


def html_report(summary: dict[str, object]) -> str:
    split_order = ("train", "val", "test")
    split_labels = {"train": "Train", "val": "Validation", "test": "Test"}
    colors = {"benign": "#2f6fb0", "malignant": "#e58a3a"}
    chart_left = 220
    chart_width = 610
    split_rows: list[str] = []
    for index, split in enumerate(split_order):
        counts = summary["split_label_counts"][split]
        y = 56 + index * 54
        total = counts["total"]
        benign_width = chart_width * counts["benign"] / total if total else 0
        malignant_width = chart_width - benign_width
        split_rows.append(
            f'<text x="18" y="{y + 23}" class="label">{split_labels[split]} · n={total:,}</text>'
            f'<rect x="{chart_left}" y="{y}" width="{benign_width:.1f}" height="34" rx="5" fill="{colors["benign"]}"/>'
            f'<rect x="{chart_left + benign_width:.1f}" y="{y}" width="{malignant_width:.1f}" height="34" rx="5" fill="{colors["malignant"]}"/>'
            f'<text x="{chart_left + 12}" y="{y + 22}" class="inside">{counts["benign"]:,} · {counts["benign"] / total:.1%}</text>'
            f'<text x="{chart_left + benign_width + 12:.1f}" y="{y + 22}" class="inside">{counts["malignant"]:,} · {counts["malignant"] / total:.1%}</text>'
        )
    overall_total = sum(summary["xml_label_counts"].values())
    overall_benign = summary["xml_label_counts"].get("0", 0)
    overall_malignant = summary["xml_label_counts"].get("1", 0)
    overall_y = 56 + len(split_order) * 54
    overall_benign_width = chart_width * overall_benign / overall_total if overall_total else 0
    split_rows.append(
        f'<text x="18" y="{overall_y + 23}" class="label">Toàn bộ · n={overall_total:,}</text>'
        f'<rect x="{chart_left}" y="{overall_y}" width="{overall_benign_width:.1f}" height="34" rx="5" fill="{colors["benign"]}"/>'
        f'<rect x="{chart_left + overall_benign_width:.1f}" y="{overall_y}" width="{chart_width - overall_benign_width:.1f}" height="34" fill="{colors["malignant"]}"/>'
        f'<text x="{chart_left + 12}" y="{overall_y + 22}" class="inside">{overall_benign:,} · {overall_benign / overall_total:.1%}</text>'
        f'<text x="{chart_left + overall_benign_width + 12:.1f}" y="{overall_y + 22}" class="inside">{overall_malignant:,} · {overall_malignant / overall_total:.1%}</text>'
    )
    split_chart_height = overall_y + 48
    split_chart = (
        f'<svg class="chart" viewBox="0 0 950 {split_chart_height}" role="img" '
        'aria-label="Tỷ lệ nhãn benign và malignant theo split">'
        '<rect width="950" height="100%" fill="white"/>'
        '<rect x="220" y="13" width="15" height="15" rx="3" fill="#2f6fb0"/>'
        '<text x="242" y="26" class="legend">Benign (0)</text>'
        '<rect x="370" y="13" width="15" height="15" rx="3" fill="#e58a3a"/>'
        '<text x="392" y="26" class="legend">Malignant (1)</text>'
        + "".join(split_rows)
        + "</svg>"
    )

    sizes = sorted(
        summary["image_size_counts"].items(),
        key=lambda item: (-item[1], item[0]),
    )
    resolution_rows: list[str] = []
    max_count = max(
        max(summary["image_size_counts"].values(), default=1),
        max(PUBLISHED_SIZE_COUNTS.values(), default=1),
    )
    resolution_bar_width = 490
    for index, (size, local_count) in enumerate(sizes):
        y = 52 + index * 46
        published_count = PUBLISHED_SIZE_COUNTS.get(size, 0)
        local_width = resolution_bar_width * local_count / max_count
        published_width = resolution_bar_width * published_count / max_count
        resolution_rows.append(
            f'<text x="18" y="{y + 13}" class="label">{html.escape(size.replace("x", " × "))}</text>'
            f'<rect x="170" y="{y}" width="{local_width:.1f}" height="15" rx="3" fill="#2f6fb0"/>'
            f'<text x="{min(170 + local_width + 8, 720):.1f}" y="{y + 13}" class="small">{local_count:,}</text>'
            f'<rect x="170" y="{y + 19}" width="{published_width:.1f}" height="15" rx="3" fill="#e58a3a"/>'
            f'<text x="{min(170 + published_width + 8, 720):.1f}" y="{y + 32}" class="small">{published_count:,}</text>'
        )
    resolution_height = 52 + len(sizes) * 46
    resolution_chart = (
        f'<svg class="chart" viewBox="0 0 950 {resolution_height}" role="img" '
        'aria-label="So sánh số ảnh theo độ phân giải giữa archive và số liệu công bố">'
        '<rect width="950" height="100%" fill="white"/>'
        '<rect x="170" y="12" width="15" height="15" rx="3" fill="#2f6fb0"/>'
        '<text x="192" y="25" class="legend">Archive</text>'
        '<rect x="290" y="12" width="15" height="15" rx="3" fill="#e58a3a"/>'
        '<text x="312" y="25" class="legend">Bài báo</text>'
        + "".join(resolution_rows)
        + "</svg>"
    )

    anomaly_rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(str(item['image_id']))}</code></td>"
        f"<td>{html.escape(str(item['split']))}</td>"
        f"<td>{html.escape(str(item['xml_size']))}</td>"
        f"<td>{html.escape(str(item['jpeg_size']))}</td>"
        f"<td>{html.escape(str(item['issue']))}</td>"
        "</tr>"
        for item in summary["annotation_anomalies"]
    ) or '<tr><td colspan="5">Không có trường hợp cần rà soát.</td></tr>'

    status = html.escape(str(summary["overall_status"]))
    n_images = int(summary["image_count"])
    n_xml = int(summary["xml_count"])
    anomaly_count = len(summary["annotation_anomalies"])
    label_delta_benign = overall_benign - PUBLISHED_LABEL_COUNTS["0"]
    label_delta_malignant = overall_malignant - PUBLISHED_LABEL_COUNTS["1"]
    return f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TN5000 — Audit dữ liệu dạng biểu đồ</title>
<style>
:root{{--ink:#172334;--muted:#526174;--line:#dce4ed;--blue:#2f6fb0;--orange:#e58a3a;--red:#b83e3e;--green:#237455}}
*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fa;color:var(--ink);font:16px/1.55 "Segoe UI",Arial,sans-serif}}
main{{max-width:1050px;margin:32px auto;padding:0 20px 48px}}.hero{{background:#173b62;color:white;padding:28px 32px;border-radius:16px}}
.hero h1{{margin:0 0 6px;font-size:30px}}.hero p{{margin:0;color:#e4edf7}}.meta{{font-size:13px!important;margin-top:12px!important;color:#d0dfef!important}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}}.card,section{{background:white;border:1px solid var(--line);border-radius:12px;padding:18px}}
.card strong{{display:block;font-size:23px;color:#173b62}}.card span{{font-size:13px;color:var(--muted)}}section{{margin:14px 0}}
h2{{font-size:20px;margin:0 0 12px}}p{{margin:7px 0}}.chart{{width:100%;height:auto;display:block}}
.label{{font-size:14px;fill:var(--ink)}}.legend,.small{{font-size:13px;fill:var(--muted)}}.inside{{font-size:13px;fill:white;font-weight:600}}
table{{width:100%;border-collapse:collapse;margin:8px 0;font-size:14px}}th,td{{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:9px 8px}}
th{{color:#34465b;background:#f6f8fb}}.pass{{color:var(--green);font-weight:700}}.warn{{color:#9a5a10;font-weight:700}}
.note{{background:#fff7e9;border-left:4px solid var(--orange);padding:12px 14px;border-radius:6px}}.danger{{background:#fff0f0;border-left:4px solid var(--red);padding:12px 14px;border-radius:6px}}
.small-text{{font-size:13px;color:var(--muted)}}a{{color:#1d5f9c}}@media(max-width:720px){{.cards{{grid-template-columns:repeat(2,1fr)}}.hero{{padding:22px}}.hero h1{{font-size:24px}}}}
</style>
</head>
<body><main>
<header class="hero"><h1>TN5000 — Audit dữ liệu</h1><p>Tổng quan phân bố nhãn, độ phân giải và các annotation cần rà soát.</p>
<p class="meta">Ngày audit: {html.escape(str(summary['audit_date_utc']))} · Archive: TN5000_forReview.zip · Read-only</p></header>
<div class="cards">
<div class="card"><strong>{n_images:,}</strong><span>ảnh đã kiểm tra</span></div>
<div class="card"><strong>{n_xml:,}</strong><span>XML đã kiểm tra</span></div>
<div class="card"><strong>{html.escape(str(summary['split_label_counts']['train']['total']))} / {html.escape(str(summary['split_label_counts']['val']['total']))} / {html.escape(str(summary['split_label_counts']['test']['total']))}</strong><span>train / validation / test</span></div>
<div class="card"><strong>{anomaly_count}</strong><span>annotation cần rà soát</span></div>
</div>
<section><h2>1. Cơ cấu nhãn theo split</h2>{split_chart}
<p class="small-text">Nhãn từ XML: {overall_benign:,} benign ({overall_benign / overall_total:.1%}) và {overall_malignant:,} malignant ({overall_malignant / overall_total:.1%}). So với số liệu công bố: benign {label_delta_benign:+d}, malignant {label_delta_malignant:+d}.</p></section>
<section><h2>2. Phân bố độ phân giải ảnh</h2>{resolution_chart}
<p class="small-text">So sánh số lượng kích thước ảnh trong archive với số liệu được công bố.</p></section>
<section><h2>3. Tình trạng kiểm tra archive</h2><table><thead><tr><th>Kiểm tra</th><th>Kết quả</th></tr></thead><tbody>
<tr><td>Trạng thái tổng thể</td><td class="warn">{status}</td></tr>
<tr><td>ZIP CRC / MD5 chính thức</td><td class="pass">{html.escape(str(summary['zip_crc_check']))} / {"Khớp" if summary['official_md5_match'] else "Không khớp"}</td></tr>
<tr><td>Ảnh giải mã / XML parse</td><td class="pass">{summary['decoded_image_count']:,}/{n_images:,} / {summary['xml_parse_ok']:,}/{n_xml:,}</td></tr>
<tr><td>Ảnh–XML ghép cặp</td><td class="pass">{summary['paired_image_xml_count']:,} cặp</td></tr>
</tbody></table></section>
<section><h2>4. Annotation cần rà soát</h2><table><thead><tr><th>Image ID</th><th>Split</th><th>Kích thước XML</th><th>Kích thước JPEG</th><th>Phát hiện</th></tr></thead><tbody>{anomaly_rows}</tbody></table>
<p class="danger"><b>Lưu ý test:</b> 004092 thuộc test và có nhãn malignant cùng sai khác kích thước XML/JPEG. Nếu chưa xác minh bằng tài liệu nguồn hoặc người có chuyên môn, cân nhắc loại khỏi test chính (n=999; 269 benign / 730 malignant) và báo cáo phân tích nhạy cảm riêng.</p></section>
<section><h2>5. Kết luận và giới hạn</h2><p class="note"><b>Kết luận:</b> Cấu trúc archive đạt; cần rà soát annotation trước khi chốt đánh giá.</p>
<p>Archive không cung cấp patient ID để xác minh tách biệt theo bệnh nhân. Audit này không xác nhận tính đúng lâm sàng của nhãn và không đánh giá hiệu năng mô hình.</p>
<p class="small-text">Chi tiết: <a href="tn5000_data_audit.md">báo cáo Markdown</a> · <a href="../outputs/extracted/tn5000_data_audit_summary.json">JSON summary</a> · <a href="../outputs/extracted/tn5000_image_audit.csv">CSV chi tiết</a> · <a href="tn5000_annotation_resolution_review.png">ảnh annotation cần rà soát</a></p></section>
</main></body></html>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.is_file():
        raise FileNotFoundError(ARCHIVE)

    md5 = hash_file(ARCHIVE, "md5")
    sha256 = hash_file(ARCHIVE, "sha256")
    image_rows: dict[str, dict[str, object]] = {}
    xml_rows: dict[str, dict[str, object]] = {}
    image_names: Counter[str] = Counter()
    xml_names: Counter[str] = Counter()
    image_size_counts: Counter[str] = Counter()
    image_modes: Counter[str] = Counter()
    split_lists: dict[str, list[str]] = {}
    xml_parse_ok = 0
    xml_one_object_count = 0
    image_decode_failures: list[str] = []
    other_file_count = 0
    duplicate_zip_names = 0
    images_processed = 0

    with zipfile.ZipFile(ARCHIVE, "r") as archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        zip_name_counts = Counter(info.filename.casefold() for info in infos)
        duplicate_zip_names = sum(1 for count in zip_name_counts.values() if count > 1)
        bad_crc = archive.testzip()

        for info in infos:
            name = info.filename.replace("\\", "/")
            suffix = PurePosixPath(name).suffix.casefold()
            stem = entry_stem(name)
            split_match = SPLIT_RE.search(name)
            if split_match:
                split_name = split_match.group(1).casefold()
                content = archive.read(info).decode("utf-8-sig")
                ids = [PurePosixPath(line.strip()).stem for line in content.splitlines() if line.strip()]
                split_lists[split_name] = ids
            elif suffix in IMAGE_EXTENSIONS:
                image_names[stem] += 1
                try:
                    with archive.open(info) as image_stream:
                        with Image.open(image_stream) as img:
                            img.load()
                            width, height = img.size
                            mode = img.mode
                    image_size_counts[f"{width}x{height}"] += 1
                    image_modes[mode] += 1
                    image_rows[stem] = {
                        "image_path": name,
                        "jpeg_width": width,
                        "jpeg_height": height,
                        "image_mode": mode,
                        "decode_ok": True,
                    }
                except Exception as exc:  # preserve failure evidence in output
                    image_decode_failures.append(f"{name}: {type(exc).__name__}: {exc}")
                    image_rows[stem] = {"image_path": name, "decode_ok": False}
                images_processed += 1
                if images_processed % 1000 == 0:
                    print(f"Decoded {images_processed}/5000 images", flush=True)
            elif suffix == ".xml":
                xml_names[stem] += 1
                try:
                    parsed = parse_xml(archive.read(info))
                    xml_parse_ok += 1
                    if len(parsed["labels"]) == 1 and len(parsed["boxes"]) == 1:
                        xml_one_object_count += 1
                    xml_rows[stem] = {"xml_path": name, **parsed, "xml_parse_ok": True}
                except Exception as exc:
                    xml_rows[stem] = {"xml_path": name, "xml_parse_ok": False, "xml_error": f"{type(exc).__name__}: {exc}"}
            else:
                other_file_count += 1

    official_split_names = {"train", "val", "test"}
    official_split_lists = {name: ids for name, ids in split_lists.items() if name in official_split_names}
    trainval_ids = split_lists.get("trainval", [])
    split_id_counts: Counter[str] = Counter()
    id_split: dict[str, str] = {}
    for split, ids in official_split_lists.items():
        for sample_id in ids:
            key = sample_id.casefold()
            split_id_counts[key] += 1
            id_split.setdefault(key, split)
    trainval_id_set = {sample_id.casefold() for sample_id in trainval_ids}
    train_plus_val_id_set = {
        sample_id.casefold()
        for split in ("train", "val")
        for sample_id in official_split_lists.get(split, [])
    }
    trainval_matches_train_plus_val = trainval_id_set == train_plus_val_id_set
    trainval_unique_id_count = len(trainval_id_set)

    all_ids = set(image_rows) | set(xml_rows) | set(split_id_counts) | trainval_id_set
    details: list[dict[str, object]] = []
    annotation_anomalies: list[dict[str, object]] = []
    xml_label_counts: Counter[str] = Counter()
    split_label_counts: dict[str, Counter[str]] = {name: Counter() for name in ("train", "val", "test")}
    xml_dimension_mismatch_count = 0
    physical_box_out_of_bounds_count = 0
    xml_box_out_of_bounds_count = 0
    no_box_count = 0

    for sample_id in sorted(all_ids):
        im = image_rows.get(sample_id, {})
        xm = xml_rows.get(sample_id, {})
        split = id_split.get(sample_id, "")
        labels = xm.get("labels", [])
        boxes = xm.get("boxes", [])
        label = labels[0] if len(labels) == 1 else ""
        if label:
            xml_label_counts[label] += 1
            if split in split_label_counts:
                split_label_counts[split][label] += 1

        jpeg_w = im.get("jpeg_width")
        jpeg_h = im.get("jpeg_height")
        xml_w = xm.get("xml_width")
        xml_h = xm.get("xml_height")
        size_mismatch = bool(xm.get("xml_parse_ok") and im.get("decode_ok") and (xml_w != jpeg_w or xml_h != jpeg_h))
        if size_mismatch:
            xml_dimension_mismatch_count += 1

        bbox_values: tuple[int, int, int, int] | tuple[()] = boxes[0] if len(boxes) == 1 else ()
        physical_oob = False
        xml_oob = False
        overshoot_right = 0
        overshoot_bottom = 0
        if bbox_values:
            xmin, ymin, xmax, ymax = bbox_values
            if jpeg_w is not None and jpeg_h is not None:
                physical_oob = xmin < 1 or ymin < 1 or xmax > jpeg_w or ymax > jpeg_h
                overshoot_right = max(0, xmax - jpeg_w)
                overshoot_bottom = max(0, ymax - jpeg_h)
                if physical_oob:
                    physical_box_out_of_bounds_count += 1
            if xml_w is not None and xml_h is not None:
                xml_oob = xmin < 1 or ymin < 1 or xmax > xml_w or ymax > xml_h
                if xml_oob:
                    xml_box_out_of_bounds_count += 1
        else:
            no_box_count += 1

        split_count = split_id_counts.get(sample_id, 0)
        row = {
            "image_id": sample_id,
            "split": split,
            "split_membership_count": split_count,
            "image_path": im.get("image_path", ""),
            "xml_path": xm.get("xml_path", ""),
            "image_decode_ok": im.get("decode_ok", False),
            "jpeg_width": jpeg_w if jpeg_w is not None else "",
            "jpeg_height": jpeg_h if jpeg_h is not None else "",
            "image_mode": im.get("image_mode", ""),
            "xml_parse_ok": xm.get("xml_parse_ok", False),
            "xml_width": xml_w if xml_w is not None else "",
            "xml_height": xml_h if xml_h is not None else "",
            "xml_object_count": len(labels),
            "label": label,
            "xmin": bbox_values[0] if bbox_values else "",
            "ymin": bbox_values[1] if bbox_values else "",
            "xmax": bbox_values[2] if bbox_values else "",
            "ymax": bbox_values[3] if bbox_values else "",
            "xml_jpeg_size_mismatch": size_mismatch,
            "box_out_of_jpeg_bounds": physical_oob,
            "box_out_of_xml_bounds": xml_oob,
            "right_edge_overshoot_px": overshoot_right,
            "bottom_edge_overshoot_px": overshoot_bottom,
            "duplicate_image_basename": image_names.get(sample_id, 0) > 1,
            "duplicate_xml_basename": xml_names.get(sample_id, 0) > 1,
            "image_missing": sample_id not in image_rows,
            "xml_missing": sample_id not in xml_rows,
        }
        details.append(row)

        issue_parts = []
        if size_mismatch:
            issue_parts.append("XML/JPEG dimension mismatch")
        if physical_oob:
            issue_parts.append(f"box exceeds JPEG bounds (right={overshoot_right}px, bottom={overshoot_bottom}px)")
        if xml_oob:
            issue_parts.append("box exceeds XML-declared bounds")
        if issue_parts:
            annotation_anomalies.append({
                "image_id": sample_id,
                "split": split or "unassigned",
                "xml_size": f"{xml_w}x{xml_h}" if xml_w is not None else "unknown",
                "jpeg_size": f"{jpeg_w}x{jpeg_h}" if jpeg_w is not None else "unknown",
                "label": label,
                "bbox": ",".join(map(str, bbox_values)) if bbox_values else "",
                "issue": "; ".join(issue_parts),
            })

    image_ids = set(image_rows)
    xml_ids = set(xml_rows)
    split_ids = set(split_id_counts)
    duplicate_split_ids = sorted(sample_id for sample_id, count in split_id_counts.items() if count > 1)
    split_counts = {
        split: {
            "total": len(ids),
            "benign": split_label_counts[split].get("0", 0),
            "malignant": split_label_counts[split].get("1", 0),
            "other_labels": {k: v for k, v in split_label_counts[split].items() if k not in {"0", "1"}},
        }
        for split, ids in sorted(official_split_lists.items())
    }
    expected_split_names = {"train", "val", "test"}
    all_image_xml_ids_match = image_ids == xml_ids
    all_split_ids_match = split_ids == image_ids
    md5_match = md5.lower() == EXPECTED_OFFICIAL_MD5
    summary: dict[str, object] = {
        "audit_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "archive_path": str(ARCHIVE),
        "archive_size_bytes": ARCHIVE.stat().st_size,
        "md5": md5,
        "sha256": sha256,
        "expected_official_md5": EXPECTED_OFFICIAL_MD5,
        "official_md5_match": md5_match,
        "zip_crc_check": "PASS" if bad_crc is None else f"FAIL: {bad_crc}",
        "zip_duplicate_entry_name_count": duplicate_zip_names,
        "image_count": len(image_rows),
        "xml_count": len(xml_rows),
        "split_list_count": len(split_lists),
        "official_split_list_count": len(official_split_lists),
        "trainval_list_count": int("trainval" in split_lists),
        "split_list_names": sorted(split_lists),
        "other_nonimage_nonxml_file_count": other_file_count,
        "unique_image_basenames": len(image_names),
        "unique_xml_basenames": len(xml_names),
        "duplicate_image_basenames": sorted(k for k, n in image_names.items() if n > 1),
        "duplicate_xml_basenames": sorted(k for k, n in xml_names.items() if n > 1),
        "paired_image_xml_count": len(image_ids & xml_ids),
        "image_xml_id_sets_match": all_image_xml_ids_match,
        "split_id_count": sum(len(v) for v in official_split_lists.values()),
        "unique_split_id_count": len(split_ids),
        "duplicate_split_ids": duplicate_split_ids,
        "split_ids_without_image": sorted(split_ids - image_ids),
        "images_without_split": sorted(image_ids - split_ids),
        "split_id_sets_match_images": all_split_ids_match,
        "split_lists_are_train_val_test": set(official_split_lists) == expected_split_names,
        "trainval_id_count": len(trainval_ids),
        "trainval_unique_id_count": trainval_unique_id_count,
        "trainval_duplicate_ids": sorted(sample_id.casefold() for sample_id, count in Counter(x.casefold() for x in trainval_ids).items() if count > 1),
        "trainval_matches_train_plus_val": trainval_matches_train_plus_val,
        "split_label_counts": split_counts,
        "xml_parse_ok": xml_parse_ok,
        "xml_one_object_count": xml_one_object_count,
        "xml_parse_failures": [k for k, v in xml_rows.items() if not v.get("xml_parse_ok")],
        "no_box_count": no_box_count,
        "xml_label_counts": dict(sorted(xml_label_counts.items())),
        "published_label_counts": PUBLISHED_LABEL_COUNTS,
        "image_size_counts": dict(sorted(image_size_counts.items())),
        "published_image_size_counts": PUBLISHED_SIZE_COUNTS,
        "image_modes": dict(sorted(image_modes.items())),
        "decoded_image_count": sum(1 for v in image_rows.values() if v.get("decode_ok")),
        "image_decode_failures": image_decode_failures,
        "xml_dimension_mismatch_count": xml_dimension_mismatch_count,
        "physical_box_out_of_bounds_count": physical_box_out_of_bounds_count,
        "xml_box_out_of_bounds_count": xml_box_out_of_bounds_count,
        "annotation_anomalies": annotation_anomalies,
        "python_version": sys.version.split()[0],
        "pillow_version": PILLOW_VERSION,
    }
    summary["archive_checks_pass"] = bool(
        bad_crc is None
        and duplicate_zip_names == 0
        and md5_match
        and len(image_rows) == 5000
        and len(xml_rows) == 5000
        and xml_parse_ok == 5000
        and xml_one_object_count == 5000
        and set(split_lists) == expected_split_names | {"trainval"}
        and all_image_xml_ids_match
        and all_split_ids_match
        and not duplicate_split_ids
        and not summary["trainval_duplicate_ids"]
        and trainval_matches_train_plus_val
        and not image_decode_failures
    )
    summary["annotation_review_required"] = bool(
        xml_dimension_mismatch_count > 0
        or physical_box_out_of_bounds_count > 0
        or xml_box_out_of_bounds_count > 0
    )
    summary["overall_status"] = (
        "STRUCTURE PASS; ANNOTATION REVIEW REQUIRED"
        if summary["archive_checks_pass"] and summary["annotation_review_required"]
        else "PASS" if summary["archive_checks_pass"] else "STRUCTURE REVIEW REQUIRED"
    )

    if details:
        with DETAIL_CSV.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(details[0]))
            writer.writeheader()
            writer.writerows(details)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    REPORT_MD.write_text(markdown_report(summary), encoding="utf-8")
    REPORT_HTML.write_text(html_report(summary), encoding="utf-8")

    print(f"Audit status: {summary['overall_status']}")
    print(f"ZIP CRC check: {summary['zip_crc_check']}")
    print(f"Archive MD5: {md5} (official match: {md5_match})")
    print(f"Images/XML/splits: {len(image_rows)}/{len(xml_rows)}/{len(split_lists)}")
    print(f"Split totals: { {k: v['total'] for k, v in split_counts.items()} }")
    print(f"Labels: {dict(sorted(xml_label_counts.items()))}")
    print(f"Dimension mismatches: {xml_dimension_mismatch_count}; JPEG-box out of bounds: {physical_box_out_of_bounds_count}")
    print(f"Report: {REPORT_MD}")
    print(f"Visual report: {REPORT_HTML}")
    print(f"Summary: {SUMMARY_JSON}")
    print(f"Detail: {DETAIL_CSV}")


if __name__ == "__main__":
    main()
