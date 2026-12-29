#!/usr/bin/env python3
"""
Run the two-arm Nyul + Augmentation comparison sequentially:
  1. run3_nyul: p_nyul + C0_none (no augmentation)
  2. run4_nyul_plus_augmentation: p_nyul + C7_all (v16 augmentation)

Follows the exact firewall protocol:
  - Train on ThyroidXL train/val only (--validation-only), selecting best checkpoint
    by validation ROC-AUC and locking Youden's J threshold on validation.
  - Record a lock manifest before held-out evaluation.
  - Evaluate each locked checkpoint once on ThyroidXL held-out test and TN5000 test.
"""

import argparse
import csv
import json
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from scripts.data_loading.build_canonical_manifests import ensure_thyroidxl_manifest
from scripts.training.provenance import sha256_file


WORKSPACE = Path(__file__).resolve().parents[2]
THYROIDXL_CSV = WORKSPACE / "outputs" / "extracted" / "thyroidxl_canonical_manifest.csv"
TN5000_CSV = WORKSPACE / "outputs" / "extracted" / "tn5000_canonical_manifest.csv"
TN5000_ZIP = WORKSPACE / "data" / "TN5000_forReview.zip"
DEFAULT_NYUL_LANDMARKS = Path("outputs/preprocessing/nyul_landmarks.json")

RUN_SPECS: Tuple[Tuple[str, str], ...] = (
    ("run3_nyul", "C0_none"),
    ("run4_nyul_plus_augmentation", "C7_all"),
)


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_output_root(output_dir: str) -> Path:
    rel = Path(output_dir)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("--output-dir must be a workspace-relative path without '..'.")
    return WORKSPACE / rel


def arm_output_rel(output_dir: str, arm_name: str) -> Path:
    return Path(output_dir) / arm_name


def run_artifact_dir(output_dir: str, arm_name: str, condition: str, seed: int) -> Path:
    return WORKSPACE / arm_output_rel(output_dir, arm_name) / f"p_nyul_v16_{condition}_seed{seed}"


def build_train_command(args, arm_name: str, condition: str) -> List[str]:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.training.train",
        "--condition",
        condition,
        "--augmentation-profile",
        "v16",
        "--preprocess-profile",
        "p_nyul",
        "--nyul-landmarks",
        args.nyul_landmarks,
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--lr",
        str(args.learning_rate),
        "--weight_decay",
        str(args.weight_decay),
        "--num_workers",
        str(args.num_workers),
        "--output_dir",
        str(arm_output_rel(args.output_dir, arm_name)),
        "--validation-only",
    ]
    if args.cpu:
        cmd.append("--cpu")
    return cmd


def build_internal_eval_command(args, arm_name: str, condition: str) -> List[str]:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.training.train",
        "--condition",
        condition,
        "--augmentation-profile",
        "v16",
        "--preprocess-profile",
        "p_nyul",
        "--nyul-landmarks",
        args.nyul_landmarks,
        "--seed",
        str(args.seed),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--output_dir",
        str(arm_output_rel(args.output_dir, arm_name)),
        "--evaluate-internal-test-only",
    ]
    if args.cpu:
        cmd.append("--cpu")
    return cmd


def build_external_eval_command(args, arm_name: str, condition: str) -> List[str]:
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "scripts.training.train",
        "--condition",
        condition,
        "--augmentation-profile",
        "v16",
        "--preprocess-profile",
        "p_nyul",
        "--nyul-landmarks",
        args.nyul_landmarks,
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--lr",
        str(args.learning_rate),
        "--weight_decay",
        str(args.weight_decay),
        "--num_workers",
        str(args.num_workers),
        "--output_dir",
        str(arm_output_rel(args.output_dir, arm_name)),
        "--evaluate-external",
        "--evaluate-only",
    ]
    if args.cpu:
        cmd.append("--cpu")
    return cmd


def format_cmd(cmd: List[str]) -> str:
    return " ".join(shlex.quote(part) if " " in part else part for part in cmd)


def run_and_tee(cmd: List[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=str(WORKSPACE),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        return proc.wait()


def selected_specs(only: str) -> Tuple[Tuple[str, str], ...]:
    if only == "all":
        return RUN_SPECS
    return tuple(spec for spec in RUN_SPECS if spec[0] == only)


def write_summary_files(root: Path, specs: Tuple[Tuple[str, str], ...], args) -> None:
    rows: List[Dict[str, object]] = []
    summaries: Dict[str, Dict[str, object]] = {}

    for arm_name, condition in specs:
        art_dir = run_artifact_dir(args.output_dir, arm_name, condition, args.seed)
        summary_path = art_dir / "summary_metrics.json"
        if not summary_path.is_file():
            continue
        with summary_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        summaries[arm_name] = data

        val_m = data.get("validation_metrics", {})
        int_m = data.get("internal_test_metrics", {})
        int_ci = data.get("internal_test_ci", {}).get("auc_ci", [None, None])
        ext_m = data.get("external_tn5000_primary_metrics", {})
        ext_ci = data.get("external_tn5000_primary_ci", {}).get("auc_ci", [None, None])
        ext_full = data.get("external_tn5000_full_metrics", {})

        rows.append({
            "arm": arm_name,
            "preprocess_profile": "p_nyul",
            "condition": condition,
            "seed": data.get("seed"),
            "best_epoch": data.get("best_epoch"),
            "locked_threshold": data.get("locked_threshold"),
            "val_auc": val_m.get("auc"),
            "thyroidxl_test_auc": int_m.get("auc"),
            "thyroidxl_test_ci_low": int_ci[0],
            "thyroidxl_test_ci_high": int_ci[1],
            "tn5000_primary_auc": ext_m.get("auc"),
            "tn5000_primary_ci_low": ext_ci[0],
            "tn5000_primary_ci_high": ext_ci[1],
            "tn5000_primary_sensitivity": ext_m.get("sensitivity"),
            "tn5000_primary_specificity": ext_m.get("specificity"),
            "tn5000_primary_balanced_accuracy": ext_m.get("balanced_accuracy"),
            "tn5000_primary_f1": ext_m.get("f1"),
            "tn5000_primary_accuracy": ext_m.get("accuracy"),
            "tn5000_primary_tp": ext_m.get("tp"),
            "tn5000_primary_fp": ext_m.get("fp"),
            "tn5000_primary_tn": ext_m.get("tn"),
            "tn5000_primary_fn": ext_m.get("fn"),
            "tn5000_full_auc": ext_full.get("auc"),
        })

    json_out = root / "comparison_summary.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": utc_timestamp(),
                "seed": args.seed,
                "nyul_landmarks": args.nyul_landmarks,
                "runs": summaries,
                "table": rows,
            },
            f,
            indent=2,
        )
        f.write("\n")

    if rows:
        csv_out = root / "comparison_summary.csv"
        with csv_out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # Also write a 4-row split-by-split table matching the team report layout
    split_defs = (
        ("ThyroidXL validation", 1906, "validation_metrics", None),
        ("ThyroidXL test", 2094, "internal_test_metrics", "internal_test_ci"),
        ("TN5000 primary test", 999, "external_tn5000_primary_metrics", "external_tn5000_primary_ci"),
        ("TN5000 full test", 1000, "external_tn5000_full_metrics", None),
    )
    split_rows: List[Dict[str, object]] = []
    for split_label, n_images, metric_key, ci_key in split_defs:
        entry: Dict[str, object] = {
            "evaluation_set": split_label,
            "num_images": n_images,
        }
        for arm_name, _ in specs:
            data = summaries.get(arm_name, {})
            m = data.get(metric_key, {}) or {}
            ci = (data.get(ci_key, {}) or {}).get("auc_ci", [None, None]) if ci_key else [None, None]
            entry[f"{arm_name}_locked_threshold"] = data.get("locked_threshold")
            entry[f"{arm_name}_auc"] = m.get("auc")
            entry[f"{arm_name}_auc_ci_low"] = ci[0]
            entry[f"{arm_name}_auc_ci_high"] = ci[1]
            entry[f"{arm_name}_accuracy"] = m.get("accuracy")
            entry[f"{arm_name}_sensitivity"] = m.get("sensitivity")
            entry[f"{arm_name}_specificity"] = m.get("specificity")
            entry[f"{arm_name}_balanced_accuracy"] = m.get("balanced_accuracy")
            entry[f"{arm_name}_f1"] = m.get("f1")
            entry[f"{arm_name}_tp"] = m.get("tp")
            entry[f"{arm_name}_fp"] = m.get("fp")
            entry[f"{arm_name}_tn"] = m.get("tn")
            entry[f"{arm_name}_fn"] = m.get("fn")
        split_rows.append(entry)

    if split_rows:
        split_csv = root / "split_metrics_table.csv"
        with split_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(split_rows[0].keys()))
            writer.writeheader()
            writer.writerows(split_rows)


def execute(args) -> int:
    specs = selected_specs(args.only)

    if args.dry_run:
        for arm_name, condition in specs:
            print(f"{arm_name}: {format_cmd(build_train_command(args, arm_name, condition))}")
        for arm_name, condition in specs:
            print(
                f"{arm_name} ThyroidXL test evaluate-only: "
                f"{format_cmd(build_internal_eval_command(args, arm_name, condition))}"
            )
        for arm_name, condition in specs:
            print(
                f"{arm_name} TN5000 evaluate-only: "
                f"{format_cmd(build_external_eval_command(args, arm_name, condition))}"
            )
        return 0

    if not THYROIDXL_CSV.is_file():
        ensure_thyroidxl_manifest()
    landmarks_file = WORKSPACE / args.nyul_landmarks if not Path(args.nyul_landmarks).is_absolute() else Path(args.nyul_landmarks)
    if not landmarks_file.is_file():
        raise FileNotFoundError(f"Nyul landmarks file is missing: {landmarks_file}")
    if not TN5000_CSV.is_file():
        raise FileNotFoundError(f"TN5000 canonical manifest is missing: {TN5000_CSV}")
    if not TN5000_ZIP.is_file():
        raise FileNotFoundError(f"TN5000 archive is missing: {TN5000_ZIP}")

    root = resolve_output_root(args.output_dir)
    if root.exists() and not args.resume:
        raise FileExistsError(
            f"Output directory already exists: '{root}'. "
            "Pass a new --output-dir or use --resume to continue."
        )
    root.mkdir(parents=True, exist_ok=True)

    # 1. Sequential validation-only training
    for arm_name, condition in specs:
        art_dir = run_artifact_dir(args.output_dir, arm_name, condition, args.seed)
        summary_path = art_dir / "summary_metrics.json"
        if args.resume and summary_path.is_file():
            print(f"\n[{arm_name}] Resuming: found existing {summary_path}.", flush=True)
            continue

        print(f"\n[{arm_name}] Starting.", flush=True)
        rc = run_and_tee(
            build_train_command(args, arm_name, condition),
            art_dir / "train.log",
        )
        if rc != 0:
            raise RuntimeError(f"[{arm_name}] Training failed with exit code {rc}.")
        print(f"[{arm_name}] Metrics and checkpoint saved under {art_dir}.", flush=True)

    # 2. Create TN5000 lock record before touching held-out splits
    lock_entries = []
    for arm_name, condition in specs:
        art_dir = run_artifact_dir(args.output_dir, arm_name, condition, args.seed)
        with (art_dir / "summary_metrics.json").open("r", encoding="utf-8") as f:
            summary = json.load(f)
        ckpt_path = WORKSPACE / summary["checkpoint_path"]
        lock_entries.append({
            "arm": arm_name,
            "preprocess_profile": "p_nyul",
            "condition": condition,
            "best_epoch": summary["best_epoch"],
            "locked_threshold": summary["locked_threshold"],
            "validation_roc_auc": summary["validation_metrics"]["auc"],
            "checkpoint_path": summary["checkpoint_path"],
            "checkpoint_sha256": sha256_file(ckpt_path),
            "config_hash": summary["config_hash"],
        })

    lock_path = root / "nyul_comparison_lock_record.json"
    with lock_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "locked_at": utc_timestamp(),
                "seed": args.seed,
                "selection_metric": "ThyroidXL validation ROC-AUC",
                "tn5000_selection_used": False,
                "thyroidxl_manifest_sha256": sha256_file(THYROIDXL_CSV),
                "tn5000_manifest_sha256": sha256_file(TN5000_CSV),
                "tn5000_archive_sha256": sha256_file(TN5000_ZIP),
                "nyul_landmarks_sha256": sha256_file(landmarks_file),
                "arms": lock_entries,
            },
            f,
            indent=2,
        )
        f.write("\n")

    # 3. Held-out ThyroidXL internal test evaluate-only
    for arm_name, condition in specs:
        art_dir = run_artifact_dir(args.output_dir, arm_name, condition, args.seed)
        print(f"\n[{arm_name}] Evaluating locked checkpoint on ThyroidXL held-out test.", flush=True)
        rc = run_and_tee(
            build_internal_eval_command(args, arm_name, condition),
            art_dir / "thyroidxl_test_eval.log",
        )
        if rc != 0:
            raise RuntimeError(f"[{arm_name}] ThyroidXL test evaluation failed with exit code {rc}.")

    # 4. External TN5000 evaluate-only
    for arm_name, condition in specs:
        art_dir = run_artifact_dir(args.output_dir, arm_name, condition, args.seed)
        print(f"\n[{arm_name}] Evaluating locked checkpoint on TN5000.", flush=True)
        rc = run_and_tee(
            build_external_eval_command(args, arm_name, condition),
            art_dir / "tn5000_eval.log",
        )
        if rc != 0:
            raise RuntimeError(f"[{arm_name}] TN5000 evaluation failed with exit code {rc}.")
        print(f"[{arm_name}] TN5000 metrics saved in {art_dir}.", flush=True)

    write_summary_files(root, specs, args)
    print(f"\nComparison summary written to: {root / 'comparison_summary.csv'}", flush=True)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--nyul-landmarks",
        default=DEFAULT_NYUL_LANDMARKS.as_posix(),
        help="Frozen ThyroidXL-train Nyul landmarks JSON.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/models/nyul_augmentation_comparison",
        help="Workspace-relative output directory.",
    )
    parser.add_argument(
        "--only",
        choices=("all", "run3_nyul", "run4_nyul_plus_augmentation"),
        default="all",
        help="Run both Nyul arms sequentially (default) or a single arm.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume in an existing --output-dir.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("--epochs and --batch-size must be positive; --num-workers cannot be negative.")

    try:
        raise SystemExit(execute(args))
    except (FileExistsError, FileNotFoundError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
