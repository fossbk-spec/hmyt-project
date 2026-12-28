#!/usr/bin/env python3
"""Run the three-profile, shared-seed v2.0 preprocessing screening."""

import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

from scripts.data_loading.build_canonical_manifests import ensure_thyroidxl_manifest
from scripts.training.provenance import (
    build_provenance,
    sha256_file,
    training_code_paths,
)


WORKSPACE = Path(__file__).resolve().parents[2]
THYROIDXL_CSV = WORKSPACE / "outputs" / "extracted" / "thyroidxl_canonical_manifest.csv"
TN5000_CSV = WORKSPACE / "outputs" / "extracted" / "tn5000_canonical_manifest.csv"
TN5000_ZIP = WORKSPACE / "data" / "TN5000_forReview.zip"
DEFAULT_NYUL_LANDMARKS = WORKSPACE / "outputs" / "preprocessing" / "nyul_landmarks.json"
SCREENING_PROFILES = ("p_base", "p_percentile", "p_nyul")
PAIRWISE_PROFILE_PAIRS = (
    ("p_percentile", "p_nyul"),
)
def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def output_root(args) -> Path:
    output_path = Path(args.output_dir)
    if output_path.is_absolute() or ".." in output_path.parts:
        raise ValueError("--output-dir must be a workspace-relative path without '..'.")
    return WORKSPACE / output_path


def run_directory(args, profile: str) -> Path:
    return output_root(args) / f"{profile}_v16_C0_none_seed{args.seed}"


def training_arguments(args, profile: str) -> Dict[str, object]:
    return {
        "condition": "C0_none",
        "augmentation_profile": "v16",
        "preprocess_profile": profile,
        "nyul_landmarks": args.nyul_landmarks if profile == "p_nyul" else None,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.learning_rate,
        "weight_decay": args.weight_decay,
        "num_workers": args.num_workers,
        "cpu": args.cpu,
        "output_dir": args.output_dir,
        "evaluate_external": False,
        "validation_only": True,
    }


def build_command(args, profile: str) -> List[str]:
    command = [
        sys.executable,
        "-m",
        "scripts.training.train",
        "--condition",
        "C0_none",
        "--augmentation-profile",
        "v16",
        "--preprocess-profile",
        profile,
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
        args.output_dir,
        "--validation-only",
    ]
    if profile == "p_nyul":
        command.extend(["--nyul-landmarks", args.nyul_landmarks])
    if args.cpu:
        command.append("--cpu")
    return command


def build_external_evaluation_command(args, profile: str) -> List[str]:
    command = [
        sys.executable,
        "-m",
        "scripts.training.train",
        "--condition",
        "C0_none",
        "--augmentation-profile",
        "v16",
        "--preprocess-profile",
        profile,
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
        args.output_dir,
        "--evaluate-external",
        "--evaluate-only",
    ]
    if profile == "p_nyul":
        command.extend(["--nyul-landmarks", args.nyul_landmarks])
    if args.cpu:
        command.append("--cpu")
    return command


def build_internal_test_evaluation_command(args, profile: str) -> List[str]:
    command = [
        sys.executable,
        "-m",
        "scripts.training.train",
        "--condition",
        "C0_none",
        "--augmentation-profile",
        "v16",
        "--preprocess-profile",
        profile,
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
        args.output_dir,
        "--evaluate-internal-test-only",
    ]
    if profile == "p_nyul":
        command.extend(["--nyul-landmarks", args.nyul_landmarks])
    if args.cpu:
        command.append("--cpu")
    return command


def create_registry(args) -> List[Dict[str, object]]:
    records = []
    for profile in SCREENING_PROFILES:
        arguments = training_arguments(args, profile)
        input_paths = [Path(args.nyul_landmarks)] if profile == "p_nyul" else []
        provenance = build_provenance(
            arguments,
            WORKSPACE,
            THYROIDXL_CSV,
            training_code_paths(WORKSPACE),
            input_paths,
        )
        records.append({
            "run_id": f"preprocess_screen_{profile}_seed{args.seed}",
            "seed": args.seed,
            "condition": "C0_none",
            "augmentation_profile": "v16",
            "preprocess_profile": profile,
            "status": "planned",
            "config_hash": provenance["config_hash"],
            "manifest_hash": provenance["manifest_hash"],
            "code_revision": provenance["code_revision"],
            "code_sha256": provenance["code_sha256"],
            "device": None,
            "started_at": None,
            "finished_at": None,
            "summary_metrics_path": None,
            "checkpoint_path": None,
            "validation_prediction_path": None,
            "log_path": None,
            "best_epoch": None,
            "validation_metrics": None,
            "locked_threshold": None,
            "attempts": [],
            "failure_reason": None,
        })
    return records


def write_registry(registry_path: Path, records: List[Dict[str, object]]) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = registry_path.with_suffix(registry_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file_handle:
        json.dump(records, file_handle, indent=2)
        file_handle.write("\n")
    temporary_path.replace(registry_path)


def load_resume_registry(
    registry_path: Path,
    expected_records: List[Dict[str, object]],
) -> List[Dict[str, object]]:
    with registry_path.open("r", encoding="utf-8") as file_handle:
        existing_records = json.load(file_handle)
    if not isinstance(existing_records, list):
        raise ValueError(f"Invalid run registry format: {registry_path}")

    existing_by_id = {record.get("run_id"): record for record in existing_records}
    expected_by_id = {record["run_id"]: record for record in expected_records}
    if set(existing_by_id) != set(expected_by_id):
        raise ValueError("Existing registry does not contain exactly the three screening runs.")

    for run_id, expected in expected_by_id.items():
        existing = existing_by_id[run_id]
        if (
            existing.get("config_hash") != expected["config_hash"]
            or existing.get("manifest_hash") != expected["manifest_hash"]
        ):
            raise ValueError(
                f"Run config or manifest changed for {run_id}; "
                "do not resume this registry with a different experiment."
            )
    return [existing_by_id[record["run_id"]] for record in expected_records]


def complete_run(record: Dict[str, object], args) -> bool:
    profile = str(record["preprocess_profile"])
    metrics_path = run_directory(args, profile) / "summary_metrics.json"
    if not metrics_path.is_file():
        record["failure_reason"] = "Training summary metrics are missing."
        return False

    with metrics_path.open("r", encoding="utf-8") as file_handle:
        metrics = json.load(file_handle)
    if (
        metrics.get("config_hash") != record["config_hash"]
        or metrics.get("manifest_hash") != record["manifest_hash"]
    ):
        record["failure_reason"] = "Training summary provenance does not match the registry."
        return False
    if metrics.get("condition") != "C0_none" or metrics.get("seed") != args.seed:
        record["failure_reason"] = "Training summary does not match the screening condition and seed."
        return False
    if metrics.get("hyperparameters", {}).get("validation_only") is not True:
        record["failure_reason"] = "Training summary was not produced in validation-only mode."
        return False

    required_artifacts = (
        metrics.get("checkpoint_path"),
        metrics.get("validation_prediction_path"),
    )
    if any(not path for path in required_artifacts):
        record["failure_reason"] = "Training summary does not list all required artifacts."
        return False
    artifact_paths = [WORKSPACE / path for path in required_artifacts]
    if any(not path.is_file() for path in artifact_paths):
        record["failure_reason"] = "A required checkpoint or validation prediction is missing."
        return False
    if (
        metrics.get("checkpoint_sha256") != sha256_file(artifact_paths[0])
        or metrics.get("validation_prediction_sha256") != sha256_file(artifact_paths[1])
    ):
        record["failure_reason"] = "Checkpoint or validation prediction hash does not match the summary."
        return False

    validation_metrics = metrics.get("validation_metrics")
    if not isinstance(validation_metrics, dict):
        record["failure_reason"] = "Validation metrics are missing from the training summary."
        return False

    record.update({
        "summary_metrics_path": str(metrics_path.relative_to(WORKSPACE)),
        "checkpoint_path": metrics["checkpoint_path"],
        "validation_prediction_path": metrics["validation_prediction_path"],
        "best_epoch": metrics["best_epoch"],
        "validation_metrics": validation_metrics,
        "locked_threshold": metrics["locked_threshold"],
        "device": metrics["device"],
        "failure_reason": None,
    })
    return True


def build_comparison(records: Sequence[Dict[str, object]], seed: int) -> Dict[str, object]:
    by_profile = {str(record["preprocess_profile"]): record for record in records}
    rows = []
    auc_by_profile = {}
    for profile in SCREENING_PROFILES:
        record = by_profile[profile]
        metrics = record["validation_metrics"]
        if not isinstance(metrics, dict):
            raise ValueError(f"Validation metrics are missing for {profile}.")
        auc = float(metrics["auc"])
        if not math.isfinite(auc):
            raise ValueError(f"Validation ROC-AUC is not finite for {profile}; cannot rank profiles.")
        auc_by_profile[profile] = auc
        row = {
            "profile": profile,
            "seed": seed,
            "validation_roc_auc": auc,
            "delta_auc_vs_p_base": auc - auc_by_profile.get("p_base", auc)
            if profile != "p_base"
            else 0.0,
            "validation_accuracy": float(metrics["accuracy"]),
            "validation_balanced_accuracy": float(metrics["balanced_accuracy"]),
            "validation_sensitivity": float(metrics["sensitivity"]),
            "validation_specificity": float(metrics["specificity"]),
            "locked_threshold": float(record["locked_threshold"]),
            "best_epoch": int(record["best_epoch"]),
            "thyroidxl_test_roc_auc": None,
            "thyroidxl_test_sensitivity": None,
            "thyroidxl_test_specificity": None,
            "tn5000_primary_roc_auc": None,
            "tn5000_primary_sensitivity": None,
            "tn5000_primary_specificity": None,
            "tn5000_full_roc_auc": None,
        }
        summary_path_value = record.get("summary_metrics_path")
        if summary_path_value:
            summary_path = WORKSPACE / str(summary_path_value)
            if summary_path.is_file():
                with summary_path.open("r", encoding="utf-8") as file_handle:
                    summary = json.load(file_handle)
                primary = summary.get("external_tn5000_primary_metrics")
                full = summary.get("external_tn5000_full_metrics")
                internal_test = summary.get("internal_test_metrics")
                if isinstance(internal_test, dict):
                    row["thyroidxl_test_roc_auc"] = float(internal_test["auc"])
                    row["thyroidxl_test_sensitivity"] = float(internal_test["sensitivity"])
                    row["thyroidxl_test_specificity"] = float(internal_test["specificity"])
                if isinstance(primary, dict):
                    row["tn5000_primary_roc_auc"] = float(primary["auc"])
                    row["tn5000_primary_sensitivity"] = float(primary["sensitivity"])
                    row["tn5000_primary_specificity"] = float(primary["specificity"])
                if isinstance(full, dict):
                    row["tn5000_full_roc_auc"] = float(full["auc"])
        rows.append(row)

    base_auc = auc_by_profile["p_base"]
    for row in rows:
        row["delta_auc_vs_p_base"] = row["validation_roc_auc"] - base_auc

    pairwise = [
        {
            "profile_a": left,
            "profile_b": right,
            "delta_auc_a_minus_b": auc_by_profile[left] - auc_by_profile[right],
        }
        for left, right in PAIRWISE_PROFILE_PAIRS
    ]
    leader = min(
        SCREENING_PROFILES,
        key=lambda profile: (-auc_by_profile[profile], SCREENING_PROFILES.index(profile)),
    )
    return {
        "seed": seed,
        "augmentation_profile": "v16",
        "condition": "C0_none",
        "selection_metric": "validation ROC-AUC",
        "interpretation": "Single-seed screening result; not evidence of seed-robust improvement.",
        "screening_leader": leader,
        "profiles": rows,
        "candidate_pairwise_auc_differences": pairwise,
    }


def write_comparison(output_path: Path, comparison: Dict[str, object]) -> None:
    with output_path.open("w", encoding="utf-8") as file_handle:
        json.dump(comparison, file_handle, indent=2)
        file_handle.write("\n")

    rows = comparison["profiles"]
    with output_path.with_name("preprocessing_screening_comparison.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file_handle:
        fieldnames = (
            "profile",
            "seed",
            "validation_roc_auc",
            "delta_auc_vs_p_base",
            "validation_accuracy",
            "validation_balanced_accuracy",
            "validation_sensitivity",
            "validation_specificity",
            "locked_threshold",
            "best_epoch",
            "thyroidxl_test_roc_auc",
            "thyroidxl_test_sensitivity",
            "thyroidxl_test_specificity",
            "tn5000_primary_roc_auc",
            "tn5000_primary_sensitivity",
            "tn5000_primary_specificity",
            "tn5000_full_roc_auc",
        )
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with output_path.with_name("preprocessing_screening_pairwise_auc.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=("profile_a", "profile_b", "delta_auc_a_minus_b"),
        )
        writer.writeheader()
        writer.writerows(comparison["candidate_pairwise_auc_differences"])


def execute(args) -> int:
    root = output_root(args)
    registry_path = root / "preprocessing_screening_registry.json"
    comparison_path = root / "preprocessing_screening_comparison.json"

    if args.dry_run:
        for profile in SCREENING_PROFILES:
            print(subprocess.list2cmdline(build_command(args, profile)))
        if args.evaluate_tn5000:
            print("ThyroidXL held-out test evaluation commands (after lock):")
            for profile in SCREENING_PROFILES:
                print(subprocess.list2cmdline(build_internal_test_evaluation_command(args, profile)))
            print("TN5000 evaluation commands (after the three runs and lock record):")
            for profile in SCREENING_PROFILES:
                print(subprocess.list2cmdline(build_external_evaluation_command(args, profile)))
        return 0

    if not THYROIDXL_CSV.is_file():
        # Built automatically from the ThyroidXL folders under data/ when missing.
        ensure_thyroidxl_manifest()
    if not Path(args.nyul_landmarks).is_file():
        # Fit the frozen train-only landmarks automatically when they do not exist yet.
        print("Nyul landmarks not found; fitting them from ThyroidXL-train.")
        subprocess.run(
            [sys.executable, "-m", "scripts.preprocessing.fit_nyul_landmarks"],
            cwd=WORKSPACE,
            check=True,
        )
        if not Path(args.nyul_landmarks).is_file():
            raise FileNotFoundError(
                f"Frozen Nyul landmarks still not found at {args.nyul_landmarks} after fitting."
            )

    expected_records = create_registry(args)
    if registry_path.exists():
        if not args.resume:
            raise FileExistsError(
                f"Run registry already exists: {registry_path}. Use --resume to preserve it."
            )
        records = load_resume_registry(registry_path, expected_records)
    else:
        if args.resume:
            raise FileNotFoundError(f"Cannot resume; run registry not found: {registry_path}")
        existing_runs = [
            str(run_directory(args, profile))
            for profile in SCREENING_PROFILES
            if run_directory(args, profile).exists()
        ]
        if existing_runs:
            raise FileExistsError(
                "Screening output directories already exist without a registry: "
                + ", ".join(existing_runs)
            )
        records = expected_records
        write_registry(registry_path, records)

    for record in records:
        if record["status"] == "complete":
            if complete_run(record, args):
                continue
            record["status"] = "failed"
            write_registry(registry_path, records)

        if record["status"] in ("failed", "running") and not args.retry_failed:
            continue

        profile = str(record["preprocess_profile"])
        attempts = record["attempts"]
        attempt_number = len(attempts) + 1
        run_dir = run_directory(args, profile)
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = run_dir / f"attempt_{attempt_number:02d}.log"
        started_at = utc_timestamp()
        attempt: Dict[str, object] = {
            "attempt": attempt_number,
            "started_at": started_at,
            "finished_at": None,
            "return_code": None,
            "log_path": str(log_path.relative_to(WORKSPACE)),
        }
        record["status"] = "running"
        record["started_at"] = started_at
        record["finished_at"] = None
        record["log_path"] = attempt["log_path"]
        record["failure_reason"] = None
        attempts.append(attempt)
        write_registry(registry_path, records)

        try:
            with log_path.open("w", encoding="utf-8") as log_file:
                process = subprocess.run(
                    build_command(args, profile),
                    cwd=str(WORKSPACE),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            attempt["return_code"] = process.returncode
            if process.returncode != 0:
                record["failure_reason"] = f"Training command returned {process.returncode}."
            else:
                complete_run(record, args)
        except OSError as error:
            record["failure_reason"] = f"Could not start training command: {error}"

        finished_at = utc_timestamp()
        attempt["finished_at"] = finished_at
        record["finished_at"] = finished_at
        record["status"] = "complete" if record["failure_reason"] is None else "failed"
        write_registry(registry_path, records)
        print(f"{record['run_id']}: {record['status']}")

    unfinished = [record for record in records if record["status"] != "complete"]
    if unfinished:
        print(f"Screening incomplete; see run registry: {registry_path}")
        return 1

    comparison = build_comparison(records, args.seed)
    if args.evaluate_tn5000:
        if not TN5000_CSV.is_file():
            raise FileNotFoundError(
                f"TN5000 canonical manifest is missing: {TN5000_CSV}"
            )
        if not TN5000_ZIP.is_file():
            raise FileNotFoundError(
                f"TN5000 archive is missing: {TN5000_ZIP}"
            )

        lock_path = root / "preprocessing_screening_tn5000_lock.json"
        lock_record = {
            "locked_at": utc_timestamp(),
            "seed": args.seed,
            "selection_metric": "ThyroidXL validation ROC-AUC",
            "screening_leader": comparison["screening_leader"],
            "tn5000_selection_used": False,
            "thyroidxl_manifest_sha256": sha256_file(THYROIDXL_CSV),
            "tn5000_manifest_sha256": sha256_file(TN5000_CSV),
            "tn5000_archive_sha256": sha256_file(TN5000_ZIP),
            "profiles": [],
        }
        for record in records:
            lock_record["profiles"].append({
                "profile": record["preprocess_profile"],
                "checkpoint_path": record["checkpoint_path"],
                "checkpoint_sha256": sha256_file(WORKSPACE / str(record["checkpoint_path"])),
                "locked_threshold": record["locked_threshold"],
                "validation_roc_auc": record["validation_metrics"]["auc"],
                "best_epoch": record["best_epoch"],
                "config_hash": record["config_hash"],
            })
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_temporary_path = lock_path.with_suffix(lock_path.suffix + ".tmp")
        with lock_temporary_path.open("w", encoding="utf-8") as file_handle:
            json.dump(lock_record, file_handle, indent=2)
            file_handle.write("\n")
        lock_temporary_path.replace(lock_path)

        for record in records:
            profile = str(record["preprocess_profile"])
            run_dir = run_directory(args, profile)
            run_dir.mkdir(parents=True, exist_ok=True)
            internal_log_path = run_dir / "thyroidxl_test_evaluate_only.log"
            print(f"Evaluating {profile} checkpoint on the locked ThyroidXL held-out test split.")
            with internal_log_path.open("w", encoding="utf-8") as log_file:
                internal_process = subprocess.run(
                    build_internal_test_evaluation_command(args, profile),
                    cwd=str(WORKSPACE),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if internal_process.returncode != 0:
                raise RuntimeError(
                    f"ThyroidXL test evaluation failed for {profile}; see "
                    f"{internal_log_path.relative_to(WORKSPACE)}"
                )

            log_path = run_dir / "tn5000_evaluate_only.log"
            print(f"Evaluating {profile} checkpoint on locked TN5000 primary/full sets.")
            with log_path.open("w", encoding="utf-8") as log_file:
                process = subprocess.run(
                    build_external_evaluation_command(args, profile),
                    cwd=str(WORKSPACE),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if process.returncode != 0:
                raise RuntimeError(
                    f"TN5000 evaluation failed for {profile}; see {log_path.relative_to(WORKSPACE)}"
                )

        comparison = build_comparison(records, args.seed)

    write_comparison(comparison_path, comparison)
    print(f"Screening leader by validation ROC-AUC: {comparison['screening_leader']}")
    print(f"Profile comparison: {comparison_path.with_suffix('.csv')}")
    print(f"Pairwise candidate differences: {root / 'preprocessing_screening_pairwise_auc.csv'}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, help="Pre-registered shared seed for all three profiles.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--nyul-landmarks",
        default=str(DEFAULT_NYUL_LANDMARKS),
        help="Frozen ThyroidXL-train Nyul landmarks generated before screening.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/models/preprocessing_screening",
        help="Workspace-relative directory for screening run artifacts.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume a matching existing run registry.")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry failed/interrupted runs; requires --resume.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print all three commands without running training.")
    parser.add_argument(
        "--evaluate-tn5000",
        action="store_true",
        help="After all three training runs complete, evaluate every locked checkpoint on TN5000 primary/full sets.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("--epochs and --batch-size must be positive; --num-workers cannot be negative.")
    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume.")
    landmarks_path = Path(args.nyul_landmarks)
    if not landmarks_path.is_absolute():
        landmarks_path = WORKSPACE / landmarks_path
    args.nyul_landmarks = str(landmarks_path.resolve())

    try:
        output_root(args)
    except ValueError as error:
        parser.error(str(error))
    try:
        raise SystemExit(execute(args))
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
