#!/usr/bin/env python3
"""Train and compare validation-only Gaussian high-pass sigma 3/5/7 runs."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


WORKSPACE = Path(__file__).resolve().parents[2]
PROFILES = ("p_hp_sigma3", "p_hp_sigma5", "p_hp_sigma7")
SIGMAS = {"p_hp_sigma3": 3, "p_hp_sigma5": 5, "p_hp_sigma7": 7}


def build_command(args, profile: str) -> List[str]:
    command = [
        sys.executable,
        "-u",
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
    if args.cpu:
        command.append("--cpu")
    return command


def run_directory(args, profile: str) -> Path:
    return (
        WORKSPACE
        / args.output_dir
        / f"{profile}_v16_C0_none_seed{args.seed}"
    )


def write_comparison(args) -> Path:
    rows: List[Dict[str, object]] = []
    for profile in PROFILES:
        run_dir = run_directory(args, profile)
        summary_path = run_dir / "summary_metrics.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Training summary is missing: {summary_path}")
        with summary_path.open("r", encoding="utf-8") as file_handle:
            summary = json.load(file_handle)
        run_config = summary.get("hyperparameters", {})
        if run_config.get("preprocess_profile") != profile:
            raise ValueError(f"Unexpected preprocessing profile in {summary_path}.")
        if run_config.get("validation_only") is not True:
            raise ValueError(f"Run was not validation-only: {summary_path}")
        metrics = summary["validation_metrics"]
        rows.append({
            "experiment": f"HP-{PROFILES.index(profile) + 1}",
            "sigma": SIGMAS[profile],
            "augmentation": "No",
            "seed": args.seed,
            "best_epoch": summary["best_epoch"],
            "validation_auc": metrics["auc"],
            "validation_threshold": summary["locked_threshold"],
            "sensitivity": metrics["sensitivity"],
            "specificity": metrics["specificity"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "run_dir": str(run_dir.relative_to(WORKSPACE)),
        })

    baseline_auc = rows[0]["validation_auc"]
    for row in rows:
        row["delta_auc_vs_sigma3"] = row["validation_auc"] - baseline_auc

    output_path = WORKSPACE / args.output_dir / "highpass_screening_validation.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training.")
    parser.add_argument(
        "--output-dir",
        default="outputs/models/highpass_screening",
        help="Workspace-relative output directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all three validation-only commands without training.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.is_absolute() or ".." in output_dir.parts:
        parser.error("--output-dir must be workspace-relative and cannot contain '..'.")
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch-size must be positive; num-workers cannot be negative.")

    commands = [(profile, build_command(args, profile)) for profile in PROFILES]
    if args.dry_run:
        for profile, command in commands:
            print(f"{profile}: {' '.join(command)}")
        return

    existing_runs = [
        str(run_directory(args, profile))
        for profile in PROFILES
        if run_directory(args, profile).exists()
    ]
    if existing_runs:
        raise FileExistsError(
            "Refusing to overwrite existing screening run directories: "
            + ", ".join(existing_runs)
        )

    for profile, command in commands:
        print(f"\nRunning {profile} (sigma={SIGMAS[profile]})", flush=True)
        subprocess.run(command, cwd=WORKSPACE, check=True)

    comparison_path = write_comparison(args)
    print(f"\nValidation comparison saved to: {comparison_path}")


if __name__ == "__main__":
    main()
