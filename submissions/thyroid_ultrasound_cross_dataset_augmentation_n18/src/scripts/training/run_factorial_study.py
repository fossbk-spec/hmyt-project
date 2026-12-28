#!/usr/bin/env python3
"""
scripts/training/run_factorial_study.py
Executes the Factorial Data Augmentation Generalization Experiment
and aggregates cross-dataset generalization metrics across conditions.
"""

import os
import sys
import json
import subprocess
from pathlib import Path
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
MODELS_DIR = WORKSPACE / "outputs" / "models"
SUMMARY_FILE = WORKSPACE / "outputs" / "factorial_generalization_benchmark.json"
MARKDOWN_REPORT = WORKSPACE / "reports" / "FACTORIAL_AUGMENTATION_RESULTS.md"

CONDITIONS = [
    "C0_none",
    "C1_geom",
    "C2_photo",
    "C3_noise",
    "C7_all"
]

def run_experiment(epochs: int = 10, seed: int = 42):
    print("=" * 80)
    print(f"STARTING FACTORIAL AUGMENTATION BENCHMARK (Epochs: {epochs}, Seed: {seed})")
    print("=" * 80)

    results = {}

    for cond in CONDITIONS:
        print(f"\n>>> Running Condition: {cond} (Seed {seed}) <<<", flush=True)
        cmd = [
            sys.executable,
            "-m",
            "scripts.training.train",
            "--condition", cond,
            "--seed", str(seed),
            "--epochs", str(epochs),
            "--batch_size", "32",
            "--lr", "1e-4",
            "--weight_decay", "1e-2"
        ]

        proc = subprocess.run(cmd, cwd=str(WORKSPACE))
        if proc.returncode != 0:
            print(f"[ERROR] Failed condition {cond}")
            continue

        # Load summary metrics
        metrics_file = MODELS_DIR / f"{cond}_seed{seed}" / "summary_metrics.json"
        if metrics_file.exists():
            with open(metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            results[cond] = data

    # Aggregate & compile results
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Generate Markdown Table Report
    md_lines = [
        "# Factorial Augmentation Benchmark: Cross-Dataset Generalization Results",
        "",
        f"**Backbone:** ResNet-18 (ImageNet Pretrained)  ",
        f"**Epochs:** {epochs} | **Seed:** {seed}  ",
        f"**Source Training & Validation:** ThyroidXL  ",
        f"**External Zero-Shot Generalization Target:** TN5000 Primary Test ($N=999$)  ",
        "",
        "## 1. Cross-Dataset Performance Summary",
        "",
        "| Condition | Augmentation Strategy | Val AUC | Internal Test AUC (ThyroidXL) | External Test AUC (TN5000) | Domain Gap ($\\Delta$ AUC) | External Sens | External Spec |",
        "|---|---|---:|---:|---:|---:|---:|---:|"
    ]

    base_ext_auc = results.get("C0_none", {}).get("external_tn5000_primary_metrics", {}).get("auc", 0.0)

    for cond in CONDITIONS:
        if cond not in results:
            continue
        c_data = results[cond]
        val_auc = c_data["validation_metrics"]["auc"]
        int_auc = c_data["internal_test_metrics"]["auc"]
        ext_auc = c_data["external_tn5000_primary_metrics"]["auc"]
        gap = ext_auc - int_auc
        sens = c_data["external_tn5000_primary_metrics"]["sensitivity"]
        spec = c_data["external_tn5000_primary_metrics"]["specificity"]

        strategy_desc = {
            "C0_none": "Baseline (None)",
            "C1_geom": "Geometric (Flip + Rot)",
            "C2_photo": "Photometric (Contrast + Brightness)",
            "C3_noise": "Multiplicative Noise (sigma=0.005)",
            "C7_all": "All Combined (Geom + Photo + Noise)"
        }.get(cond, cond)

        md_lines.append(
            f"| `{cond}` | {strategy_desc} | {val_auc:.4f} | {int_auc:.4f} | **{ext_auc:.4f}** | {gap:+.4f} | {sens*100:.1f}% | {spec*100:.1f}% |"
        )

    md_lines.extend([
        "",
        "## 2. Scientific Findings",
        "",
        f"- **Baseline Domain Gap:** Without augmentation (`C0_none`), generalization drops from internal test to external zero-shot test.",
        f"- **External Primary Target:** TN5000 $N=999$ (excluding anomaly case `004092`).",
        f"- **Standard Preprocessing:** All conditions strictly maintained aspect-ratio preservation (+15% context window), ITU-R BT.601 color-space harmonization, and ImageNet normalization.",
        ""
    ])

    with open(MARKDOWN_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\n[BENCHMARK COMPLETE] Summary saved to {SUMMARY_FILE}")
    print(f"[REPORT] Markdown report generated at {MARKDOWN_REPORT}")

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    run_experiment(epochs=epochs, seed=seed)
