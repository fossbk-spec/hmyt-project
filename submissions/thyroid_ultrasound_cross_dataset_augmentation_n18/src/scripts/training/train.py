#!/usr/bin/env python3
"""
scripts/training/train.py
End-to-End Training & Cross-Dataset Evaluation Pipeline.
Strictly implements Research Protocol v1.6 Sections 9, 10, 11, and 12.
"""

import sys
import json
import csv
import time
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import __version__ as PILLOW_VERSION
from torchvision import __version__ as TORCHVISION_VERSION

from scripts.data_loading.dataset import (
    ThyroidXLDataset,
    TN5000Dataset,
    UltrasoundAugmentor,
)
from scripts.modeling.model import ThyroidResNet18, get_weighted_bce_loss
from scripts.modeling.metrics import (
    compute_roc_auc,
    find_optimal_threshold_youden,
    compute_classification_metrics,
    bootstrap_ci
)
from scripts.preprocessing.preprocess import NYUL_PERCENTILES, UnifiedThyroidPreprocessor
from scripts.training.experiment_config import FACTORIAL_CONDITIONS, PREPROCESS_PROFILES
from scripts.data_loading.build_canonical_manifests import ensure_thyroidxl_manifest
from scripts.training.provenance import build_provenance, sha256_file, training_code_paths

WORKSPACE = Path(__file__).resolve().parents[2]
THYROIDXL_CSV = WORKSPACE / "outputs" / "extracted" / "thyroidxl_canonical_manifest.csv"
TN5000_CSV = WORKSPACE / "outputs" / "extracted" / "tn5000_canonical_manifest.csv"
TN5000_ZIP = WORKSPACE / "data" / "TN5000_forReview.zip"
def _load_nyul_landmarks(path: str) -> List[float]:
    with open(path, "r", encoding="utf-8") as file_handle:
        payload = json.load(file_handle)
    if not isinstance(payload, dict) or not isinstance(payload.get("landmarks"), list):
        raise ValueError("Nyul landmark file must be produced by fit_nyul_landmarks.")
    if payload.get("fit_partition") != "ThyroidXL train":
        raise ValueError("Nyul landmarks must be fitted from the ThyroidXL training partition.")
    if payload.get("manifest_sha256") != sha256_file(THYROIDXL_CSV):
        raise ValueError("Nyul landmarks were fitted from a different ThyroidXL manifest.")
    if payload.get("percentiles") != list(NYUL_PERCENTILES):
        raise ValueError("Nyul landmark percentiles do not match the configured profile.")
    if payload.get("fit_sample_count", 0) < 1:
        raise ValueError("Nyul landmarks file contains no fitted training samples.")
    return payload["landmarks"]


def build_preprocessor(args) -> UnifiedThyroidPreprocessor:
    profile = PREPROCESS_PROFILES[args.preprocess_profile].copy()
    if args.preprocess_profile == "p_nyul":
        if not args.nyul_landmarks:
            raise ValueError("--nyul-landmarks is required when --preprocess-profile p_nyul.")
        profile["nyul_landmarks"] = _load_nyul_landmarks(args.nyul_landmarks)
    return UnifiedThyroidPreprocessor(**profile)


def build_augmentor(args, condition_flags: Dict[str, bool]) -> UltrasoundAugmentor:
    rng = np.random.default_rng(args.seed)
    return UltrasoundAugmentor(
        use_geometric=condition_flags["geom"],
        use_photometric=condition_flags["photo"],
        use_noise=condition_flags["noise"],
        rng=rng,
    )


def build_run_provenance(args) -> Dict[str, Any]:
    input_paths = [Path(args.nyul_landmarks)] if args.nyul_landmarks else []
    return build_provenance(
        vars(args),
        WORKSPACE,
        THYROIDXL_CSV,
        training_code_paths(WORKSPACE),
        input_paths,
    )


def set_seed(seed: int):
    """Pins all random seeds for reproducible runs."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def evaluate_external_only(args) -> None:
    """Evaluate an already trained checkpoint on TN5000 without retraining or changing it."""
    set_seed(args.seed)
    if not TN5000_CSV.is_file():
        raise FileNotFoundError(
            f"TN5000 canonical manifest is missing: {TN5000_CSV}"
        )
    if not TN5000_ZIP.is_file():
        raise FileNotFoundError(
            f"TN5000 archive is missing: {TN5000_ZIP}"
        )

    run_dir = WORKSPACE / args.output_dir / f"{args.preprocess_profile}_{args.augmentation_profile}_{args.condition}_seed{args.seed}"
    summary_path = run_dir / "summary_metrics.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Training summary is missing: {summary_path}")

    with summary_path.open("r", encoding="utf-8") as file_handle:
        summary = json.load(file_handle)
    if summary.get("condition") != args.condition or summary.get("seed") != args.seed:
        raise ValueError("TN5000 evaluation does not match the trained condition and seed.")
    if summary.get("hyperparameters", {}).get("validation_only") is not True:
        raise ValueError("TN5000 evaluation requires a validation-only screening checkpoint.")

    checkpoint_path = WORKSPACE / summary["checkpoint_path"]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Locked checkpoint is missing: {checkpoint_path}")
    if summary.get("checkpoint_sha256") != sha256_file(checkpoint_path):
        raise ValueError("Locked checkpoint hash does not match the training summary.")

    locked_threshold = summary.get("locked_threshold")
    if locked_threshold is None:
        raise ValueError("Locked validation threshold is missing from the training summary.")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    preprocessor = build_preprocessor(args)
    model = ThyroidResNet18(pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    tn5000_primary_ds = TN5000Dataset(
        manifest_path=str(TN5000_CSV),
        zip_path=str(TN5000_ZIP),
        split="test",
        primary_only=True,
        preprocessor=preprocessor,
    )
    tn5000_full_ds = TN5000Dataset(
        manifest_path=str(TN5000_CSV),
        zip_path=str(TN5000_ZIP),
        split="test",
        primary_only=False,
        preprocessor=preprocessor,
    )

    try:
        primary_loader = DataLoader(
            tn5000_primary_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        full_loader = DataLoader(
            tn5000_full_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        primary_targets, primary_probs, primary_ids = run_evaluation_epoch(model, primary_loader, device)
        primary_metrics = compute_classification_metrics(
            primary_targets,
            primary_probs,
            threshold=float(locked_threshold),
        )
        primary_ci = bootstrap_ci(
            primary_targets,
            primary_probs,
            threshold=float(locked_threshold),
            seed=args.seed,
        )

        primary_prediction_path = run_dir / "tn5000_primary_predictions.csv"
        with primary_prediction_path.open("w", encoding="utf-8", newline="") as file_handle:
            writer = csv.writer(file_handle)
            writer.writerow(("sample_id", "label", "probability"))
            writer.writerows(zip(primary_ids, primary_targets.tolist(), primary_probs.tolist()))

        full_targets, full_probs, full_ids = run_evaluation_epoch(model, full_loader, device)
        full_metrics = compute_classification_metrics(
            full_targets,
            full_probs,
            threshold=float(locked_threshold),
        )

        full_prediction_path = run_dir / "tn5000_full_predictions.csv"
        with full_prediction_path.open("w", encoding="utf-8", newline="") as file_handle:
            writer = csv.writer(file_handle)
            writer.writerow(("sample_id", "label", "probability"))
            writer.writerows(zip(full_ids, full_targets.tolist(), full_probs.tolist()))

        summary.update({
            "external_evaluation_mode": "locked_checkpoint_evaluate_only",
            "external_tn5000_primary_metrics": primary_metrics,
            "external_tn5000_primary_ci": primary_ci,
            "external_tn5000_primary_predictions_path": str(primary_prediction_path.relative_to(WORKSPACE)),
            "external_tn5000_full_metrics": full_metrics,
            "external_tn5000_full_predictions_path": str(full_prediction_path.relative_to(WORKSPACE)),
        })
        with summary_path.open("w", encoding="utf-8") as file_handle:
            json.dump(summary, file_handle, indent=2)
            file_handle.write("\n")

        print(
            f"TN5000 primary AUC: {primary_metrics['auc']:.4f} "
            f"(95% CI: {primary_ci['auc_ci']})",
            flush=True,
        )
        print(f"TN5000 full AUC: {full_metrics['auc']:.4f}", flush=True)
    finally:
        tn5000_primary_ds.close()
        tn5000_full_ds.close()

def evaluate_internal_test_only(args) -> None:
    """Evaluate an already trained checkpoint on the ThyroidXL held-out test split."""
    set_seed(args.seed)
    if not THYROIDXL_CSV.is_file():
        raise FileNotFoundError(
            f"ThyroidXL canonical manifest is missing: {THYROIDXL_CSV}"
        )

    run_dir = WORKSPACE / args.output_dir / f"{args.preprocess_profile}_{args.augmentation_profile}_{args.condition}_seed{args.seed}"
    summary_path = run_dir / "summary_metrics.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Training summary is missing: {summary_path}")

    with summary_path.open("r", encoding="utf-8") as file_handle:
        summary = json.load(file_handle)
    if summary.get("condition") != args.condition or summary.get("seed") != args.seed:
        raise ValueError("ThyroidXL test evaluation does not match the trained condition and seed.")
    if summary.get("hyperparameters", {}).get("validation_only") is not True:
        raise ValueError("ThyroidXL test evaluation requires a validation-only screening checkpoint.")

    checkpoint_path = WORKSPACE / summary["checkpoint_path"]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Locked checkpoint is missing: {checkpoint_path}")
    if summary.get("checkpoint_sha256") != sha256_file(checkpoint_path):
        raise ValueError("Locked checkpoint hash does not match the training summary.")

    locked_threshold = summary.get("locked_threshold")
    if locked_threshold is None:
        raise ValueError("Locked validation threshold is missing from the training summary.")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    preprocessor = build_preprocessor(args)
    model = ThyroidResNet18(pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    test_ds = ThyroidXLDataset(
        manifest_path=str(THYROIDXL_CSV),
        workspace_dir=str(WORKSPACE),
        split="test",
        preprocessor=preprocessor,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    targets, probs, sample_ids = run_evaluation_epoch(model, test_loader, device)
    test_metrics = compute_classification_metrics(
        targets,
        probs,
        threshold=float(locked_threshold),
    )
    test_ci = bootstrap_ci(
        targets,
        probs,
        threshold=float(locked_threshold),
        seed=args.seed,
    )

    prediction_path = run_dir / "thyroidxl_test_predictions.csv"
    with prediction_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.writer(file_handle)
        writer.writerow(("sample_id", "label", "probability"))
        writer.writerows(zip(sample_ids, targets.tolist(), probs.tolist()))

    summary.update({
        "internal_test_evaluation_mode": "locked_checkpoint_evaluate_only",
        "internal_test_metrics": test_metrics,
        "internal_test_ci": test_ci,
        "internal_test_predictions_path": str(prediction_path.relative_to(WORKSPACE)),
    })
    with summary_path.open("w", encoding="utf-8") as file_handle:
        json.dump(summary, file_handle, indent=2)
        file_handle.write("\n")

    print(
        f"ThyroidXL held-out test AUC: {test_metrics['auc']:.4f} "
        f"(95% CI: {test_ci['auc_ci']})",
        flush=True,
    )

def run_evaluation_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    criterion: nn.Module = None,
):
    """
    Runs model inference over a DataLoader in eval mode.
    Returns (y_true, y_prob, sample_ids), or (y_true, y_prob, sample_ids, avg_loss)
    when criterion is provided.
    """
    model.eval()
    all_targets = []
    all_probs = []
    all_ids = []
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            targets = batch["label"].numpy()
            sample_ids = batch["sample_id"]

            logits = model(images).squeeze(-1)
            if criterion is not None:
                targets_dev = batch["label"].to(device)
                total_loss += criterion(logits, targets_dev).item()
                n_batches += 1
            probs = torch.sigmoid(logits).cpu().numpy()

            all_targets.extend(targets)
            all_probs.extend(probs)
            all_ids.extend(sample_ids)

    y_true = np.array(all_targets, dtype=np.float32)
    y_prob = np.array(all_probs, dtype=np.float32)
    if criterion is not None:
        return y_true, y_prob, all_ids, total_loss / max(1, n_batches)
    return y_true, y_prob, all_ids

def train_condition(args):
    set_seed(args.seed)
    if not THYROIDXL_CSV.is_file():
        # Built automatically from the ThyroidXL folders under data/ when missing.
        ensure_thyroidxl_manifest()
    provenance = build_run_provenance(args)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"Executing condition '{args.condition}', seed {args.seed} on device: {device}")

    # Output directories
    run_dir = WORKSPACE / args.output_dir / f"{args.preprocess_profile}_{args.augmentation_profile}_{args.condition}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cond_flags = FACTORIAL_CONDITIONS[args.condition]
    preprocessor = build_preprocessor(args)
    augmentor = build_augmentor(args, cond_flags)

    train_ds = ThyroidXLDataset(
        manifest_path=str(THYROIDXL_CSV),
        workspace_dir=str(WORKSPACE),
        split="train",
        augmentor=augmentor,
        preprocessor=preprocessor,
    )
    val_ds = ThyroidXLDataset(
        manifest_path=str(THYROIDXL_CSV),
        workspace_dir=str(WORKSPACE),
        split="val",
        preprocessor=preprocessor,
    )
    test_ds = None
    if not args.validation_only:
        test_ds = ThyroidXLDataset(
            manifest_path=str(THYROIDXL_CSV),
            workspace_dir=str(WORKSPACE),
            split="test",
            preprocessor=preprocessor,
        )
    tn5000_primary_ds = None
    tn5000_full_ds = None
    if args.evaluate_external:
        tn5000_primary_ds = TN5000Dataset(
            manifest_path=str(TN5000_CSV),
            zip_path=str(TN5000_ZIP),
            split="test",
            primary_only=True,
            preprocessor=preprocessor,
        )
        tn5000_full_ds = TN5000Dataset(
            manifest_path=str(TN5000_CSV),
            zip_path=str(TN5000_ZIP),
            split="test",
            primary_only=False,
            preprocessor=preprocessor,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers
    )
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )
    if args.evaluate_external:
        tn5000_primary_loader = DataLoader(
            tn5000_primary_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )
        tn5000_full_loader = DataLoader(
            tn5000_full_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

    # 3. Model, Loss, Optimizer, Scheduler
    model = ThyroidResNet18(pretrained=True).to(device)

    # pos_weight = 5643 / 1992 = 2.832831
    criterion = get_weighted_bce_loss(pos_weight_value=2.832831).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0)

    # Training state
    best_val_auc = -1.0
    best_checkpoint_path = run_dir / "best_model.pt"
    history = []

    print("\nStarting Training Loop...")
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        n_batches = 0

        for batch in train_loader:
            images = batch["image"].to(device)
            targets = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(images).squeeze(-1)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = (torch.sigmoid(logits.detach()) >= 0.5).to(targets.dtype)
            train_correct += int((preds == targets).sum().item())
            train_total += targets.numel()
            n_batches += 1

        scheduler.step()
        train_loss /= max(1, n_batches)
        train_acc = train_correct / max(1, train_total)

        # Validation evaluation
        val_targets, val_probs, _, val_loss = run_evaluation_epoch(
            model, val_loader, device, criterion=criterion
        )
        val_acc = float(np.mean((val_probs >= 0.5) == (val_targets == 1.0)))
        val_auc = compute_roc_auc(val_targets, val_probs)

        # Checkpoint saving
        is_best = val_auc > best_val_auc
        if is_best:
            best_val_auc = val_auc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_auc": val_auc,
                "condition": args.condition,
                "seed": args.seed
            }, best_checkpoint_path)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_auc": val_auc,
            "is_best": is_best,
            "lr": scheduler.get_last_lr()[0]
        })

        if epoch % 5 == 0 or epoch == 1 or is_best:
            print(
                f"Epoch [{epoch:02d}/{args.epochs:02d}] - "
                f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.4f} - "
                f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f} - "
                f"Val AUC: {val_auc:.4f} {'[BEST]' if is_best else ''}",
                flush=True,
            )

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time/60:.2f} mins. Best Val AUC: {best_val_auc:.4f}", flush=True)

    # 4. Final Evaluation using Best Checkpoint
    print("\n--- Final Evaluation with Locked Checkpoint ---", flush=True)
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    # Determine locked decision threshold on Validation Set
    val_targets, val_probs, val_ids = run_evaluation_epoch(model, val_loader, device)
    locked_threshold, best_j = find_optimal_threshold_youden(val_targets, val_probs)
    val_metrics = compute_classification_metrics(val_targets, val_probs, threshold=locked_threshold)
    print(f"Locked Validation Threshold: {locked_threshold:.4f} (Youden J: {best_j:.4f}, Val AUC: {val_metrics['auc']:.4f})", flush=True)
    validation_prediction_path = run_dir / "validation_predictions.csv"
    with validation_prediction_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.writer(file_handle)
        writer.writerow(("sample_id", "label", "probability"))
        writer.writerows(zip(val_ids, val_targets.tolist(), val_probs.tolist()))

    internal_test_metrics = None
    internal_ci = None
    if test_loader is not None:
        test_targets, test_probs, _ = run_evaluation_epoch(model, test_loader, device)
        internal_test_metrics = compute_classification_metrics(
            test_targets,
            test_probs,
            threshold=locked_threshold,
        )
        internal_ci = bootstrap_ci(
            test_targets,
            test_probs,
            threshold=locked_threshold,
            seed=args.seed,
        )
        print(
            f"Internal Test AUC: {internal_test_metrics['auc']:.4f} "
            f"(95% CI: {internal_ci['auc_ci']})",
            flush=True,
        )

    summary_report = {
        "condition": args.condition,
        "seed": args.seed,
        "best_epoch": checkpoint["epoch"],
        "locked_threshold": locked_threshold,
        "config_hash": provenance["config_hash"],
        "manifest_hash": provenance["manifest_hash"],
        "code_revision": provenance["code_revision"],
        "code_sha256": provenance["code_sha256"],
        "input_sha256": provenance["input_sha256"],
        "device": str(device),
        "device_name": device_name,
        "cuda_version": torch.version.cuda,
        "package_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pillow": PILLOW_VERSION,
            "torch": torch.__version__,
            "torchvision": TORCHVISION_VERSION,
        },
        "checkpoint_path": str(best_checkpoint_path.relative_to(WORKSPACE)),
        "checkpoint_sha256": sha256_file(best_checkpoint_path),
        "validation_prediction_path": str(validation_prediction_path.relative_to(WORKSPACE)),
        "validation_prediction_sha256": sha256_file(validation_prediction_path),
        "validation_metrics": val_metrics,
        "training_time_seconds": total_time,
        "hyperparameters": vars(args)
    }
    if internal_test_metrics is not None and internal_ci is not None:
        summary_report["internal_test_metrics"] = internal_test_metrics
        summary_report["internal_test_ci"] = internal_ci

    if args.evaluate_external:
        tn_targets, tn_probs, _ = run_evaluation_epoch(model, tn5000_primary_loader, device)
        external_primary_metrics = compute_classification_metrics(
            tn_targets,
            tn_probs,
            threshold=locked_threshold,
        )
        external_primary_ci = bootstrap_ci(
            tn_targets,
            tn_probs,
            threshold=locked_threshold,
            seed=args.seed,
        )
        print(
            f"External TN5000 Primary Test AUC: {external_primary_metrics['auc']:.4f} "
            f"(95% CI: {external_primary_ci['auc_ci']})",
            flush=True,
        )

        tn_full_targets, tn_full_probs, _ = run_evaluation_epoch(model, tn5000_full_loader, device)
        external_full_metrics = compute_classification_metrics(
            tn_full_targets,
            tn_full_probs,
            threshold=locked_threshold,
        )
        summary_report.update({
            "external_tn5000_primary_metrics": external_primary_metrics,
            "external_tn5000_primary_ci": external_primary_ci,
            "external_tn5000_full_metrics": external_full_metrics,
        })

    with open(run_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)

    with open(run_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Results and checkpoints successfully saved to: {run_dir}")

    if tn5000_primary_ds is not None:
        tn5000_primary_ds.close()
    if tn5000_full_ds is not None:
        tn5000_full_ds.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ThyroidXL Cross-Dataset Classifier Training")
    parser.add_argument("--condition", type=str, default="C0_none", choices=list(FACTORIAL_CONDITIONS.keys()))
    parser.add_argument("--augmentation-profile", choices=("v16",), default="v16")
    parser.add_argument("--preprocess-profile", choices=list(PREPROCESS_PROFILES), default="p_base")
    parser.add_argument("--nyul-landmarks", help="JSON file containing frozen ThyroidXL-train Nyul landmarks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    parser.add_argument("--output_dir", type=str, default="outputs/models")
    parser.add_argument("--evaluate-external", action="store_true", help="Run TN5000 only after an approved lock record.")
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate an existing locked checkpoint on TN5000 without training.",
    )
    parser.add_argument(
        "--evaluate-internal-test-only",
        action="store_true",
        help="Evaluate an existing locked checkpoint on the ThyroidXL held-out test split.",
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Skip internal test evaluation during preprocessing screening.",
    )

    args = parser.parse_args()
    if args.evaluate_internal_test_only and args.evaluate_external:
        parser.error("--evaluate-internal-test-only cannot be combined with --evaluate-external.")
    if args.evaluate_internal_test_only and args.validation_only:
        parser.error("--evaluate-internal-test-only cannot be combined with --validation-only.")
    if args.evaluate_internal_test_only:
        evaluate_internal_test_only(args)
        raise SystemExit(0)
    if args.evaluate_only and not args.evaluate_external:
        parser.error("--evaluate-only requires --evaluate-external.")
    if args.evaluate_only and args.validation_only:
        parser.error("--evaluate-only cannot be combined with --validation-only.")
    if args.evaluate_only:
        evaluate_external_only(args)
        raise SystemExit(0)
    if args.validation_only and args.evaluate_external:
        parser.error("--validation-only cannot be combined with --evaluate-external.")
    train_condition(args)
