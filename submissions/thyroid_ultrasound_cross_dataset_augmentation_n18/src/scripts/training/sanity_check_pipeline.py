#!/usr/bin/env python3
"""
scripts/training/sanity_check_pipeline.py
Fast verification of Dataset, DataLoader, Model forward pass, and Loss calculation.
"""

from pathlib import Path
import torch
from torch.utils.data import DataLoader

from scripts.data_loading.dataset import ThyroidXLDataset, TN5000Dataset, UltrasoundAugmentor
from scripts.modeling.model import ThyroidResNet18, get_weighted_bce_loss
from scripts.modeling.metrics import compute_roc_auc

WORKSPACE = Path(__file__).resolve().parents[2]
THYROIDXL_CSV = WORKSPACE / "outputs" / "extracted" / "thyroidxl_canonical_manifest.csv"
TN5000_CSV = WORKSPACE / "outputs" / "extracted" / "tn5000_canonical_manifest.csv"
TN5000_ZIP = WORKSPACE / "data" / "TN5000_forReview.zip"

def test_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing pipeline on device: {device}")

    # 1. Augmentor
    aug = UltrasoundAugmentor(use_geometric=True, use_photometric=True, use_noise=True)

    # 2. Datasets
    print("Testing ThyroidXLDataset...")
    ds_train = ThyroidXLDataset(str(THYROIDXL_CSV), str(WORKSPACE), split="train", augmentor=aug)
    ds_val = ThyroidXLDataset(str(THYROIDXL_CSV), str(WORKSPACE), split="val")
    ds_test = ThyroidXLDataset(str(THYROIDXL_CSV), str(WORKSPACE), split="test")

    print("Testing TN5000Dataset...")
    ds_tn = TN5000Dataset(str(TN5000_CSV), str(TN5000_ZIP), split="test", primary_only=True)

    # 3. Loaders (batch size 4)
    train_loader = DataLoader(ds_train, batch_size=4, shuffle=True)
    val_loader = DataLoader(ds_val, batch_size=4, shuffle=False)
    tn_loader = DataLoader(ds_tn, batch_size=4, shuffle=False)

    batch_train = next(iter(train_loader))
    batch_val = next(iter(val_loader))
    batch_tn = next(iter(tn_loader))

    assert batch_train["image"].shape == (4, 3, 224, 224), f"Shape mismatch: {batch_train['image'].shape}"
    assert batch_val["image"].shape == (4, 3, 224, 224), f"Shape mismatch: {batch_val['image'].shape}"
    assert batch_tn["image"].shape == (4, 3, 224, 224), f"Shape mismatch: {batch_tn['image'].shape}"

    # 4. Model & Loss forward pass
    model = ThyroidResNet18(pretrained=True).to(device)
    criterion = get_weighted_bce_loss(pos_weight_value=2.832831).to(device)

    imgs = batch_train["image"].to(device)
    labels = batch_train["label"].to(device)

    logits = model(imgs).squeeze(-1)
    loss = criterion(logits, labels)

    print(f"Sample Logits: {logits.detach().cpu().numpy()}")
    print(f"Sample Labels: {labels.detach().cpu().numpy()}")
    print(f"Loss value: {loss.item():.4f}")

    assert not torch.isnan(loss), "Loss is NaN!"
    assert loss.item() > 0, "Loss <= 0!"

    ds_tn.close()
    print("\n[SANITY CHECK PASSED] All datasets, loaders, model forward pass, and loss calculations are verified!")

if __name__ == "__main__":
    test_pipeline()
