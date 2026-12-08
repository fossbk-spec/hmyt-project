"""
Training script for 2D SLO Diabetic Retinopathy risk classification using ViT-B/16.
Supports controlled comparison between MAE and ImageNet (augreg2) initializations,
input normalization (0.5/0.5 vs ImageNet stats), brightness augmentation U(0.9, 1.1),
AdamW optimizer, OneCycleLR scheduler, and layer-wise learning rate decay (0.55).
"""

import argparse
import os
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import timm
from sklearn.metrics import roc_auc_score, average_precision_score


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RandomBrightnessUniform:
    def __init__(self, low: float = 0.9, high: float = 1.1):
        self.low = low
        self.high = high

    def __call__(self, img: Image.Image) -> Image.Image:
        factor = random.uniform(self.low, self.high)
        return TF.adjust_brightness(img, factor)


class FairVisionSLODataset(Dataset):
    def __init__(self, csv_path: str, img_dir: str, split: str, transform=None):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["slo_filename"])
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(float(row["dr_class"]), dtype=torch.float32)
        race = int(row["race_id"])
        return image, label, race


def build_transforms(norm_mode: str = "half", use_aug: bool = True, img_size: int = 224):
    if norm_mode == "half":
        mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
    elif norm_mode == "imagenet":
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    else:
        raise ValueError(f"Unsupported norm_mode: {norm_mode}")

    train_ops = [T.Resize((img_size, img_size))]
    if use_aug:
        train_ops.extend([
            T.RandomHorizontalFlip(p=0.5),
            RandomBrightnessUniform(0.9, 1.1),
        ])
    train_ops.extend([T.ToTensor(), T.Normalize(mean=mean, std=std)])

    eval_ops = [
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ]
    return T.Compose(train_ops), T.Compose(eval_ops)


def get_vit_layer_decay_params(model: nn.Module, base_lr: float, weight_decay: float, layer_decay: float = 0.55):
    num_layers = len(model.blocks) + 2  # patch_embed + 12 blocks + head -> 14 stages (28 groups w/ decay/no_decay)
    param_groups = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("patch_embed") or name in {"cls_token", "pos_embed"}:
            layer_id = 0
        elif name.startswith("blocks."):
            block_idx = int(name.split(".")[1])
            layer_id = block_idx + 1
        else:
            layer_id = num_layers - 1

        scale = layer_decay ** (num_layers - 1 - layer_id)
        no_decay = param.ndim <= 1 or name.endswith(".bias")
        wd = 0.0 if no_decay else weight_decay
        group_key = (layer_id, no_decay)

        if group_key not in param_groups:
            param_groups[group_key] = {
                "params": [],
                "lr": base_lr * scale,
                "weight_decay": wd,
            }
        param_groups[group_key]["params"].append(param)

    return list(param_groups.values())


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_probs, all_labels = [], []
    for images, labels, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    auc = roc_auc_score(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    return auc, ap, y_true, y_prob


def train(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf, eval_tf = build_transforms(norm_mode=args.norm_mode, use_aug=args.use_aug, img_size=args.img_size)
    train_ds = FairVisionSLODataset(args.csv_path, args.img_dir, "train", transform=train_tf)
    val_ds = FairVisionSLODataset(args.csv_path, args.img_dir, "val", transform=eval_tf)
    test_ds = FairVisionSLODataset(args.csv_path, args.img_dir, "test", transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = timm.create_model(args.model_name, pretrained=True, num_classes=1)
    if args.mae_ckpt and os.path.isfile(args.mae_ckpt):
        ckpt = torch.load(args.mae_ckpt, map_location="cpu")
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state, strict=False)
    model.to(device)

    param_groups = get_vit_layer_decay_params(model, base_lr=args.lr, weight_decay=args.weight_decay, layer_decay=args.layer_decay)
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[g["lr"] for g in param_groups],
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_val_auc = -1.0
    os.makedirs(args.output_dir, exist_ok=True)
    best_path = os.path.join(args.output_dir, f"slo_{args.tag}_seed{args.seed}.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(images).squeeze(-1)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        val_auc, val_ap, _, _ = evaluate(model, val_loader, device)
        print(f"[Epoch {epoch:02d}/{args.epochs:02d}] Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_auc, test_ap, _, _ = evaluate(model, test_loader, device)
    print(f"[Seed {args.seed}] Best Val AUC: {best_val_auc:.4f} | Test AUC: {test_auc:.4f} | Test AP: {test_ap:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 2D SLO ViT-B/16 on Harvard-FairVision")
    parser.add_argument("--csv_path", type=str, required=True)
    parser.add_argument("--img_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints/slo")
    parser.add_argument("--tag", type=str, default="vitb_mae")
    parser.add_argument("--model_name", type=str, default="vit_base_patch16_224.augreg2_in21k_ft_in1k")
    parser.add_argument("--mae_ckpt", type=str, default="")
    parser.add_argument("--norm_mode", type=str, default="half", choices=["half", "imagenet"])
    parser.add_argument("--use_aug", action="store_true")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--layer_decay", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    train(args)
