"""
Training script for 3D OCT Diabetic Retinopathy risk classification using r3d_18
with Fair Identity Scaling (FIS, c=0.5) via 1D Wasserstein-1 distance over a
256-sample rolling loss buffer and mixed-precision (AMP fp16) training.
"""

import argparse
from collections import deque
import os
import random
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r3d_18, R3D_18_Weights
from sklearn.metrics import roc_auc_score, average_precision_score


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FairVisionOCT3DDataset(Dataset):
    def __init__(self, csv_path: str, vol_dir: str, split: str, target_shape=(64, 128, 128)):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.vol_dir = vol_dir
        self.target_shape = target_shape

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        vol_path = os.path.join(self.vol_dir, row["oct_filename"])
        vol = np.load(vol_path).astype(np.float32)  # (D, H, W)
        if vol.max() > 1.0:
            vol = vol / 255.0

        tensor = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
        tensor = F.interpolate(tensor, size=self.target_shape, mode="trilinear", align_corners=False)
        tensor = tensor.squeeze(0).repeat(3, 1, 1, 1)  # (3, 64, 128, 128)
        tensor = (tensor - 0.5) / 0.5

        label = torch.tensor(float(row["dr_class"]), dtype=torch.float32)
        group = int(row["race_id"])
        return tensor, label, group


class FairIdentityScalingLoss(nn.Module):
    """
    FIS loss combining individual sample loss scaling and subgroup loss scaling
    via 1D Wasserstein-1 distance over a rolling loss buffer (size=256, c=0.5).
    """

    def __init__(self, num_groups: int = 3, buffer_size: int = 256, c: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.num_groups = num_groups
        self.buffer_size = buffer_size
        self.c = c
        self.eps = eps
        self.global_buffer = deque(maxlen=buffer_size)
        self.group_buffers = {g: deque(maxlen=buffer_size) for g in range(num_groups)}

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        per_sample_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        detached_losses = per_sample_loss.detach().cpu().numpy()
        group_ids = groups.detach().cpu().numpy()

        for l_val, g_id in zip(detached_losses, group_ids):
            self.global_buffer.append(float(l_val))
            if int(g_id) in self.group_buffers:
                self.group_buffers[int(g_id)].append(float(l_val))

        if len(self.global_buffer) < 32:
            return per_sample_loss.mean()

        global_arr = np.asarray(self.global_buffer, dtype=np.float64)
        mean_global = float(np.mean(global_arr)) + self.eps

        # Individual scaling weights (gradient-detached)
        w_ind = (per_sample_loss.detach() / mean_global).clamp(min=0.2, max=5.0)

        # Group-level Wasserstein-1 scaling weights
        group_weights = {}
        for g in range(self.num_groups):
            if len(self.group_buffers[g]) >= 8:
                g_arr = np.asarray(self.group_buffers[g], dtype=np.float64)
                w1 = wasserstein_distance(g_arr, global_arr)
                direction = 1.0 if np.mean(g_arr) >= mean_global else -1.0
                group_weights[g] = 1.0 + direction * (w1 / mean_global)
            else:
                group_weights[g] = 1.0

        w_grp = torch.tensor(
            [group_weights.get(int(g), 1.0) for g in group_ids],
            device=logits.device,
            dtype=per_sample_loss.dtype,
        ).clamp(min=0.2, max=5.0)

        w_total = self.c * w_ind + (1.0 - self.c) * w_grp
        w_total = w_total / (w_total.mean() + self.eps)
        return (w_total.detach() * per_sample_loss).mean()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool = True):
    model.eval()
    all_probs, all_labels = [], []
    for vols, labels, _ in loader:
        vols = vols.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(vols).squeeze(-1)
            probs = torch.sigmoid(logits).float().cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
    y_prob = np.concatenate(all_probs)
    y_true = np.concatenate(all_labels)
    return roc_auc_score(y_true, y_prob), average_precision_score(y_true, y_prob)


def train(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = FairVisionOCT3DDataset(args.csv_path, args.vol_dir, "train")
    val_ds = FairVisionOCT3DDataset(args.csv_path, args.vol_dir, "val")
    test_ds = FairVisionOCT3DDataset(args.csv_path, args.vol_dir, "test")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    weights = R3D_18_Weights.KINETICS400_V1 if args.pretrained else None
    model = r3d_18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = FairIdentityScalingLoss(num_groups=3, buffer_size=256, c=args.fis_c) if args.use_fis else nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_val_auc = -1.0
    os.makedirs(args.output_dir, exist_ok=True)
    tag = "r3d18_fis" if args.use_fis else "r3d18_erm"
    best_path = os.path.join(args.output_dir, f"{tag}_seed{args.seed}.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for vols, labels, groups in train_loader:
            vols = vols.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(vols).squeeze(-1)
                loss = criterion(logits, labels, groups) if args.use_fis else criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        val_auc, val_ap = evaluate(model, val_loader, device, amp=args.amp)
        print(f"[Epoch {epoch:02d}/{args.epochs:02d}] Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    test_auc, test_ap = evaluate(model, test_loader, device, amp=args.amp)
    print(f"[Seed {args.seed}] Best Val AUC: {best_val_auc:.4f} | Test AUC: {test_auc:.4f} | Test AP: {test_ap:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 3D OCT r3d_18 with optional FIS loss")
    parser.add_argument("--csv_path", type=str, required=True)
    parser.add_argument("--vol_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints/oct3d")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--use_fis", action="store_true")
    parser.add_argument("--fis_c", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    train(args)
