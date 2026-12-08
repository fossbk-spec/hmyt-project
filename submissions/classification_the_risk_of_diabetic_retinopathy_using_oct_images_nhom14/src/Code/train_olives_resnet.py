"""
Training script for OLIVES 5-fold patient-grouped cross-validation using ResNet-18.
Supports both binary DR/DME classification and 5-biomarker multi-label detection
(DRT/ME, IRF, FAVF, IR HRF, PAVF) with strict Patient_ID GroupKFold splitting.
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
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score


BIOMARKER_COLS = ["DRT/ME", "IRF", "FAVF", "IR HRF", "PAVF"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class OLIVESDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: str, task: str = "biomarkers", transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.task = task
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["image_path"])
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)

        if self.task == "dr_dme":
            target = torch.tensor([float(row["label_dr_dme"])], dtype=torch.float32)
        else:
            target = torch.tensor([float(row[c]) for c in BIOMARKER_COLS], dtype=torch.float32)
        return image, target


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_probs, all_targets = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        probs = torch.sigmoid(model(images)).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(targets.numpy())
    y_prob = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_targets, axis=0)

    aucs = []
    for col_idx in range(y_true.shape[1]):
        if len(np.unique(y_true[:, col_idx])) > 1:
            aucs.append(roc_auc_score(y_true[:, col_idx], y_prob[:, col_idx]))
    return float(np.mean(aucs)), aucs


def train_cv(args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.csv_path)

    train_tf = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    gkf = GroupKFold(n_splits=args.n_splits)
    num_outputs = 1 if args.task == "dr_dme" else len(BIOMARKER_COLS)
    fold_scores = []

    os.makedirs(args.output_dir, exist_ok=True)
    for fold, (train_idx, val_idx) in enumerate(gkf.split(df, groups=df["Patient_ID"]), start=1):
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        # Verify zero patient overlap
        overlap = set(train_df["Patient_ID"]).intersection(set(val_df["Patient_ID"]))
        assert len(overlap) == 0, f"Patient leakage detected in fold {fold}: {overlap}"

        train_loader = DataLoader(OLIVESDataset(train_df, args.img_dir, args.task, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
        val_loader = DataLoader(OLIVESDataset(val_df, args.img_dir, args.task, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, num_outputs)
        model.to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        criterion = nn.BCEWithLogitsLoss()

        best_auc = -1.0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for images, targets in train_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(images), targets)
                loss.backward()
                optimizer.step()

            mean_auc, per_label_auc = evaluate(model, val_loader, device)
            if mean_auc > best_auc:
                best_auc = mean_auc
                torch.save(model.state_dict(), os.path.join(args.output_dir, f"olives_{args.task}_fold{fold}.pt"))

        fold_scores.append(best_auc)
        print(f"[Fold {fold}/{args.n_splits}] Best Mean AUROC: {best_auc:.4f}")

    print(f"5-Fold Patient-Grouped Mean AUROC ({args.task}): {np.mean(fold_scores):.4f} +/- {np.std(fold_scores):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet-18 on OLIVES with 5-Fold Patient-Grouped CV")
    parser.add_argument("--csv_path", type=str, required=True)
    parser.add_argument("--img_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints/olives")
    parser.add_argument("--task", type=str, default="biomarkers", choices=["dr_dme", "biomarkers"])
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    train_cv(args)
