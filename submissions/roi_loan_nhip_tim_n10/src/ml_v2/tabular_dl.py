"""PyTorch Tabular Deep Learning: Residual MLP, Long-Tail Losses, and Anatomy-Aware MTL (Tab-AMTL)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(4)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResidualTabularEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, out_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h)


class ResidualTabularMLP(nn.Module):
    def __init__(self, in_dim: int, num_labels: int = 9, hidden_dim: int = 256, out_dim: int = 128, dropout: float = 0.3):
        super().__init__()
        self.encoder = ResidualTabularEncoder(in_dim, hidden_dim=hidden_dim, out_dim=out_dim, dropout=dropout)
        self.classifier = nn.Linear(out_dim, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))


class AnatomyAwareTabularMTL(nn.Module):
    """Shared tabular encoder with 9-label MI head + 5-territory auxiliary anatomy head."""

    def __init__(
        self,
        in_dim: int,
        num_labels: int = 9,
        num_regions: int = 5,
        hidden_dim: int = 256,
        out_dim: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.encoder = ResidualTabularEncoder(in_dim, hidden_dim=hidden_dim, out_dim=out_dim, dropout=dropout)
        self.mi_head = nn.Linear(out_dim, num_labels)
        self.anat_head = nn.Linear(out_dim, num_regions)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.mi_head(z), self.anat_head(z)


class WeightedBCELoss(nn.Module):
    def __init__(self, pos_weight: torch.Tensor):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * targets + (1.0 - probs) * (1.0 - targets)
        focal_weight = (1.0 - pt).clamp(min=1e-6) ** self.gamma
        if self.pos_weight is not None:
            class_w = targets * self.pos_weight + (1.0 - targets)
            focal_weight = focal_weight * class_w
        return (focal_weight * bce).mean()


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for Multi-Label Classification (Ridnik et al., ICCV 2021)."""

    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        xs_pos = torch.sigmoid(logits)
        xs_neg = 1.0 - xs_pos

        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        los_pos = targets * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1.0 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1.0 - targets)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1.0 - targets)
            one_sided_w = torch.pow((1.0 - pt).clamp(min=self.eps), one_sided_gamma)
            loss = loss * one_sided_w

        return -loss.mean()


def compute_pos_weight(y_train: np.ndarray, cap: float = 20.0) -> torch.Tensor:
    pos = np.maximum(y_train.sum(axis=0), 1.0)
    neg = np.maximum((y_train == 0).sum(axis=0), 1.0)
    w = np.minimum(neg / pos, cap)
    return torch.tensor(w, dtype=torch.float32)


def make_loss_fn(loss_name: str, y_train: np.ndarray, pw_cap: float = 20.0) -> nn.Module:
    if loss_name == "weighted_bce":
        return WeightedBCELoss(compute_pos_weight(y_train, cap=pw_cap))
    elif loss_name == "focal":
        return FocalLoss(gamma=2.0, pos_weight=compute_pos_weight(y_train, cap=min(pw_cap, 10.0)))
    elif loss_name == "asl":
        return AsymmetricLoss(gamma_neg=4.0, gamma_pos=0.0, clip=0.05)
    elif loss_name == "bce":
        return nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unknown loss_name: {loss_name}")


def _macro_ap_safe(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    aps = []
    for j in range(y_true.shape[1]):
        if 0 < y_true[:, j].sum() < len(y_true):
            aps.append(average_precision_score(y_true[:, j], y_prob[:, j]))
    return float(np.mean(aps)) if aps else 0.0


def train_one_fold_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_eval_val: np.ndarray,
    X_eval_test: np.ndarray,
    loss_name: str = "asl",
    seed: int = 42,
    hidden_dim: int = 256,
    out_dim: int = 128,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    max_epochs: int = 60,
    patience: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = ResidualTabularMLP(X_tr.shape[1], y_tr.shape[1], hidden_dim=hidden_dim, out_dim=out_dim, dropout=dropout)
    criterion = make_loss_fn(loss_name, y_tr)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    ds_tr = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32))
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    t_X_va = torch.tensor(X_va, dtype=torch.float32)
    t_X_ev_val = torch.tensor(X_eval_val, dtype=torch.float32)
    t_X_ev_test = torch.tensor(X_eval_test, dtype=torch.float32)

    best_ap = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in dl_tr:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_prob = torch.sigmoid(model(t_X_va)).numpy()
        va_ap = _macro_ap_safe(y_va, va_prob)
        if va_ap > best_ap + 1e-5:
            best_ap = va_ap
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_oof = torch.sigmoid(model(t_X_va)).numpy()
        p_val = torch.sigmoid(model(t_X_ev_val)).numpy()
        p_test = torch.sigmoid(model(t_X_ev_test)).numpy()
    return p_oof, p_val, p_test, best_epoch


def train_one_fold_amtl(
    X_tr: np.ndarray,
    y_mi_tr: np.ndarray,
    y_anat_tr: np.ndarray,
    X_va: np.ndarray,
    y_mi_va: np.ndarray,
    X_eval_val: np.ndarray,
    X_eval_test: np.ndarray,
    anat_groups: List[List[int]],
    loss_name: str = "asl",
    lambda_anat: float = 0.3,
    lambda_cons: float = 0.2,
    seed: int = 42,
    hidden_dim: int = 256,
    out_dim: int = 128,
    dropout: float = 0.3,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    max_epochs: int = 60,
    patience: int = 12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = AnatomyAwareTabularMTL(
        in_dim=X_tr.shape[1],
        num_labels=y_mi_tr.shape[1],
        num_regions=y_anat_tr.shape[1],
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        dropout=dropout,
    )
    crit_mi = make_loss_fn(loss_name, y_mi_tr)
    crit_anat = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    ds_tr = TensorDataset(
        torch.tensor(X_tr, dtype=torch.float32),
        torch.tensor(y_mi_tr, dtype=torch.float32),
        torch.tensor(y_anat_tr, dtype=torch.float32),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)

    t_X_va = torch.tensor(X_va, dtype=torch.float32)
    t_X_ev_val = torch.tensor(X_eval_val, dtype=torch.float32)
    t_X_ev_test = torch.tensor(X_eval_test, dtype=torch.float32)

    best_ap = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, y_mi_b, y_an_b in dl_tr:
            optimizer.zero_grad()
            mi_logits, anat_logits = model(xb)
            loss = crit_mi(mi_logits, y_mi_b)
            if lambda_anat > 0:
                loss = loss + lambda_anat * crit_anat(anat_logits, y_an_b)
            if lambda_cons > 0:
                mi_probs = torch.sigmoid(mi_logits)
                anat_probs = torch.sigmoid(anat_logits)
                # Derived region probability = max of constituent MI label probabilities
                derived_regions = torch.stack([mi_probs[:, idxs].max(dim=1).values for idxs in anat_groups], dim=1)
                loss_cons = F.mse_loss(anat_probs, derived_regions)
                loss = loss + lambda_cons * loss_cons
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_mi_logits, _ = model(t_X_va)
            va_prob = torch.sigmoid(va_mi_logits).numpy()
        va_ap = _macro_ap_safe(y_mi_va, va_prob)
        if va_ap > best_ap + 1e-5:
            best_ap = va_ap
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_oof = torch.sigmoid(model(t_X_va)[0]).numpy()
        p_val = torch.sigmoid(model(t_X_ev_val)[0]).numpy()
        p_test = torch.sigmoid(model(t_X_ev_test)[0]).numpy()
    return p_oof, p_val, p_test, best_epoch
