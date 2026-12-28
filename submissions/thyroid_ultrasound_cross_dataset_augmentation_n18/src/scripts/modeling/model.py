#!/usr/bin/env python3
"""
scripts/modeling/model.py
ResNet-18 Thyroid Nodule Malignancy Classifier.
Complies with Research Protocol v1.6 Section 11:
- ResNet-18 backbone (ImageNet weights)
- Single linear head 512 -> 1 logit
- Weighted BCE with Logits loss (pos_weight = N_benign / N_malignant)
"""

from typing import Optional
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class ThyroidResNet18(nn.Module):
    """
    Fixed ResNet-18 architecture for binary thyroid nodule classification.
    Input: (B, 3, 224, 224)
    Output: (B, 1) logit
    """
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)

        # Replace the 1000-class fc head with a single logit linear projection
        in_features = self.backbone.fc.in_features  # 512
        self.backbone.fc = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Returns raw logit
        return self.backbone(x)

def get_weighted_bce_loss(pos_weight_value: float) -> nn.BCEWithLogitsLoss:
    """
    Instantiates BCEWithLogitsLoss with fixed positive class weight.
    pos_weight = N_benign / N_malignant computed strictly from training split.
    """
    pw = torch.tensor([pos_weight_value], dtype=torch.float32)
    return nn.BCEWithLogitsLoss(pos_weight=pw)
