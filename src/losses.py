"""Segmentation loss criteria and class-weighting utilities.

Provides:
    - SoftDiceLoss: Float32 soft Dice loss (binary sigmoid or multi-class softmax).
    - BCEDiceLoss: Equal blend of BCEWithLogitsLoss and binary SoftDiceLoss.
    - FocalTverskyLoss: Float32 Focal Tversky loss (Salehi et al. / Abraham & Khan).
    - compute_inverse_freq_weights: Inverse-frequency class weights for CrossEntropyLoss.
    - build_seg_criterion: Factory mapping config loss names to criteria.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _prepare_probs_and_targets(
    logits: torch.Tensor,
    targets: torch.Tensor,
    seg_classes: int,
    batch_reduction: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Cast logits to float32 probabilities and shape-align float32 targets."""
    logits_f = logits.float()
    if seg_classes == 1:
        probs = torch.sigmoid(logits_f)
        tgt = targets.float()
        if tgt.ndim == probs.ndim - 1:
            tgt = tgt.unsqueeze(1)
        reduce_dims = (
            tuple(range(0, probs.ndim))
            if batch_reduction
            else tuple(range(1, probs.ndim))
        )
        return probs, tgt, reduce_dims

    probs = torch.softmax(logits_f, dim=1)
    tgt_idx = targets
    if tgt_idx.ndim == probs.ndim and tgt_idx.size(1) == 1:
        tgt_idx = tgt_idx.squeeze(1)
    one_hot = F.one_hot(tgt_idx.long(), num_classes=seg_classes)
    perm = (0, one_hot.ndim - 1, *range(1, one_hot.ndim - 1))
    tgt = one_hot.permute(*perm).float()
    reduce_dims = (
        (0, *range(2, probs.ndim))
        if batch_reduction
        else tuple(range(2, probs.ndim))
    )
    return probs, tgt, reduce_dims


class SoftDiceLoss(nn.Module):
    """Soft Dice loss computed in float32 to prevent mixed-precision underflow."""

    def __init__(
        self,
        seg_classes: int = 1,
        smooth: float = 1.0,
        batch_reduction: bool = True,
    ) -> None:
        super().__init__()
        if seg_classes < 1:
            raise ValueError(f"seg_classes must be >= 1, got {seg_classes}")
        self.seg_classes = int(seg_classes)
        self.smooth = float(smooth)
        self.batch_reduction = bool(batch_reduction)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, tgt, dims = _prepare_probs_and_targets(
            logits, targets, self.seg_classes, batch_reduction=self.batch_reduction
        )
        inter = (probs * tgt).sum(dim=dims)
        denom = probs.sum(dim=dims) + tgt.sum(dim=dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class BCEDiceLoss(nn.Module):
    """0.5 * BCEWithLogitsLoss + 0.5 * SoftDiceLoss for binary segmentation."""

    def __init__(self, smooth: float = 1.0, batch_reduction: bool = True) -> None:
        super().__init__()
        self.batch_reduction = bool(batch_reduction)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(
            seg_classes=1,
            smooth=smooth,
            batch_reduction=self.batch_reduction,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        tgt_f = targets.float()
        if tgt_f.ndim == logits_f.ndim - 1:
            tgt_f = tgt_f.unsqueeze(1)
        return 0.5 * self.bce(logits_f, tgt_f) + 0.5 * self.dice(logits_f, tgt_f)


class FocalTverskyLoss(nn.Module):
    """Focal Tversky loss computed in float32, returning a scalar mean."""

    def __init__(
        self,
        seg_classes: int = 1,
        alpha: float = 0.3,
        beta: float = 0.7,
        gamma: float = 0.75,
        smooth: float = 1.0,
        batch_reduction: bool = True,
    ) -> None:
        super().__init__()
        if seg_classes < 1:
            raise ValueError(f"seg_classes must be >= 1, got {seg_classes}")
        self.seg_classes = int(seg_classes)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.smooth = float(smooth)
        self.batch_reduction = bool(batch_reduction)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs, tgt, dims = _prepare_probs_and_targets(
            logits, targets, self.seg_classes, batch_reduction=self.batch_reduction
        )
        tp = (probs * tgt).sum(dim=dims)
        fp = (probs * (1.0 - tgt)).sum(dim=dims)
        fn = ((1.0 - probs) * tgt).sum(dim=dims)
        tversky = (tp + self.smooth) / (
            tp + self.beta * fn + self.alpha * fp + self.smooth
        )
        return ((1.0 - tversky).clamp(min=1e-7) ** self.gamma).mean()


def compute_inverse_freq_weights(
    labels: np.ndarray,
    num_classes: int,
    device: str | torch.device,
) -> torch.Tensor:
    """Compute inverse-frequency class weights for ``CrossEntropyLoss``."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(
        np.float32
    )
    weights = np.zeros(num_classes, dtype=np.float32)
    present = counts > 0
    if present.any():
        weights[present] = counts.sum() / (num_classes * counts[present])
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_seg_criterion(seg_loss_name: str, seg_classes: int) -> nn.Module:
    """Build a segmentation loss criterion by name and class count."""
    if seg_loss_name == "default":
        return nn.BCEWithLogitsLoss() if seg_classes == 1 else nn.CrossEntropyLoss()
    if seg_loss_name == "bce_dice":
        if seg_classes != 1:
            raise ValueError(
                "bce_dice loss is only defined for binary segmentation "
                f"(seg_classes == 1); got seg_classes={seg_classes}."
            )
        return BCEDiceLoss(batch_reduction=True)
    if seg_loss_name == "focal_tversky":
        return FocalTverskyLoss(seg_classes=seg_classes, batch_reduction=True)
    raise ValueError(f"Unknown segmentation loss: {seg_loss_name!r}")


__all__ = [
    "SoftDiceLoss",
    "BCEDiceLoss",
    "FocalTverskyLoss",
    "compute_inverse_freq_weights",
    "build_seg_criterion",
]
