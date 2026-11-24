"""Metric calculations and diagnostic evaluation for multi-task cancer imaging.

Provides:
    - dice_coefficient: Mean Dice coefficient over a batch (with configurable empty score).
    - positive_slice_dice: Dice computed strictly on samples with non-empty ground-truth masks.
    - iou_coefficient: Jaccard Index (Intersection over Union).
    - compute_comprehensive_metrics: Full suite of segmentation and classification metrics.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import torch
import torch.nn.functional as F


def _prepare_multiclass_pred_target(
    seg_pred: torch.Tensor,
    seg_target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert multi-class logits to label map and squeeze singleton channel on targets."""
    pred = torch.argmax(seg_pred, dim=1)
    if seg_target.ndim == 4 and seg_target.size(1) == 1:
        seg_target = seg_target.squeeze(1)
    return pred, seg_target


def dice_coefficient(
    seg_pred: torch.Tensor,
    seg_target: torch.Tensor,
    seg_classes: int,
    empty_score: float = 1.0,
) -> float:
    """Compute mean Dice coefficient over a batch.

    Args:
        seg_pred: Raw segmentation logits (B, C, H, W) or (B, 1, H, W).
        seg_target: Ground-truth masks.
        seg_classes: Number of segmentation classes (1 = binary).
        empty_score: Value assigned when both pred and target are empty (union == 0).
                     Default is 1.0 (historical convention), set to 0.0 or np.nan for diagnostic analysis.

    Returns:
        Mean Dice score as a Python float.
    """
    if seg_classes == 1:
        pred = (torch.sigmoid(seg_pred) > 0.5).float()
        intersection = (pred * seg_target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + seg_target.sum(dim=(1, 2, 3))
        empty_val = torch.full_like(union, fill_value=empty_score)
        scores = torch.where(
            union == 0,
            empty_val,
            (2.0 * intersection) / (union + 1e-8),
        )
        return float(scores.mean().item())

    pred, seg_target = _prepare_multiclass_pred_target(seg_pred, seg_target)
    scores = []
    for c in range(seg_classes):
        p = (pred == c).float()
        t = (seg_target == c).float()
        inter = (p * t).sum()
        union = p.sum() + t.sum()
        if float(union) == 0.0:
            scores.append(float(empty_score))
        else:
            scores.append(float((2.0 * inter) / (union + 1e-8)))
    return float(np.mean(scores))


def dice_coefficient_per_sample(
    seg_pred: torch.Tensor,
    seg_target: torch.Tensor,
    seg_classes: int,
    empty_score: float = 1.0,
) -> torch.Tensor:
    """Compute per-sample Dice coefficient over a batch.

    Binary branch (``seg_classes == 1``): returns the per-sample Dice tensor
    ``(B,)`` computed with the same sigmoid-threshold and ``empty_score``
    convention as :func:`dice_coefficient` (union == 0 -> ``empty_score``).

    Multi-class branch: per-sample score is the mean over classes of that
    sample's per-class Dice, using the same ``empty_score`` convention
    (a class with zero foreground in both pred and target contributes
    ``empty_score`` for that sample). Returns a tensor of shape ``(B,)``.

    Args:
        seg_pred: Raw segmentation logits (B, C, H, W) or (B, 1, H, W).
        seg_target: Ground-truth masks.
        seg_classes: Number of segmentation classes (1 = binary).
        empty_score: Value assigned when both pred and target are empty.

    Returns:
        Per-sample Dice tensor of shape ``(B,)``.
    """
    if seg_classes == 1:
        pred = (torch.sigmoid(seg_pred) > 0.5).float()
        intersection = (pred * seg_target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + seg_target.sum(dim=(1, 2, 3))
        empty_val = torch.full_like(union, fill_value=empty_score)
        return torch.where(
            union == 0,
            empty_val,
            (2.0 * intersection) / (union + 1e-8),
        )

    # Multi-class: per-sample = mean over classes of that sample's per-class dice.
    pred, seg_target = _prepare_multiclass_pred_target(seg_pred, seg_target)
    batch = seg_pred.size(0)
    per_sample = torch.zeros(batch, dtype=torch.float32, device=seg_pred.device)
    for c in range(seg_classes):
        p = (pred == c).float()
        t = (seg_target == c).float()
        inter = (p * t).sum(dim=(1, 2) if p.ndim == 3 else (1, 2, 3))
        union = p.sum(dim=(1, 2) if p.ndim == 3 else (1, 2, 3)) + t.sum(dim=(1, 2) if t.ndim == 3 else (1, 2, 3))
        empty_val = torch.full_like(union, fill_value=empty_score)
        per_sample += torch.where(
            union == 0,
            empty_val,
            (2.0 * inter) / (union + 1e-8),
        )
    return per_sample / float(seg_classes)


def positive_slice_dice(
    seg_pred: torch.Tensor,
    seg_target: torch.Tensor,
    seg_classes: int,
) -> float | None:
    """Compute mean Dice coefficient strictly on samples/slices that contain foreground lesions.

    Filters out empty ground-truth masks (sum == 0) to eliminate true-negative empty mask inflation.

    Args:
        seg_pred: Raw segmentation logits.
        seg_target: Ground-truth masks.
        seg_classes: Number of segmentation classes.

    Returns:
        Mean foreground Dice score, or None if no positive slices exist in the batch.
    """
    if seg_classes == 1:
        target_sums = seg_target.sum(dim=(1, 2, 3))
        pos_mask = target_sums > 0
        if not pos_mask.any():
            return None
        pred = (torch.sigmoid(seg_pred[pos_mask]) > 0.5).float()
        target = seg_target[pos_mask]
        intersection = (pred * target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        scores = (2.0 * intersection) / (union + 1e-8)
        return float(scores.mean().item())

    # Multi-class: compute foreground-only dice (classes >= 1)
    pred, seg_target = _prepare_multiclass_pred_target(seg_pred, seg_target)
    scores = []
    for c in range(1, seg_classes):
        p = (pred == c).float()
        t = (seg_target == c).float()
        if float(t.sum()) == 0.0:
            continue
        inter = (p * t).sum()
        union = p.sum() + t.sum()
        scores.append(float((2.0 * inter) / (union + 1e-8)))

    if not scores:
        return None
    return float(np.mean(scores))


def iou_coefficient(
    seg_pred: torch.Tensor,
    seg_target: torch.Tensor,
    seg_classes: int,
) -> float:
    """Compute Intersection over Union (Jaccard Index) over a batch."""
    if seg_classes == 1:
        pred = (torch.sigmoid(seg_pred) > 0.5).float()
        intersection = (pred * seg_target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + seg_target.sum(dim=(1, 2, 3)) - intersection
        scores = torch.where(
            union == 0,
            torch.ones_like(union),
            intersection / (union + 1e-8),
        )
        return float(scores.mean().item())

    pred, seg_target = _prepare_multiclass_pred_target(seg_pred, seg_target)
    scores = []
    for c in range(seg_classes):
        p = (pred == c).float()
        t = (seg_target == c).float()
        inter = (p * t).sum()
        union = p.sum() + t.sum() - inter
        if float(union) == 0.0:
            scores.append(1.0)
        else:
            scores.append(float(inter / (union + 1e-8)))
    return float(np.mean(scores))


def compute_comprehensive_metrics(
    seg_pred: torch.Tensor,
    seg_target: torch.Tensor,
    cls_pred: torch.Tensor,
    cls_target: torch.Tensor,
    seg_classes: int,
    num_classes: int,
) -> dict[str, float]:
    """Compute full suite of multi-task diagnostic metrics.

    Returns dict with:
        - dice_all: Standard macro Dice (empty=1.0)
        - dice_pos: Positive-slice foreground Dice (empty excluded)
        - iou: Jaccard index
        - cls_acc: Top-1 classification accuracy
        - cls_balanced_acc: Mean per-class recall
        - empty_mask_pct: Percentage of samples with zero foreground in ground truth
    """
    metrics: dict[str, float] = {}

    # Segmentation
    metrics["dice_all"] = dice_coefficient(seg_pred, seg_target, seg_classes, empty_score=1.0)
    metrics["dice_zero_empty"] = dice_coefficient(seg_pred, seg_target, seg_classes, empty_score=0.0)
    pos_dice = positive_slice_dice(seg_pred, seg_target, seg_classes)
    metrics["dice_pos"] = pos_dice if pos_dice is not None else float("nan")
    metrics["iou"] = iou_coefficient(seg_pred, seg_target, seg_classes)

    if seg_classes == 1:
        target_sums = seg_target.sum(dim=(1, 2, 3))
        empty_count = int((target_sums == 0).sum().item())
        metrics["empty_mask_pct"] = (empty_count / max(1, len(seg_target))) * 100.0
    else:
        # Multi-class: check if all foreground classes are 0
        fg_sum = (seg_target > 0).float().sum(dim=(1, 2) if seg_target.ndim == 3 else (1, 2, 3))
        empty_count = int((fg_sum == 0).sum().item())
        metrics["empty_mask_pct"] = (empty_count / max(1, len(seg_target))) * 100.0

    # Classification
    pred_labels = cls_pred.argmax(dim=1)
    correct = (pred_labels == cls_target).float()
    metrics["cls_acc"] = float(correct.mean().item()) * 100.0

    # Balanced accuracy (mean recall per class)
    per_class_recalls = []
    for c in range(num_classes):
        c_mask = cls_target == c
        if c_mask.any():
            rec = (pred_labels[c_mask] == c).float().mean().item()
            per_class_recalls.append(rec)
    metrics["cls_balanced_acc"] = (float(np.mean(per_class_recalls)) * 100.0) if per_class_recalls else 0.0

    return metrics


# ---------------------------------------------------------------------------
# Journal-v2 disaggregated / absent-class-aware metrics (public helpers)
# ---------------------------------------------------------------------------

def _to_2d_mask_tensor(x) -> torch.Tensor:
    """Normalize a mask to a float ``(N, H, W)`` tensor (accepts 3D or 4D, torch/np)."""
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    x = x.float()
    if x.ndim == 4 and x.size(1) == 1:
        x = x.squeeze(1)
    if x.ndim != 3:
        raise ValueError(f"expected (N,H,W) or (N,1,H,W) mask, got shape {tuple(x.shape)}")
    return x


def _binary_per_sample_dice(pred: torch.Tensor, target: torch.Tensor, eps: float) -> torch.Tensor:
    """Per-sample binary Dice ``(N,)`` with union==0 -> 0.0 (empty handled by caller)."""
    inter = (pred * target).sum(dim=(1, 2))
    union = pred.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    return torch.where(
        union > 0,
        (2.0 * inter) / (union + eps),
        torch.zeros_like(union),
    )


def compute_disaggregated_dice(
    preds,
    targets,
    seg_classes: int,
    foreground_classes: list[int] | None = None,
    background_idx: int = 0,
    eps: float = 1e-9,
) -> dict:
    """Disaggregated Dice metrics separating empty-mask behaviour from foreground quality.

    Binary branch (``seg_classes == 1``)
        ``preds`` / ``targets`` are binary masks of shape ``(N, H, W)`` or
        ``(N, 1, H, W)``. Returns per-sample ``dice_empty1`` (D(empty, empty)=1)
        and ``dice_empty0`` (D(empty, empty)=0) averages, the empty-ground-truth
        fraction ``rho``, the empty-prediction fraction, ``q_empty =
        P(hatY=empty | Y=empty)`` (``None`` when no empty-GT sample exists), the
        positive-slice Dice ``dice_pos_only`` (``None`` when none), and
        ``identity_max_err = |D_all,1 - (rho*q_empty + (1-rho)*D_pos)|`` which is
        asserted ``< 1e-9`` whenever ``0 < rho < 1``.

    Multi-class branch (``seg_classes > 1``)
        ``preds`` / ``targets`` are integer-label masks of shape ``(N, H, W)``.
        ``dice_fg_present`` averages binary Dice ONLY over the foreground
        classes that are actually present in each sample's ground truth, and
        only over samples that have at least one such class. ``per_class_fg_dice``
        reports per-foreground-class Dice over the samples where that class is
        present in the ground truth. ``dice_multiclass_naive_empty1`` is the
        (deliberately named *naive*) unweighted macro Dice over all
        ``0 .. seg_classes-1`` with ``empty_score = 1.0``, reported both at the
        sample level and batch level (batch-level pools all provided samples,
        the ``batch_size=32`` convention) to expose the absent-class inflation.

    Args:
        preds: Predicted masks (binary float or integer-label).
        targets: Ground-truth masks (same layout as ``preds``).
        seg_classes: 1 for binary, else number of label classes.
        foreground_classes: Explicit foreground label list (e.g. ``[1]`` for PANDA
            whose on-disk masks are ``{0, 1}``; ``[1, 2, 3, 4]`` for PanNuke whose
            masks use ``{1..4}`` nuclear classes with ``5`` as background and no ``0``).
            Defaults to all classes except ``background_idx``.
        background_idx: Label treated as background when ``foreground_classes`` is
            not supplied (default ``0``).
        eps: Numerical stabiliser for Dice denominators.

    Returns:
        ``dict`` of metrics (keys depend on the branch; see docstring).
    """
    if seg_classes == 1:
        return _compute_binary_disaggregated(preds, targets, eps)

    pred = _to_2d_mask_tensor(preds).long()
    tgt = _to_2d_mask_tensor(targets).long()
    n = pred.shape[0]
    fg_classes = (
        list(foreground_classes)
        if foreground_classes is not None
        else [c for c in range(seg_classes) if c != background_idx]
    )

    # --- dice_fg_present: per-sample mean over GT-present foreground classes ---
    sample_fg_dice: list[float] = []
    per_class_vals: dict[int, list[float]] = {c: [] for c in fg_classes}
    n_fg_present_samples = 0
    empty_fg_gt_count = 0
    pred_fg_empty_among_empty_gt = 0
    for i in range(n):
        present = [c for c in fg_classes if bool((tgt[i] == c).any())]
        if not present:
            empty_fg_gt_count += 1
            # empty-GT foreground: does the prediction also emit no foreground?
            pred_has_fg = any(bool((pred[i] == c).any()) for c in fg_classes)
            if not pred_has_fg:
                pred_fg_empty_among_empty_gt += 1
            continue
        n_fg_present_samples += 1
        vals: list[float] = []
        for c in present:
            p = (pred[i] == c).float()
            t = (tgt[i] == c).float()
            d = float(
                torch.where(
                    (p.sum() + t.sum()) > 0,
                    (2.0 * (p * t).sum()) / ((p.sum() + t.sum()) + eps),
                    torch.zeros((), device=pred.device),
                ).item()
            )
            vals.append(d)
            per_class_vals[c].append(d)
        sample_fg_dice.append(sum(vals) / len(vals))

    dice_fg_present = float(np.mean(sample_fg_dice)) if sample_fg_dice else None
    per_class_fg_dice = {
        int(c): (float(np.mean(v)) if v else None) for c, v in per_class_vals.items()
    }
    empty_fg_gt_frac = empty_fg_gt_count / max(1, n)
    q_empty_fg = (
        pred_fg_empty_among_empty_gt / empty_fg_gt_count if empty_fg_gt_count > 0 else None
    )

    # --- naive macro Dice over ALL classes with empty_score=1.0 ---
    def _naive_sample_level() -> float:
        total = 0.0
        for i in range(n):
            vals = []
            for c in range(seg_classes):
                p = (pred[i] == c).float()
                t = (tgt[i] == c).float()
                union = p.sum() + t.sum()
                if union == 0:
                    vals.append(1.0)
                else:
                    vals.append(float((2.0 * (p * t).sum()) / (union + eps)))
            total += sum(vals) / len(vals)
        return total / max(1, n)

    def _naive_batch_level() -> float:
        # Pool ALL provided samples (equivalent to a single batch_size=32 pool).
        vals = []
        for c in range(seg_classes):
            p = (pred == c).float()
            t = (tgt == c).float()
            union = p.sum() + t.sum()
            if union == 0:
                vals.append(1.0)
            else:
                vals.append(float((2.0 * (p * t).sum()) / (union + eps)))
        return sum(vals) / len(vals)

    return {
        "n_samples": n,
        "foreground_classes": fg_classes,
        "n_fg_present_samples": n_fg_present_samples,
        "empty_fg_gt_frac": empty_fg_gt_frac,
        "q_empty_fg": q_empty_fg,
        "dice_fg_present": dice_fg_present,
        "per_class_fg_dice": per_class_fg_dice,
        "dice_multiclass_naive_empty1": _naive_sample_level(),
        "dice_multiclass_naive_empty1_batch": _naive_batch_level(),
    }


def _empty_score_of(union: torch.Tensor, dice_val: torch.Tensor, score: float = 1.0) -> torch.Tensor:
    return torch.where(union > 0, dice_val, torch.full_like(dice_val, float(score)))


def _compute_binary_disaggregated(preds, targets, eps: float) -> dict:
    pred = _to_2d_mask_tensor(preds)
    tgt = _to_2d_mask_tensor(targets)
    n = pred.shape[0]

    pred_sum = pred.sum(dim=(1, 2))
    tgt_sum = tgt.sum(dim=(1, 2))
    inter = (pred * tgt).sum(dim=(1, 2))

    gt_empty = tgt_sum == 0
    pred_empty = pred_sum == 0
    n_empty_gt = int(gt_empty.sum())
    n_pos_gt = n - n_empty_gt
    n_empty_pred = int(pred_empty.sum())

    rho = n_empty_gt / n if n else 0.0

    # per-sample Dice (union==0 -> 0 here; we rebuild empty1/empty0 with the
    # desired convention)
    base = torch.where(
        (pred_sum + tgt_sum) > 0,
        (2.0 * inter) / ((pred_sum + tgt_sum) + eps),
        torch.zeros_like(pred_sum, dtype=torch.float64),
    )
    # D(empty, empty) = empty_score convention: the 1.0/0.0 score applies only
    # to samples whose GT AND prediction are BOTH empty. An empty-GT sample
    # with a non-empty prediction has union > 0, so it contributes its true
    # (zero) Dice -- which is exactly what makes the disaggregated identity
    # D_all,1 = rho*q_empty + (1-rho)*D_pos hold to machine precision.
    dice_empty1 = torch.where(gt_empty & pred_empty, torch.ones_like(base), base)
    dice_empty0 = torch.where(gt_empty & pred_empty, torch.zeros_like(base), base)

    dice_all_empty1 = float(dice_empty1.to(torch.float64).mean())
    dice_all_empty0 = float(dice_empty0.to(torch.float64).mean())

    pos_mask = ~gt_empty
    dice_pos_only = float(dice_empty1.to(torch.float64)[pos_mask].mean()) if n_pos_gt > 0 else None

    # q_empty = P(pred empty | gt empty)
    if n_empty_gt > 0:
        q_empty = float((gt_empty & pred_empty).sum()) / n_empty_gt
    else:
        q_empty = None

    identity_max_err = None
    if 0 < rho < 1 and q_empty is not None and dice_pos_only is not None:
        recon = rho * q_empty + (1.0 - rho) * dice_pos_only
        identity_max_err = abs(dice_all_empty1 - recon)
        if not identity_max_err < 1e-9:
            raise AssertionError(
                f"binary disaggregated-Dice identity violated: "
                f"|{dice_all_empty1} - ({rho:.6g}*{q_empty:.6g} + {1-rho:.6g}*{dice_pos_only:.6g})| "
                f"= {identity_max_err:.3e} >= 1e-9"
            )

    return {
        "n_samples": n,
        "n_empty_gt": n_empty_gt,
        "n_pos_gt": n_pos_gt,
        "empty_gt_frac": rho,
        "empty_pred_frac": n_empty_pred / n if n else 0.0,
        "q_empty": q_empty,
        "dice_all_empty1": dice_all_empty1,
        "dice_all_empty0": dice_all_empty0,
        "dice_pos_only": dice_pos_only,
        "identity_max_err": identity_max_err,
    }


def compute_classification_metrics(
    y_true,
    y_pred,
    num_classes: int,
    ordinal: bool = False,
) -> dict:
    """Classification quality metrics robust to degenerate (single-class) splits.

    Args:
        y_true / y_pred: 1-D sequences of integer class labels (list or ndarray).
        num_classes: Total number of classes (drives the confusion-matrix shape and
            the macro/weighted F1 reduction over all classes).
        ordinal: If True, compute quadratic-weighted kappa (QWK); otherwise ``None``.

    Returns:
        ``dict`` with ``accuracy`` (float), ``macro_f1`` (float, zero-division=0),
        ``weighted_f1`` (float), ``per_class_f1`` (list of ``num_classes`` floats),
        ``confusion_matrix`` (``num_classes`` x ``num_classes`` nested list of ints),
        and ``qwk`` (float if ``ordinal`` else ``None``; ``None`` if the split is
        degenerate single-class so QWK is undefined).
    """
    import sklearn.metrics as skm

    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    n = len(y_true)

    acc = float((y_true == y_pred).mean()) if n else 0.0

    per_class = skm.f1_score(
        y_true, y_pred, labels=list(range(num_classes)), average=None, zero_division=0
    )
    per_class = [float(x) for x in np.asarray(per_class, dtype=np.float64)]
    macro_f1 = float(np.mean(per_class)) if per_class else 0.0
    weighted_f1 = float(
        skm.f1_score(y_true, y_pred, labels=list(range(num_classes)), average="weighted", zero_division=0)
    )

    cm = skm.confusion_matrix(
        y_true, y_pred, labels=list(range(num_classes))
    )
    confusion_matrix = cm.astype(int).tolist()

    qwk: float | None = None
    if ordinal:
        try:
            # sklearn's cohen_kappa_score emits a UserWarning + UndefinedMetricWarning
            # and returns nan for a single-class split; suppress both and map the
            # undefined (nan) result to None per this function's documented contract.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                warnings.simplefilter("ignore")
                qwk = float(
                    skm.cohen_kappa_score(
                        y_true,
                        y_pred,
                        labels=list(range(num_classes)),
                        weights="quadratic",
                    )
                )
            if not math.isfinite(qwk):
                qwk = None
        except ValueError:
            # Degenerate single-class split: QWK undefined -> report None, no raise.
            qwk = None

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_f1": per_class,
        "confusion_matrix": confusion_matrix,
        "qwk": qwk,
    }