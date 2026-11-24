"""Modular Campaign II (inner_val_outer_test) runner.

Clean, standalone execution path for Campaign II multi-task experiments:
  - Deterministic seeding and DataLoader worker initialization.
  - Zero-leakage 90/10 inner-train / inner-val splitting (patient/group-aware).
  - bf16 autocast on CUDA with NO GradScaler (eliminating scaler/PCGrad/GradNorm
    interactions).
  - Task modes: ``joint``, ``cls_only``, ``seg_only``.
  - Gradient methods: ``static``, ``pcgrad``, ``gradnorm_param``, ``gradnorm_canon``.
  - True gradient accumulation (``grad_accum >= 1``) with partial final window
    normalization.
  - Shared-encoder gradient-interference probing written to ``grad_log.jsonl``.
  - Strict one-shot outer-test evaluation writing ``fold_metrics.json``,
    ``run_config.json``, ``test_preds.npz``, ``epoch_log.jsonl``, and
    ``grad_log.jsonl`` matching ``scripts/build_final_registry.py``.
"""
from __future__ import annotations

import contextlib
import logging
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit, StratifiedShuffleSplit
from torch.utils.data import DataLoader

from src.checkpoints import load_checkpoint, save_checkpoint
from src.config import DATASET_META, GRAD_CLIP_MAX_NORM, RESULTS_DIR
from src.data import MultiTaskDataset, build_transforms
from src.losses import build_seg_criterion, compute_inverse_freq_weights
from src.metrics import (
    compute_classification_metrics,
    dice_coefficient,
    dice_coefficient_per_sample,
    positive_slice_dice,
)
from src.models import MultiTaskUNet
from src.optimization import (
    GradNormCanonicalController,
    GradNormParamController,
    pcgrad_project,
    probe_shared_gradients,
    shared_encoder_params,
    shared_grad_anchor_param,
)
from src.utils import append_jsonl, atomic_json_write

logger = logging.getLogger(__name__)


def _seed_worker(worker_id: int) -> None:
    """Deterministically seed Python, NumPy, and PyTorch inside DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def foreground_classes_for(dataset: str, seg_classes: int) -> list[int] | None:
    """Return foreground mask class IDs for disaggregated evaluation."""
    if seg_classes == 1:
        return None
    if dataset == "panda":
        return [1, 2, 3, 4, 5]
    if dataset == "pannuke":
        return [0, 1, 2, 3, 4]
    return [c for c in range(seg_classes) if c != 0]


def make_inner_val_split(
    train_idx: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
    fold_idx: int,
    grouping: str | None,
    val_frac: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split ``train_idx`` into ``(inner_train, inner_val)``.

    Uses ``GroupShuffleSplit`` when ``grouping != "image"`` and the subset has
    at least 2 groups with fewer unique groups than samples; otherwise uses
    ``StratifiedShuffleSplit`` (with a ``ShuffleSplit`` fallback if any rare
    class has fewer than 2 samples). Asserts zero sample and group overlap.
    """
    outer_train_idx = np.asarray(train_idx)
    sub_labels = labels[outer_train_idx]
    sub_groups = groups[outer_train_idx]
    n = len(outer_train_idx)
    n_unique_groups = len(np.unique(sub_groups))
    split_seed = int(seed) + int(fold_idx)
    x_dummy = np.zeros(n, dtype=np.int64)

    if grouping != "image" and 2 <= n_unique_groups < n:
        splitter = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=split_seed)
        sub_tr, sub_va = next(splitter.split(x_dummy, sub_labels, sub_groups))
    else:
        try:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=val_frac, random_state=split_seed
            )
            sub_tr, sub_va = next(splitter.split(x_dummy, sub_labels))
        except ValueError:
            splitter = ShuffleSplit(
                n_splits=1, test_size=val_frac, random_state=split_seed
            )
            sub_tr, sub_va = next(splitter.split(x_dummy))

    inner_train = outer_train_idx[sub_tr]
    inner_val = outer_train_idx[sub_va]

    assert set(inner_train.tolist()).isdisjoint(inner_val.tolist()), (
        "inner train/val sample overlap"
    )
    assert set(np.unique(groups[inner_train])).isdisjoint(set(np.unique(groups[inner_val]))), (
        "inner train/val group overlap (leakage!)"
    )
    return inner_train, inner_val


def _infer_num_classes(
    info: dict,
    dataset: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> int:
    if info.get("num_classes") is not None:
        return int(info["num_classes"])
    n = len(y_true)
    if y_prob.ndim == 2 and y_prob.shape[0] == n and y_prob.shape[1] >= 2:
        return int(y_prob.shape[1])
    if dataset in DATASET_META:
        return int(DATASET_META[dataset]["num_classes"])
    max_lab = max(int(y_true.max(initial=0)), int(y_pred.max(initial=0)))
    return max(2, max_lab + 1)


def compute_test_disaggregated(
    info: dict,
    dataset: str,
    seg_classes: int,
    fg_classes: list[int] | None = None,
) -> dict:
    """Compute outer-test classification and disaggregated Dice summary."""
    y_true = np.asarray(info.get("y_true", []), dtype=np.int64)
    n = len(y_true)
    if n == 0:
        return {}

    y_pred = np.asarray(info["y_pred"], dtype=np.int64)
    y_prob = np.asarray(info.get("y_prob", []), dtype=np.float32)
    empty_gt = np.asarray(info["empty_gt"], dtype=bool)
    empty_pred = np.asarray(info["empty_pred"], dtype=bool)
    dice_all1 = np.asarray(info["per_sample_dice_all1"], dtype=np.float64)
    dice_all0 = np.asarray(info["per_sample_dice_all0"], dtype=np.float64)
    dice_fg = np.asarray(info["per_sample_dice_fg"], dtype=np.float64)

    num_classes = _infer_num_classes(info, dataset, y_true, y_pred, y_prob)
    cls_metrics = compute_classification_metrics(
        y_true, y_pred, num_classes, ordinal=(dataset == "panda")
    )

    if seg_classes == 1:
        n_empty_gt = int(empty_gt.sum())
        n_pos_gt = n - n_empty_gt
        empty_gt_frac = float(n_empty_gt / n)
        empty_pred_frac = float(empty_pred.sum() / n)
        q_empty = (
            float((empty_gt & empty_pred).sum() / n_empty_gt)
            if n_empty_gt > 0
            else None
        )
        dice_all_empty1 = float(dice_all1.mean())
        dice_all_empty0 = float(dice_all0.mean())
        dice_pos_only = (
            float(dice_all1[~empty_gt].mean()) if n_pos_gt > 0 else None
        )
        identity_max_err = None
        if 0.0 < empty_gt_frac < 1.0 and q_empty is not None and dice_pos_only is not None:
            recon = empty_gt_frac * q_empty + (1.0 - empty_gt_frac) * dice_pos_only
            identity_max_err = abs(dice_all_empty1 - recon)
            assert identity_max_err < 1e-9, (
                f"binary disaggregated-Dice identity error {identity_max_err:.3e} >= 1e-9"
            )
        disagg = {
            "n_empty_gt": n_empty_gt,
            "n_pos_gt": n_pos_gt,
            "empty_gt_frac": empty_gt_frac,
            "empty_pred_frac": empty_pred_frac,
            "q_empty": q_empty,
            "dice_all_empty1": dice_all_empty1,
            "dice_all_empty0": dice_all_empty0,
            "dice_pos_only": dice_pos_only,
            "identity_max_err": identity_max_err,
        }
    else:
        fg_present_mask = ~empty_gt.astype(bool)
        n_fg_present = int(fg_present_mask.sum())
        n_empty_fg = n - n_fg_present
        disagg = {
            "n_fg_present": n_fg_present,
            "empty_fg_gt_frac": float(n_empty_fg / n),
            "q_empty_fg": (
                float((empty_gt & empty_pred).sum() / n_empty_fg)
                if n_empty_fg > 0
                else None
            ),
            "dice_fg_present": (
                float(dice_fg[fg_present_mask].mean()) if n_fg_present > 0 else None
            ),
            "dice_all_empty1": float(dice_all1.mean()),
            "dice_all_empty0": float(dice_all0.mean()),
        }

    return {
        "n_test": n,
        "classification": cls_metrics,
        "disaggregated": disagg,
    }


def _write_test_preds_npz(path: Path, info: dict) -> Path:
    """Atomically write outer-test per-sample predictions as a numpy ``.npz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".npz.tmp")
    with tmp.open("wb") as fh:
        np.savez(
            fh,
            y_true=np.asarray(info["y_true"], dtype=np.int64),
            y_pred=np.asarray(info["y_pred"], dtype=np.int64),
            y_prob=np.asarray(info["y_prob"], dtype=np.float32),
            per_sample_dice_all1=np.asarray(info["per_sample_dice_all1"], dtype=np.float32),
            per_sample_dice_all0=np.asarray(info["per_sample_dice_all0"], dtype=np.float32),
            per_sample_dice_fg=np.asarray(info["per_sample_dice_fg"], dtype=np.float32),
            empty_gt=np.asarray(info["empty_gt"], dtype=bool),
            empty_pred=np.asarray(info["empty_pred"], dtype=bool),
            case_ids=np.asarray(info["case_ids"], dtype=object),
            groups=np.asarray(info["groups"], dtype=object),
        )
    os.replace(tmp, path)
    return path


def _accumulate_grad(param: nn.Parameter, grad: torch.Tensor | None) -> None:
    if grad is None:
        return
    g = grad.detach().to(dtype=param.dtype)
    param.grad = g if param.grad is None else (param.grad + g)


def _step_pcgrad(
    enc_params: list[nn.Parameter],
    non_enc_params: list[nn.Parameter],
    seg_loss: torch.Tensor,
    cls_loss: torch.Tensor,
    w_seg: float,
    w_cls: float,
    window_len: int,
) -> None:
    """Compute PCGrad-projected shared-encoder grads and non-encoder task grads."""
    scale = 1.0 / float(window_len)
    loss_seg_w = (w_seg * seg_loss) * scale
    loss_cls_w = (w_cls * cls_loss) * scale

    g_cls = torch.autograd.grad(
        loss_cls_w, enc_params, retain_graph=True, allow_unused=True
    )
    g_seg = torch.autograd.grad(
        loss_seg_w, enc_params, retain_graph=True, allow_unused=True
    )
    g_cls_f = [None if g is None else g.detach().float() for g in g_cls]
    g_seg_f = [None if g is None else g.detach().float() for g in g_seg]
    gc_proj, gs_proj = pcgrad_project(enc_params, g_cls_f, g_seg_f)

    for p, gc, gs in zip(enc_params, gc_proj, gs_proj):
        if gc is None and gs is None:
            continue
        combined = (
            (gc if gc is not None else torch.zeros_like(p, dtype=torch.float32))
            + (gs if gs is not None else torch.zeros_like(p, dtype=torch.float32))
        )
        _accumulate_grad(p, combined)

    if non_enc_params:
        g_non_enc = torch.autograd.grad(
            loss_seg_w + loss_cls_w,
            non_enc_params,
            retain_graph=False,
            allow_unused=True,
        )
        for p, g in zip(non_enc_params, g_non_enc):
            _accumulate_grad(p, g)


def _amp_context(device: str | torch.device):
    if str(device).startswith("cuda"):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    opt_params: list[nn.Parameter],
    enc_params: list[nn.Parameter],
    non_enc_params: list[nn.Parameter],
    anchor_param: nn.Parameter,
    seg_criterion: nn.Module,
    cls_criterion: nn.Module,
    device: str,
    seg_classes: int,
    task_mode: str,
    grad_method: str,
    w_seg: float,
    w_cls: float,
    grad_accum: int,
    smoke_test: bool,
    gn_ctrl: GradNormParamController | None,
    canon_ctrl: GradNormCanonicalController | None,
    grad_probe_record: list[dict],
) -> tuple[float, float, float, float, float, int]:
    """Execute one Campaign II training epoch with grad_accum and probes."""
    model.train()
    if task_mode == "cls_only":
        base_model = model._orig_mod if hasattr(model, "_orig_mod") else model
        unet_mod = getattr(base_model, "unet", None)
        if unet_mod is not None:
            unet_mod.decoder.eval()
            unet_mod.segmentation_head.eval()
    optimizer.zero_grad(set_to_none=True)

    n_loader = len(loader)
    total_batches = min(2, n_loader) if smoke_test else n_loader
    if total_batches == 0:
        raise RuntimeError("Empty train_loader in Campaign II training epoch")

    if task_mode == "joint":
        probe_steps = (
            {0, 1}
            if smoke_test
            else set(
                int(i)
                for i in np.linspace(0, n_loader - 1, min(8, n_loader), dtype=int)
            )
        )
    else:
        probe_steps = set()

    total_loss_sum = 0.0
    correct = 0
    total = 0
    dice_vals: list[float] = []
    steps = 0
    opt_steps = 0
    non_finite_skips = 0
    max_non_finite_skips = 25
    non_blocking = str(device).startswith("cuda")

    for step, (images, masks, labels) in enumerate(loader):
        if step >= total_batches:
            break

        w_start = (step // grad_accum) * grad_accum
        window_len = min(w_start + grad_accum, total_batches) - w_start

        images = images.to(device, non_blocking=non_blocking)
        masks = masks.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)

        with _amp_context(device):
            seg_out, cls_out = model(images)

        seg_out_f = seg_out.float()
        cls_out_f = cls_out.float()

        if task_mode == "cls_only":
            cls_loss = cls_criterion(cls_out_f, labels)
            backward_loss = cls_loss
            reported_loss = cls_loss
        elif task_mode == "seg_only":
            seg_loss = seg_criterion(seg_out_f, masks)
            backward_loss = seg_loss
            reported_loss = seg_loss
        else:
            seg_loss = seg_criterion(seg_out_f, masks)
            cls_loss = cls_criterion(cls_out_f, labels)
            if grad_method == "gradnorm_param":
                assert gn_ctrl is not None
                backward_loss, w_seg, w_cls = gn_ctrl.compute_loss(
                    seg_loss, cls_loss, anchor_param
                )
                reported_loss = w_seg * seg_loss + w_cls * cls_loss
            elif grad_method == "gradnorm_canon":
                assert canon_ctrl is not None
                if step % grad_accum == 0:
                    w_seg, w_cls = canon_ctrl.step_weights(seg_loss, cls_loss, anchor_param)
                else:
                    w_seg, w_cls = canon_ctrl.current_weights()
                backward_loss = w_seg * seg_loss + w_cls * cls_loss
                reported_loss = backward_loss
            else:
                backward_loss = w_seg * seg_loss + w_cls * cls_loss
                reported_loss = backward_loss

        if not (torch.isfinite(reported_loss) and torch.isfinite(backward_loss)):
            raise RuntimeError(
                f"Non-finite training loss at step {step}: {reported_loss.item()}"
            )

        if step in probe_steps:
            rec = probe_shared_gradients(model, cls_loss, seg_loss, w_seg, w_cls)
            rec["step"] = int(step)
            rec["w_seg"] = float(w_seg)
            rec["w_cls"] = float(w_cls)
            grad_probe_record.append(rec)

        if task_mode == "joint" and grad_method == "pcgrad":
            _step_pcgrad(
                enc_params, non_enc_params, seg_loss, cls_loss, w_seg, w_cls, window_len
            )
        else:
            (backward_loss / float(window_len)).backward()

        is_boundary = ((step + 1) % grad_accum == 0) or ((step + 1) == total_batches)
        if is_boundary:
            grads_finite = all(
                bool(torch.isfinite(p.grad).all())
                for p in opt_params
                if p.grad is not None
            )
            if not grads_finite:
                non_finite_skips += 1
                logger.warning(
                    "Non-finite gradient detected at step %d (skip %d/%d); "
                    "zeroing gradients and skipping optimizer.step().",
                    step,
                    non_finite_skips,
                    max_non_finite_skips,
                )
                optimizer.zero_grad(set_to_none=True)
                if non_finite_skips > max_non_finite_skips:
                    raise RuntimeError(
                        f"Exceeded {max_non_finite_skips} non-finite gradient skips "
                        f"in training epoch (skips={non_finite_skips})."
                    )
            else:
                torch.nn.utils.clip_grad_norm_(opt_params, GRAD_CLIP_MAX_NORM)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if gn_ctrl is not None:
                    gn_ctrl.normalize_()
                    w_seg, w_cls = gn_ctrl.current_weights()
                opt_steps += 1

        total_loss_sum += float(reported_loss.detach().item())
        correct += int((cls_out_f.detach().argmax(dim=1) == labels).sum().item())
        total += int(labels.size(0))
        dice_vals.append(dice_coefficient(seg_out_f.detach(), masks.detach(), seg_classes))
        steps += 1

    return (
        total_loss_sum / steps,
        correct / total,
        float(np.mean(dice_vals)),
        float(w_seg),
        float(w_cls),
        opt_steps,
    )


def _append_batch_eval_detail(
    detail: dict,
    seg_out_f: torch.Tensor,
    cls_out_f: torch.Tensor,
    masks: torch.Tensor,
    labels: torch.Tensor,
    seg_classes: int,
    active_fg: list[int] | None,
) -> None:
    """Record per-sample predictions and Dice arrays for outer-test evaluation."""
    b = int(labels.size(0))
    prob = torch.softmax(cls_out_f, dim=1)
    pred_lab = cls_out_f.argmax(dim=1)
    detail["y_true"].extend(int(x) for x in labels.cpu().tolist())
    detail["y_pred"].extend(int(x) for x in pred_lab.cpu().tolist())
    detail["y_prob"].append(prob.cpu().numpy().astype(np.float32))

    d_all1 = dice_coefficient_per_sample(seg_out_f, masks, seg_classes, empty_score=1.0)
    d_all0 = dice_coefficient_per_sample(seg_out_f, masks, seg_classes, empty_score=0.0)
    detail["per_sample_dice_all1"].extend(float(x) for x in d_all1.tolist())
    detail["per_sample_dice_all0"].extend(float(x) for x in d_all0.tolist())

    if seg_classes == 1:
        pred_bin = (torch.sigmoid(seg_out_f) > 0.5).float()
        e_pred = pred_bin.sum(dim=(1, 2, 3)) == 0
        e_gt = masks.float().sum(dim=(1, 2, 3)) == 0
        detail["empty_pred"].extend(bool(x) for x in e_pred.tolist())
        detail["empty_gt"].extend(bool(x) for x in e_gt.tolist())
        for j in range(b):
            detail["per_sample_dice_fg"].append(
                float("nan") if bool(e_gt[j]) else float(d_all1[j])
            )
    else:
        mask_2d = masks.squeeze(1) if (masks.ndim == 4 and masks.size(1) == 1) else masks
        pred_mask = torch.argmax(seg_out_f, dim=1)
        fg = active_fg if active_fg is not None else list(range(1, seg_classes))
        for j in range(b):
            present = [c for c in fg if bool((mask_2d[j] == c).any())]
            gt_empty_j = len(present) == 0
            pred_empty_j = not any(bool((pred_mask[j] == c).any()) for c in fg)
            detail["empty_gt"].append(gt_empty_j)
            detail["empty_pred"].append(pred_empty_j)
            if gt_empty_j:
                detail["per_sample_dice_fg"].append(float("nan"))
            else:
                vals = []
                for c in present:
                    p = (pred_mask[j] == c).float()
                    t = (mask_2d[j] == c).float()
                    u = p.sum() + t.sum()
                    vals.append(
                        float((2.0 * (p * t).sum()) / (u + 1e-9)) if u > 0 else 0.0
                    )
                detail["per_sample_dice_fg"].append(sum(vals) / len(vals))


def _run_eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    seg_criterion: nn.Module,
    cls_criterion: nn.Module,
    device: str,
    seg_classes: int,
    task_mode: str,
    w_seg: float,
    w_cls: float,
    smoke_test: bool,
    collect_detail: bool = False,
    fg_classes: list[int] | None = None,
    case_ids: list[str] | None = None,
    groups: np.ndarray | None = None,
) -> tuple[float, float, float, float | None, dict | None]:
    """Run inner-val or one-shot outer-test evaluation."""
    model.eval()
    total_batches = min(2, len(loader)) if smoke_test else len(loader)
    if total_batches == 0:
        raise RuntimeError("Empty eval loader in Campaign II")

    total_loss_sum = 0.0
    correct = 0
    total = 0
    dice_vals: list[float] = []
    pos_dice_vals: list[float] = []
    steps = 0
    detail = (
        {
            "y_true": [],
            "y_pred": [],
            "y_prob": [],
            "per_sample_dice_all1": [],
            "per_sample_dice_all0": [],
            "per_sample_dice_fg": [],
            "empty_gt": [],
            "empty_pred": [],
        }
        if collect_detail
        else None
    )

    non_blocking = str(device).startswith("cuda")
    with torch.no_grad():
        for step, (images, masks, labels) in enumerate(loader):
            if step >= total_batches:
                break
            images = images.to(device, non_blocking=non_blocking)
            masks = masks.to(device, non_blocking=non_blocking)
            labels = labels.to(device, non_blocking=non_blocking)

            with _amp_context(device):
                seg_out, cls_out = model(images)

            seg_out_f = seg_out.float()
            cls_out_f = cls_out.float()

            if task_mode == "cls_only":
                loss = cls_criterion(cls_out_f, labels)
            elif task_mode == "seg_only":
                loss = seg_criterion(seg_out_f, masks)
            else:
                loss = w_seg * seg_criterion(seg_out_f, masks) + w_cls * cls_criterion(
                    cls_out_f, labels
                )

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite eval loss at step {step}: {loss.item()}")

            total_loss_sum += float(loss.item())
            correct += int((cls_out_f.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))
            dice_vals.append(dice_coefficient(seg_out_f, masks, seg_classes))
            pos_d = positive_slice_dice(seg_out_f, masks, seg_classes)
            if pos_d is not None:
                pos_dice_vals.append(pos_d)
            steps += 1

            if detail is not None:
                _append_batch_eval_detail(
                    detail, seg_out_f, cls_out_f, masks, labels, seg_classes, fg_classes
                )

    if detail is not None:
        n_eval = len(detail["y_true"])
        detail["y_prob"] = (
            np.concatenate(detail["y_prob"], axis=0)
            if detail["y_prob"]
            else np.zeros((0, 0), dtype=np.float32)
        )
        detail["case_ids"] = (
            list(case_ids[:n_eval])
            if case_ids is not None
            else [str(i) for i in range(n_eval)]
        )
        detail["groups"] = (
            list(groups[:n_eval]) if groups is not None else [str(i) for i in range(n_eval)]
        )

    val_dice_pos = float(np.mean(pos_dice_vals)) if pos_dice_vals else None
    return (
        total_loss_sum / steps,
        correct / total,
        float(np.mean(dice_vals)),
        val_dice_pos,
        detail,
    )


def _write_grad_epoch_summary(
    grad_log_path: Path,
    dataset: str,
    encoder: str,
    fold_idx: int,
    epoch: int,
    w_seg: float,
    w_cls: float,
    grad_probe_record: list[dict],
) -> None:
    cos = np.asarray([p["cos_sim"] for p in grad_probe_record], dtype=np.float64)
    ncls = np.asarray([p["norm_cls"] for p in grad_probe_record], dtype=np.float64)
    nseg = np.asarray([p["norm_seg"] for p in grad_probe_record], dtype=np.float64)
    mean_cls = float(np.mean(ncls))
    mean_seg = float(np.mean(nseg))
    record = {
        "dataset": dataset,
        "encoder": encoder,
        "fold": int(fold_idx),
        "epoch": int(epoch),
        "n_probes": int(len(grad_probe_record)),
        "mean_cos_sim": float(np.mean(cos)),
        "std_cos_sim": float(np.std(cos, ddof=1)) if cos.size > 1 else 0.0,
        "min_cos_sim": float(np.min(cos)),
        "conflict_rate": float(np.mean(cos < 0.0)),
        "mean_norm_cls": mean_cls,
        "mean_norm_seg": mean_seg,
        "norm_ratio": float(mean_cls / mean_seg) if mean_seg > 0.0 else 0.0,
        "w_seg": float(w_seg),
        "w_cls": float(w_cls),
        "probes": list(grad_probe_record),
    }
    append_jsonl(grad_log_path, record)
    grad_probe_record.clear()


def run_campaign2_fold(
    dataset: str,
    encoder: str,
    bundle: dict,
    meta: dict,
    args,
    device: str,
    fold_idx: int,
    outer_train_idx: np.ndarray,
    outer_test_idx: np.ndarray,
    k_folds: int = 5,
    seed: int = 42,
    skip_connections: bool = False,
    smoke_test: bool = False,
    run_id: str | None = None,
    campaign_dir: Path | None = None,
    run_config: dict | None = None,
    fold_artifact_dir: Path | None = None,
    model: nn.Module | None = None,
) -> dict:
    """Execute one Campaign II outer fold under ``inner_val_outer_test``."""
    deterministic = bool(getattr(args, "deterministic", False))
    if deterministic:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    images = bundle["images"]
    masks = bundle["masks"]
    labels = bundle["labels"]
    groups = bundle["groups"]

    inner_train_idx, inner_val_idx = make_inner_val_split(
        train_idx=outer_train_idx,
        labels=labels,
        groups=groups,
        seed=seed,
        fold_idx=fold_idx,
        grouping=meta.get("grouping"),
        val_frac=0.1,
    )

    tr_ids = set(inner_train_idx.tolist())
    va_ids = set(inner_val_idx.tolist())
    te_ids = set(outer_test_idx.tolist())
    assert tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids), (
        "LEAKAGE: inner-train / inner-val / outer-test share sample IDs"
    )
    tr_g = set(groups[inner_train_idx].tolist())
    va_g = set(groups[inner_val_idx].tolist())
    te_g = set(groups[outer_test_idx].tolist())
    assert tr_g.isdisjoint(va_g) and tr_g.isdisjoint(te_g) and va_g.isdisjoint(te_g), (
        "LEAKAGE: inner-train / inner-val / outer-test share group IDs"
    )

    img_size = int(getattr(args, "img_size", None) or meta["img_size"])
    allow_vflip = dataset != "siim"
    train_tf, val_tf = build_transforms(img_size, allow_vflip=allow_vflip)
    batch_size = int(args.batch_size)
    grad_accum = max(1, int(getattr(args, "grad_accum", 1)))
    binary_positive_min = int(meta.get("binary_positive_min", 1))
    num_workers = max(0, int(getattr(args, "num_workers", 0)))

    gen = torch.Generator()
    if deterministic:
        gen.manual_seed(seed + 1000 * fold_idx)

    common_loader_kwargs: dict = {
        "num_workers": num_workers,
        "pin_memory": str(device).startswith("cuda"),
    }
    if num_workers > 0 and deterministic:
        common_loader_kwargs["worker_init_fn"] = _seed_worker

    train_val_loader_kwargs: dict = {
        **common_loader_kwargs,
        "persistent_workers": (num_workers > 0),
    }
    if num_workers > 0:
        train_val_loader_kwargs["prefetch_factor"] = 2

    test_loader_kwargs: dict = {
        **common_loader_kwargs,
        "persistent_workers": False,
    }

    train_ds = MultiTaskDataset(
        images[inner_train_idx], masks[inner_train_idx], labels[inner_train_idx],
        seg_classes=meta["seg_classes"], binary_positive_min=binary_positive_min,
        crop_to_mask_bbox=False, transform=train_tf, cache_size=0,
    )
    val_ds = MultiTaskDataset(
        images[inner_val_idx], masks[inner_val_idx], labels[inner_val_idx],
        seg_classes=meta["seg_classes"], binary_positive_min=binary_positive_min,
        crop_to_mask_bbox=False, transform=val_tf, cache_size=0,
    )
    test_ds = MultiTaskDataset(
        images[outer_test_idx], masks[outer_test_idx], labels[outer_test_idx],
        seg_classes=meta["seg_classes"], binary_positive_min=binary_positive_min,
        crop_to_mask_bbox=False, transform=val_tf, cache_size=0,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=gen, **train_val_loader_kwargs
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, **train_val_loader_kwargs
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, **test_loader_kwargs
    )

    if model is None:
        model = MultiTaskUNet(
            encoder_name=encoder,
            num_classes=meta["num_classes"],
            seg_classes=meta["seg_classes"],
            skip_connections=(not skip_connections),
        )
    model = model.to(device)

    task_mode = getattr(args, "task_mode", "joint")
    grad_method = getattr(args, "grad_method", "static")
    seg_loss_name = getattr(args, "seg_loss", "default")
    seg_criterion = build_seg_criterion(seg_loss_name, meta["seg_classes"])
    cls_w = compute_inverse_freq_weights(labels[inner_train_idx], meta["num_classes"], device)
    cls_criterion = nn.CrossEntropyLoss(weight=cls_w)

    enc_params = shared_encoder_params(model)
    enc_set = set(enc_params)
    non_enc_params = [
        p for p in model.parameters() if p.requires_grad and p not in enc_set
    ]
    anchor_param = shared_grad_anchor_param(model)

    gn_ctrl: GradNormParamController | None = None
    canon_ctrl: GradNormCanonicalController | None = None
    opt_params = [p for p in model.parameters() if p.requires_grad]
    alpha_raw = getattr(args, "gradnorm_alpha", None)
    gradnorm_alpha = 1.5 if alpha_raw is None else float(alpha_raw)
    if task_mode == "joint" and grad_method == "gradnorm_param":
        gn_ctrl = GradNormParamController(alpha=gradnorm_alpha, device=device)
        opt_params = opt_params + [p for p in gn_ctrl.parameters() if p.requires_grad]
    elif task_mode == "joint" and grad_method == "gradnorm_canon":
        canon_ctrl = GradNormCanonicalController(alpha=gradnorm_alpha, lr=0.025, device=device)

    optimizer = optim.Adam(opt_params, lr=float(args.lr))

    run_id = run_id or f"{dataset}_{encoder}_f{fold_idx}of{k_folds}"
    campaign_dir = Path(campaign_dir) if campaign_dir else (RESULTS_DIR / "campaign2_controlled")
    fold_dir = Path(fold_artifact_dir) if fold_artifact_dir else (campaign_dir / run_id / f"fold_{fold_idx}")
    fold_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = fold_dir / "best.pt"
    epoch_log_path = fold_dir / "epoch_log.jsonl"
    grad_log_path = fold_dir / "grad_log.jsonl"
    for p in (epoch_log_path, grad_log_path):
        p.unlink(missing_ok=True)

    cfg_to_write = run_config if run_config is not None else {
        "campaign": "campaign2_controlled",
        "run_id": run_id,
        "control_id": getattr(args, "control_id", None),
        "dataset": dataset,
        "encoder": encoder,
        "fold": int(fold_idx),
        "k_folds": int(k_folds),
        "task_mode": task_mode,
        "seg_loss": seg_loss_name,
        "grad_method": grad_method,
        "eval_protocol": "inner_val_outer_test",
        "lambda_seg": float(getattr(args, "lambda_seg", 5.0)),
        "lambda_cls": float(getattr(args, "lambda_cls", 1.0)),
        "gradnorm_alpha": gradnorm_alpha,
        "img_size": img_size,
        "allow_vflip": bool(allow_vflip),
        "batch_dice_reduction": bool(seg_loss_name in {"bce_dice", "focal_tversky"}),
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "epochs": int(args.epochs),
        "patience": int(args.patience),
        "lr": float(args.lr),
        "seed": int(seed),
        "deterministic": deterministic,
        "save_best_pt": bool(getattr(args, "save_best_pt", False)),
    }
    atomic_json_write(fold_dir / "run_config.json", cfg_to_write)

    ref_w_seg = float(getattr(args, "lambda_seg", 5.0))
    ref_w_cls = float(getattr(args, "lambda_cls", 1.0))
    w_seg = ref_w_seg
    w_cls = ref_w_cls
    fg_classes = foreground_classes_for(dataset, meta["seg_classes"])
    effective_epochs = 1 if smoke_test else int(args.epochs)
    patience = int(getattr(args, "patience", 8))

    monitor_name = (
        "val_cls" if task_mode == "cls_only"
        else ("val_seg" if task_mode == "seg_only" else "val_combined")
    )
    best_monitor = float("inf")
    best_epoch = 0
    patience_ctr = 0
    total_opt_steps = 0
    grad_probe_record: list[dict] = []

    for epoch in range(1, effective_epochs + 1):
        tr_loss, tr_acc, tr_dice, w_seg, w_cls, epoch_opt_steps = _run_train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            opt_params=opt_params,
            enc_params=enc_params,
            non_enc_params=non_enc_params,
            anchor_param=anchor_param,
            seg_criterion=seg_criterion,
            cls_criterion=cls_criterion,
            device=device,
            seg_classes=meta["seg_classes"],
            task_mode=task_mode,
            grad_method=grad_method,
            w_seg=w_seg,
            w_cls=w_cls,
            grad_accum=grad_accum,
            smoke_test=smoke_test,
            gn_ctrl=gn_ctrl,
            canon_ctrl=canon_ctrl,
            grad_probe_record=grad_probe_record,
        )
        total_opt_steps += epoch_opt_steps

        vl_loss, vl_acc, vl_dice, vl_dice_pos, _ = _run_eval_epoch(
            model=model,
            loader=val_loader,
            seg_criterion=seg_criterion,
            cls_criterion=cls_criterion,
            device=device,
            seg_classes=meta["seg_classes"],
            task_mode=task_mode,
            w_seg=ref_w_seg,
            w_cls=ref_w_cls,
            smoke_test=smoke_test,
        )

        monitor = vl_loss
        is_best = monitor < best_monitor
        if is_best:
            best_monitor = monitor
            best_epoch = epoch
            patience_ctr = 0
            save_checkpoint(model, ckpt_path)
        else:
            patience_ctr += 1

        append_jsonl(
            epoch_log_path,
            {
                "dataset": dataset,
                "encoder": encoder,
                "fold": int(fold_idx),
                "k_folds": int(k_folds),
                "epoch": int(epoch),
                "tr_loss": float(tr_loss),
                "tr_acc": float(tr_acc),
                "tr_dice": float(tr_dice),
                "val_loss": float(vl_loss),
                "val_acc": float(vl_acc),
                "val_dice": float(vl_dice),
                "val_dice_pos": vl_dice_pos,
                "monitor": float(monitor),
                "monitor_name": monitor_name,
                "best_monitor": float(best_monitor),
                "patience_ctr": int(patience_ctr),
                "is_best": bool(is_best),
                "w_seg": float(w_seg),
                "w_cls": float(w_cls),
                "task_mode": task_mode,
                "grad_method": grad_method,
            },
        )

        if task_mode == "joint" and grad_probe_record:
            _write_grad_epoch_summary(
                grad_log_path, dataset, encoder, fold_idx, epoch, w_seg, w_cls, grad_probe_record
            )

        if not smoke_test and patience_ctr >= patience:
            logger.info(
                "[campaign2] %s fold %d: early stop at epoch %d (patience=%d)",
                dataset, fold_idx, epoch, patience,
            )
            break

    if ckpt_path.exists():
        load_checkpoint(model, ckpt_path, device)

    test_loss, test_acc, test_dice, _, test_ps = _run_eval_epoch(
        model=model,
        loader=test_loader,
        seg_criterion=seg_criterion,
        cls_criterion=cls_criterion,
        device=device,
        seg_classes=meta["seg_classes"],
        task_mode=task_mode,
        w_seg=ref_w_seg,
        w_cls=ref_w_cls,
        smoke_test=smoke_test,
        collect_detail=True,
        fg_classes=fg_classes,
        case_ids=list(test_ds.case_ids),
        groups=groups[outer_test_idx],
    )

    assert test_ps is not None
    test_ps["num_classes"] = int(meta["num_classes"])
    test_npz_path = _write_test_preds_npz(fold_dir / "test_preds.npz", test_ps)
    test_summary = compute_test_disaggregated(
        test_ps,
        dataset=dataset,
        seg_classes=meta["seg_classes"],
        fg_classes=fg_classes,
    )

    fold_metrics = {
        "run_id": run_id,
        "dataset": dataset,
        "encoder": encoder,
        "fold": int(fold_idx),
        "k_folds": int(k_folds),
        "status": "completed",
        "task_mode": task_mode,
        "grad_method": grad_method,
        "seg_loss": seg_loss_name,
        "lambda_seg": ref_w_seg,
        "lambda_cls": ref_w_cls,
        "final_w_seg": float(w_seg),
        "final_w_cls": float(w_cls),
        "img_size": img_size,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "seed": int(seed),
        "deterministic": deterministic,
        "n_inner_train": int(len(inner_train_idx)),
        "n_inner_val": int(len(inner_val_idx)),
        "n_outer_test": int(len(outer_test_idx)),
        "best_monitor": float(best_monitor) if best_monitor < float("inf") else None,
        "best_epoch": int(best_epoch),
        "final_test": {
            "loss": float(test_loss),
            "acc": float(test_acc),
            "dice": float(test_dice),
            **test_summary,
        },
        "test_npz": str(test_npz_path),
    }
    atomic_json_write(fold_dir / "fold_metrics.json", fold_metrics)

    if not getattr(args, "save_best_pt", False) and ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except OSError:
            pass

    del train_loader, val_loader, test_loader

    return {
        "status": "completed",
        "fold": int(fold_idx),
        "final_val_acc": float(test_acc),
        "final_val_dice": float(test_dice),
        "best_monitor": float(best_monitor) if best_monitor < float("inf") else None,
        "test": fold_metrics["final_test"],
        "fold_dir": str(fold_dir),
        "optimizer_steps": int(total_opt_steps),
        "final_w_seg": float(w_seg),
        "final_w_cls": float(w_cls),
    }
