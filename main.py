#!/usr/bin/env python3
"""Unified CLI entry point for the multi-task medical imaging training pipeline.

Consolidates all execution logic into a single script with argparse-based
configuration. Supports three experimental phases (V1, V2, V2.1) and
four datasets (TCGA, PANDA, SIIM, PanNuke) with two encoder backbones.

Usage examples::

    # Run V1 baseline on TCGA with VGG16
    python main.py --phase v1 --datasets tcga --encoders vgg16

    # Run V2 (GradNorm) on all datasets
    python main.py --phase v2

    # Run V2.1 PanNuke control
    python main.py --phase v2.1 --datasets pannuke

    # Dry-run to inspect configuration
    python main.py --phase v2 --dry-run
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch

from src.config import (
    CHECKPOINT_DIR,
    DATASET_META,
    DATASET_ROOTS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DATASETS,
    DEFAULT_ENCODERS,
    EPOCH_LOG_FILE,
    GRAD_CLIP_MAX_NORM,
    GRADNORM_WEIGHT_CLAMP,
    PHASE_CONFIGS,
    PAPER_TARGETS,
    RANDOM_SEED,
    REPRO_DISABLE_CUDNN,
    REPRO_SUMMARY_FILE,
    REQUIRED_MATRIX,
    RESULTS_DIR,
)
from src.campaign2 import foreground_classes_for, run_campaign2_fold
from src.data import load_dataset_bundle, make_group_kfold_splits
from src.training import train_kfold_cv, train_single_run
from src.utils import atomic_json_write, fmt_seconds, now_iso

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with phase-aware defaults."""
    p = argparse.ArgumentParser(
        description="Multi-task UNet training for medical imaging (V1/V2/V2.1 phases)"
    )

    # Experiment selection
    p.add_argument(
        "--phase",
        choices=["v1", "v2", "v2.1"],
        default="v1",
        help="Experimental phase (default: v1)",
    )
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--encoders", nargs="*", default=None)
    p.add_argument("--matrix", choices=["required", "cartesian"], default="required")

    # K-Fold Cross-Validation flags
    p.add_argument(
        "--k-folds",
        type=int,
        default=None,
        help="Number of folds for group-aware cross-validation (e.g., 5 for 5-fold GroupKFold)",
    )
    p.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Specific fold index to run (0-indexed) when --k-folds is enabled. If omitted, runs all folds.",
    )

    # Training hyperparameters (overridden by --phase unless explicitly set)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lambda-seg", type=float, default=None)
    p.add_argument("--lambda-cls", type=float, default=None)
    p.add_argument("--gradnorm-alpha", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=-1)
    p.add_argument("--cache-size", type=int, default=-1)
    p.add_argument("--seed", type=int, default=RANDOM_SEED)

    # I/O flags
    p.add_argument("--force-redownload-all", action="store_true")
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--dry-run", action="store_true")

    compile_group = p.add_mutually_exclusive_group()
    compile_group.add_argument("--compile", dest="compile", action="store_true")
    compile_group.add_argument("--no-compile", dest="compile", action="store_false")
    p.set_defaults(compile=False)

    # Ablation flags
    p.add_argument(
        "--no-skip-connections",
        action="store_true",
        default=False,
        help="Ablation: bypass UNet decoder skip connections (tests high-res feature transfer)",
    )
    p.add_argument(
        "--no-macenko",
        action="store_true",
        default=False,
        help="Ablation: bypass Macenko normalization (tests domain shift impact)",
    )
    p.add_argument(
        "--enable-gradnorm",
        action="store_true",
        default=False,
        help="Explicitly enable GradNorm, overriding phase default",
    )
    p.add_argument(
        "--disable-gradnorm",
        action="store_true",
        default=False,
        help="Explicitly disable GradNorm, overriding phase default",
    )
    p.add_argument(
        "--static-weights",
        action="store_true",
        default=False,
        help="Use fixed lambda weights for loss computation, bypassing GradNorm dynamic updates",
    )
    p.add_argument(
        "--gradnorm-mode",
        type=str,
        choices=["parameterized", "canonical"],
        default="parameterized",
        help="GradNorm formulation. 'parameterized' (default) uses the "
        "GradNormBalancer log-weights inside the primary Adam optimizer. "
        "'canonical' (Chen et al. 2018) uses raw task-weight parameters in a "
        "DEDICATED Adam optimizer (lr=0.025) with strict gradient detachment "
        "(the model receives no L_grad gradient) and per-step renormalization "
        "to sum=2.",
    )

    # Smoke test flag
    p.add_argument(
        "--smoke-test",
        action="store_true",
        default=False,
        help="Smoke test mode: forces 1 epoch, 2 batches max, no checkpoint saving",
    )

    # Output path for the summary JSON (enables collision-free parallel runs)
    p.add_argument(
        "--summary-out",
        type=str,
        default=None,
        help="Path for the output summary JSON (default: checkpoints/optimized_summary.json)",
    )

    # Run label for consistent checkpoint/summary naming
    p.add_argument(
        "--run-label",
        type=str,
        default=None,
        help="Run label for checkpoint naming (e.g. '01_g1_tcga_vgg16'). "
        "If omitted, auto-generated as '<dataset>_<encoder>'. "
        "Artifacts are deterministic: results/kfold_campaign/<run-label>/best.pt and "
        "results/kfold_campaign/<run-label>/final.state.pt (no timestamps; the same "
        "run-label always maps to the same paths, enabling resume).",
    )

    # -------------------------------------------------------------------
    # Journal-v2 (campaign2_controlled) hardening flags
    # -------------------------------------------------------------------
    p.add_argument(
        "--task-mode",
        choices=["joint", "cls_only", "seg_only"],
        default="joint",
        help="Which objective(s) receive gradients through the shared encoder. "
        "'joint' (default): both L_seg and L_cls. 'cls_only': only L_cls "
        "(decoder gradients do not backprop into the encoder). 'seg_only': "
        "only L_seg (cls-head gradients do not backprop into the encoder). "
        "Model/splits/augments/epochs/LR stay identical across modes so "
        "comparisons are strictly matched.",
    )
    p.add_argument(
        "--seg-loss",
        choices=["default", "bce_dice", "focal_tversky"],
        default="default",
        help="Segmentation loss. 'default': BCEWithLogits (binary) / CrossEntropy "
        "(multiclass). 'bce_dice': 0.5*BCE + 0.5*SoftDice (binary; raises if used "
        "with seg_classes>1). 'focal_tversky': FocalTverskyLoss(alpha=0.3,"
        "beta=0.7,gamma=0.75) on sigmoid/softmax. SoftDice and FocalTversky are "
        "computed in float32 to avoid bf16 underflow.",
    )
    p.add_argument(
        "--grad-method",
        choices=["static", "gradnorm_param", "gradnorm_canon", "pcgrad"],
        default="static",
        help="Shared-encoder gradient-interference method. 'static' (default): "
        "single backward of the combined weighted loss. 'pcgrad': exact PCGrad "
        "(Yu et al. 2020) projection of the two weighted task gradients "
        "(lambda_seg=5.0/lambda_cls=1.0, same as static) onto each other's normal "
        "plane when they conflict (dot<0). 'gradnorm_param'/'gradnorm_canon': "
        "delegate to --enable-gradnorm / --gradnorm-mode (parameterized / "
        "canonical GradNorm).",
    )
    p.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Optional square image size override (e.g. 256 or 512 for PANDA). "
        "Defaults to DATASET_META[ds]['img_size'].",
    )
    p.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Gradient accumulation factor. Keep effective batch size at 32 via "
        "--batch-size 16 --grad-accum 2 (fits 24 GB VRAM). Warns if "
        "batch_size * grad_accum != 32.",
    )
    p.add_argument(
        "--eval-protocol",
        choices=["legacy", "inner_val_outer_test"],
        default="legacy",
        help="Evaluation protocol. 'legacy' (default): the historical "
        "single train/val split. 'inner_val_outer_test': inside each outer fold, "
        "the outer train is split 90/10 into inner-train/inner-val (zero patient/"
        "group leakage); training + early stopping + best.pt selection use "
        "inner-val strictly, and the final one-shot evaluation runs on the "
        "untouched outer test set, writing test_preds.npz + grad_log.jsonl.",
    )
    p.add_argument(
        "--campaign-dir",
        type=str,
        default=None,
        help="Override the output root for campaign2 artifacts (e.g. "
        "results/campaign2_controlled). Defaults to results/campaign2_controlled.",
    )
    p.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Campaign2 run identifier (used to build <campaign-dir>/<run-id>/). "
        "Defaults to '<dataset>_<encoder>'.",
    )
    p.add_argument(
        "--control-id",
        type=str,
        default=None,
        help="Optional control-group identifier stamped into the run config and "
        "summary for matched-pair campaign2 comparisons.",
    )
    p.add_argument(
        "--save-best-pt",
        action="store_true",
        default=False,
        help="Keep best.pt after the outer-test evaluation. When omitted, best.pt "
        "is removed after test_preds.npz is written to keep disk clean.",
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        default=False,
        help="Deterministic mode: disables torch.compile, seeds torch/numpy/CUDA, "
        "sets cuDNN deterministic=True / benchmark=False, and uses a fixed-seed "
        "DataLoader generator.",
    )

    return p

# ---------------------------------------------------------------------------
# Phase configuration application
# ---------------------------------------------------------------------------

def apply_phase_config(args: argparse.Namespace) -> None:
    """Override CLI defaults with phase-specific hyperparameters.

    Explicitly provided CLI values take precedence over phase defaults.
    """
    phase = PHASE_CONFIGS[args.phase]

    if args.lr is None:
        args.lr = phase["lr"]
    if args.epochs is None:
        args.epochs = phase["epochs"]
    if args.patience is None:
        args.patience = phase["patience"]
    if args.lambda_seg is None:
        args.lambda_seg = phase["lambda_seg"]
    if args.lambda_cls is None:
        args.lambda_cls = phase["lambda_cls"]
    if args.gradnorm_alpha is None:
        args.gradnorm_alpha = phase["gradnorm_alpha"]

    # GradNorm toggle is phase-controlled
    args.use_gradnorm = phase["use_gradnorm"]

    logger.info(
        "Phase %s applied: lr=%g, epochs=%d, patience=%d, "
        "lambda_seg=%g, lambda_cls=%g, gradnorm=%s, alpha=%g",
        args.phase, args.lr, args.epochs, args.patience,
        args.lambda_seg, args.lambda_cls, args.use_gradnorm, args.gradnorm_alpha,
    )

# ---------------------------------------------------------------------------
# Run orchestration
# ---------------------------------------------------------------------------

def _selected_runs(matrix_mode: str, datasets: list[str], encoders: list[str]) -> list[tuple[str, str]]:
    """Build the (dataset, encoder) run matrix."""
    datasets = [d.lower().strip() for d in datasets if d.strip()]
    encoders = [e.strip() for e in encoders if e.strip()]

    unsupported = [d for d in datasets if d not in DATASET_META]
    if unsupported:
        raise ValueError(f"Unsupported datasets: {unsupported}")

    if matrix_mode == "required":
        runs = [(d, e) for d, e in REQUIRED_MATRIX if d in datasets and e in encoders]
    else:
        runs = [(d, e) for d in datasets for e in encoders]

    if not runs:
        raise RuntimeError("No runs selected. Check --datasets/--encoders")
    return runs


def _paper_compare(dataset: str, encoder: str, result: dict) -> dict:
    """Compare run results against paper reference targets.

    Robust to ``ended_early`` runs (e.g. NaN) where ``final_val_acc`` /
    ``final_val_dice`` may be ``None``: the deltas are then ``None`` rather
    than raising, so the summary is still written with the diagnosis intact.
    """
    key = f"{dataset}_{encoder}"
    target = PAPER_TARGETS.get(key)
    if not target:
        return {}
    fva = result.get("final_val_acc")
    fvd = result.get("final_val_dice")
    return {
        "paper_acc": float(target["acc"]),
        "paper_dice": float(target["dice"]),
        "acc_delta": (float(fva) - float(target["acc"])) if fva is not None else None,
        "dice_delta": (float(fvd) - float(target["dice"])) if fvd is not None else None,
    }


def _hardware_profile() -> dict:
    """Collect hardware information for audit logging."""
    cpu_affinity = None
    try:
        cpu_affinity = len(os.sched_getaffinity(0))
    except Exception:
        cpu_affinity = None

    cpu_logical = os.cpu_count() or 0
    meminfo = Path("/proc/meminfo")
    ram_total_gb = 0.0
    ram_available_gb = 0.0
    if meminfo.exists():
        try:
            for line in meminfo.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    key = parts[0][:-1]
                    val = float(parts[1])
                    if key == "MemTotal":
                        ram_total_gb = val / (1024.0 * 1024.0)
                    elif key == "MemAvailable":
                        ram_available_gb = val / (1024.0 * 1024.0)
        except Exception:
            pass

    gpu_profile = {"name": None, "total_mem_gb": 0.0, "free_mem_gb": 0.0, "capability": None}
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            gpu_profile = {
                "name": props.name,
                "total_mem_gb": round(float(total_bytes) / (1024.0**3), 2),
                "free_mem_gb": round(float(free_bytes) / (1024.0**3), 2),
                "capability": f"{props.major}.{props.minor}",
            }
        except Exception:
            gpu_profile = {"name": torch.cuda.get_device_name(0), "total_mem_gb": 0.0, "free_mem_gb": 0.0, "capability": None}

    return {
        "cpu_logical": int(cpu_logical),
        "cpu_affinity": int(cpu_affinity) if cpu_affinity is not None else None,
        "ram_total_gb": round(float(ram_total_gb), 2),
        "ram_available_gb": round(float(ram_available_gb), 2),
        "gpu": gpu_profile,
    }


def _resolve_summary_path(args: argparse.Namespace) -> Path:
    """Resolve the target summary file path from CLI args."""
    if args.summary_out:
        p = Path(args.summary_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return REPRO_SUMMARY_FILE


def _campaign2_run(
    dataset: str,
    encoder: str,
    bundle: dict,
    meta: dict,
    args: argparse.Namespace,
    device: str,
) -> dict:
    """Run the journal-v2 *inner_val_outer_test* campaign2 protocol for one
    (dataset, encoder) across the requested fold(s).

    For each fold, the outer train split is deterministically split 90/10 into
    inner-train / inner-val (zero patient/group leakage), trained with early
    stopping on the inner-val active objective, and evaluated strictly once on
    the untouched outer test. Full per-fold artifacts
    (fold_metrics.json / test_preds.npz / epoch_log.jsonl / grad_log.jsonl /
    run_config.json) plus a run-level ``summary.json`` are written under
    ``<campaign-dir>/<run-id>/``.

    ``--task-mode`` / ``--seg-loss`` / ``--grad-method`` / ``--img-size`` /
    ``--grad-accum`` / ``--deterministic`` / ``--save-best-pt`` are all
    honoured and stamped into every artifact so runs are auditable and
    strictly comparable.
    """
    from src.config import RESULTS_DIR as _RESULTS_DIR

    k_folds = int(getattr(args, "k_folds", None) or 5)
    k_folds = max(2, k_folds)
    campaign_dir = (
        Path(args.campaign_dir) if args.campaign_dir
        else _RESULTS_DIR / "campaign2_controlled"
    )
    run_id = args.run_id or f"{dataset}_{encoder}"
    seed = int(args.seed)
    target_folds = (
        [int(args.fold)] if getattr(args, "fold", None) is not None
        else list(range(k_folds))
    )

    logger.info("=" * 80)
    logger.info(
        "CAMPAIGN2 %d-fold inner_val_outer_test: %s x %s (folds: %s) "
        "[task_mode=%s, seg_loss=%s, grad_method=%s, img_size=%s, bs=%d x ga=%d]",
        k_folds, dataset.upper(), encoder, target_folds,
        getattr(args, "task_mode", "joint"), getattr(args, "seg_loss", "default"),
        getattr(args, "grad_method", "static"),
        getattr(args, "img_size", None) or meta["img_size"],
        args.batch_size, getattr(args, "grad_accum", 1),
    )
    logger.info("=" * 80)

    # Outer group-aware K-fold splits (reuse the validated splitter so the
    # outer train/test partitions have the same zero-leakage guarantee).
    # Provenance sidecar is wired identically to the legacy k-fold branch
    # (train_kfold_cv): required so a degenerate one-group-per-sample
    # cardinality with grouping='patient' is validated via the sidecar
    # instead of FATALing as a grouping defect.
    splits = make_group_kfold_splits(
        bundle["labels"], bundle["groups"], n_splits=k_folds, seed=seed,
        grouping=meta.get("grouping"),
        provenance_path=DATASET_ROOTS[dataset] / "preprocessed" / "grouping_provenance.json",
    )

    run_dir = campaign_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    fg_classes = foreground_classes_for(dataset, meta["seg_classes"])

    def _run_config(fold_idx: int) -> dict:
        return {
            "campaign": "campaign2_controlled",
            "run_id": run_id,
            "control_id": getattr(args, "control_id", None),
            "dataset": dataset,
            "encoder": encoder,
            "fold": int(fold_idx),
            "k_folds": k_folds,
            "phase": args.phase,
            "task_mode": getattr(args, "task_mode", "joint"),
            "seg_loss": getattr(args, "seg_loss", "default"),
            "grad_method": getattr(args, "grad_method", "static"),
            "eval_protocol": "inner_val_outer_test",
            "foreground_classes": fg_classes,
            "lambda_seg": float(args.lambda_seg),
            "lambda_cls": float(args.lambda_cls),
            "gradnorm_alpha": float(args.gradnorm_alpha) if args.gradnorm_alpha is not None else None,
            "use_gradnorm": bool(args.use_gradnorm),
            "gradnorm_mode": getattr(args, "gradnorm_mode", "parameterized"),
            "img_size": int(getattr(args, "img_size", None) or meta["img_size"]),
            "batch_size": int(args.batch_size),
            "grad_accum": int(getattr(args, "grad_accum", 1)),
            "effective_batch_size": int(args.batch_size) * int(getattr(args, "grad_accum", 1)),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "lr": float(args.lr),
            "seed": seed,
            "deterministic": bool(getattr(args, "deterministic", False)),
            "save_best_pt": bool(getattr(args, "save_best_pt", False)),
            "no_skip_connections": bool(args.no_skip_connections),
            "no_macenko": bool(args.no_macenko),
        }

    fold_results: list[dict] = []
    for fold_idx in target_folds:
        outer_tr, outer_te = splits[fold_idx]
        fc = run_campaign2_fold(
            dataset=dataset,
            encoder=encoder,
            bundle=bundle,
            meta=meta,
            args=args,
            device=device,
            fold_idx=fold_idx,
            outer_train_idx=np.asarray(outer_tr),
            outer_test_idx=np.asarray(outer_te),
            k_folds=k_folds,
            seed=seed,
            skip_connections=args.no_skip_connections,
            smoke_test=args.smoke_test,
            run_id=run_id,
            campaign_dir=campaign_dir,
            run_config=_run_config(fold_idx),
        )
        fold_results.append(fc)
        logger.info(
            "  [campaign2] fold %d: test acc=%.4f dice=%.4f best_monitor=%s",
            fold_idx, fc["final_val_acc"], fc["final_val_dice"], fc.get("best_monitor"),
        )

    # Run-level summary (written once all requested folds complete).
    from src.utils import atomic_json_write
    summary = {
        "campaign": "campaign2_controlled",
        "run_id": run_id,
        "control_id": getattr(args, "control_id", None),
        "dataset": dataset,
        "encoder": encoder,
        "k_folds": k_folds,
        "completed_folds": len(fold_results),
        "partial": len(fold_results) < len(target_folds),
        "task_mode": getattr(args, "task_mode", "joint"),
        "seg_loss": getattr(args, "seg_loss", "default"),
        "grad_method": getattr(args, "grad_method", "static"),
        "lambda_seg": float(args.lambda_seg),
        "lambda_cls": float(args.lambda_cls),
        "gradnorm_alpha": float(args.gradnorm_alpha) if args.gradnorm_alpha is not None else None,
        "img_size": int(getattr(args, "img_size", None) or meta["img_size"]),
        "batch_size": int(args.batch_size),
        "grad_accum": int(getattr(args, "grad_accum", 1)),
        "seed": seed,
        "deterministic": bool(getattr(args, "deterministic", False)),
        "save_best_pt": bool(getattr(args, "save_best_pt", False)),
        "folds": [
            {
                "fold": f.get("fold"),
                "status": f.get("status"),
                "final_test": f.get("test"),
            }
            for f in fold_results
        ],
    }
    atomic_json_write(run_dir / "summary.json", summary)

    # Fold the mean test metrics into the caller's result dict.
    accs = [f["final_val_acc"] for f in fold_results]
    dices = [f["final_val_dice"] for f in fold_results]
    return {
        "status": "completed",
        "protocol": "inner_val_outer_test",
        "mean_test_acc": float(np.mean(accs)) if accs else None,
        "std_test_acc": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "mean_test_dice": float(np.mean(dices)) if dices else None,
        "std_test_dice": float(np.std(dices, ddof=1)) if len(dices) > 1 else 0.0,
        "final_val_acc": float(np.mean(accs)) if accs else None,
        "final_val_dice": float(np.mean(dices)) if dices else None,
        "fold_results": fold_results,
    }


def run_reproduction(args: argparse.Namespace) -> dict:
    """Execute the full training pipeline.

    Sets up device, seeds, hardware profiling, dataset loading,
    and iterates over the (dataset, encoder) run matrix.
    """
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = _resolve_summary_path(args)

    # RTX 3090 (Ampere) optimizations
    # TF32: maximize Tensor Core throughput without losing practical precision
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    # CuDNN benchmarking: input sizes per dataset are fixed, so CuDNN can profile
    # and select the fastest convolution algorithms.
    torch.backends.cudnn.benchmark = True
    if REPRO_DISABLE_CUDNN:
        torch.backends.cudnn.enabled = False
        logger.info("CuDNN disabled via REPRO_DISABLE_CUDNN for stability")

    # Journal-v2 deterministic mode: force full reproducibility (cuDNN
    # deterministic, no benchmark, torch.compile off, fixed seeds).
    if getattr(args, "deterministic", False):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        args.compile = False
        logger.info(
            "--deterministic: cuDNN deterministic=True / benchmark=False, "
            "torch.compile disabled, fixed seed=%d", args.seed,
        )

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = _hardware_profile()

    logger.info("Device: %s", device.upper())
    logger.info("Checkpoints: %s", CHECKPOINT_DIR)
    logger.info(
        "Hardware: cpu=%d affinity=%s ram_avail_gb=%.2f gpu=%s gpu_free_gb=%.2f",
        hardware["cpu_logical"], hardware["cpu_affinity"],
        hardware["ram_available_gb"],
        hardware["gpu"]["name"], hardware["gpu"]["free_mem_gb"],
    )

    datasets = args.datasets if args.datasets else DEFAULT_DATASETS
    encoders = args.encoders if args.encoders else DEFAULT_ENCODERS
    runs = _selected_runs(args.matrix, datasets, encoders)

    # Load dataset bundles once per dataset
    bundles = {}
    for dataset in sorted(set(d for d, _ in runs)):
        root = DATASET_ROOTS[dataset]
        eff_img_size = int(getattr(args, "img_size", None) or DATASET_META[dataset]["img_size"])
        bundle = load_dataset_bundle(
            dataset, root, skip_macenko=args.no_macenko, img_size=eff_img_size
        )
        bundles[dataset] = bundle
        labels, counts = np.unique(bundle["labels"], return_counts=True)
        label_dist = {int(k): int(v) for k, v in zip(labels, counts)}
        logger.info(
            "  %s: samples=%d groups=%d labels=%s",
            dataset.upper(), len(bundle["images"]),
            len(np.unique(bundle["groups"])), label_dist,
        )

    if args.dry_run:
        summary = {
            "timestamp": now_iso(),
            "status": "dry-run",
            "phase": args.phase,
            "device": device,
            "runs": [f"{d}_{e}" for d, e in runs],
        }
        atomic_json_write(summary_path, summary)
        logger.info("Dry-run complete. Summary: %s", summary_path)
        return summary

    start_wall = time.time()
    run_results: dict[str, dict] = {}

    def _jsonable_paths(x):
        """Recursively convert ``Path`` objects to ``str`` so the per-run
        summary (fold_results carry ``fold_dir`` Paths) is JSON-serializable."""
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, dict):
            return {k: _jsonable_paths(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_jsonable_paths(v) for v in x]
        return x

    is_c2 = getattr(args, "eval_protocol", "legacy") == "inner_val_outer_test"
    protected_c2_summaries: set[Path] = set()
    if is_c2:
        c2_dir = Path(args.campaign_dir) if getattr(args, "campaign_dir", None) else RESULTS_DIR / "campaign2_controlled"
        protected_c2_summaries = {
            (c2_dir / (getattr(args, "run_id", None) or f"{d}_{e}") / "summary.json").resolve()
            for d, e in runs
        }
    write_repro_summary = not (is_c2 and summary_path.resolve() in protected_c2_summaries)

    def _stamped_args_dict() -> dict:
        return {
            "datasets": datasets,
            "encoders": encoders,
            "phase": args.phase,
            "eval_protocol": getattr(args, "eval_protocol", "legacy"),
            "task_mode": getattr(args, "task_mode", "joint"),
            "seg_loss": getattr(args, "seg_loss", "default"),
            "grad_method": getattr(args, "grad_method", "static"),
            "img_size": getattr(args, "img_size", None),
            "grad_accum": int(getattr(args, "grad_accum", 1)),
            "k_folds": args.k_folds,
            "fold": args.fold,
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lambda_seg": args.lambda_seg,
            "lambda_cls": args.lambda_cls,
            "gradnorm_alpha": args.gradnorm_alpha,
            "use_gradnorm": args.use_gradnorm,
            # GradNorm formulation (parameterized vs canonical). Stamped so
            # canonical runs are distinguishable in the summary and map to
            # their own deterministic run paths (distinct run_label).
            "gradnorm_mode": args.gradnorm_mode,
            # PROTOCOL parameters (paper §4.1): global grad-norm clip and
            # GradNorm log-weight clamp. Stamped so the exact stabilizer
            # settings used by this run are auditable.
            "grad_clip_max_norm": GRAD_CLIP_MAX_NORM,
            "gradnorm_weight_clamp": GRADNORM_WEIGHT_CLAMP,
            "num_workers": args.num_workers,
            "cache_size": args.cache_size,
            "compile": args.compile,
            "no_skip_connections": args.no_skip_connections,
            "no_macenko": args.no_macenko,
            "seed": args.seed,
            "deterministic": bool(getattr(args, "deterministic", False)),
            "save_best_pt": bool(getattr(args, "save_best_pt", False)),
        }

    for i, (dataset, encoder) in enumerate(runs, start=1):
        run_key = f"{dataset}_{encoder}"
        run_label = args.run_label or run_key

        # F-23: the authoritative resume decision (deterministic state path +
        # config/dataset fingerprint validation + loud branch logging) happens
        # inside train_single_run/_resolve_resume, where the per-fold run_label
        # is known. We only log the intent here; no stale path check.
        if args.resume:
            logger.info(
                "[%d/%d] %s: --resume on; will load results/kfold_campaign/<run_label>/final.state.pt "
                "if present (FATAL on corrupt/mismatch), else fresh start",
                i, len(runs), run_key,
            )
        else:
            logger.info(
                "[%d/%d] %s: --no-resume; deliberate fresh start (prior state ignored)",
                i, len(runs), run_key,
            )

        if getattr(args, "eval_protocol", "legacy") == "inner_val_outer_test":
            result = _campaign2_run(
                dataset=dataset,
                encoder=encoder,
                bundle=bundles[dataset],
                meta=DATASET_META[dataset],
                args=args,
                device=device,
            )
        elif args.k_folds is not None and args.k_folds > 1:
            result = train_kfold_cv(
                dataset=dataset,
                encoder=encoder,
                bundle=bundles[dataset],
                meta=DATASET_META[dataset],
                args=args,
                device=device,
                epoch_log_file=EPOCH_LOG_FILE,
                k_folds=args.k_folds,
                skip_connections=args.no_skip_connections,
                static_weights=getattr(args, "static_weights", False),
                smoke_test=args.smoke_test,
                run_label=run_label,
            )
            # Compare mean metrics to paper target
            result["final_val_acc"] = result["mean_val_acc"]
            result["final_val_dice"] = result["mean_val_dice"]
        else:
            result = train_single_run(
                dataset=dataset,
                encoder=encoder,
                bundle=bundles[dataset],
                meta=DATASET_META[dataset],
                args=args,
                device=device,
                epoch_log_file=EPOCH_LOG_FILE,
                run_index=i,
                total_runs=len(runs),
                skip_connections=args.no_skip_connections,
                static_weights=getattr(args, "static_weights", False),
                smoke_test=args.smoke_test,
                run_label=run_label,
            )
        result.update(_paper_compare(dataset, encoder, result))
        run_results[run_key] = result

        checkpoint_summary = {
            "timestamp": now_iso(),
            "status": "running",
            "phase": args.phase,
            "device": device,
            "hardware": hardware,
            "args": _stamped_args_dict(),
            "runs": run_results,
        }
        # fold_results carry ``fold_dir`` PosixPath objects (from
        # train_campaign2_fold); convert them to str so the JSON write at
        # main.py:790 cannot fail with "PosixPath is not JSON serializable".
        if write_repro_summary:
            atomic_json_write(summary_path, _jsonable_paths(checkpoint_summary))

    total_sec = time.time() - start_wall

    # Build results table
    table = []
    for dataset, encoder in runs:
        key = f"{dataset}_{encoder}"
        r = run_results[key]
        if "std_val_acc" in r and "std_val_dice" in r:
            acc_str = f"{100.0 * r['mean_val_acc']:.2f} +/- {100.0 * r['std_val_acc']:.2f}"
            dice_str = f"{100.0 * r['mean_val_dice']:.2f} +/- {100.0 * r['std_val_dice']:.2f}"
        elif r.get("final_val_acc") is None or r.get("final_val_dice") is None:
            # ended_early (e.g. NaN): final metrics unavailable. Surface the
            # early-termination reason instead of a misleading 0.00.
            reason = r.get("ended_early", "unknown")
            acc_str = f"N/A (ended_early={reason})"
            dice_str = f"N/A (ended_early={reason})"
        else:
            acc_str = f"{100.0 * r['final_val_acc']:.2f}"
            dice_str = f"{100.0 * r['final_val_dice']:.2f}"

        table.append(
            {
                "dataset": dataset,
                "encoder": encoder,
                "acc": acc_str,
                "dice": dice_str,
                "paper_acc": round(100.0 * r.get("paper_acc", 0.0), 2) if "paper_acc" in r else None,
                "paper_dice": round(100.0 * r.get("paper_dice", 0.0), 2) if "paper_dice" in r else None,
            }
        )

    # Zero-silent-fallback: if any run ended early (e.g. NaN), the top-level
    # summary must say so explicitly (never a silent "completed").
    ended_early_runs = {
        key: r.get("ended_early")
        for key, r in run_results.items()
        if r.get("ended_early")
    }
    overall_status = "ended_early" if ended_early_runs else "completed"

    final_summary = {
        "timestamp": now_iso(),
        "status": overall_status,
        "ended_early": ended_early_runs or None,
        "phase": args.phase,
        "device": device,
        "hardware": hardware,
        "duration_sec": float(total_sec),
        "duration_hms": fmt_seconds(total_sec),
        "args": _stamped_args_dict(),
        "runs": run_results,
        "table": table,
    }

    if write_repro_summary:
        atomic_json_write(summary_path, _jsonable_paths(final_summary))

    logger.info("\nFinal metrics")
    logger.info("Dataset  Encoder         Acc(%)             Dice(%)")
    logger.info("-----------------------------------------------------------------")
    for row in table:
        logger.info("%-8s %-14s %-18s %-18s", row["dataset"], row["encoder"], str(row["acc"]), str(row["dice"]))
    logger.info("-----------------------------------------------------------------")
    logger.info("Total wall time: %s", fmt_seconds(total_sec))
    logger.info("Summary: %s", summary_path)

    return final_summary

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    """CLI entry point."""
    # Resolve working directory to project root
    os.chdir(Path(__file__).resolve().parent)

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )

    parser = build_arg_parser()
    args = parser.parse_args()

    # Apply phase-specific defaults
    apply_phase_config(args)

    # GradNorm CLI overrides
    if args.enable_gradnorm:
        args.use_gradnorm = True
        if args.gradnorm_alpha is None or args.gradnorm_alpha == 0.0:
            args.gradnorm_alpha = 1.5
        logger.info("--enable-gradnorm: GradNorm explicitly enabled (phase default overridden, alpha=%g)", args.gradnorm_alpha)
    elif args.disable_gradnorm:
        args.use_gradnorm = False
        logger.info("--disable-gradnorm: GradNorm explicitly disabled (phase default overridden)")

    # Journal-v2 --grad-method: map the GradNorm methods onto the existing
    # --enable-gradnorm / --gradnorm-mode machinery so they wire seamlessly.
    # 'static' and 'pcgrad' are standalone (no GradNorm) — 'pcgrad' is handled
    # directly in the training loop (shared-encoder projection).
    grad_method = getattr(args, "grad_method", "static")
    if grad_method in ("gradnorm_param", "gradnorm_canon"):
        args.use_gradnorm = True
        args.gradnorm_mode = (
            "parameterized" if grad_method == "gradnorm_param" else "canonical"
        )
        if args.gradnorm_alpha is None or args.gradnorm_alpha == 0.0:
            args.gradnorm_alpha = 1.5
        logger.info(
            "--grad-method %s: GradNorm enabled (%s, alpha=%g)",
            grad_method, args.gradnorm_mode, args.gradnorm_alpha,
        )
    # 'static' / 'pcgrad': leave use_gradnorm at the phase/flag default (no GradNorm).

    # GradNorm requires create_graph=True (double-backward), which is incompatible
    # with torch.compile's AOT Autograd.  Force compile off when GradNorm is active.
    if args.use_gradnorm and args.compile:
        logger.warning(
            "GradNorm requires double-backward graph. Disabling torch.compile "
            "for this run to prevent AOT Autograd crashes."
        )
        args.compile = False

    # Set checkpoint directory
    args.checkpoint_dir = CHECKPOINT_DIR

    summary = run_reproduction(args)
    # Zero-silent-fallback: a run that ended early (e.g. NaN) must produce a
    # non-zero exit code so unattended gates (set -e) fail loudly. The summary
    # and partial artifacts are already written with the full diagnosis.
    if isinstance(summary, dict) and summary.get("status") == "ended_early":
        logger.error(
            "One or more runs ended early: %s (see summary + per-run epoch log "
            "for the non-finite diagnosis). Exiting non-zero.",
            summary.get("ended_early"),
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())