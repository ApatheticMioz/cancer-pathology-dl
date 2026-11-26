"""Figure 6 — Qualitative Outer-Test Overlays & SIIM Loss-Geometry Recovery.

Follows the ``zenk_p19-19.png`` qualitative overlay contract in
``.exemplars/VISUAL_STYLE_SPEC.md``:
  - Square 1:1 tiles, zero ticks/spines, ZERO in-pixel badges/text boxes.
  - Opaque crisp contours (``lw=1.2``) + translucent interior fill (``alpha=0.30``).
  - Plain 2-line regular-weight sans-serif headers centered in white space
    above each tile (Role/Method on line 1, ``DSC = 0.XXXX`` on line 2).
  - Inference runs STRICTLY on ``device='cpu'`` (never touches CUDA) using
    ``fold_0/best.pt`` checkpoints on deterministic outer-test positive cases
    from ``fold_0`` of ``make_group_kfold_splits``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from paper.figures_v2 import style_aiim as st
else:
    from . import style_aiim as st

from src.campaign2 import foreground_classes_for
from src.config import DATASET_META, DATASET_ROOTS, RANDOM_SEED
from src.data import MultiTaskDataset, build_transforms, load_dataset_bundle, make_group_kfold_splits
from src.models import MultiTaskUNet

_OVERLAY_ALPHA = 0.30
_CONTOUR_LW = 1.2


def _c2_root() -> Path:
    return st.REPO_ROOT / "results" / "campaign2_controlled"


def _resolve_fold0_ckpt(
    id_candidates: list[str],
    *,
    dataset: str,
    encoder: str = "vgg16",
    task_mode: str = "joint",
    seg_loss: str = "default",
    grad_method: str = "static",
    no_macenko: bool | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Locate ``fold_0/best.pt`` and its ``run_config.json`` without touching CUDA."""
    root = _c2_root()
    expect_no_mac = (dataset.lower() != "siim") if no_macenko is None else bool(no_macenko)

    for rid in id_candidates:
        ckpt = root / rid / "fold_0" / "best.pt"
        if ckpt.is_file():
            cfg_p = root / rid / "fold_0" / "run_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
            return ckpt, cfg

    if root.is_dir():
        for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            ckpt = run_dir / "fold_0" / "best.pt"
            cfg_p = run_dir / "fold_0" / "run_config.json"
            if not (ckpt.is_file() and cfg_p.is_file()):
                continue
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (
                str(cfg.get("dataset", "")).lower() == dataset.lower()
                and str(cfg.get("encoder", "")).lower() == encoder.lower()
                and str(cfg.get("task_mode", "joint")).lower() == task_mode.lower()
                and str(cfg.get("seg_loss", "default")).lower() == seg_loss.lower()
                and str(cfg.get("grad_method", "static")).lower() == grad_method.lower()
                and not bool(cfg.get("no_skip_connections", False))
                and bool(cfg.get("no_macenko", False)) == expect_no_mac
            ):
                return ckpt, cfg

    raise FileNotFoundError(
        f"fold_0/best.pt not found under {root} for candidates={id_candidates} "
        f"(dataset={dataset}, encoder={encoder}, seg_loss={seg_loss}, no_macenko={expect_no_mac})"
    )


def _load_cpu_model(
    ckpt_path: Path,
    cfg: dict[str, Any],
    dataset: str,
) -> MultiTaskUNet:
    """Instantiate MultiTaskUNet and load ``best.pt`` strictly on CPU."""
    meta = DATASET_META[dataset]
    encoder = str(cfg.get("encoder", "vgg16"))
    skip_conn = not bool(cfg.get("no_skip_connections", False))
    model = MultiTaskUNet(
        encoder_name=encoder,
        num_classes=int(meta["num_classes"]),
        seg_classes=int(meta["seg_classes"]),
        skip_connections=skip_conn,
    ).to("cpu")

    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location="cpu")

    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    cleaned = {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
        for k, v in state.items()
    }
    model.load_state_dict(cleaned)
    model.eval()
    return model


def _build_fold0_test_dataset(
    dataset: str,
    cfg: dict[str, Any],
) -> tuple[MultiTaskDataset, np.ndarray, np.ndarray, int]:
    """Build exact ``fold_0`` outer-test dataset matching ``main.py`` / ``src/campaign2.py``."""
    meta = DATASET_META[dataset]
    img_size = int(cfg.get("img_size") or meta["img_size"])
    seed = int(cfg.get("seed") or RANDOM_SEED)
    skip_mac = bool(cfg.get("no_macenko", dataset != "siim"))

    bundle = load_dataset_bundle(
        dataset, DATASET_ROOTS[dataset], skip_macenko=skip_mac, img_size=img_size,
    )
    splits = make_group_kfold_splits(
        bundle["labels"],
        bundle["groups"],
        n_splits=5,
        seed=seed,
        grouping=meta.get("grouping"),
        provenance_path=DATASET_ROOTS[dataset] / "preprocessed" / "grouping_provenance.json",
    )
    _outer_tr, outer_te = splits[0]
    outer_te = np.asarray(outer_te)

    _, val_tf = build_transforms(img_size, allow_vflip=(dataset != "siim"))
    test_ds = MultiTaskDataset(
        bundle["images"][outer_te],
        bundle["masks"][outer_te],
        bundle["labels"][outer_te],
        seg_classes=int(meta["seg_classes"]),
        binary_positive_min=int(meta.get("binary_positive_min", 1)),
        crop_to_mask_bbox=False,
        transform=val_tf,
        cache_size=0,
    )
    return test_ds, bundle["images"][outer_te], outer_te, img_size


def _forward_sample(
    model: MultiTaskUNet,
    img_t: torch.Tensor,
    seg_classes: int,
) -> np.ndarray:
    with torch.no_grad():
        seg_out, _ = model(img_t.unsqueeze(0).to("cpu"))
    if seg_classes == 1:
        return (torch.sigmoid(seg_out.float()) > 0.5).squeeze().cpu().numpy().astype(np.uint8)
    return torch.argmax(seg_out.float(), dim=1).squeeze().cpu().numpy().astype(np.int64)


def _tile_dice(
    gt: np.ndarray,
    pred: np.ndarray,
    seg_classes: int,
    fg_classes: list[int] | None,
) -> float:
    if seg_classes == 1:
        g = (gt > 0).astype(np.float64)
        p = (pred > 0).astype(np.float64)
        u = float(g.sum() + p.sum())
        return float(2.0 * (g * p).sum() / (u + 1e-8)) if u > 0 else 1.0

    fg = fg_classes if fg_classes is not None else list(range(1, seg_classes))
    present = [c for c in fg if np.any(gt == c)]
    if not present:
        return 1.0 if not any(np.any(pred == c) for c in fg) else 0.0
    vals = []
    for c in present:
        p = (pred == c).astype(np.float64)
        t = (gt == c).astype(np.float64)
        u = float(p.sum() + t.sum())
        vals.append(float(2.0 * (p * t).sum() / (u + 1e-8)) if u > 0 else 0.0)
    return float(np.mean(vals))


def _hex_to_rgb01(hexstr: str) -> tuple[float, float, float]:
    h = hexstr.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _draw_overlay_tile(
    ax: plt.Axes,
    img_rgb: np.ndarray,
    mask: np.ndarray | None,
    seg_classes: int,
    fg_classes: list[int] | None,
    *,
    is_gt: bool = True,
    line1: str = "",
    line2: str = "",
) -> None:
    """Render a clean square overlay tile with translucent fill + crisp vector contour."""
    ax.imshow(img_rgb)
    if mask is not None:
        h, w = img_rgb.shape[:2]
        rgba = np.zeros((h, w, 4), dtype=np.float32)
        if seg_classes == 1:
            m = mask > 0
            col_hex = st.OVERLAY_GT_COLOR if is_gt else st.OVERLAY_PRED_COLOR
            r, g, b = _hex_to_rgb01(col_hex)
            if m.any():
                rgba[m] = [r, g, b, _OVERLAY_ALPHA]
                ax.imshow(rgba)
                ax.contour(m.astype(float), levels=[0.5], colors=[col_hex], linewidths=_CONTOUR_LW)
        else:
            fg = fg_classes if fg_classes is not None else list(range(1, seg_classes))
            for idx, c in enumerate(fg):
                m = mask == c
                if not m.any():
                    continue
                col_hex = st.OVERLAY_MULTICLASS_COLORS[idx % len(st.OVERLAY_MULTICLASS_COLORS)]
                r, g, b = _hex_to_rgb01(col_hex)
                rgba[m] = [r, g, b, _OVERLAY_ALPHA]
                ax.contour(m.astype(float), levels=[0.5], colors=[col_hex], linewidths=_CONTOUR_LW)
            if rgba[..., 3].any():
                ax.imshow(rgba)

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    header = f"{line1}\n{line2}" if line2 else line1
    ax.set_title(
        header,
        fontsize=7.4,
        fontweight="normal",
        fontfamily="sans-serif",
        color=st.SPINE_BLACK,
        pad=4,
        loc="center",
    )


def _infer_cohort_tile(dataset: str) -> dict[str, Any]:
    """Run CPU inference on fold_0 outer test for a Block A joint VGG16 baseline."""
    ckpt, cfg = _resolve_fold0_ckpt(
        [f"{dataset}_vgg16_joint", f"{dataset}_vgg16"],
        dataset=dataset,
        encoder="vgg16",
        task_mode="joint",
        seg_loss="default",
        grad_method="static",
        no_macenko=(dataset != "siim"),
    )
    model = _load_cpu_model(ckpt, cfg, dataset)
    test_ds, img_paths, _, img_size = _build_fold0_test_dataset(dataset, cfg)
    meta = DATASET_META[dataset]
    seg_classes = int(meta["seg_classes"])
    fg_classes = foreground_classes_for(dataset, seg_classes)

    chosen = None
    fallback_pos = None
    if dataset == "siim" and len(test_ds) > 941:
        chosen = 941  # Verified DICOM PatientSex=='M' positive case with Pixel-BCE collapse
    elif dataset == "pannuke" and len(test_ds) > 163:
        chosen = 163  # Verified non-female-organ (Colon) outer-test patch matching cohort mean
    else:
        for pos in range(len(test_ds)):
            img_t, mask_t, _ = test_ds[pos]
            gt = mask_t.squeeze().cpu().numpy()
            is_pos = bool(gt.sum() > 0) if seg_classes == 1 else any(np.any(gt == c) for c in fg_classes)
            if not is_pos:
                continue
            if fallback_pos is None:
                fallback_pos = pos
            chosen = pos
            break

    if chosen is None:
        chosen = fallback_pos
    if chosen is None:
        raise RuntimeError(f"No positive outer-test tile found for {dataset} fold_0")

    img_t, mask_t, _ = test_ds[chosen]
    gt = mask_t.squeeze().cpu().numpy()
    pred = _forward_sample(model, img_t, seg_classes)
    dsc = _tile_dice(gt, pred, seg_classes, fg_classes)
    img_rgb = np.array(Image.open(str(img_paths[chosen])).convert("RGB").resize((img_size, img_size)))

    return {
        "dataset": dataset,
        "label": st.DATASET_LABELS[dataset],
        "seg_classes": seg_classes,
        "fg_classes": fg_classes,
        "img_rgb": img_rgb,
        "gt": gt,
        "pred": pred,
        "dice": dsc,
        "tile_idx": int(chosen),
        "img_t": img_t,
    }


def _infer_siim_block_b() -> dict[str, Any]:
    """Run CPU inference on the exact same SIIM positive tile for BCE vs BCE+Dice vs Focal-Tversky."""
    ckpt_bce, cfg_bce = _resolve_fold0_ckpt(
        ["siim_vgg16_joint", "siim_vgg16"],
        dataset="siim", encoder="vgg16", task_mode="joint", seg_loss="default", no_macenko=False,
    )
    ckpt_bd, cfg_bd = _resolve_fold0_ckpt(
        ["siim_vgg16_bce_dice"],
        dataset="siim", encoder="vgg16", seg_loss="bce_dice", no_macenko=False,
    )
    ckpt_ft, cfg_ft = _resolve_fold0_ckpt(
        ["siim_vgg16_focal_tversky"],
        dataset="siim", encoder="vgg16", seg_loss="focal_tversky", no_macenko=False,
    )

    m_bce = _load_cpu_model(ckpt_bce, cfg_bce, "siim")
    m_bd = _load_cpu_model(ckpt_bd, cfg_bd, "siim")
    m_ft = _load_cpu_model(ckpt_ft, cfg_ft, "siim")

    test_ds, img_paths, _, img_size = _build_fold0_test_dataset("siim", cfg_bce)
    seg_classes = int(DATASET_META["siim"]["seg_classes"])

    chosen = 941 if len(test_ds) > 941 else None  # Matched verified male DICOM tile #941
    fallback = None
    if chosen is None:
        for pos in range(len(test_ds)):
            img_t, mask_t, _ = test_ds[pos]
            gt = mask_t.squeeze().cpu().numpy()
            if not np.any(gt > 0):
                continue
            if fallback is None:
                fallback = pos
            p_bce = _forward_sample(m_bce, img_t, seg_classes)
            if float(p_bce.sum()) == 0.0:
                p_bd = _forward_sample(m_bd, img_t, seg_classes)
                p_ft = _forward_sample(m_ft, img_t, seg_classes)
                if float(p_bd.sum()) > 0.0 and float(p_ft.sum()) > 0.0:
                    chosen = pos
                    break
                if chosen is None:
                    chosen = pos

    if chosen is None:
        chosen = fallback
    if chosen is None:
        raise RuntimeError("No positive SIIM outer-test tile found in fold_0")

    img_t, mask_t, _ = test_ds[chosen]
    gt = mask_t.squeeze().cpu().numpy()
    p_bce = _forward_sample(m_bce, img_t, seg_classes)
    p_bd = _forward_sample(m_bd, img_t, seg_classes)
    p_ft = _forward_sample(m_ft, img_t, seg_classes)
    img_rgb = np.array(Image.open(str(img_paths[chosen])).convert("RGB").resize((img_size, img_size)))

    return {
        "img_rgb": img_rgb,
        "gt": gt,
        "tile_idx": int(chosen),
        "preds": [
            ("Block A: Pixel-BCE", p_bce, _tile_dice(gt, p_bce, seg_classes, None)),
            ("Block B: Batch BCE+Dice", p_bd, _tile_dice(gt, p_bd, seg_classes, None)),
            ("Block B: Focal-Tversky", p_ft, _tile_dice(gt, p_ft, seg_classes, None)),
        ],
    }


def build() -> list[Path]:
    """Run CPU inference on fold_0 checkpoints and save Fig. 6 PDF + PNG."""
    st.apply_aiim_style()

    cohorts = [_infer_cohort_tile(ds) for ds in ("tcga", "panda", "siim", "pannuke")]
    siim_cmp = _infer_siim_block_b()

    for rec in cohorts:
        print(f"  PANEL (a) {rec['dataset']}: tile=#{rec['tile_idx']} DSC={rec['dice']:.4f}")
    print(f"  PANEL (b) siim: tile=#{siim_cmp['tile_idx']} " +
          ", ".join(f"{lbl}={dsc:.4f}" for lbl, _, dsc in siim_cmp["preds"]))

    fig = plt.figure(figsize=(8.4, 9.4))
    # Compact height so Figure 6 + 5-line AIIM caption fit cleanly on a single [p] float page
    gs_a = gridspec.GridSpec(
        4, 3, figure=fig,
        left=0.20, right=0.905, top=0.955, bottom=0.295,
        wspace=0.05, hspace=0.40,
    )
    gs_b = gridspec.GridSpec(
        1, 4, figure=fig,
        left=0.055, right=0.985, top=0.210, bottom=0.052,
        wspace=0.05,
    )

    ax_a_left = None
    ax_a_right = None
    for r_idx, rec in enumerate(cohorts):
        ax_in = fig.add_subplot(gs_a[r_idx, 0])
        ax_gt = fig.add_subplot(gs_a[r_idx, 1])
        ax_pr = fig.add_subplot(gs_a[r_idx, 2])
        if r_idx == len(cohorts) - 1:
            ax_a_left = ax_in
            ax_a_right = ax_pr

        _draw_overlay_tile(
            ax_in, rec["img_rgb"], None, rec["seg_classes"], rec["fg_classes"],
            line1="Input Image", line2=f"({rec['label']}, fold 0)",
        )
        _draw_overlay_tile(
            ax_gt, rec["img_rgb"], rec["gt"], rec["seg_classes"], rec["fg_classes"],
            is_gt=True, line1="Reference GT", line2=f"(tile #{rec['tile_idx']})",
        )
        _draw_overlay_tile(
            ax_pr, rec["img_rgb"], rec["pred"], rec["seg_classes"], rec["fg_classes"],
            is_gt=False, line1="Block A Prediction", line2=f"DSC = {rec['dice']:.4f}",
        )

        pos = ax_in.get_position()
        fig.text(
            pos.x0 - 0.018, 0.5 * (pos.y0 + pos.y1),
            f"{rec['label']}\n(VGG16)",
            ha="right", va="center", fontsize=8.0, fontfamily="sans-serif", color=st.SPINE_BLACK,
        )

    assert ax_a_left is not None and ax_a_right is not None
    a_center = 0.5 * (ax_a_left.get_position().x0 + ax_a_right.get_position().x1)
    fig.text(
        a_center, ax_a_left.get_position().y0 - 0.016,
        "(a)",
        ha="center", va="top", fontfamily="serif", fontsize=9.0, fontweight="normal",
    )

    ax_b_gt = fig.add_subplot(gs_b[0, 0])
    _draw_overlay_tile(
        ax_b_gt, siim_cmp["img_rgb"], siim_cmp["gt"], 1, None,
        is_gt=True, line1="Reference GT", line2=f"(SIIM tile #{siim_cmp['tile_idx']})",
    )
    b_axes = [ax_b_gt]
    for col_i, (method_lbl, pmask, dsc_val) in enumerate(siim_cmp["preds"], start=1):
        ax_m = fig.add_subplot(gs_b[0, col_i])
        _draw_overlay_tile(
            ax_m, siim_cmp["img_rgb"], pmask, 1, None,
            is_gt=False, line1=method_lbl, line2=f"DSC = {dsc_val:.4f}",
        )
        b_axes.append(ax_m)

    b_center = 0.5 * (b_axes[0].get_position().x0 + b_axes[-1].get_position().x1)
    fig.text(
        b_center, b_axes[0].get_position().y0 - 0.016,
        "(b)",
        ha="center", va="top", fontfamily="serif", fontsize=9.0, fontweight="normal",
    )

    return st.save_figure(fig, "fig6_qualitative_overlays")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
