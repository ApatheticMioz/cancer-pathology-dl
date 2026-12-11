"""Figure 9 — Qualitative Outer-Test Overlays & SIIM Loss-Geometry Recovery.

Follows the ``zenk_p19-19.png`` qualitative overlay contract in
``.exemplars/VISUAL_STYLE_SPEC.md``:
  - Square 1:1 tiles, zero ticks/spines, ZERO in-pixel badges/text boxes.
  - True grayscale FLAIR rendering for TCGA-LGG MRI (channel 1 extracted as gray).
  - Opaque crisp contours (lw=1.2) + translucent interior fill (alpha=0.30).
  - Distinct color semantics: Binary GT/Pred (#2E5BFF / #E05A47) never collide
    with Multiclass Histology channels (ColorBrewer Dark2 palette), and binary
    prediction tiles overlay a thin dashed GT contour for direct error localization.
  - Panel (b) includes a dedicated cropped apical-lung zoom row directly beneath
    the full chest radiographs to show the thin pneumothorax pleural-line rescue.
  - Inference runs STRICTLY on ``device='cpu'`` using ``fold_0/best.pt``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from paper.figures_v2 import style_aiim as st
else:
    from . import style_aiim as st

_OVERLAY_ALPHA = 0.30
_CONTOUR_LW = 1.2

# Dedicated ColorBrewer Dark2 palette for multiclass histology so Blue/Coral
# exclusively denote Binary GT vs Binary Prediction.
_HISTO_COLORS: list[str] = [
    "#1B9E77",  # Ch.1 teal-green
    "#D95F02",  # Ch.2 burnt orange
    "#7570B3",  # Ch.3 slate-purple
    "#E7298A",  # Ch.4 magenta
    "#66A61E",  # Ch.5 olive
]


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
    root = _c2_root()
    for rid in id_candidates:
        ckpt = root / rid / "fold_0" / "best.pt"
        if ckpt.is_file():
            cfg_p = root / rid / "fold_0" / "run_config.json"
            cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
            return ckpt, cfg
    raise FileNotFoundError(f"fold_0/best.pt not found for {id_candidates}")


def _load_cpu_model(ckpt_path: Path, cfg: dict[str, Any], dataset: str) -> Any:
    from src.config import DATASET_META
    from src.models import MultiTaskUNet

    meta = DATASET_META[dataset]
    encoder = str(cfg.get("encoder", "vgg16"))
    skip_conn = not bool(cfg.get("no_skip_connections", False))
    # The checkpoint state dict below overwrites every parameter, so the
    # ImageNet-prefetched encoder weights are discarded anyway; skipping the
    # Hub fetch keeps qualitative rendering reproducible offline.
    model = MultiTaskUNet(
        encoder_name=encoder,
        num_classes=int(meta["num_classes"]),
        seg_classes=int(meta["seg_classes"]),
        skip_connections=skip_conn,
        encoder_weights=None,
    ).to("cpu")
    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "model_state" in state:
        state = state["model_state"]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    cleaned = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in state.items()}
    model.load_state_dict(cleaned)
    model.eval()
    return model


def _build_fold0_test_dataset(dataset: str, cfg: dict[str, Any]) -> tuple[Any, np.ndarray, np.ndarray, int]:
    from src.config import DATASET_META, DATASET_ROOTS, RANDOM_SEED
    from src.data import MultiTaskDataset, build_transforms, load_dataset_bundle, make_group_kfold_splits

    meta = DATASET_META[dataset]
    img_size = int(cfg.get("img_size") or meta["img_size"])
    seed = int(cfg.get("seed") or RANDOM_SEED)
    skip_mac = bool(cfg.get("no_macenko", dataset != "siim"))
    bundle = load_dataset_bundle(dataset, DATASET_ROOTS[dataset], skip_macenko=skip_mac, img_size=img_size)
    splits = make_group_kfold_splits(
        bundle["labels"], bundle["groups"], n_splits=5, seed=seed,
        grouping=meta.get("grouping"),
        provenance_path=DATASET_ROOTS[dataset] / "preprocessed" / "grouping_provenance.json",
    )
    _, outer_te = splits[0]
    outer_te = np.asarray(outer_te)
    _, val_tf = build_transforms(img_size, allow_vflip=(dataset != "siim"))
    test_ds = MultiTaskDataset(
        bundle["images"][outer_te], bundle["masks"][outer_te], bundle["labels"][outer_te],
        seg_classes=int(meta["seg_classes"]),
        binary_positive_min=int(meta.get("binary_positive_min", 1)),
        crop_to_mask_bbox=False, transform=val_tf, cache_size=0,
    )
    return test_ds, bundle["images"][outer_te], outer_te, img_size


def _forward_sample(model: Any, img_t: torch.Tensor, seg_classes: int) -> np.ndarray:
    with torch.no_grad():
        seg_out, _ = model(img_t.unsqueeze(0).to("cpu"))
    if seg_classes == 1:
        return (torch.sigmoid(seg_out.float()) > 0.5).squeeze().cpu().numpy().astype(np.uint8)
    return torch.argmax(seg_out.float(), dim=1).squeeze().cpu().numpy().astype(np.int64)


def _tile_dice(gt: np.ndarray, pred: np.ndarray, seg_classes: int, fg_classes: list[int] | None) -> float:
    if seg_classes == 1:
        g, p = (gt > 0).astype(np.float64), (pred > 0).astype(np.float64)
        u = float(g.sum() + p.sum())
        return float(2.0 * (g * p).sum() / (u + 1e-8)) if u > 0 else 1.0
    fg = fg_classes if fg_classes is not None else list(range(1, seg_classes))
    present = [c for c in fg if np.any(gt == c)]
    if not present:
        return 1.0 if not any(np.any(pred == c) for c in fg) else 0.0
    vals = []
    for c in present:
        p, t = (pred == c).astype(np.float64), (gt == c).astype(np.float64)
        u = float(p.sum() + t.sum())
        vals.append(float(2.0 * (p * t).sum() / (u + 1e-8)) if u > 0 else 0.0)
    return float(np.mean(vals))


def _hex_to_rgb01(hexstr: str) -> tuple[float, float, float]:
    h = hexstr.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _prepare_display_image(img_path: Path, dataset: str, img_size: int) -> np.ndarray:
    img_rgb = np.array(Image.open(str(img_path)).convert("RGB").resize((img_size, img_size)))
    if dataset == "tcga":
        flair = img_rgb[:, :, 1]
        return np.stack([flair, flair, flair], axis=-1)
    return img_rgb


def _draw_overlay_tile(
    ax: plt.Axes,
    img_rgb: np.ndarray,
    mask: np.ndarray | None,
    seg_classes: int,
    fg_classes: list[int] | None,
    *,
    is_gt: bool = True,
    gt_ref_mask: np.ndarray | None = None,
    crop_box: tuple[int, int, int, int] | None = None,
    line1: str = "",
    line2: str = "",
) -> None:
    if crop_box is not None:
        y0, y1, x0, x1 = crop_box
        img_rgb = img_rgb[y0:y1, x0:x1]
        if mask is not None:
            mask = mask[y0:y1, x0:x1]
        if gt_ref_mask is not None:
            gt_ref_mask = gt_ref_mask[y0:y1, x0:x1]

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
            if (not is_gt) and gt_ref_mask is not None and np.any(gt_ref_mask > 0):
                ax.contour((gt_ref_mask > 0).astype(float), levels=[0.5],
                           colors=[st.OVERLAY_GT_COLOR], linewidths=0.85, linestyles="--")
        else:
            fg = fg_classes if fg_classes is not None else list(range(1, seg_classes))
            for idx, c in enumerate(fg):
                m = mask == c
                if not m.any():
                    continue
                col_hex = _HISTO_COLORS[idx % len(_HISTO_COLORS)]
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
    if header:
        ax.set_title(header, fontsize=8.2, fontweight="normal", fontfamily="sans-serif",
                     color=st.SPINE_BLACK, pad=4, loc="center")


def _apical_crop_box(gt_mask: np.ndarray, pad_frac: float = 0.45) -> tuple[int, int, int, int]:
    """Compute a square crop centered on the GT lesion with surrounding context."""
    h, w = gt_mask.shape[:2]
    ys, xs = np.where(gt_mask > 0)
    if ys.size == 0:
        return (0, h // 2, 0, w // 2)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    span = max(y1 - y0, x1 - x0, int(0.24 * min(h, w)))
    side = int(span * (1.0 + 2.0 * pad_frac))
    side = min(max(side, int(0.32 * min(h, w))), min(h, w))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    r0 = max(0, min(h - side, cy - side // 2))
    c0 = max(0, min(w - side, cx - side // 2))
    return (r0, r0 + side, c0, c0 + side)


def _infer_cohort_tile(dataset: str) -> dict[str, Any]:
    from src.campaign2 import foreground_classes_for
    from src.config import DATASET_META

    ckpt, cfg = _resolve_fold0_ckpt(
        [f"{dataset}_vgg16_joint", f"{dataset}_vgg16"],
        dataset=dataset, encoder="vgg16", task_mode="joint", seg_loss="default",
        grad_method="static", no_macenko=(dataset != "siim"),
    )
    model = _load_cpu_model(ckpt, cfg, dataset)
    test_ds, img_paths, _, img_size = _build_fold0_test_dataset(dataset, cfg)
    meta = DATASET_META[dataset]
    seg_classes = int(meta["seg_classes"])
    fg_classes = foreground_classes_for(dataset, seg_classes)

    chosen = None
    if dataset == "siim" and len(test_ds) > 941:
        chosen = 941
    elif dataset == "pannuke" and len(test_ds) > 163:
        chosen = 163
    else:
        for pos in range(len(test_ds)):
            _, mask_t, _ = test_ds[pos]
            gt = mask_t.squeeze().cpu().numpy()
            if (bool(gt.sum() > 0) if seg_classes == 1 else any(np.any(gt == c) for c in fg_classes)):
                chosen = pos
                break
    if chosen is None:
        raise RuntimeError(f"No positive outer-test tile found for {dataset} fold_0")

    img_t, mask_t, _ = test_ds[chosen]
    gt = mask_t.squeeze().cpu().numpy()
    pred = _forward_sample(model, img_t, seg_classes)
    dsc = _tile_dice(gt, pred, seg_classes, fg_classes)
    img_rgb = _prepare_display_image(Path(str(img_paths[chosen])), dataset, img_size)
    return {
        "dataset": dataset, "label": st.DATASET_LABELS[dataset],
        "seg_classes": seg_classes, "fg_classes": fg_classes,
        "img_rgb": img_rgb, "gt": gt, "pred": pred, "dice": dsc, "tile_idx": int(chosen),
    }


def _infer_siim_block_b() -> dict[str, Any]:
    from src.config import DATASET_META

    ckpt_bce, cfg_bce = _resolve_fold0_ckpt(["siim_vgg16_joint"], dataset="siim", encoder="vgg16", seg_loss="default", no_macenko=False)
    ckpt_bd, cfg_bd = _resolve_fold0_ckpt(["siim_vgg16_bce_dice"], dataset="siim", encoder="vgg16", seg_loss="bce_dice", no_macenko=False)
    ckpt_ft, cfg_ft = _resolve_fold0_ckpt(["siim_vgg16_focal_tversky"], dataset="siim", encoder="vgg16", seg_loss="focal_tversky", no_macenko=False)

    m_bce, m_bd, m_ft = _load_cpu_model(ckpt_bce, cfg_bce, "siim"), _load_cpu_model(ckpt_bd, cfg_bd, "siim"), _load_cpu_model(ckpt_ft, cfg_ft, "siim")
    test_ds, img_paths, _, img_size = _build_fold0_test_dataset("siim", cfg_bce)
    seg_classes = int(DATASET_META["siim"]["seg_classes"])
    chosen = 941
    img_t, mask_t, _ = test_ds[chosen]
    gt = mask_t.squeeze().cpu().numpy()
    p_bce, p_bd, p_ft = _forward_sample(m_bce, img_t, seg_classes), _forward_sample(m_bd, img_t, seg_classes), _forward_sample(m_ft, img_t, seg_classes)
    img_rgb = _prepare_display_image(Path(str(img_paths[chosen])), "siim", img_size)
    return {
        "img_rgb": img_rgb, "gt": gt, "tile_idx": int(chosen),
        "crop_box": _apical_crop_box(gt),
        "preds": [
            ("Pixel BCE", p_bce, _tile_dice(gt, p_bce, seg_classes, None)),
            ("BCE+Dice", p_bd, _tile_dice(gt, p_bd, seg_classes, None)),
            ("Focal-Tversky", p_ft, _tile_dice(gt, p_ft, seg_classes, None)),
        ],
    }


def build() -> list[Path]:
    """Run CPU inference on fold_0 checkpoints and save Fig. 9 PDF + PNG."""
    st.apply_aiim_style()
    cohorts = [_infer_cohort_tile(ds) for ds in ("tcga", "panda", "siim", "pannuke")]
    siim_cmp = _infer_siim_block_b()

    fig = plt.figure(figsize=(st.FIG_WIDTH, 11.0))
    gs_a = gridspec.GridSpec(4, 3, figure=fig, left=0.18, right=0.92, top=0.96, bottom=0.40, wspace=0.05, hspace=0.38)
    gs_b = gridspec.GridSpec(2, 4, figure=fig, left=0.08, right=0.985, top=0.33, bottom=0.075, wspace=0.05, hspace=0.12)

    ax_a_left = ax_a_right = None
    for r_idx, rec in enumerate(cohorts):
        ax_in = fig.add_subplot(gs_a[r_idx, 0])
        ax_gt = fig.add_subplot(gs_a[r_idx, 1])
        ax_pr = fig.add_subplot(gs_a[r_idx, 2])
        if r_idx == len(cohorts) - 1:
            ax_a_left, ax_a_right = ax_in, ax_pr
        _draw_overlay_tile(ax_in, rec["img_rgb"], None, rec["seg_classes"], rec["fg_classes"],
                           line1="Input Image", line2=f"({rec['label']}, fold 0)")
        _draw_overlay_tile(ax_gt, rec["img_rgb"], rec["gt"], rec["seg_classes"], rec["fg_classes"],
                           is_gt=True, line1="Reference GT", line2=f"(tile #{rec['tile_idx']})")
        _draw_overlay_tile(ax_pr, rec["img_rgb"], rec["pred"], rec["seg_classes"], rec["fg_classes"],
                           is_gt=False, gt_ref_mask=rec["gt"] if rec["seg_classes"] == 1 else None,
                           line1="Joint Prediction", line2=f"Dice = {rec['dice']:.4f}")
        pos = ax_in.get_position()
        fig.text(pos.x0 - 0.018, 0.5 * (pos.y0 + pos.y1), f"{rec['label']}\n(VGG16)",
                 ha="right", va="center", fontsize=8.8, fontfamily="sans-serif", color=st.SPINE_BLACK)

    assert ax_a_left is not None and ax_a_right is not None
    a_center = 0.5 * (ax_a_left.get_position().x0 + ax_a_right.get_position().x1)
    fig.text(a_center, ax_a_left.get_position().y0 - 0.014, "(a)", ha="center", va="top",
             fontfamily="serif", fontsize=10.0, fontweight="normal")

    # Panel (b) Row 0: Full CXR; Row 1: Dedicated Apical-Lung Zoom
    ax_b_gt = fig.add_subplot(gs_b[0, 0])
    _draw_overlay_tile(ax_b_gt, siim_cmp["img_rgb"], siim_cmp["gt"], 1, None,
                       is_gt=True, line1="Reference GT", line2=f"(SIIM tile #{siim_cmp['tile_idx']})")
    ax_b_gt_z = fig.add_subplot(gs_b[1, 0])
    _draw_overlay_tile(ax_b_gt_z, siim_cmp["img_rgb"], siim_cmp["gt"], 1, None,
                       is_gt=True, crop_box=siim_cmp["crop_box"])
    fig.text(ax_b_gt.get_position().x0 - 0.012, 0.5 * (ax_b_gt.get_position().y0 + ax_b_gt.get_position().y1),
             "Full CXR", ha="right", va="center", fontsize=8.0, color=st.SPINE_BLACK)
    fig.text(ax_b_gt_z.get_position().x0 - 0.012, 0.5 * (ax_b_gt_z.get_position().y0 + ax_b_gt_z.get_position().y1),
             "Apical\nZoom", ha="right", va="center", fontsize=8.0, color=st.SPINE_BLACK)

    b_axes = [ax_b_gt_z]
    for col_i, (method_lbl, pmask, dsc_val) in enumerate(siim_cmp["preds"], start=1):
        ax_m = fig.add_subplot(gs_b[0, col_i])
        _draw_overlay_tile(ax_m, siim_cmp["img_rgb"], pmask, 1, None,
                           is_gt=False, gt_ref_mask=siim_cmp["gt"], line1=method_lbl, line2=f"Dice = {dsc_val:.4f}")
        ax_mz = fig.add_subplot(gs_b[1, col_i])
        _draw_overlay_tile(ax_mz, siim_cmp["img_rgb"], pmask, 1, None,
                           is_gt=False, gt_ref_mask=siim_cmp["gt"], crop_box=siim_cmp["crop_box"])
        b_axes.append(ax_mz)

    b_center = 0.5 * (b_axes[0].get_position().x0 + b_axes[-1].get_position().x1)
    fig.text(b_center, b_axes[0].get_position().y0 - 0.012, "(b)", ha="center", va="top",
             fontfamily="serif", fontsize=10.0, fontweight="normal")

    leg_handles = [
        patches.Patch(facecolor=st.OVERLAY_GT_COLOR, alpha=0.45, edgecolor=st.OVERLAY_GT_COLOR, lw=1.2, label="Binary GT (solid/dashed)"),
        patches.Patch(facecolor=st.OVERLAY_PRED_COLOR, alpha=0.45, edgecolor=st.OVERLAY_PRED_COLOR, lw=1.2, label="Binary Pred"),
        patches.Patch(facecolor=_HISTO_COLORS[0], alpha=0.45, edgecolor=_HISTO_COLORS[0], lw=1.2, label="Histology Ch.1"),
        patches.Patch(facecolor=_HISTO_COLORS[1], alpha=0.45, edgecolor=_HISTO_COLORS[1], lw=1.2, label="Histology Ch.2"),
        patches.Patch(facecolor=_HISTO_COLORS[2], alpha=0.45, edgecolor=_HISTO_COLORS[2], lw=1.2, label="Histology Ch.3"),
        patches.Patch(facecolor=_HISTO_COLORS[3], alpha=0.45, edgecolor=_HISTO_COLORS[3], lw=1.2, label="Histology Ch.4"),
    ]
    fig.legend(handles=leg_handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=6, frameon=True, facecolor=st.BG_WHITE, edgecolor="#CCCCCC",
               fontsize=7.2, columnspacing=0.9, handletextpad=0.35)

    return st.save_figure(fig, "fig9_qualitative_overlays")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
