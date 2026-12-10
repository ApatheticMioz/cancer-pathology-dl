"""Figure 3 — Block A Multi-Task Transfer Asymmetry & Fold-Level Foreground Stability.

Two-panel publication figure built from ``results/final_registry.json`` and
per-fold ``fold_metrics.json``:
  - (a) Two-row stacked paired MTL transfer Delta_MTL: top zoomed [-1.5, +4.0] pp
        for classification accuracy (joint - cls_only) and bottom [-22.5, +2.5] pp
        for disaggregated foreground Dice (joint - seg_only) with 95% CIs.
  - (b) Five-fold outer-test foreground Dice boxplots + beeswarm dots with
        paired fold-slope connectors (joint vs seg_only), exposing SIIM collapse.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from paper.figures_v2 import style_aiim as st
else:
    from . import style_aiim as st

_COHORTS = ["tcga", "panda", "siim", "pannuke"]
_ENCODERS = ["vgg16", "mobilenet_v2"]
_ENC_SHORT = {"vgg16": "VGG16", "mobilenet_v2": "MNV2"}


def _baseline_run(
    registry: dict[str, Any],
    dataset: str,
    encoder: str,
    task_mode: str,
) -> tuple[str | None, dict[str, Any] | None]:
    cands = [
        f"{dataset}_{encoder}_{task_mode}",
        f"{dataset}_{encoder}" if task_mode == "joint" else f"{dataset}_{encoder}_{task_mode}",
    ]
    return st.resolve_run(
        registry,
        cands,
        dataset=dataset,
        encoder=encoder,
        task_mode=task_mode,
        seg_loss="default",
        grad_method="static",
        no_skip_connections=False,
        no_macenko=(dataset != "siim"),
    )


def _paired_transfer_delta(
    registry: dict[str, Any],
    joint_id: str | None,
    joint_run: dict[str, Any] | None,
    single_id: str | None,
    single_run: dict[str, Any] | None,
    kind: str,
) -> tuple[float, float, float] | None:
    if joint_id is None or joint_run is None or single_id is None or single_run is None:
        return None

    p_single = st.get_paired_record(registry, single_id)
    if p_single and p_single.get("control") == joint_id:
        val = p_single.get("delta_acc" if kind == "acc" else "delta_dice_fg")
        ci = p_single.get("delta_acc_ci95" if kind == "acc" else "delta_dice_fg_ci95")
        if val is not None and math.isfinite(float(val)):
            d = -st.scale_delta_pct(val)
            if ci is not None:
                return (d, -st.scale_delta_pct(ci[1]), -st.scale_delta_pct(ci[0]))
            return (d, d, d)

    p_joint = st.get_paired_record(registry, joint_id)
    if p_joint and p_joint.get("control") == single_id:
        val = p_joint.get("delta_acc" if kind == "acc" else "delta_dice_fg")
        ci = p_joint.get("delta_acc_ci95" if kind == "acc" else "delta_dice_fg_ci95")
        if val is not None and math.isfinite(float(val)):
            d = st.scale_delta_pct(val)
            if ci is not None:
                return (d, st.scale_delta_pct(ci[0]), st.scale_delta_pct(ci[1]))
            return (d, d, d)

    return None


def _beeswarm_offsets(vals: list[float], tol: float = 1.6, step: float = 0.048) -> np.ndarray:
    """Deterministic horizontal offsets separating tied/clustered fold points."""
    arr = np.asarray(vals, dtype=float)
    offs = np.zeros(len(arr), dtype=float)
    order = np.argsort(arr)
    used: list[tuple[float, float]] = []
    for idx in order:
        v = arr[idx]
        chosen = 0.0
        for ring in range(0, 6):
            cands = [0.0] if ring == 0 else [-ring * step, ring * step]
            placed = False
            for cand in cands:
                if all(abs(v - uv) > tol or abs(cand - uc) > step * 0.8 for uv, uc in used):
                    chosen = cand
                    placed = True
                    break
            if placed:
                break
        offs[idx] = chosen
        used.append((v, chosen))
    return offs


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 3 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)

    fig = plt.figure(figsize=(10.2, 4.35))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.068, right=0.985, top=0.84, bottom=0.23,
        wspace=0.22, width_ratios=[1.0, 1.18],
    )
    inner_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 0], hspace=0.14, height_ratios=[0.95, 1.25],
    )
    ax_a1 = fig.add_subplot(inner_a[0, 0])
    ax_a2 = fig.add_subplot(inner_a[1, 0], sharex=ax_a1)
    ax_b = fig.add_subplot(outer[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Two-row stacked paired MTL Transfer (Acc top, D_fg bottom)
    # ------------------------------------------------------------------
    st.box_axes(ax_a1, x_grid=False, y_grid=True)
    st.box_axes(ax_a2, x_grid=False, y_grid=True)
    ax_a1.axhline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)
    ax_a2.axhline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)

    x_ticks, x_labels = [], []
    pos_idx = 0
    for c_idx, ds in enumerate(_COHORTS):
        if c_idx > 0:
            ax_a1.axvline(pos_idx - 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
            ax_a2.axvline(pos_idx - 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
        for enc in _ENCODERS:
            j_id, j_run = _baseline_run(registry, ds, enc, "joint")
            c_id, c_run = _baseline_run(registry, ds, enc, "cls_only")
            s_id, s_run = _baseline_run(registry, ds, enc, "seg_only")

            d_acc = _paired_transfer_delta(registry, j_id, j_run, c_id, c_run, "acc")
            d_seg = _paired_transfer_delta(registry, j_id, j_run, s_id, s_run, "dice_fg")
            mk = st.ENCODER_MARKERS[enc]

            if d_acc is not None:
                st.plot_ci_errorbar(
                    ax_a1, pos_idx, d_acc[0], d_acc[1], d_acc[2],
                    color=st.TAB10[0], marker=mk, markersize=5.0, capsize=2.5, zorder=4,
                )
            if d_seg is not None:
                st.plot_ci_errorbar(
                    ax_a2, pos_idx, d_seg[0], d_seg[1], d_seg[2],
                    color=st.TAB10[3], marker=mk, markersize=5.0, capsize=2.5, zorder=4,
                )

            x_ticks.append(pos_idx)
            x_labels.append(f"{st.DATASET_LABELS[ds]} ({_ENC_SHORT[enc]})")
            pos_idx += 1

    plt.setp(ax_a1.get_xticklabels(), visible=False)
    ax_a1.set_ylim(-1.2, 3.8)
    ax_a1.set_ylabel(r"$\Delta \mathrm{Acc}$ (pp)", fontsize=8.4)
    ax_a2.set_ylim(-22.5, 2.5)
    ax_a2.set_ylabel(r"$\Delta \overline{D}_{\mathrm{fg/pos}}$ (pp)", fontsize=8.4)
    ax_a2.set_xticks(x_ticks)
    ax_a2.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=7.5)
    ax_a2.set_xlim(-0.6, len(x_ticks) - 0.4)

    leg_handles = [
        Line2D([0], [0], color=st.TAB10[0], marker="o", ls="none", markersize=4.8,
               label=r"$\Delta$ Acc (joint $-$ cls_only)"),
        Line2D([0], [0], color=st.TAB10[3], marker="o", ls="none", markersize=4.8,
               label=r"$\Delta \overline{D}_{\mathrm{fg}}$ (joint $-$ seg_only)"),
        Line2D([0], [0], color=st.SPINE_BLACK, marker="o", ls="none", markersize=4.6, label="VGG16"),
        Line2D([0], [0], color=st.SPINE_BLACK, marker="s", ls="none", markersize=4.6, label="MobileNetV2"),
    ]
    ax_a1.legend(
        handles=leg_handles, loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, frameon=False, fontsize=7.2, columnspacing=0.9, handletextpad=0.3,
    )

    # ------------------------------------------------------------------
    # Panel (b): Fold-Level Foreground Dice Box + Beeswarm + Paired Slopes
    # ------------------------------------------------------------------
    st.box_axes(ax_b, x_grid=False, y_grid=True)
    bx_ticks, bx_labels = [], []

    cur_x = 0
    for c_idx, ds in enumerate(_COHORTS):
        if c_idx > 0:
            ax_b.axvline(cur_x - 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
        for enc in _ENCODERS:
            j_id, _ = _baseline_run(registry, ds, enc, "joint")
            s_id, _ = _baseline_run(registry, ds, enc, "seg_only")
            j_folds = st.load_fold_fg_dice(j_id) if j_id else []
            s_folds = st.load_fold_fg_dice(s_id) if s_id else []

            j_offs = _beeswarm_offsets(j_folds) if j_folds else np.array([])
            s_offs = _beeswarm_offsets(s_folds) if s_folds else np.array([])

            if j_folds and s_folds and len(j_folds) == len(s_folds):
                for jf, sf, jo, so in zip(j_folds, s_folds, j_offs, s_offs):
                    ax_b.plot([cur_x - 0.18 + jo, cur_x + 0.18 + so], [jf, sf],
                              color="#999999", linewidth=0.65, alpha=0.45, zorder=2)

            for vals, offs, off, col, mk in [
                (j_folds, j_offs, -0.18, st.TAB10[0], "o"),
                (s_folds, s_offs, +0.18, st.TAB10[2], "s"),
            ]:
                if not vals:
                    continue
                pos = cur_x + off
                ax_b.boxplot(
                    [vals], positions=[pos], widths=0.26, patch_artist=True, showfliers=False,
                    boxprops=dict(facecolor=st.BG_WHITE, edgecolor="#4D4D4D", linewidth=0.8),
                    medianprops=dict(color=col, linewidth=1.3),
                    whiskerprops=dict(color="#4D4D4D", linewidth=0.8),
                    capprops=dict(color="#4D4D4D", linewidth=0.8),
                    zorder=3,
                )
                ax_b.scatter(
                    np.full(len(vals), pos) + offs, vals,
                    color=col, marker=mk, s=19, alpha=0.9,
                    edgecolors=st.SPINE_BLACK, linewidths=0.35, zorder=4,
                )

            if ds == "siim" and j_folds:
                n_col = sum(1 for v in j_folds if v < 0.5)
                if n_col > 0:
                    top_y = max(j_folds) + 3.0
                    ax_b.text(cur_x - 0.18, top_y, f"{n_col}/5\n=0",
                              ha="center", va="bottom", fontsize=6.1, color=st.TAB10[3], linespacing=0.95)

            bx_ticks.append(cur_x)
            bx_labels.append(f"{st.DATASET_LABELS[ds]} ({_ENC_SHORT[enc]})")
            cur_x += 1

    ax_b.set_xticks(bx_ticks)
    ax_b.set_xticklabels(bx_labels, rotation=30, ha="right", fontsize=7.5)
    ax_b.set_xlim(-0.6, len(bx_ticks) - 0.4)
    ax_b.set_ylim(-4.0, 92.0)
    ax_b.set_ylabel(r"Outer-Fold Foreground Dice $\overline{D}_{\mathrm{fg/pos}}$ (%)")

    b_handles = [
        Line2D([0], [0], color=st.TAB10[0], marker="o", ls="none", markersize=5.0,
               markeredgecolor=st.SPINE_BLACK, markeredgewidth=0.4, label="joint (5 folds)"),
        Line2D([0], [0], color=st.TAB10[2], marker="s", ls="none", markersize=5.0,
               markeredgecolor=st.SPINE_BLACK, markeredgewidth=0.4, label="seg_only (5 folds)"),
        Line2D([0], [0], color="#999999", lw=0.8, label="Paired outer fold"),
    ]
    ax_b.legend(
        handles=b_handles, loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=3, frameon=False, fontsize=7.2, columnspacing=0.9, handletextpad=0.3,
    )

    fig.canvas.draw()
    for ax_p, plbl in [(ax_a2, "(a)"), (ax_b, "(b)")]:
        pos = ax_p.get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1), 0.02, plbl,
            ha="center", va="bottom", fontfamily="serif", fontsize=10.0, fontweight="normal",
        )

    return st.save_figure(fig, "fig3_mtl_transfer")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
