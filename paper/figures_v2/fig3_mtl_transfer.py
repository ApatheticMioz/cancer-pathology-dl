"""Figure 3 — Block A Multi-Task Transfer Asymmetry & Fold-Level Foreground Stability.

Two-panel publication figure built from ``results/final_registry.json`` and
per-fold ``fold_metrics.json``:
  - (a) Paired MTL transfer Delta_MTL = (joint - cls_only) for accuracy (pp) and
        (joint - seg_only) for disaggregated foreground/positive Dice (pp) across
        all 4 cohorts x 2 encoders with 95% cluster-bootstrap CIs.
  - (b) Five-fold outer-test foreground Dice boxplots with overlaid fold dots
        (matching Phitidis et al. Fig. 2 style) comparing joint vs. seg_only
        across all four cohorts, exposing SIIM-ACR fold-level collapse.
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
    """Compute (delta_pp, ci_lo_pp, ci_hi_pp) for (joint - single)."""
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


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 3 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)

    fig = plt.figure(figsize=(st.FIG_WIDTH, 4.1))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.065, right=0.985, top=0.84, bottom=0.24,
        wspace=0.22, width_ratios=[1.0, 1.15],
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Paired MTL Transfer Delta_MTL across 4 cohorts x 2 encoders
    # ------------------------------------------------------------------
    st.box_axes(ax_a, x_grid=False, y_grid=True)
    ax_a.axhline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)

    x_ticks, x_labels = [], []
    pos_idx = 0
    for c_idx, ds in enumerate(_COHORTS):
        if c_idx > 0:
            ax_a.axvline(pos_idx - 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
        for enc in _ENCODERS:
            j_id, j_run = _baseline_run(registry, ds, enc, "joint")
            c_id, c_run = _baseline_run(registry, ds, enc, "cls_only")
            s_id, s_run = _baseline_run(registry, ds, enc, "seg_only")

            d_acc = _paired_transfer_delta(registry, j_id, j_run, c_id, c_run, "acc")
            d_seg = _paired_transfer_delta(registry, j_id, j_run, s_id, s_run, "dice_fg")
            mk = st.ENCODER_MARKERS[enc]

            if d_acc is not None:
                st.plot_ci_errorbar(
                    ax_a, pos_idx - 0.16, d_acc[0], d_acc[1], d_acc[2],
                    color=st.TAB10[0], marker=mk, markersize=5.2, zorder=4,
                )
            if d_seg is not None:
                st.plot_ci_errorbar(
                    ax_a, pos_idx + 0.16, d_seg[0], d_seg[1], d_seg[2],
                    color=st.TAB10[3], marker=mk, markersize=5.2, zorder=4,
                )

            x_ticks.append(pos_idx)
            x_labels.append(f"{st.DATASET_LABELS[ds]} ({_ENC_SHORT[enc]})")
            pos_idx += 1

    ax_a.set_xticks(x_ticks)
    ax_a.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=7.6)
    ax_a.set_xlim(-0.6, len(x_ticks) - 0.4)
    ax_a.set_ylabel(r"Paired MTL Transfer $\Delta_{\mathrm{MTL}}$ (pp)")

    leg_handles = [
        Line2D([0], [0], color=st.TAB10[0], marker="o", ls="none", markersize=5.0,
               label=r"$\Delta$ Acc (joint $-$ cls_only)"),
        Line2D([0], [0], color=st.TAB10[3], marker="o", ls="none", markersize=5.0,
               label=r"$\Delta \overline{D}_{\mathrm{fg}}$ (joint $-$ seg_only)"),
        Line2D([0], [0], color=st.SPINE_BLACK, marker="o", ls="none", markersize=4.8,
               label="VGG16"),
        Line2D([0], [0], color=st.SPINE_BLACK, marker="s", ls="none", markersize=4.8,
               label="MobileNetV2"),
    ]
    ax_a.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.4,
        columnspacing=0.9,
        handletextpad=0.35,
    )

    # ------------------------------------------------------------------
    # Panel (b): Fold-Level Foreground Dice Distributions (Joint vs Seg-Only)
    # ------------------------------------------------------------------
    st.box_axes(ax_b, x_grid=False, y_grid=True)
    bx_ticks, bx_labels = [], []
    rng = np.random.default_rng(42)

    cur_x = 0
    for c_idx, ds in enumerate(_COHORTS):
        if c_idx > 0:
            ax_b.axvline(cur_x - 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
        for enc in _ENCODERS:
            j_id, _ = _baseline_run(registry, ds, enc, "joint")
            s_id, _ = _baseline_run(registry, ds, enc, "seg_only")
            j_folds = st.load_fold_fg_dice(j_id) if j_id else []
            s_folds = st.load_fold_fg_dice(s_id) if s_id else []

            for vals, off, col, mk in [
                (j_folds, -0.17, st.TAB10[0], "o"),
                (s_folds, +0.17, st.TAB10[2], "s"),
            ]:
                if not vals:
                    continue
                pos = cur_x + off
                ax_b.boxplot(
                    [vals],
                    positions=[pos],
                    widths=0.26,
                    patch_artist=True,
                    showfliers=False,
                    boxprops=dict(facecolor=st.BG_WHITE, edgecolor="#4D4D4D", linewidth=0.8),
                    medianprops=dict(color=col, linewidth=1.3),
                    whiskerprops=dict(color="#4D4D4D", linewidth=0.8),
                    capprops=dict(color="#4D4D4D", linewidth=0.8),
                    zorder=2,
                )
                jit = rng.uniform(-0.055, 0.055, size=len(vals))
                ax_b.scatter(
                    np.full(len(vals), pos) + jit,
                    vals,
                    color=col,
                    marker=mk,
                    s=18,
                    alpha=0.85,
                    edgecolors=st.SPINE_BLACK,
                    linewidths=0.35,
                    zorder=4,
                )

            bx_ticks.append(cur_x)
            bx_labels.append(f"{st.DATASET_LABELS[ds]} ({_ENC_SHORT[enc]})")
            cur_x += 1

    ax_b.set_xticks(bx_ticks)
    ax_b.set_xticklabels(bx_labels, rotation=30, ha="right", fontsize=7.6)
    ax_b.set_xlim(-0.6, len(bx_ticks) - 0.4)
    ax_b.set_ylim(-3.0, 92.0)
    ax_b.set_ylabel(r"Outer-Fold Foreground Dice $\overline{D}_{\mathrm{fg/pos}}$ (%)")

    b_handles = [
        Line2D([0], [0], color=st.TAB10[0], marker="o", ls="none", markersize=5.0,
               markeredgecolor=st.SPINE_BLACK, markeredgewidth=0.4, label=r"\texttt{joint} (5 folds)"),
        Line2D([0], [0], color=st.TAB10[2], marker="s", ls="none", markersize=5.0,
               markeredgecolor=st.SPINE_BLACK, markeredgewidth=0.4, label=r"\texttt{seg\_only} (5 folds)"),
    ]
    # Use clean plain-text labels to avoid mathtext parser issues when usetex=False
    b_handles[0].set_label("joint (5 folds)")
    b_handles[1].set_label("seg_only (5 folds)")
    ax_b.legend(
        handles=b_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.2,
        handletextpad=0.35,
    )

    fig.canvas.draw()
    for ax_p, plbl in [(ax_a, "(a)"), (ax_b, "(b)")]:
        pos = ax_p.get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1), 0.02, plbl,
            ha="center", va="bottom", fontfamily="serif", fontsize=10.0, fontweight="normal",
        )

    return st.save_figure(fig, "fig3_mtl_transfer")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
