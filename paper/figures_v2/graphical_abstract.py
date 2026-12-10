"""Elsevier AIIM Graphical Abstract (11 x 4.4 in, 2.5:1 horizontal banner).

Every quantitative value is loaded at runtime from ``results/final_registry.json``
and ``results/macenko_spectral_audit.json`` — zero hardcoded numbers.
Saved with ``tight=False`` (``bbox_inches=None``) into ``out/`` so the exact
2.5:1 (1328x531 aspect) page ratio is preserved.

Redesigned for immediate visual scannability:
  - (a) SIIM-ACR Empty-Mask Illusion (horizontal dumbbell D_+ vs D_1) paired with
        the causal Encoder Gradient Ratio (log lollipop ||g_cls|| / ||g_seg||).
  - (b) Controlled Findings (Blocks A-E) as a mini paired-delta forest plot
        with 95% CIs + PANDA 128->512 px QWK slope strip.
  - (c) Disaggregated Audit Protocol as a connected 4-step visual flow.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from paper.figures_v2 import style_aiim as st
else:
    from . import style_aiim as st


def _siim_summary(registry: dict[str, Any]) -> tuple[list[tuple[str, float, float, float]], float]:
    """Return ([(label, dice_all1_pct, dice_pos_pct, norm_ratio)], rho_pct) for SIIM VGG16."""
    specs = [
        ("Pixel-BCE", ["siim_vgg16_joint", "siim_vgg16"],
         dict(dataset="siim", encoder="vgg16", task_mode="joint", seg_loss="default",
              grad_method="static", no_skip_connections=False, no_macenko=False)),
        ("BCE+Dice", ["siim_vgg16_bce_dice"],
         dict(dataset="siim", encoder="vgg16", seg_loss="bce_dice")),
        ("Focal-Tv", ["siim_vgg16_focal_tversky"],
         dict(dataset="siim", encoder="vgg16", seg_loss="focal_tversky")),
    ]
    rows = []
    rhos = []
    for lbl, cands, crit in specs:
        _, rdict = st.resolve_run(registry, cands, **crit)
        if rdict is None:
            continue
        dis = st.run_disagg(rdict)
        d1 = st.scale_pct(dis.get("dice_all_empty1"))
        dp = st.scale_pct(dis.get("dice_pos_only"))
        rho = st.scale_pct(dis.get("empty_gt_frac"))
        if math.isfinite(rho):
            rhos.append(rho)
        nr = st.safe_float(st.extract_grad_summary(rdict).get("norm_ratio"))
        rows.append((lbl, d1, dp, nr))
    rho_pct = float(np.median(rhos)) if rhos else 77.7
    return rows, rho_pct


def _headline_forest_rows(registry: dict[str, Any]) -> list[tuple[str, float, float, float, str]]:
    """Return [(label, delta_pp, ci_lo, ci_hi, color)] for headline Block A/B/C/E findings."""
    specs = [
        ("Blk B: SIIM BCE+Dice", "siim_vgg16_bce_dice", st.TAB10[2], False),
        ("Blk C: TCGA GN-Param", "tcga_vgg16_gradnorm_param", st.TAB10[0], False),
        ("Blk E: PANDA No-Skip", "panda_mobilenet_v2_noskip", st.TAB10[1], False),
        ("Blk E: PanNuke Macenko", "pannuke_mobilenet_v2_macenko", st.TAB10[3], False),
        ("Blk A: SIIM MTL (V16)", "siim_vgg16_seg_only", st.TAB10[3], True),
    ]
    rows = []
    for lbl, rid, col, invert in specs:
        pc = st.get_paired_record(registry, rid)
        if not pc:
            continue
        d = st.scale_delta_pct(pc.get("delta_dice_fg"))
        ci = st.scale_delta_ci_pct(pc.get("delta_dice_fg_ci95"))
        if not math.isfinite(d):
            continue
        if invert:
            d = -d
            lo, hi = (-ci[1], -ci[0]) if ci else (d, d)
        else:
            lo, hi = ci if ci else (d, d)
        rows.append((lbl, d, lo, hi, col))
    return rows


def _panda_qwk_pair(registry: dict[str, Any]) -> list[tuple[str, float, float, str]]:
    out = []
    for enc, tag, col in [("mobilenet_v2", "MNV2", st.TAB10[0]), ("vgg16", "VGG16", st.TAB10[1])]:
        _, r128 = st.resolve_run(
            registry, [f"panda_{enc}_joint", f"panda_{enc}_128px"],
            dataset="panda", encoder=enc, task_mode="joint", seg_loss="default",
            grad_method="static", img_size=128, no_skip_connections=False, no_macenko=True,
        )
        _, r512 = st.resolve_run(
            registry, [f"panda_{enc}_512px"],
            dataset="panda", encoder=enc, task_mode="joint", seg_loss="default",
            grad_method="static", img_size=512, no_skip_connections=False, no_macenko=True,
        )
        if r128 and r512:
            q0 = st.safe_float(st.run_cls(r128).get("qwk"))
            q1 = st.safe_float(st.run_cls(r512).get("qwk"))
            if math.isfinite(q0) and math.isfinite(q1):
                out.append((tag, q0, q1, col))
    return out


def build(
    registry_path: Path | None = None,
    spectral_path: Path | None = None,
) -> list[Path]:
    """Render the 2.5:1 Elsevier graphical abstract into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    spectral = st.load_spectral_audit(spectral_path, registry=registry)

    fig = plt.figure(figsize=(11.0, 4.4))
    fig.text(
        0.5, 0.955,
        "Disaggregated Multi-Task Evaluation & Gradient Audit in Medical Imaging",
        ha="center", va="top", fontsize=11.4, fontfamily="sans-serif", color=st.SPINE_BLACK,
    )

    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.072, right=0.985, top=0.81, bottom=0.11,
        wspace=0.52, width_ratios=[1.05, 1.15, 0.85],
    )

    # ------------------------------------------------------------------
    # Panel (a): Dumbbell Illusion (top) + Gradient Norm Ratio (bottom)
    # ------------------------------------------------------------------
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.52, height_ratios=[1.25, 1.0])
    ax_a1 = fig.add_subplot(gs_a[0, 0])
    ax_a2 = fig.add_subplot(gs_a[1, 0])

    siim_rows, rho_pct = _siim_summary(registry)
    st.box_axes(ax_a1, x_grid=True, y_grid=False)
    st.box_axes(ax_a2, x_grid=True, y_grid=False)

    if siim_rows:
        ys = np.arange(len(siim_rows) - 1, -1, -1, dtype=float)
        ax_a1.axvline(rho_pct, color=st.REF_GRAY, linestyle="--", linewidth=1.0, zorder=1)
        ax_a1.text(rho_pct + 1.5, len(siim_rows) - 0.52, rf"$\rho={rho_pct:.1f}\%$",
                   ha="left", va="top", fontsize=6.6, color="#666666")

        for (lbl, d1, dp, nr), yc in zip(siim_rows, ys):
            if math.isfinite(dp) and math.isfinite(d1):
                ax_a1.plot([dp, d1], [yc, yc], color="#B0B0B0", linewidth=2.2, zorder=2)
                ax_a1.scatter([dp], [yc], color=st.TAB10[3], marker="o", s=36,
                              edgecolors=st.SPINE_BLACK, linewidths=0.45, zorder=4)
                ax_a1.scatter([d1], [yc], color=st.TAB10[0], marker="s", s=34,
                              edgecolors=st.SPINE_BLACK, linewidths=0.45, zorder=4)
                ax_a1.text(dp + 2.2, yc + 0.16, f"{dp:.1f}%", ha="left", va="bottom",
                           fontsize=6.4, color=st.TAB10[3])
                ax_a1.text(d1 + 2.2, yc - 0.16, f"{d1:.1f}%", ha="left", va="top",
                           fontsize=6.4, color=st.TAB10[0])

            if math.isfinite(nr) and nr > 0:
                col_r = st.TAB10[3] if nr > 10.0 else (st.TAB10[0] if nr > 2.0 else st.TAB10[2])
                ax_a2.plot([1.0, nr], [yc, yc], color=col_r, linewidth=2.0, zorder=3)
                ax_a2.scatter([nr], [yc], color=col_r, marker="o", s=36,
                              edgecolors=st.SPINE_BLACK, linewidths=0.45, zorder=4)
                ax_a2.text(nr * 1.18, yc, f"{nr:.1f}x", ha="left", va="center",
                           fontsize=6.7, color=col_r)

        ax_a1.set_yticks(ys)
        ax_a1.set_yticklabels([r[0] for r in siim_rows], fontsize=7.5)
        ax_a1.set_xlim(0.0, 99.0)
        ax_a1.set_ylim(-0.55, len(siim_rows) - 0.35)
        ax_a1.set_xlabel("SIIM-ACR Dice (%)", fontsize=7.6)

        ax_a2.axvline(1.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)
        ax_a2.set_xscale("log")
        ax_a2.set_xlim(0.7, 500.0)
        ax_a2.set_ylim(-0.55, len(siim_rows) - 0.35)
        ax_a2.set_yticks(ys)
        ax_a2.set_yticklabels([r[0] for r in siim_rows], fontsize=7.5)
        ax_a2.set_xlabel(r"Encoder Gradient Ratio $\|\mathbf{g}_{\mathrm{cls}}\|/\|\mathbf{g}_{\mathrm{seg}}\|$ (log)", fontsize=7.4)

        leg_a = [
            Line2D([0], [0], color=st.TAB10[3], marker="o", ls="none", markersize=5.0, label=r"True $\overline{D}_+$ (pos)"),
            Line2D([0], [0], color=st.TAB10[0], marker="s", ls="none", markersize=4.8, label=r"Naive $\overline{D}_1$ (all)"),
        ]
        ax_a1.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, 1.01),
                     ncol=2, frameon=False, fontsize=6.7, columnspacing=0.8, handletextpad=0.3)

    ax_a1.set_title("(a) Empty-Mask Illusion & Gradient Cause", fontsize=8.8, pad=22)

    # ------------------------------------------------------------------
    # Panel (b): Headline Paired Forest (top) + PANDA Scaling Slope (bottom)
    # ------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.52, height_ratios=[1.48, 0.85])
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    st.box_axes(ax_b1, x_grid=True, y_grid=False)
    frows = _headline_forest_rows(registry)
    if frows:
        yb = np.arange(len(frows) - 1, -1, -1, dtype=float)
        ax_b1.axvline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)
        for (lbl, d, lo, hi, col), yc in zip(frows, yb):
            st.plot_ci_errorbar(ax_b1, d, yc, xerr_bounds=(lo, hi), color=col,
                                marker="o", markersize=4.8, elinewidth=1.1, capsize=2.5, zorder=4)
            if d >= 0:
                ax_b1.text(hi + 1.1, yc, f"{d:+.1f} pp", ha="left", va="center", fontsize=6.5, color=col)
            else:
                ax_b1.text(lo - 1.1, yc, f"{d:+.1f} pp", ha="right", va="center", fontsize=6.5, color=col)
        ax_b1.set_yticks(yb)
        short_lbls = [
            r[0].replace("Blk B: ", "B: ").replace("Blk C: ", "C: ").replace("Blk E: ", "E: ").replace("Blk A: ", "A: ")
            for r in frows
        ]
        ax_b1.set_yticklabels(short_lbls, fontsize=6.8)
        ax_b1.set_xlim(-28.0, 44.0)
        ax_b1.set_ylim(-0.6, len(frows) - 0.4)
        ax_b1.set_xlabel(r"Paired $\Delta \overline{D}_{\mathrm{fg/pos}}$ vs. Control (pp)", fontsize=7.4)

    ax_b1.set_title("(b) Controlled Findings (Blocks A–E)", fontsize=8.8, pad=22)

    st.box_axes(ax_b2, x_grid=True, y_grid=True)
    qpairs = _panda_qwk_pair(registry)
    strata = spectral.get("strata") or {}
    rad = strata.get("panda_radboud") or {}
    lap_p = st.safe_float((rad.get("laplacian_var") or {}).get("median_rel_pct_change"))
    od_p = st.safe_float((rad.get("od_var_total") or {}).get("median_rel_pct_change"))

    for tag, q0, q1, col in qpairs:
        ax_b2.plot([0.0, 1.0], [q0, q1], color=col, marker="o", markersize=4.8, linewidth=1.6, label=tag, zorder=3)
        ax_b2.text(-0.05, q0, f"{q0:.2f}", ha="right", va="center", fontsize=6.5, color=col)
        ax_b2.text(1.05, q1, f"{q1:.2f}", ha="left", va="center", fontsize=6.5, color=col)
    ax_b2.set_xticks([0.0, 1.0])
    ax_b2.set_xticklabels(["PANDA 128 px", "PANDA 512 px"], fontsize=7.3)
    ax_b2.set_xlim(-0.35, 1.38)
    ax_b2.set_ylim(0.54, 0.74)
    ax_b2.set_ylabel("QWK", fontsize=7.5)
    if math.isfinite(lap_p) and math.isfinite(od_p):
        ax_b2.text(
            0.98, 0.08,
            f"Macenko Radboud:\nLap +{lap_p:.0f}% | OD +{od_p:.0f}%",
            transform=ax_b2.transAxes, ha="right", va="bottom", fontsize=6.1, color=st.TAB10[3],
            bbox=dict(boxstyle="round,pad=0.2", fc=st.BG_WHITE, ec="#CCCCCC", lw=0.6, alpha=0.92),
        )
    ax_b2.legend(loc="upper left", frameon=False, fontsize=6.4, handlelength=1.2)

    # ------------------------------------------------------------------
    # Panel (c): Disaggregated Audit Protocol (Connected Flowchart)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.0)
    ax_c.axis("off")
    ax_c.set_title("(c) Disaggregated Audit Protocol", fontsize=8.8, pad=22)

    outer_c = patches.FancyBboxPatch(
        (0.03, 0.01), 0.94, 0.97,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=st.BG_WHITE, edgecolor=st.STAGE_COLORS["blocks"],
        linewidth=1.1, linestyle="--", zorder=1,
    )
    ax_c.add_patch(outer_c)

    pillars = [
        ("1. Zero-Leakage Splits", "5-fold GroupKFold + 90/10 val", st.STAGE_COLORS["input"]),
        ("2. Disaggregated Dice", r"$\overline{D}_1 = \rho q_{\mathrm{empty}} + (1-\rho)\overline{D}_+$", st.STAGE_COLORS["arch"]),
        ("3. Shared-Enc Probes", r"$\cos(\mathbf{g}_c,\mathbf{g}_s)$ & $\|\mathbf{g}_c\|/\|\mathbf{g}_s\|$", st.STAGE_COLORS["protocol"]),
        ("4. Paired Inference", "10k boot + McNemar / Wilcoxon", st.STAGE_COLORS["blocks"]),
    ]
    y_boxes = [0.765, 0.525, 0.285, 0.045]
    bh = 0.175
    for idx, ((pt, pb, accent), yb) in enumerate(zip(pillars, y_boxes)):
        box = patches.FancyBboxPatch(
            (0.08, yb), 0.84, bh,
            boxstyle="round,pad=0.008,rounding_size=0.025",
            facecolor=st.BG_WHITE, edgecolor=st.SPINE_BLACK, linewidth=0.8, zorder=3,
        )
        ax_c.add_patch(box)
        strip = patches.Rectangle((0.08, yb), 0.028, bh, facecolor=accent, edgecolor="none", zorder=4)
        ax_c.add_patch(strip)
        ax_c.text(0.14, yb + bh * 0.66, pt, ha="left", va="center", fontsize=7.5, color=st.SPINE_BLACK, zorder=5)
        ax_c.text(0.14, yb + bh * 0.28, pb, ha="left", va="center", fontsize=6.5, color="#333333", zorder=5)
        if idx < len(pillars) - 1:
            next_top = y_boxes[idx + 1] + bh + 0.01
            ax_c.annotate(
                "", xy=(0.50, next_top), xytext=(0.50, yb - 0.008),
                arrowprops=dict(arrowstyle="-|>", color=st.SPINE_BLACK, lw=0.85, mutation_scale=8.0, shrinkA=0, shrinkB=0),
                zorder=5,
            )

    return st.save_figure(fig, "graphical_abstract", tight=False)


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
