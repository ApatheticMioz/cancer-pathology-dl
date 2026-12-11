"""Figure 2 — The Empty-Mask Metric Illusion & Gradient Restoration on SIIM-ACR.

Three-panel publication figure built strictly from ``results/final_registry.json``
and per-fold ``grad_log.jsonl``:
  - (a) Two-row analytical & empirical identity panel:
        Top: zoomed operating regime D_+ in [-2, 44]%, D_1 in [74, 82]% separating
             all 8 SIIM Block A/B runs with 95% CIs and zero label collisions.
        Bottom: full [0, 100]% theoretical iso-specificity curves (q_empty = 1.0,
                0.5, 0.0) of Equation (4) with the zoomed window highlighted.
  - (b) Cleveland horizontal dumbbell chart (D_+ -> D_1 with 95% CIs relative to
        the all-empty floor rho) paired with an aligned q_empty (%) column.
  - (c) Five-fold median +/- IQR shared-encoder gradient restoration across epochs:
        norm_cls / norm_seg ratio (top, log scale) and task cosine similarity (bottom).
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


def _select_siim_runs(registry: dict[str, Any]) -> list[tuple[str, str, dict[str, Any], str, str]]:
    """Return ordered list of (run_id, short_label, run_dict, color, marker) for SIIM."""
    specs = [
        ("Pixel BCE (VGG16)", ["siim_vgg16_joint", "siim_vgg16"],
         dict(dataset="siim", encoder="vgg16", task_mode="joint", seg_loss="default",
              grad_method="static", no_skip_connections=False, no_macenko=False),
         st.TAB10[3], "o"),
        ("Seg-Only (VGG16)", ["siim_vgg16_seg_only"],
         dict(dataset="siim", encoder="vgg16", task_mode="seg_only", seg_loss="default",
              grad_method="static", no_skip_connections=False, no_macenko=False),
         st.TAB10[5], "o"),
        ("Pixel BCE (MNV2)", ["siim_mobilenet_v2_joint", "siim_mobilenet_v2"],
         dict(dataset="siim", encoder="mobilenet_v2", task_mode="joint", seg_loss="default",
              grad_method="static", no_skip_connections=False, no_macenko=False),
         st.TAB10[3], "s"),
        ("Seg-Only (MNV2)", ["siim_mobilenet_v2_seg_only"],
         dict(dataset="siim", encoder="mobilenet_v2", task_mode="seg_only", seg_loss="default",
              grad_method="static", no_skip_connections=False, no_macenko=False),
         st.TAB10[5], "s"),
        ("BCE+Dice (VGG16)", ["siim_vgg16_bce_dice"],
         dict(dataset="siim", encoder="vgg16", seg_loss="bce_dice"),
         st.TAB10[0], "o"),
        ("Focal-Tversky (VGG16)", ["siim_vgg16_focal_tversky"],
         dict(dataset="siim", encoder="vgg16", seg_loss="focal_tversky"),
         st.TAB10[2], "o"),
        ("BCE+Dice (MNV2)", ["siim_mobilenet_v2_bce_dice"],
         dict(dataset="siim", encoder="mobilenet_v2", seg_loss="bce_dice"),
         st.TAB10[0], "s"),
        ("Focal-Tversky (MNV2)", ["siim_mobilenet_v2_focal_tversky"],
         dict(dataset="siim", encoder="mobilenet_v2", seg_loss="focal_tversky"),
         st.TAB10[2], "s"),
    ]
    out = []
    seen_ids: set[str] = set()
    for label, cands, crit, color, marker in specs:
        rid, rdict = st.resolve_run(registry, cands, **crit)
        if rid is not None and rdict is not None and rid not in seen_ids:
            seen_ids.add(rid)
            out.append((rid, label, rdict, color, marker))
    return out


def _err_bounds_pct(
    rdict: dict[str, Any],
    val_pct: float,
    ci_key: str,
    sd_key: str,
) -> tuple[float, float]:
    ci = st.scale_ci_pct(st.get_ci(rdict, ci_key))
    if ci is not None:
        return ci
    dis = st.run_disagg(rdict)
    sd = st.safe_float(dis.get(sd_key))
    if math.isfinite(sd):
        sd_pct = st.scale_pct(sd)
        return (max(0.0, val_pct - sd_pct), min(100.0, val_pct + sd_pct))
    return (val_pct, val_pct)


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 2 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    selected = _select_siim_runs(registry)

    # Three explicitly spaced GridSpecs so (b)'s y-tick labels have generous
    # clearance from (a)'s right spine at full 6.6-in LaTeX print width.
    fig = plt.figure(figsize=(10.8, 4.55))
    gs_a = gridspec.GridSpec(
        2, 1, figure=fig,
        left=0.062, right=0.315, top=0.83, bottom=0.16,
        hspace=0.22, height_ratios=[1.22, 0.92],
    )
    ax_a_zoom = fig.add_subplot(gs_a[0, 0])
    ax_a_full = fig.add_subplot(gs_a[1, 0])

    gs_b = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.445, right=0.715, top=0.83, bottom=0.16,
        wspace=0.06, width_ratios=[1.72, 0.88],
    )
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1], sharey=ax_b1)

    gs_c = gridspec.GridSpec(
        2, 1, figure=fig,
        left=0.785, right=0.985, top=0.83, bottom=0.16,
        hspace=0.15, height_ratios=[1.12, 1.0],
    )
    ax_c_top = fig.add_subplot(gs_c[0, 0])
    ax_c_bot = fig.add_subplot(gs_c[1, 0], sharex=ax_c_top)

    # ------------------------------------------------------------------
    # Panel (a): Zoomed operating band (top) + Full analytical curves (bottom)
    # ------------------------------------------------------------------
    st.box_axes(ax_a_zoom, x_grid=True, y_grid=True)
    st.box_axes(ax_a_full, x_grid=True, y_grid=True)

    rhos = [
        st.safe_float(st.run_disagg(rdict).get("empty_gt_frac"))
        for _, _, rdict, _, _ in selected
    ]
    rhos = [r for r in rhos if math.isfinite(r) and 0.0 < r < 1.0]
    rho = float(np.median(rhos)) if rhos else 0.777

    d_pos_grid = np.linspace(0.0, 100.0, 201)
    for q_val, ls, inline_lbl, y_adj in [
        (1.0, "-", r"$q_{\mathrm{empty}} = 1.0$", -5.0),
        (0.5, "--", r"$q_{\mathrm{empty}} = 0.5$", 4.5),
        (0.0, ":", r"$q_{\mathrm{empty}} = 0.0$", 4.5),
    ]:
        d1_curve = (rho * q_val) * 100.0 + (1.0 - rho) * d_pos_grid
        ax_a_full.plot(d_pos_grid, d1_curve, color=st.NULL_GRAY, linestyle=ls, linewidth=1.05, zorder=1)
        x_txt = 96.0 if q_val == 1.0 else (26.0 if q_val == 0.5 else 75.0)
        ha_txt = "right" if q_val != 0.5 else "center"
        y_txt = (rho * q_val) * 100.0 + (1.0 - rho) * x_txt + y_adj
        ax_a_full.text(x_txt, y_txt, inline_lbl, ha=ha_txt, va="center", fontsize=6.1, color="#4D4D4D",
                       bbox=dict(facecolor=st.BG_WHITE, edgecolor="none", pad=0.35), zorder=2)

    ax_a_full.axhline(rho * 100.0, color=st.REF_GRAY, linestyle="-.", linewidth=0.85, zorder=1)
    ax_a_full.text(97.0, rho * 100.0 - 3.5, rf"Floor $\rho={rho:.3f}$",
                   ha="right", va="top", fontsize=6.0, color="#666666",
                   bbox=dict(facecolor=st.BG_WHITE, edgecolor="none", pad=0.35), zorder=2)

    # Zoomed band references
    ax_a_zoom.plot(d_pos_grid, (rho * 1.0) * 100.0 + (1.0 - rho) * d_pos_grid,
                   color=st.NULL_GRAY, linestyle="-", linewidth=1.0, zorder=1)
    ax_a_zoom.axhline(rho * 100.0, color=st.REF_GRAY, linestyle="-.", linewidth=0.9, zorder=1)
    ax_a_zoom.text(0.0, 78.05, rf"Floor $\rho={rho:.3f}$", ha="left", va="bottom", fontsize=5.8, color="#666666")

    # Highlight zoomed region on full plot
    zoom_box = patches.Rectangle((-2.0, 74.0), 46.0, 8.2, fill=False,
                                 edgecolor="#555555", linestyle="--", linewidth=0.8, zorder=3)
    ax_a_full.add_patch(zoom_box)

    pts = []
    a_handles = []
    for rid, label, rdict, color, marker in selected:
        dis = st.run_disagg(rdict)
        d_pos = st.scale_pct(dis.get("dice_pos_only"))
        d_all1 = st.scale_pct(dis.get("dice_all_empty1"))
        if not (math.isfinite(d_pos) and math.isfinite(d_all1)):
            continue
        lo_y, hi_y = _err_bounds_pct(rdict, d_all1, "dice_all_empty1", "sd_dice_all_empty1")
        lo_x, hi_x = _err_bounds_pct(rdict, d_pos, "dice_fg", "sd_dice_pos_only")
        mfc_pt = st.BG_WHITE if marker == "s" else color
        st.plot_ci_errorbar(
            ax_a_zoom, d_pos, d_all1, lo_y, hi_y, xerr_bounds=(lo_x, hi_x),
            color=color, marker=marker, mfc=mfc_pt, markersize=4.8, elinewidth=0.85, capsize=2.0, zorder=4,
        )
        ax_a_full.scatter([d_pos], [d_all1], color=color, marker=marker, s=14,
                          facecolors=mfc_pt, edgecolors=color, linewidths=0.7, zorder=4)
        a_handles.append(Line2D([0], [0], color=color, marker=marker, mfc=mfc_pt, ls="none", markersize=4.6, label=label))
        pts.append((label, d_pos, d_all1, color))

    zoom_offsets = {
        "Pixel BCE (MNV2)": (0.8, 74.65, "left"),
        "Pixel BCE (VGG16)": (9.5, 75.35, "left"),
        "Seg-Only (MNV2)": (14.5, 81.10, "center"),
        "Seg-Only (VGG16)": (24.5, 81.65, "center"),
        "BCE+Dice (MNV2)": (25.5, 75.15, "center"),
        "Focal-Tversky (MNV2)": (36.0, 74.45, "center"),
        "BCE+Dice (VGG16)": (36.8, 81.35, "center"),
        "Focal-Tversky (VGG16)": (43.2, 79.75, "right"),
    }
    for lbl, px, py, col in pts:
        if lbl in zoom_offsets:
            tx, ty, ha_s = zoom_offsets[lbl]
            short = lbl.replace(" (MNV2)", " M").replace(" (VGG16)", " V")
            ax_a_zoom.annotate(
                short, xy=(px, py), xytext=(tx, ty),
                fontsize=5.7, color=col, ha=ha_s, va="center",
                arrowprops=dict(arrowstyle="-", color=col, lw=0.5, shrinkA=0, shrinkB=2.5),
                zorder=5,
            )

    ax_a_zoom.set_xlim(-2.5, 44.5)
    ax_a_zoom.set_ylim(73.7, 82.4)
    ax_a_zoom.set_xticks([0, 10, 20, 30, 40])
    ax_a_zoom.set_yticks([75, 78, 81])
    ax_a_zoom.set_ylabel(r"Zoomed $\overline{D}_1$ (%)", fontsize=8.0)
    ax_a_zoom.tick_params(labelsize=7.0)

    ax_a_full.set_xlim(-5.0, 102.0)
    ax_a_full.set_ylim(0.0, 106.0)
    ax_a_full.set_yticks([0, 25, 50, 75, 100])
    ax_a_full.set_ylabel(r"Full $\overline{D}_1$ (%)", fontsize=8.0)
    ax_a_full.set_xlabel(r"Positive-Case Dice $\overline{D}_{\mathrm{pos}}$ (%)", fontsize=8.2)
    ax_a_full.tick_params(labelsize=7.0)

    ax_a_zoom.legend(
        handles=a_handles, loc="lower center", bbox_to_anchor=(0.5, 1.03),
        ncol=2, frameon=False, fontsize=5.8, columnspacing=0.65, handletextpad=0.25,
    )

    # ------------------------------------------------------------------
    # Panel (b): Horizontal Cleveland Dumbbell (D_+ -> D_1) + q_empty
    # ------------------------------------------------------------------
    st.box_axes(ax_b1, x_grid=True, y_grid=False)
    st.box_axes(ax_b2, x_grid=True, y_grid=False)

    if selected:
        y_rows = np.arange(len(selected) - 1, -1, -1, dtype=float)
        ax_b1.axvline(rho * 100.0, color=st.REF_GRAY, linestyle="-.", linewidth=0.95, zorder=1)
        ax_b1.text(rho * 100.0 - 1.8, -0.45, rf"$\rho={rho*100:.1f}\%$",
                   ha="right", va="bottom", fontsize=6.1, color="#666666")

        for (_, label, rdict, _, _), yc in zip(selected, y_rows):
            dis = st.run_disagg(rdict)
            dp = st.scale_pct(dis.get("dice_pos_only"))
            d1 = st.scale_pct(dis.get("dice_all_empty1"))
            qe = st.scale_pct(dis.get("q_empty"))

            if math.isfinite(dp) and math.isfinite(d1):
                ax_b1.plot([dp, d1], [yc, yc], color="#B8B8B8", linewidth=2.1, zorder=2)
                lo_p, hi_p = _err_bounds_pct(rdict, dp, "dice_fg", "sd_dice_pos_only")
                lo_1, hi_1 = _err_bounds_pct(rdict, d1, "dice_all_empty1", "sd_dice_all_empty1")
                st.plot_ci_errorbar(ax_b1, dp, yc, xerr_bounds=(lo_p, hi_p),
                                    color=st.TAB10[3], marker="o", markersize=4.6, capsize=2.0, zorder=4)
                st.plot_ci_errorbar(ax_b1, d1, yc, xerr_bounds=(lo_1, hi_1),
                                    color=st.TAB10[0], marker="s", markersize=4.3, capsize=2.0, zorder=4)
                if dp < 15.0:
                    ax_b1.text(hi_p + 2.4, yc, f"{dp:.1f}", ha="left", va="center",
                               fontsize=6.3, color=st.TAB10[3],
                               bbox=dict(fc=st.BG_WHITE, ec="none", alpha=0.75, pad=0.1))
                else:
                    ax_b1.text(lo_p - 2.2, yc, f"{dp:.1f}", ha="right", va="center",
                               fontsize=6.3, color=st.TAB10[3])

            if math.isfinite(qe):
                lo_q, hi_q = _err_bounds_pct(rdict, qe, "q_empty", "sd_q_empty")
                st.plot_ci_errorbar(ax_b2, qe, yc, xerr_bounds=(lo_q, hi_q),
                                    color=st.TAB10[2], marker="D", markersize=4.0, capsize=2.0, zorder=4)
                ax_b2.text(lo_q - 1.3, yc, f"{qe:.1f}", ha="right", va="center",
                           fontsize=6.0, color=st.TAB10[2])

        for k in range(len(selected) - 1):
            if k in (1, 3, 5):
                ax_b1.axhline(k + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.8, zorder=1)
                ax_b2.axhline(k + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.8, zorder=1)

        ax_b1.set_yticks(y_rows)
        ax_b1.set_yticklabels([lbl for _, lbl, _, _, _ in selected], fontsize=6.9)
        ax_b1.set_xlim(-4.5, 92.0)
        ax_b1.set_ylim(-0.6, len(selected) - 0.35)
        ax_b1.set_xlabel("Dice (%)", fontsize=8.2)
        ax_b1.tick_params(axis="x", labelsize=7.0)

        ax_b2.set_xlim(77.0, 102.5)
        ax_b2.set_xticks([80, 90, 100])
        ax_b2.set_xlabel(r"$q_{\mathrm{empty}}$ (%)", fontsize=8.2)
        ax_b2.tick_params(axis="x", labelsize=7.0)
        plt.setp(ax_b2.get_yticklabels(), visible=False)

        b_handles = [
            Line2D([0], [0], color=st.TAB10[3], marker="o", ls="none", markersize=4.6, label=r"$\overline{D}_{\mathrm{pos}}$ (positive cases)"),
            Line2D([0], [0], color=st.TAB10[0], marker="s", ls="none", markersize=4.3, label=r"$\overline{D}_{1}$ (all, empty=1)"),
            Line2D([0], [0], color=st.TAB10[2], marker="D", ls="none", markersize=4.0, label=r"$q_{\mathrm{empty}}$"),
        ]
        ax_b1.legend(handles=b_handles, loc="lower left", bbox_to_anchor=(-0.06, 1.03),
                     ncol=3, frameon=False, fontsize=6.2, columnspacing=0.6, handletextpad=0.2)

    # ------------------------------------------------------------------
    # Panel (c): 5-fold Median +/- IQR Gradient Restoration
    # ------------------------------------------------------------------
    st.box_axes(ax_c_top, x_grid=True, y_grid=True)
    st.box_axes(ax_c_bot, x_grid=True, y_grid=True)

    joint_runs = [
        (rid, lbl, rdict, color, marker)
        for rid, lbl, rdict, color, marker in selected
        if st.run_cfg(rdict).get("task_mode", "joint") == "joint"
    ]

    max_nr = 1.0
    plotted = False
    for rid, lbl, rdict, color, marker in joint_runs:
        ls = "-" if "VGG16" in lbl else "--"
        eps, fstats = st.load_grad_trajectory_folds(rid)
        if eps.size == 0:
            eps, series = st.extract_grad_trajectory(rdict)
            if eps.size == 0:
                continue
            nr_m = series.get("norm_ratio", np.array([]))
            cs_m = series.get("mean_cos_sim", np.array([]))
            nr_lo = nr_hi = cs_lo = cs_hi = None
        else:
            nr_m, nr_lo, nr_hi = fstats["norm_ratio"]
            cs_m, cs_lo, cs_hi = fstats["mean_cos_sim"]

        plotted = True
        valid_nr = np.isfinite(nr_m) & (nr_m > 0)
        if valid_nr.any():
            max_nr = max(max_nr, float(np.nanmax(nr_hi[valid_nr] if nr_hi is not None else nr_m[valid_nr])))
            best_nr = st.safe_float(st.extract_grad_summary(rdict).get("norm_ratio"))
            suffix = f" ({best_nr:.1f}x)" if math.isfinite(best_nr) else ""
            ax_c_top.plot(eps[valid_nr], nr_m[valid_nr], color=color, linestyle=ls,
                          marker=marker, markersize=2.5, markevery=3, linewidth=1.35, label=lbl + suffix, zorder=3)
            if nr_lo is not None and nr_hi is not None:
                ax_c_top.fill_between(eps[valid_nr], np.maximum(0.5, nr_lo[valid_nr]), nr_hi[valid_nr],
                                      color=color, alpha=0.14, zorder=2)

        valid_cs = np.isfinite(cs_m)
        if valid_cs.any():
            ax_c_bot.plot(eps[valid_cs], cs_m[valid_cs], color=color, linestyle=ls,
                          marker=marker, markersize=2.5, markevery=3, linewidth=1.35, zorder=3)
            if cs_lo is not None and cs_hi is not None:
                ax_c_bot.fill_between(eps[valid_cs], cs_lo[valid_cs], cs_hi[valid_cs],
                                      color=color, alpha=0.14, zorder=2)

    if plotted:
        ax_c_top.set_yscale("log")
        ax_c_top.set_ylim(0.42, max(220.0, max_nr * 1.4))
        ax_c_top.axhline(1.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.85, zorder=1)
        ax_c_top.text(28.5, 0.54, "Parity (1:1)", fontsize=5.8, color="#444444", va="bottom", ha="right")
        ax_c_bot.axhline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.85, zorder=1)
        ax_c_top.legend(
            loc="lower center", bbox_to_anchor=(0.48, 1.03),
            ncol=2, frameon=False, fontsize=5.6, columnspacing=0.5, handlelength=1.25, handletextpad=0.25,
        )

    plt.setp(ax_c_top.get_xticklabels(), visible=False)
    ax_c_top.set_ylabel(r"$\|\mathbf{g}_{\mathrm{cls}}\| / \|\mathbf{g}_{\mathrm{seg}}\|$", fontsize=8.2)
    ax_c_bot.set_ylabel(r"$\cos(\mathbf{g}_{\mathrm{cls}}, \mathbf{g}_{\mathrm{seg}})$", fontsize=8.2)
    ax_c_bot.set_xlabel("Epoch", fontsize=8.2)
    ax_c_top.tick_params(axis="y", labelsize=7.0)
    ax_c_bot.tick_params(labelsize=7.0)

    fig.canvas.draw()
    b_center = 0.5 * (ax_b1.get_position().x0 + ax_b2.get_position().x1)
    for px, plbl in [
        (0.5 * (ax_a_full.get_position().x0 + ax_a_full.get_position().x1), "(a)"),
        (b_center, "(b)"),
        (0.5 * (ax_c_bot.get_position().x0 + ax_c_bot.get_position().x1), "(c)"),
    ]:
        fig.text(px, 0.02, plbl, ha="center", va="bottom", fontfamily="serif", fontsize=10.0, fontweight="normal")

    return st.save_figure(fig, "fig2_empty_mask_illusion")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
