"""Figure 2 — The Empty-Mask Metric Illusion & Gradient Restoration on SIIM-ACR.

Three-panel publication figure built strictly from ``results/final_registry.json``:
  - (a) Analytical identity D_bar_1 = rho * q_empty + (1 - rho) * D_bar_+ curves
        with empirical SIIM Block A (joint, seg_only) and Block B (bce_dice,
        focal_tversky) points overlaid.
  - (b) Grouped metric contrast: inflated dice_all_empty1 vs true dice_pos_only
        and q_empty (%) with 95% cluster-bootstrap CI / fold-SD error bars.
  - (c) Shared-encoder gradient restoration across epochs: norm_cls / norm_seg
        ratio (top, log scale) and task cosine similarity (bottom).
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


def _select_siim_runs(registry: dict[str, Any]) -> list[tuple[str, str, dict[str, Any], str, str]]:
    """Return ordered list of (run_id, short_label, run_dict, color, marker) for SIIM."""
    # Pure TAB10 by intervention; marker/linestyle encodes backbone (V16=circle, MNV2=square)
    specs = [
        ("Joint BCE (V16)", ["siim_vgg16_joint", "siim_vgg16"],
         dict(dataset="siim", encoder="vgg16", task_mode="joint", seg_loss="default",
              grad_method="static", no_skip_connections=False, no_macenko=False),
         st.TAB10[3], "o"),
        ("Seg-Only (V16)", ["siim_vgg16_seg_only"],
         dict(dataset="siim", encoder="vgg16", task_mode="seg_only", seg_loss="default",
              grad_method="static", no_skip_connections=False, no_macenko=False),
         st.TAB10[5], "o"),
        ("Joint BCE (MNV2)", ["siim_mobilenet_v2_joint", "siim_mobilenet_v2"],
         dict(dataset="siim", encoder="mobilenet_v2", task_mode="joint", seg_loss="default",
              grad_method="static", no_skip_connections=False, no_macenko=False),
         st.TAB10[3], "s"),
        ("Seg-Only (MNV2)", ["siim_mobilenet_v2_seg_only"],
         dict(dataset="siim", encoder="mobilenet_v2", task_mode="seg_only", seg_loss="default",
              grad_method="static", no_skip_connections=False, no_macenko=False),
         st.TAB10[5], "s"),
        ("BCE+Dice (V16)", ["siim_vgg16_bce_dice"],
         dict(dataset="siim", encoder="vgg16", seg_loss="bce_dice"),
         st.TAB10[0], "o"),
        ("Focal-Tv (V16)", ["siim_vgg16_focal_tversky"],
         dict(dataset="siim", encoder="vgg16", seg_loss="focal_tversky"),
         st.TAB10[2], "o"),
        ("BCE+Dice (MNV2)", ["siim_mobilenet_v2_bce_dice"],
         dict(dataset="siim", encoder="mobilenet_v2", seg_loss="bce_dice"),
         st.TAB10[0], "s"),
        ("Focal-Tv (MNV2)", ["siim_mobilenet_v2_focal_tversky"],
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

    fig = plt.figure(figsize=(st.FIG_WIDTH, 4.1))
    outer = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.06, right=0.985, top=0.82, bottom=0.24,
        wspace=0.28, width_ratios=[1.05, 1.32, 1.15],
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    inner_c = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 2], hspace=0.14, height_ratios=[1.15, 1.0],
    )
    ax_c_top = fig.add_subplot(inner_c[0, 0])
    ax_c_bot = fig.add_subplot(inner_c[1, 0], sharex=ax_c_top)

    # ------------------------------------------------------------------
    # Panel (a): Analytical identity curves + empirical SIIM runs
    # ------------------------------------------------------------------
    st.box_axes(ax_a, x_grid=True, y_grid=True)
    rhos = [
        st.safe_float(st.run_disagg(rdict).get("empty_gt_frac"))
        for _, _, rdict, _, _ in selected
    ]
    rhos = [r for r in rhos if math.isfinite(r) and 0.0 < r < 1.0]

    if rhos:
        rho = float(np.median(rhos))
        d_pos_grid = np.linspace(0.0, 100.0, 201)
        for q_val, ls, inline_lbl, y_adj in [
            (1.0, "-", r"$q_{\mathrm{empty}} = 1.0$", -4.5),
            (0.5, "--", r"$q_{\mathrm{empty}} = 0.5$", 3.5),
            (0.0, ":", r"$q_{\mathrm{empty}} = 0.0$", 3.5),
        ]:
            d1_curve = (rho * q_val) * 100.0 + (1.0 - rho) * d_pos_grid
            ax_a.plot(
                d_pos_grid, d1_curve,
                color=st.NULL_GRAY, linestyle=ls, linewidth=1.1, zorder=1,
            )
            y_at_96 = (rho * q_val) * 100.0 + (1.0 - rho) * 96.0 + y_adj
            ax_a.text(
                97.0, y_at_96, inline_lbl,
                ha="right", va="center", fontsize=6.8, color="#4D4D4D",
                bbox=dict(facecolor=st.BG_WHITE, edgecolor="none", pad=0.6),
                zorder=2,
            )

        ax_a.axhline(
            rho * 100.0, color=st.REF_GRAY, linestyle="-.", linewidth=0.9, zorder=1,
        )
        ax_a.text(
            97.0, rho * 100.0 - 4.0, rf"Floor $\rho = {rho:.3f}$",
            ha="right", va="top", fontsize=6.8, color="#666666",
            bbox=dict(facecolor=st.BG_WHITE, edgecolor="none", pad=0.6),
            zorder=2,
        )

        # Plot points cleanly + compact non-overlapping legend above Panel (a)
        a_handles = []
        pts = []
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
                ax_a, d_pos, d_all1, lo_y, hi_y,
                xerr_bounds=(lo_x, hi_x),
                color=color, marker=marker, mfc=mfc_pt, markersize=5.2, zorder=4,
            )
            a_handles.append(
                Line2D([0], [0], color=color, marker=marker, mfc=mfc_pt, ls="none", markersize=5.0, label=label)
            )
            pts.append((label, d_pos, d_all1, color))

        # Clean staggered callouts for the collapse vs recovery milestones
        callout_specs = {
            "Joint BCE (MNV2)": dict(xytext=(8, -14), textcoords="offset points", ha="left"),
            "Joint BCE (V16)": dict(xytext=(10, -22), textcoords="offset points", ha="left"),
            "BCE+Dice (V16)": dict(xytext=(24.0, 95.5), textcoords="data", ha="center"),
            "Focal-Tv (V16)": dict(xytext=(10, -11), textcoords="offset points", ha="left"),
        }
        for lbl, px, py, col in pts:
            if lbl in callout_specs:
                spec = callout_specs[lbl]
                ax_a.annotate(
                    lbl.replace(" (MNV2)", " MNV2").replace(" (V16)", " V16"),
                    xy=(px, py),
                    xytext=spec["xytext"],
                    textcoords=spec["textcoords"],
                    fontsize=6.3,
                    color=col,
                    ha=spec["ha"],
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=0, shrinkB=2),
                    zorder=5,
                )

        ax_a.legend(
            handles=a_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
            fontsize=6.3,
            columnspacing=0.8,
            handletextpad=0.3,
        )
    else:
        ax_a.text(
            0.5, 0.5, "Awaiting SIIM runs in\nfinal_registry.json",
            ha="center", va="center", transform=ax_a.transAxes,
            fontsize=8.2, color=st.NULL_GRAY,
        )

    ax_a.set_xlim(-5.0, 102.0)
    ax_a.set_ylim(0.0, 106.0)
    ax_a.set_xlabel(r"True Positive Dice $\overline{D}_+$ (%)")
    ax_a.set_ylabel(r"Reported Overall Dice $\overline{D}_1$ (%)")

    # ------------------------------------------------------------------
    # Panel (b): Grouped metric contrast (dice_all_empty1 vs dice_pos_only vs q_empty)
    # ------------------------------------------------------------------
    st.box_axes(ax_b, x_grid=False, y_grid=True)
    if selected:
        x_idx = np.arange(len(selected), dtype=float)
        width = 0.25
        metrics_spec = [
            ("dice_all_empty1", "dice_all_empty1", "sd_dice_all_empty1",
             r"$\overline{D}_1$ (all, empty=1)", st.TAB10[0], -width),
            ("dice_pos_only", "dice_fg", "sd_dice_pos_only",
             r"$\overline{D}_+$ (pos-only)", st.TAB10[3], 0.0),
            ("q_empty", "q_empty", "sd_q_empty",
             r"$q_{\mathrm{empty}}$ (empty spec.)", st.TAB10[2], width),
        ]
        for key, ci_k, sd_k, mlabel, mcolor, offset in metrics_spec:
            vals, err_lo, err_hi = [], [], []
            for _, _, rdict, _, _ in selected:
                v = st.scale_pct(st.run_disagg(rdict).get(key))
                vals.append(v if math.isfinite(v) else 0.0)
                if math.isfinite(v):
                    lo, hi = _err_bounds_pct(rdict, v, ci_k, sd_k)
                    err_lo.append(max(0.0, v - lo))
                    err_hi.append(max(0.0, hi - v))
                else:
                    err_lo.append(0.0)
                    err_hi.append(0.0)
            ax_b.bar(
                x_idx + offset, vals, width=width, color=mcolor,
                edgecolor=st.SPINE_BLACK, linewidth=0.5, label=mlabel, zorder=3,
            )
            ax_b.errorbar(
                x_idx + offset, vals, yerr=[err_lo, err_hi],
                fmt="none", ecolor=st.SPINE_BLACK, elinewidth=0.8, capsize=2.0, zorder=4,
            )
            if key == "dice_pos_only":
                for xi, (rid_i, _, _, _, _) in enumerate(selected):
                    v = vals[xi]
                    eh = err_hi[xi]
                    ax_b.text(
                        xi + offset, v + eh + 2.0, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=5.5, color=st.TAB10[3],
                        bbox=dict(boxstyle="square,pad=0.05", fc=st.BG_WHITE, ec="none", alpha=0.88),
                        zorder=5,
                    )

        for xi in range(len(selected) - 1):
            ax_b.axvline(xi + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.8, zorder=1)

        ax_b.set_xticks(x_idx)
        ax_b.set_xticklabels(
            [lbl for _, lbl, _, _, _ in selected],
            rotation=30, ha="right", fontsize=7.4,
        )
        ax_b.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            frameon=False,
            fontsize=6.8,
            columnspacing=0.9,
            handletextpad=0.35,
        )
    else:
        ax_b.text(
            0.5, 0.5, "Awaiting SIIM disaggregated metrics",
            ha="center", va="center", transform=ax_b.transAxes,
            fontsize=8.2, color=st.NULL_GRAY,
        )

    ax_b.set_ylim(0.0, 108.0)
    ax_b.set_ylabel("Score (%)")

    # ------------------------------------------------------------------
    # Panel (c): Shared-encoder gradient restoration across epochs
    # ------------------------------------------------------------------
    st.box_axes(ax_c_top, x_grid=True, y_grid=True)
    st.box_axes(ax_c_bot, x_grid=True, y_grid=True)

    joint_runs = [
        (rid, lbl, rdict, color, marker)
        for rid, lbl, rdict, color, marker in selected
        if st.run_cfg(rdict).get("task_mode", "joint") == "joint"
        and rdict.get("grad_log")
    ]

    plotted_traj = False
    max_nr = 1.0
    for rid, lbl, rdict, color, marker in joint_runs:
        epochs, series = st.extract_grad_trajectory(rdict)
        if epochs.size == 0:
            continue
        plotted_traj = True
        nr = series.get("norm_ratio", np.array([]))
        cs = series.get("mean_cos_sim", np.array([]))
        ls = "-" if "V16" in lbl else "--"

        valid_nr = np.isfinite(nr) & (nr > 0)
        if valid_nr.any():
            max_nr = max(max_nr, float(np.max(nr[valid_nr])))
            best_g = st.extract_grad_summary(rdict)
            best_nr = st.safe_float(best_g.get("norm_ratio"))
            suffix = f" ({best_nr:.1f}x)" if math.isfinite(best_nr) else ""
            ax_c_top.plot(
                epochs[valid_nr], nr[valid_nr],
                color=color, linestyle=ls, marker=marker, markersize=3.0,
                linewidth=1.3, label=lbl + suffix, zorder=3,
            )
        valid_cs = np.isfinite(cs)
        if valid_cs.any():
            ax_c_bot.plot(
                epochs[valid_cs], cs[valid_cs],
                color=color, linestyle=ls, marker=marker, markersize=3.0,
                linewidth=1.3, zorder=3,
            )

    if plotted_traj:
        ax_c_top.set_yscale("log")
        ax_c_top.set_ylim(0.5, max(200.0, max_nr * 1.6))
        ax_c_top.axhline(1.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.8, zorder=1)
        ax_c_bot.axhline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.8, zorder=1)
        ax_c_top.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
            fontsize=6.2,
            columnspacing=0.7,
            handlelength=1.5,
            handletextpad=0.35,
        )
    else:
        if joint_runs:
            xs_c = np.arange(len(joint_runs), dtype=float)
            ratios = []
            coss = []
            lbls_c = []
            for _, lbl, rdict, color, _ in joint_runs:
                gs = st.extract_grad_summary(rdict)
                nr_v = st.safe_float(gs.get("norm_ratio"))
                cs_v = st.safe_float(gs.get("mean_cos_sim"))
                ratios.append(nr_v if math.isfinite(nr_v) and nr_v > 0 else np.nan)
                coss.append(cs_v if math.isfinite(cs_v) else np.nan)
                lbls_c.append(lbl)
            if any(math.isfinite(r) and r > 0 for r in ratios):
                ax_c_top.bar(
                    xs_c,
                    [r if (math.isfinite(r) and r > 0) else 1.0 for r in ratios],
                    color=[c for *_, c, _ in joint_runs],
                    edgecolor=st.SPINE_BLACK, linewidth=0.6,
                )
                ax_c_top.set_yscale("log")
            ax_c_bot.bar(xs_c, np.nan_to_num(coss, nan=0.0), color=[c for *_, c, _ in joint_runs],
                         edgecolor=st.SPINE_BLACK, linewidth=0.6)
            ax_c_bot.set_xticks(xs_c)
            ax_c_bot.set_xticklabels(lbls_c, rotation=25, ha="right", fontsize=7.0)
        else:
            ax_c_top.text(
                0.5, 0.5, "Awaiting SIIM grad_log",
                ha="center", va="center", transform=ax_c_top.transAxes,
                fontsize=8.0, color=st.NULL_GRAY,
            )

    plt.setp(ax_c_top.get_xticklabels(), visible=False)
    ax_c_top.set_ylabel(r"$\|\mathbf{g}_{\mathrm{cls}}\| / \|\mathbf{g}_{\mathrm{seg}}\|$")
    ax_c_bot.set_ylabel(r"$\cos(\mathbf{g}_{\mathrm{cls}}, \mathbf{g}_{\mathrm{seg}})$")
    ax_c_bot.set_xlabel("Epoch" if plotted_traj else "SIIM Joint Configuration")

    # Align (a), (b), (c) at the exact same figure y baseline
    fig.canvas.draw()
    for ax_p, plbl in [(ax_a, "(a)"), (ax_b, "(b)"), (ax_c_bot, "(c)")]:
        pos = ax_p.get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1), 0.02, plbl,
            ha="center", va="bottom", fontfamily="serif", fontsize=10.0, fontweight="normal",
        )

    return st.save_figure(fig, "fig2_empty_mask_illusion")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
