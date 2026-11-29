"""Figure 7 — Block E Targeted Ablations: Forest Plot & Loss-Ratio Sensitivity (replaces Table 8A).

Two-panel publication figure built strictly from ``results/final_registry.json``:
  - (a) Paired forest plot of Delta (95% cluster-bootstrap CI) across all 7 Block E
        ablations (Macenko, No-Skip, Loss Ratios), contrasting disaggregated
        Delta D_fg against naive Delta D_1 alongside an aligned boxed numeric strip.
  - (b) Static loss-ratio sweep (10:1, 5:1, 1:1, 1:10) on PANDA VGG16 showing
        Accuracy, present-foreground Dice, and QWK x 100 peaking at 5:1.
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

_BLOCK_E_ORDER = [
    ("Macenko", "panda_mobilenet_v2_macenko", "Macenko (PANDA, MNV2)"),
    ("Macenko", "pannuke_mobilenet_v2_macenko", "Macenko (PanNuke, MNV2)"),
    ("Skip", "tcga_mobilenet_v2_noskip", "No-Skip (TCGA, MNV2)"),
    ("Skip", "panda_mobilenet_v2_noskip", "No-Skip (PANDA, MNV2)"),
    ("Ratio", "panda_vgg16_lambda_10_1", r"Ratio $\lambda=10:1$ (PANDA, V16)"),
    ("Ratio", "panda_vgg16_lambda_1_1", r"Ratio $\lambda=1:1$ (PANDA, V16)"),
    ("Ratio", "panda_vgg16_lambda_1_10", r"Ratio $\lambda=1:10$ (PANDA, V16)"),
]


def _select_block_e_rows(registry: dict[str, Any]) -> list[tuple[str, str, str, dict[str, Any], dict[str, Any] | None]]:
    runs = st.get_runs(registry)
    out = []
    for grp, rid, lbl in _BLOCK_E_ORDER:
        if rid in runs:
            out.append((grp, rid, lbl, runs[rid], st.get_paired_record(registry, rid)))
    return out


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 7 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    runs = st.get_runs(registry)
    rows = _select_block_e_rows(registry)

    fig = plt.figure(figsize=(st.FIG_WIDTH, 4.0))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.195, right=0.985, top=0.83, bottom=0.21,
        wspace=0.26, width_ratios=[1.62, 0.88],
    )
    inner_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.03, width_ratios=[1.15, 0.85])
    ax_a = fig.add_subplot(inner_a[0, 0])
    ax_a_tbl = fig.add_subplot(inner_a[0, 1])
    ax_b = fig.add_subplot(outer[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Forest Plot + Boxed Aligned Numeric Strip
    # ------------------------------------------------------------------
    st.box_axes(ax_a, x_grid=True, y_grid=False)
    ax_a.axvline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)
    st.box_axes(ax_a_tbl, x_grid=False, y_grid=False, edgecolor="#CCCCCC", lw=0.7)
    ax_a_tbl.set_xticks([])
    ax_a_tbl.set_yticks([])

    n_rows = len(rows)
    y_centers = np.array([n_rows - 1 - i for i in range(n_rows)], dtype=float)
    all_x_vals = [0.0]

    hdr_y = n_rows - 0.15
    col_xs = [0.15, 0.43, 0.70, 0.90]
    for cx, htxt, hcol in [
        (col_xs[0], r"$\Delta \overline{D}_{\mathrm{fg}}$", st.TAB10[3]),
        (col_xs[1], r"$\Delta \overline{D}_1$", st.TAB10[0]),
        (col_xs[2], r"$\Delta$Acc", st.SPINE_BLACK),
        (col_xs[3], "Comp.", "#555555"),
    ]:
        ax_a_tbl.text(cx, hdr_y, htxt, ha="center", va="center", fontsize=7.4, color=hcol)
    ax_a_tbl.axhline(n_rows - 0.45, color="#CCCCCC", linewidth=0.7, zorder=1)

    prev_grp = None
    for (grp, rid, lbl, rdict, paired), yc in zip(rows, y_centers):
        if prev_grp is not None and grp != prev_grp:
            ax_a.axhline(yc + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
            ax_a_tbl.axhline(yc + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
        prev_grp = grp
        if paired is None:
            continue

        dfg = st.scale_delta_pct(paired.get("delta_dice_fg"))
        dfg_ci = st.scale_delta_ci_pct(paired.get("delta_dice_fg_ci95"))
        p_fg = st.safe_float(paired.get("wilcoxon_p_fg"))
        lo_fg, hi_fg = dfg_ci if dfg_ci else (dfg, dfg)
        all_x_vals.extend([lo_fg, hi_fg])
        st.plot_ci_errorbar(ax_a, dfg, yc + 0.15, xerr_bounds=(lo_fg, hi_fg),
                            color=st.TAB10[3], marker="o", markersize=5.0, zorder=4)
        sig = "*" if (math.isfinite(p_fg) and p_fg < 0.05) else ""
        ax_a_tbl.text(col_xs[0], yc, f"{dfg:+.1f}{sig}", ha="center", va="center",
                      fontsize=7.2, color=st.TAB10[3])

        d1 = st.scale_delta_pct(paired.get("delta_dice_all_empty1"))
        d1_ci = st.scale_delta_ci_pct(paired.get("delta_dice_all_empty1_ci95"))
        p_1 = st.safe_float(paired.get("wilcoxon_p_all1"))
        lo_1, hi_1 = d1_ci if d1_ci else (d1, d1)
        all_x_vals.extend([lo_1, hi_1])
        st.plot_ci_errorbar(ax_a, d1, yc - 0.15, xerr_bounds=(lo_1, hi_1),
                            color=st.TAB10[0], marker="s", markersize=4.6, mfc=st.BG_WHITE, zorder=4)
        sig1 = "*" if (math.isfinite(p_1) and p_1 < 0.05) else ""
        ax_a_tbl.text(col_xs[1], yc, f"{d1:+.1f}{sig1}", ha="center", va="center",
                      fontsize=7.2, color=st.TAB10[0])

        dacc = st.scale_delta_pct(paired.get("delta_acc"))
        p_mc = st.safe_float(paired.get("mcnemar_midp"))
        asig = "*" if (math.isfinite(p_mc) and p_mc < 0.05) else ""
        ax_a_tbl.text(col_xs[2], yc, f"{dacc:+.1f}{asig}", ha="center", va="center",
                      fontsize=7.2, color=st.SPINE_BLACK)

        comp_txt = f"{abs(dfg / d1):.1f}x" if (abs(dfg) > 1.0 and abs(d1) > 0.1) else "---"
        ax_a_tbl.text(col_xs[3], yc, comp_txt, ha="center", va="center", fontsize=6.9, color="#555555")

    ax_a.set_xlim(min(all_x_vals) - 2.0, max(2.2, max(all_x_vals) + 1.8))
    ax_a.set_ylim(-0.6, n_rows + 0.18)
    ax_a_tbl.set_xlim(0.0, 1.0)
    ax_a_tbl.set_ylim(-0.6, n_rows + 0.18)
    ax_a.set_yticks(y_centers)
    ax_a.set_yticklabels([r[2] for r in rows], fontsize=7.6)
    ax_a.set_xlabel(r"Paired Delta vs. Control $\Delta$ (pp)")

    handles = [
        Line2D([0], [0], color=st.TAB10[3], marker="o", ls="none", markersize=5.0,
               label=r"Disagg. $\Delta \overline{D}_{\mathrm{fg}}$ (95% CI)"),
        Line2D([0], [0], color=st.TAB10[0], marker="s", mfc=st.BG_WHITE, ls="none",
               markersize=4.8, label=r"Naive $\Delta \overline{D}_1$ (empty=1)"),
    ]
    ax_a.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, frameon=False, fontsize=7.4, columnspacing=1.0, handletextpad=0.35)

    # ------------------------------------------------------------------
    # Panel (b): Static Loss-Ratio Sweep on PANDA VGG16
    # ------------------------------------------------------------------
    st.box_axes(ax_b, x_grid=True, y_grid=True)
    ratio_specs = [
        ("panda_vgg16_lambda_10_1", "10:1"),
        ("panda_vgg16_joint", "5:1\n(Ctrl)"),
        ("panda_vgg16_lambda_1_1", "1:1"),
        ("panda_vgg16_lambda_1_10", "1:10"),
    ]
    xs_r = np.arange(len(ratio_specs), dtype=float)
    accs, acc_lo, acc_hi = [], [], []
    dfgs, dfg_lo, dfg_hi = [], [], []
    qwks = []
    for rid, _ in ratio_specs:
        rdict = runs[rid]
        accs.append(st.scale_pct(st.run_cls(rdict).get("accuracy")))
        aci = st.scale_ci_pct(st.get_ci(rdict, "acc"))
        acc_lo.append(aci[0]); acc_hi.append(aci[1])
        dfgs.append(st.scale_pct(st.run_disagg(rdict).get("dice_fg_present")))
        dci = st.scale_ci_pct(st.get_ci(rdict, "dice_fg"))
        dfg_lo.append(dci[0]); dfg_hi.append(dci[1])
        qwks.append(st.scale_pct(st.run_cls(rdict).get("qwk")))

    st.plot_ci_errorbar(ax_b, xs_r - 0.05, accs, acc_lo, acc_hi, color=st.TAB10[0],
                        marker="o", markersize=5.0, linestyle="-", label="Accuracy (%)")
    st.plot_ci_errorbar(ax_b, xs_r + 0.05, dfgs, dfg_lo, dfg_hi, color=st.TAB10[3],
                        marker="s", markersize=4.8, linestyle="-", label=r"$\overline{D}_{\mathrm{fg}}$ (%)")
    ax_b.plot(xs_r, qwks, color=st.TAB10[2], marker="^", markersize=5.0,
              linestyle="--", linewidth=1.3, label=r"QWK ($\times 100$)", zorder=4)

    ax_b.set_xticks(xs_r)
    ax_b.set_xticklabels([s[1] for s in ratio_specs], fontsize=7.6)
    ax_b.set_xlim(-0.4, len(ratio_specs) - 0.6)
    ax_b.set_ylim(41.0, 64.0)
    ax_b.set_xlabel(r"Static Ratio $\lambda_{\mathrm{seg}} : \lambda_{\mathrm{cls}}$ (PANDA VGG16)")
    ax_b.set_ylabel("Outer-Test Score (% / QWK x 100)")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                frameon=False, fontsize=7.0, columnspacing=0.8, handletextpad=0.3)

    fig.canvas.draw()
    a_center = 0.5 * (ax_a.get_position().x0 + ax_a_tbl.get_position().x1)
    fig.text(a_center, 0.02, "(a)", ha="center", va="bottom", fontfamily="serif", fontsize=10.0)
    b_center = 0.5 * (ax_b.get_position().x0 + ax_b.get_position().x1)
    fig.text(b_center, 0.02, "(b)", ha="center", va="bottom", fontfamily="serif", fontsize=10.0)

    return st.save_figure(fig, "fig7_ablations_forest")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
