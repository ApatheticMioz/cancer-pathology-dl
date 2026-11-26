"""Figure 5 — Block E Matched Ablations & Macenko Spectral Distortion Audit.

Two-panel publication figure built strictly from ``results/final_registry.json``
and ``results/macenko_spectral_audit.json``:
  - (a) Paired forest plot of Delta (95% cluster-bootstrap CI) strictly for the
        7 Block E ablation runs (Macenko, No-Skip, Loss Ratios), contrasting
        disaggregated Delta D_fg (pp) against naive Delta D_1 (pp) with an
        aligned right-side table strip so zero numeric labels collide near x=0.
  - (b) Macenko spectral audit: median relative % change (plus Cohen's d_z)
        in Laplacian variance and Total OD variance across PANDA Karolinska,
        PANDA Radboud, and PanNuke.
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
    ("Ratio", "panda_vgg16_lambda_1_1", r"Ratio $\lambda=1:1$ (PANDA, V16)"),
    ("Ratio", "panda_vgg16_lambda_10_1", r"Ratio $\lambda=10:1$ (PANDA, V16)"),
    ("Ratio", "panda_vgg16_lambda_1_10", r"Ratio $\lambda=1:10$ (PANDA, V16)"),
]


def _select_block_e_rows(
    registry: dict[str, Any],
) -> list[tuple[str, str, str, dict[str, Any], dict[str, Any] | None]]:
    """Select strictly the 7 Block E ablation runs in display order."""
    runs = st.get_runs(registry)
    out: list[tuple[str, str, str, dict[str, Any], dict[str, Any] | None]] = []
    seen: set[str] = set()

    for grp, target_rid, lbl in _BLOCK_E_ORDER:
        rid = target_rid if target_rid in runs else None
        if rid is None:
            # Config-based fallback strictly matching the 7 Block E arms
            for cand_id, cand_r in sorted(runs.items()):
                if cand_id in seen:
                    continue
                cfg = st.run_cfg(cand_r)
                if grp == "Macenko" and cand_id.endswith("_macenko") and not bool(cfg.get("no_macenko", True)):
                    rid = cand_id
                    break
                if grp == "Skip" and bool(cfg.get("no_skip_connections", False)):
                    rid = cand_id
                    break
                if grp == "Ratio" and "_lambda_" in cand_id:
                    rid = cand_id
                    break
        if rid is None:
            continue
        seen.add(rid)
        rdict = runs[rid]
        paired = st.get_paired_record(registry, rid)
        out.append((grp, rid, lbl, rdict, paired))
    return out


def build(
    registry_path: Path | None = None,
    spectral_path: Path | None = None,
) -> list[Path]:
    """Render Figure 5 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    spectral = st.load_spectral_audit(spectral_path, registry=registry)
    rows = _select_block_e_rows(registry)

    fig = plt.figure(figsize=(12.4, 4.8))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.165, right=0.985, top=0.86, bottom=0.19,
        wspace=0.25, width_ratios=[1.55, 0.95],
    )
    inner_a = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0, 0], wspace=0.03, width_ratios=[1.25, 0.72],
    )
    ax_a = fig.add_subplot(inner_a[0, 0])
    ax_a_tbl = fig.add_subplot(inner_a[0, 1])
    ax_b = fig.add_subplot(outer[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Forest Plot of Paired Deltas + Aligned Table Strip
    # ------------------------------------------------------------------
    st.box_axes(ax_a, x_grid=True, y_grid=False)
    ax_a.axvline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)
    ax_a_tbl.axis("off")

    if rows:
        n_rows = len(rows)
        y_centers = np.array([n_rows - 1 - i for i in range(n_rows)], dtype=float)
        all_x_vals = [0.0]

        # Column headers in right-side table strip
        hdr_y = n_rows - 0.15
        col_xs = [0.16, 0.50, 0.84]
        for cx, htxt, hcol in [
            (col_xs[0], r"$\Delta \overline{D}_{\mathrm{fg}}$", st.TAB10[3]),
            (col_xs[1], r"$\Delta \overline{D}_1$", st.TAB10[0]),
            (col_xs[2], r"$\Delta$ Acc", "#222222"),
        ]:
            ax_a_tbl.text(
                cx, hdr_y, htxt,
                ha="center", va="center", fontsize=7.5, color=hcol,
            )

        prev_grp = None
        for (grp, rid, lbl, rdict, paired), yc in zip(rows, y_centers):
            if prev_grp is not None and grp != prev_grp:
                ax_a.axhline(yc + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
                ax_a_tbl.axhline(yc + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
            prev_grp = grp

            if paired is None:
                continue

            # Disaggregated Dice_fg delta
            dfg = st.scale_delta_pct(paired.get("delta_dice_fg"))
            dfg_ci = st.scale_delta_ci_pct(paired.get("delta_dice_fg_ci95"))
            p_fg = st.safe_float(paired.get("wilcoxon_p_fg"))
            if math.isfinite(dfg):
                lo_fg = dfg_ci[0] if dfg_ci else dfg
                hi_fg = dfg_ci[1] if dfg_ci else dfg
                all_x_vals.extend([lo_fg, hi_fg])
                st.plot_ci_errorbar(
                    ax_a, dfg, yc + 0.15,
                    xerr_bounds=(lo_fg, hi_fg),
                    color=st.TAB10[3], marker="o", markersize=5.2, zorder=4,
                )
                sig = "*" if (math.isfinite(p_fg) and p_fg < 0.05) else ""
                ax_a_tbl.text(
                    col_xs[0], yc, f"{dfg:+.1f}{sig}",
                    ha="center", va="center", fontsize=7.3, color=st.TAB10[3],
                )

            # Naive dice_all_empty1 delta
            d1 = st.scale_delta_pct(paired.get("delta_dice_all_empty1"))
            d1_ci = st.scale_delta_ci_pct(paired.get("delta_dice_all_empty1_ci95"))
            p_1 = st.safe_float(paired.get("wilcoxon_p_all1"))
            if math.isfinite(d1):
                lo_1 = d1_ci[0] if d1_ci else d1
                hi_1 = d1_ci[1] if d1_ci else d1
                all_x_vals.extend([lo_1, hi_1])
                st.plot_ci_errorbar(
                    ax_a, d1, yc - 0.15,
                    xerr_bounds=(lo_1, hi_1),
                    color=st.TAB10[0], marker="s", markersize=4.8, mfc=st.BG_WHITE, zorder=4,
                )
                sig1 = "*" if (math.isfinite(p_1) and p_1 < 0.05) else ""
                ax_a_tbl.text(
                    col_xs[1], yc, f"{d1:+.1f}{sig1}",
                    ha="center", va="center", fontsize=7.3, color=st.TAB10[0],
                )

            # Accuracy delta
            dacc = st.scale_delta_pct(paired.get("delta_acc"))
            p_mc = st.safe_float(paired.get("mcnemar_midp"))
            if math.isfinite(dacc):
                asig = "*" if (math.isfinite(p_mc) and p_mc < 0.05) else ""
                ax_a_tbl.text(
                    col_xs[2], yc, f"{dacc:+.1f}{asig}",
                    ha="center", va="center", fontsize=7.3, color="#222222",
                )

        x_min = min(all_x_vals) - 2.2
        x_max = max(2.2, max(all_x_vals) + 2.2)
        ax_a.set_xlim(x_min, x_max)
        ax_a.set_ylim(-0.6, n_rows + 0.15)
        ax_a_tbl.set_xlim(0.0, 1.0)
        ax_a_tbl.set_ylim(-0.6, n_rows + 0.15)
        ax_a.set_yticks(y_centers)
        ax_a.set_yticklabels([r[2] for r in rows], fontsize=7.5)

        handles = [
            Line2D([0], [0], color=st.TAB10[3], marker="o", ls="none", markersize=5.2,
                   label=r"Disagg. $\Delta \overline{D}_{\mathrm{fg}}$ (95% CI)"),
            Line2D([0], [0], color=st.TAB10[0], marker="s", mfc=st.BG_WHITE, ls="none",
                   markersize=5.0, label=r"Naive $\Delta \overline{D}_1$ (empty=1)"),
        ]
        ax_a.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
            fontsize=7.3,
            columnspacing=1.0,
            handletextpad=0.35,
        )
    else:
        ax_a.set_xlim(-20.0, 5.0)
        ax_a.set_ylim(-0.5, 2.5)
        ax_a.set_yticks([])
        ax_a.text(
            0.5, 0.5, "Awaiting Block E paired ablation runs\nin final_registry.json",
            ha="center", va="center", transform=ax_a.transAxes,
            fontsize=8.2, color=st.NULL_GRAY,
        )

    ax_a.set_xlabel(r"Paired Delta vs. Control $\Delta$ (pp)")

    # ------------------------------------------------------------------
    # Panel (b): Macenko Spectral Audit (% change in Laplacian & OD Var)
    # ------------------------------------------------------------------
    st.box_axes(ax_b, x_grid=False, y_grid=True)
    strata = spectral.get("strata") or {}
    stratum_specs = [
        ("panda_karolinska", "PANDA\nKarolinska"),
        ("panda_radboud", "PANDA\nRadboud"),
        ("pannuke_overall", "PanNuke\nOverall"),
    ]
    available_strata = [(k, lbl) for k, lbl in stratum_specs if k in strata]

    if available_strata:
        xs = np.arange(len(available_strata), dtype=float)
        width = 0.31
        metric_bars = [
            ("laplacian_var", r"Laplacian Var. ($\Delta$%)", st.TAB10[0], -0.195),
            ("od_var_total", r"Total OD Var. ($\Delta$%)", st.TAB10[1], 0.195),
        ]
        ymax = max(
            [
                st.safe_float(strata[skey].get(mkey, {}).get("median_rel_pct_change"))
                for skey, _ in available_strata
                for mkey, _, _, _ in metric_bars
            ]
            + [100.0]
        )
        ymax = ymax if math.isfinite(ymax) else 100.0
        for mkey, mlbl, mcol, xoff in metric_bars:
            vals, dzs = [], []
            for skey, _ in available_strata:
                rec = strata[skey].get(mkey, {})
                v = st.safe_float(rec.get("median_rel_pct_change"))
                dz = st.safe_float(rec.get("cohen_dz"))
                vals.append(v if math.isfinite(v) else 0.0)
                dzs.append(dz)
            bars = ax_b.bar(
                xs + xoff, vals, width=width, color=mcol,
                edgecolor=st.SPINE_BLACK, linewidth=0.6, label=mlbl, zorder=3,
            )
            for bar, v, dz in zip(bars, vals, dzs):
                dz_txt = f"\n$d_z$={dz:.2f}" if math.isfinite(dz) else ""
                ax_b.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + max(70.0, ymax * 0.025),
                    f"+{v:.0f}%{dz_txt}",
                    ha="center", va="bottom", fontsize=6.4, color=st.SPINE_BLACK,
                    bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.85),
                    zorder=4,
                )

        for k in range(len(available_strata) - 1):
            ax_b.axvline(k + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)

        ax_b.set_xticks(xs)
        ax_b.set_xticklabels([lbl for _, lbl in available_strata], fontsize=7.8)
        ax_b.set_xlim(-0.58, len(available_strata) - 0.35)
        ax_b.set_ylim(0.0, max(100.0, ymax * 1.30))
        ax_b.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
            fontsize=7.3,
            columnspacing=0.9,
            handletextpad=0.35,
        )
    else:
        ax_b.text(
            0.5, 0.5, "macenko_spectral_audit.json\nstrata not found",
            ha="center", va="center", transform=ax_b.transAxes,
            fontsize=8.2, color=st.NULL_GRAY,
        )

    ax_b.set_ylabel("Median Relative Change (%)")
    ax_b.set_xlabel("Cohort / Provider Stratum")

    # Align (a) and (b) at the exact same figure y baseline
    fig.canvas.draw()
    a_center = 0.5 * (ax_a.get_position().x0 + ax_a_tbl.get_position().x1)
    fig.text(
        a_center, 0.025, "(a)",
        ha="center", va="bottom", fontfamily="serif", fontsize=9.0, fontweight="normal",
    )
    b_center = 0.5 * (ax_b.get_position().x0 + ax_b.get_position().x1)
    fig.text(
        b_center, 0.025, "(b)",
        ha="center", va="bottom", fontfamily="serif", fontsize=9.0, fontweight="normal",
    )

    return st.save_figure(fig, "fig5_ablations_and_macenko")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
