"""Figure 8 — Native-Resolution Macenko Spectral & Texture Perturbation Audit (replaces Table 8B).

Two-panel publication figure built strictly from ``results/macenko_spectral_audit.json``
(N = 18,417 native-resolution pairs across PANDA 512 px and PanNuke 256 px):
  - (a) Two-column Cleveland dot audit across all 5 spectral/texture metrics
        (including GLCM Homogeneity directly as a row rather than a callout box):
        Left: Fold-change ratio (Macenko / Raw, log scale around 1.0x baseline).
        Right: Signed Cohen's d_z paired effect size (linear scale around 0).
  - (b) 2x2 small-multiple ISUP-grade trajectories (ISUP 0-5) on independent
        linear % scales so progressive escalation in Laplacian Var., GLCM Contrast,
        GLCM Entropy, and GLCM Homogeneity drop are not compressed by OD Var.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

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


def build(
    registry_path: Path | None = None,
    spectral_path: Path | None = None,
) -> list[Path]:
    """Render Figure 8 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    spectral = st.load_spectral_audit(spectral_path, registry=registry)
    strata = spectral.get("strata") or {}

    fig = plt.figure(figsize=(10.4, 4.45))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.115, right=0.985, top=0.83, bottom=0.20,
        wspace=0.25, width_ratios=[1.28, 1.02],
    )
    inner_a = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0, 0], wspace=0.07, width_ratios=[1.28, 0.92],
    )
    ax_a1 = fig.add_subplot(inner_a[0, 0])
    ax_a2 = fig.add_subplot(inner_a[0, 1], sharey=ax_a1)

    inner_b = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[0, 1], wspace=0.28, hspace=0.28)
    ax_b_grid = [
        fig.add_subplot(inner_b[0, 0]),
        fig.add_subplot(inner_b[0, 1]),
        fig.add_subplot(inner_b[1, 0]),
        fig.add_subplot(inner_b[1, 1]),
    ]

    # ------------------------------------------------------------------
    # Panel (a): Cleveland Log-Fold Dot Plot + Cohen's d_z Effect Size
    # ------------------------------------------------------------------
    st.box_axes(ax_a1, x_grid=True, y_grid=False)
    st.box_axes(ax_a2, x_grid=True, y_grid=False)

    stratum_specs = [
        ("panda_karolinska", "PANDA Karolinska (n=5,456)", st.TAB10[0], "o", 0.20),
        ("panda_radboud", "PANDA Radboud (n=5,060)", st.TAB10[1], "s", 0.0),
        ("pannuke_overall", "PanNuke (n=7,901)", st.TAB10[3], "D", -0.20),
    ]
    metric_specs = [
        ("od_var_total", "Total OD Var."),
        ("laplacian_var", "Laplacian Var."),
        ("glcm_contrast", "GLCM Contrast"),
        ("glcm_entropy", "GLCM Entropy"),
        ("glcm_homogeneity", "GLCM Homog."),
    ]
    y_rows = np.arange(len(metric_specs) - 1, -1, -1, dtype=float)

    ax_a1.axvline(1.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)
    ax_a2.axvline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)

    for r_i, (mkey, _) in enumerate(metric_specs):
        yc = y_rows[r_i]
        if r_i > 0:
            ax_a1.axhline(yc + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.75, zorder=1)
            ax_a2.axhline(yc + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.75, zorder=1)

    for skey, slbl, scol, smk, y_off in stratum_specs:
        sdict = strata.get(skey, {})
        for r_i, (mkey, _) in enumerate(metric_specs):
            yc = y_rows[r_i] + y_off
            rec = sdict.get(mkey, {})
            pct = st.safe_float(rec.get("median_rel_pct_change"))
            dz = st.safe_float(rec.get("cohen_dz"))
            if math.isfinite(pct):
                fold = max(0.05, 1.0 + pct / 100.0)
                ax_a1.plot([1.0, fold], [yc, yc], color=scol, linewidth=1.15, alpha=0.65, zorder=2)
                ax_a1.scatter([fold], [yc], color=scol, marker=smk, s=26,
                              edgecolors=st.SPINE_BLACK, linewidths=0.35, zorder=4)
                pct_txt = (
                    f"+{pct/1000.0:.1f}k%" if pct >= 1000.0
                    else (f"{pct:+.0f}%" if abs(pct) >= 15.0 else f"{pct:+.1f}%")
                )
                if mkey == "glcm_homogeneity":
                    if skey != "panda_karolinska":
                        ax_a1.text(fold * 0.88, yc, pct_txt, ha="right", va="center", fontsize=5.6, color=scol)
                elif pct >= 200.0 or (skey == "panda_radboud" and mkey in ("glcm_contrast", "glcm_entropy")):
                    ax_a1.text(fold * 1.16, yc, pct_txt, ha="left", va="center", fontsize=5.6, color=scol)

            if math.isfinite(dz):
                ax_a2.plot([0.0, dz], [yc, yc], color=scol, linewidth=1.15, alpha=0.65, zorder=2)
                ax_a2.scatter([dz], [yc], color=scol, marker=smk, s=26,
                              edgecolors=st.SPINE_BLACK, linewidths=0.35, zorder=4)
                if abs(dz) >= 2.2:
                    ha_s = "left" if dz >= 0 else "right"
                    dx = 0.25 if dz >= 0 else -0.25
                    ax_a2.text(dz + dx, yc, f"{dz:+.1f}", ha=ha_s, va="center", fontsize=5.6, color=scol)

    ax_a1.set_xscale("log")
    ax_a1.set_xlim(0.24, 180.0)
    ax_a1.set_xticks([0.5, 1.0, 3.0, 10.0, 50.0])
    ax_a1.set_xticklabels(["0.5x", "1x", "3x", "10x", "50x"], fontsize=7.0)
    ax_a1.set_yticks(y_rows)
    ax_a1.set_yticklabels([m[1] for m in metric_specs], fontsize=7.6)
    ax_a1.set_ylim(-0.55, len(metric_specs) - 0.45)
    ax_a1.set_xlabel("Median Shift (Macenko / Raw, log)")

    ax_a2.set_xlim(-6.8, 11.8)
    ax_a2.set_xticks([-4, 0, 4, 8])
    ax_a2.set_xlabel(r"Effect Size (Cohen's $d_z$)")
    plt.setp(ax_a2.get_yticklabels(), visible=False)

    a_handles = [
        Line2D([0], [0], color=scol, marker=smk, ls="none", markersize=4.8,
               markeredgecolor=st.SPINE_BLACK, markeredgewidth=0.35, label=slbl)
        for _, slbl, scol, smk, _ in stratum_specs
    ]
    ax_a1.legend(
        handles=a_handles, loc="lower left", bbox_to_anchor=(0.0, 1.02),
        ncol=3, frameon=False, fontsize=6.4, columnspacing=0.65, handletextpad=0.2,
    )

    # ------------------------------------------------------------------
    # Panel (b): 2x2 Independent-Scale ISUP 0-5 Escalation Small-Multiples
    # ------------------------------------------------------------------
    grades = np.arange(6, dtype=float)
    grade_keys = [f"panda_grade{i}" for i in range(6)]
    b_specs = [
        ("laplacian_var", "Laplacian Var. (%)", st.TAB10[0], "o"),
        ("glcm_contrast", "GLCM Contrast (%)", st.TAB10[3], "s"),
        ("glcm_entropy", "GLCM Entropy (%)", st.TAB10[2], "^"),
        ("glcm_homogeneity", "GLCM Homogeneity (%)", st.TAB10[4], "D"),
    ]
    for idx, (ax_m, (mkey, mtitle, col, mk)) in enumerate(zip(ax_b_grid, b_specs)):
        st.box_axes(ax_m, x_grid=True, y_grid=True)
        ys = [st.safe_float(strata.get(gk, {}).get(mkey, {}).get("median_rel_pct_change")) for gk in grade_keys]
        ax_m.plot(grades, ys, color=col, marker=mk, markersize=4.2, linewidth=1.45, zorder=3)
        if mkey == "glcm_homogeneity":
            ax_m.axhline(0.0, color=st.REF_GRAY, linestyle="--", linewidth=0.8, zorder=1)
        ymin, ymax = min(ys), max(ys)
        span = max(ymax - ymin, 2.0)
        ax_m.set_ylim(ymin - 0.18 * span, ymax + 0.20 * span)
        ax_m.set_title(mtitle, fontsize=7.6, pad=4)
        ax_m.set_xticks(grades)
        if idx >= 2:
            ax_m.set_xticklabels([f"{i}" for i in range(6)], fontsize=7.2)
            ax_m.set_xlabel("ISUP Grade", fontsize=7.6)
        else:
            ax_m.set_xticklabels([])
        ax_m.tick_params(axis="y", labelsize=6.8)

    fig.canvas.draw()
    a_center = 0.5 * (ax_a1.get_position().x0 + ax_a2.get_position().x1)
    b_center = 0.5 * (ax_b_grid[0].get_position().x0 + ax_b_grid[1].get_position().x1)
    for px, plbl in [(a_center, "(a)"), (b_center, "(b)")]:
        fig.text(px, 0.02, plbl, ha="center", va="bottom",
                 fontfamily="serif", fontsize=10.0, fontweight="normal")

    return st.save_figure(fig, "fig8_macenko_spectral_audit")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
