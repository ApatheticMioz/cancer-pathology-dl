"""Figure 8 — Native-Resolution Macenko Spectral & Texture Perturbation Audit (replaces Table 8B).

Two-panel publication figure built strictly from ``results/macenko_spectral_audit.json``
(N = 18,417 native-resolution pairs across PANDA 512 px and PanNuke 256 px):
  - (a) Log-scale paired median relative % amplification across four structural
        texture/spectral metrics (Laplacian Var, GLCM Contrast, GLCM Entropy,
        Total OD Var) with Cohen's d_z annotations across PANDA Karolinska,
        PANDA Radboud, and PanNuke, plus GLCM Homogeneity reduction callout.
  - (b) ISUP-grade-stratified spectral sensitivity (ISUP 0 through 5), showing
        rising texture and entropy distortion in higher-grade prostate cancer.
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

    fig = plt.figure(figsize=(st.FIG_WIDTH, 4.1))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.075, right=0.985, top=0.82, bottom=0.22,
        wspace=0.26, width_ratios=[1.22, 0.95],
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Log-Scale Multi-Metric Spectral & GLCM Amplification
    # ------------------------------------------------------------------
    st.box_axes(ax_a, x_grid=False, y_grid=True)
    stratum_specs = [
        ("panda_karolinska", "PANDA Karol.\n(n=5,456)", st.TAB10[0]),
        ("panda_radboud", "PANDA Radb.\n(n=5,060)", st.TAB10[1]),
        ("pannuke_overall", "PanNuke\n(n=7,901)", st.TAB10[3]),
    ]
    metric_specs = [
        ("laplacian_var", "Laplacian\nVar."),
        ("glcm_contrast", "GLCM\nContrast"),
        ("glcm_entropy", "GLCM\nEntropy"),
        ("od_var_total", "Total OD\nVar."),
    ]
    xs = np.arange(len(metric_specs), dtype=float)
    w = 0.25
    offsets = [-0.27, 0.0, 0.27]

    for (skey, slbl, scol), off in zip(stratum_specs, offsets):
        sdict = strata.get(skey, {})
        vals, dzs = [], []
        for mkey, _ in metric_specs:
            rec = sdict.get(mkey, {})
            v = abs(st.safe_float(rec.get("median_rel_pct_change")))
            dz = st.safe_float(rec.get("cohen_dz"))
            vals.append(v if (math.isfinite(v) and v > 0) else 1.0)
            dzs.append(dz)
        bars = ax_a.bar(xs + off, vals, width=w, color=scol, edgecolor=st.SPINE_BLACK,
                        linewidth=0.5, label=slbl.replace("\n", " "), zorder=3)
        for bar, v, dz in zip(bars, vals, dzs):
            dz_t = f"\n{dz:.1f}" if math.isfinite(dz) else ""
            pct_t = f"+{v/1000.0:.1f}k" if v >= 1000.0 else f"+{v:.0f}%"
            ax_a.text(bar.get_x() + bar.get_width() / 2.0, v * 1.15, f"{pct_t}{dz_t}",
                      ha="center", va="bottom", fontsize=5.3, color=st.SPINE_BLACK,
                      linespacing=0.92, zorder=5)

    for k in range(len(metric_specs) - 1):
        ax_a.axvline(k + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.8, zorder=1)

    ax_a.set_yscale("log")
    ax_a.set_ylim(2.0, 26000.0)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([m[1] for m in metric_specs], fontsize=7.8)
    ax_a.set_ylabel("Median Relative Amplification (% , log scale)")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
                fontsize=6.8, columnspacing=0.7, handletextpad=0.3)

    # Compact homogeneity drop annotation placed in clear central gap above Contrast/Entropy
    hom_k = st.safe_float(strata.get("panda_karolinska", {}).get("glcm_homogeneity", {}).get("median_rel_pct_change"))
    hom_r = st.safe_float(strata.get("panda_radboud", {}).get("glcm_homogeneity", {}).get("median_rel_pct_change"))
    hom_p = st.safe_float(strata.get("pannuke_overall", {}).get("glcm_homogeneity", {}).get("median_rel_pct_change"))
    ax_a.text(
        0.50, 0.95,
        f"GLCM Homogeneity drop:\nKarol. {hom_k:+.1f}% | Radb. {hom_r:+.1f}% | PanNuke {hom_p:+.1f}%\n(Bar labels: +% and Cohen $d_z$; all $p<10^{{-300}}$)",
        transform=ax_a.transAxes, ha="center", va="top", fontsize=6.3, color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", fc=st.BG_WHITE, ec="#CCCCCC", lw=0.6, alpha=0.95),
        zorder=6,
    )

    # ------------------------------------------------------------------
    # Panel (b): ISUP-Grade-Stratified Spectral Sensitivity (PANDA 0..5)
    # ------------------------------------------------------------------
    st.box_axes(ax_b, x_grid=True, y_grid=True)
    grades = np.arange(6, dtype=float)
    grade_keys = [f"panda_grade{i}" for i in range(6)]
    for mkey, mlbl, col, mk in [
        ("laplacian_var", "Laplacian Var.", st.TAB10[0], "o"),
        ("glcm_contrast", "GLCM Contrast", st.TAB10[3], "s"),
        ("glcm_entropy", "GLCM Entropy", st.TAB10[2], "^"),
        ("od_var_total", "Total OD Var.", st.TAB10[1], "D"),
    ]:
        ys = [abs(st.safe_float(strata.get(gk, {}).get(mkey, {}).get("median_rel_pct_change"))) for gk in grade_keys]
        ax_b.plot(grades, ys, color=col, marker=mk, markersize=4.8, linewidth=1.4, label=mlbl, zorder=3)

    ax_b.set_yscale("log")
    ax_b.set_ylim(5.0, 12000.0)
    ax_b.set_xticks(grades)
    ax_b.set_xticklabels([f"ISUP {i}" for i in range(6)], fontsize=7.8)
    ax_b.set_xlabel("PANDA ISUP Prostate Grade")
    ax_b.set_ylabel("Median Relative Amplification (% , log scale)")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False,
                fontsize=7.0, columnspacing=0.9, handletextpad=0.3)

    fig.canvas.draw()
    for ax_p, plbl in [(ax_a, "(a)"), (ax_b, "(b)")]:
        pos = ax_p.get_position()
        fig.text(0.5 * (pos.x0 + pos.x1), 0.02, plbl, ha="center", va="bottom",
                 fontfamily="serif", fontsize=10.0, fontweight="normal")

    return st.save_figure(fig, "fig8_macenko_spectral_audit")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
