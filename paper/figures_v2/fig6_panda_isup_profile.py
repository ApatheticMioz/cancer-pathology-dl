"""Figure 6 — PANDA Per-Class ISUP Grading Profile & Center-Stratified Gains (new).

Two-panel publication figure built from ``results/final_registry.json``:
  - (a) Per-class ISUP 0–5 F1 curves across 128, 256, and 512 px for both
        backbones, exposing the intermediate Gleason 2–4 diagnostic bottleneck.
  - (b) Center-stratified grading agreement (Macro-F1 & QWK) at 128 vs. 512 px
        across Karolinska (3-class masks) and Radboud (6-class Gleason masks).
"""

from __future__ import annotations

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


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 6 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    runs = st.get_runs(registry)

    fig = plt.figure(figsize=(st.FIG_WIDTH, 3.8))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.065, right=0.985, top=0.82, bottom=0.22,
        wspace=0.24, width_ratios=[1.15, 1.0],
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Per-Class ISUP 0-5 F1 Profile across Resolution
    # ------------------------------------------------------------------
    st.box_axes(ax_a, x_grid=True, y_grid=True)
    isup_x = np.arange(6, dtype=float)
    specs_a = [
        ("panda_mobilenet_v2_joint", "MNV2 128 px", st.TAB10[0], "--", "s"),
        ("panda_mobilenet_v2_256px", "MNV2 256 px", st.TAB10[0], "-.", "s"),
        ("panda_mobilenet_v2_512px", "MNV2 512 px", st.TAB10[0], "-", "s"),
        ("panda_vgg16_joint", "VGG16 128 px", st.TAB10[1], "--", "o"),
        ("panda_vgg16_256px", "VGG16 256 px", st.TAB10[1], "-.", "o"),
        ("panda_vgg16_512px", "VGG16 512 px", st.TAB10[1], "-", "o"),
    ]
    for rid, lbl, col, ls, mk in specs_a:
        r = runs.get(rid)
        if not r:
            continue
        f1s = st.run_cls(r).get("per_class_f1") or []
        if len(f1s) != 6:
            continue
        mfc = st.BG_WHITE if ls == "--" else col
        ax_a.plot(isup_x, f1s, color=col, linestyle=ls, marker=mk, mfc=mfc,
                  markersize=4.8, linewidth=1.4, label=lbl, zorder=3)

    ax_a.axvspan(1.65, 4.35, color="#EAEAEA", alpha=0.55, zorder=0)
    ax_a.text(3.0, 0.72, "Intermediate\nGleason 2–4 bottleneck", ha="center", va="top",
              fontsize=7.2, color="#4D4D4D", bbox=dict(fc=st.BG_WHITE, ec="none", alpha=0.8, pad=0.8))
    ax_a.set_xticks(isup_x)
    ax_a.set_xticklabels([f"ISUP {i}" for i in range(6)], fontsize=7.8)
    ax_a.set_ylim(0.22, 0.78)
    ax_a.set_ylabel("Per-Class F1 Score")
    ax_a.set_xlabel("ISUP Prostate Grade")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3,
                frameon=False, fontsize=7.0, columnspacing=0.8, handlelength=1.7)

    # ------------------------------------------------------------------
    # Panel (b): Center-Stratified Grading Gains (128 vs 512 px)
    # ------------------------------------------------------------------
    st.box_axes(ax_b, x_grid=False, y_grid=True)
    prov_specs = [
        ("panda_mobilenet_v2_joint", "MNV2 128"),
        ("panda_mobilenet_v2_512px", "MNV2 512"),
        ("panda_vgg16_joint", "VGG16 128"),
        ("panda_vgg16_512px", "VGG16 512"),
    ]
    xs = np.arange(len(prov_specs), dtype=float)
    w = 0.19
    bar_defs = [
        ("karolinska", "macro_f1", "Karol. Macro-F1 (%)", st.TAB10[0], -1.5 * w),
        ("radboud", "macro_f1", "Radb. Macro-F1 (%)", st.TAB10[3], -0.5 * w),
        ("karolinska", "qwk", r"Karol. QWK ($\times 100$)", st.TAB10[2], 0.5 * w),
        ("radboud", "qwk", r"Radb. QWK ($\times 100$)", st.TAB10[1], 1.5 * w),
    ]
    for prov_k, met_k, lbl, col, off in bar_defs:
        vals = []
        for rid, _ in prov_specs:
            pdat = st.run_stats(runs[rid])["provider_stratified"][prov_k]
            vals.append(st.scale_pct(pdat[met_k]))
        ax_b.bar(xs + off, vals, width=w, color=col, edgecolor=st.SPINE_BLACK,
                 linewidth=0.5, label=lbl, zorder=3)
        for xi, v in zip(xs, vals):
            ax_b.text(xi + off, v + 1.2, f"{v:.1f}", ha="center", va="bottom",
                      fontsize=5.7, color=st.SPINE_BLACK, rotation=0)

    for k in range(len(prov_specs) - 1):
        ax_b.axvline(k + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.8, zorder=1)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([s[1] for s in prov_specs], fontsize=7.8)
    ax_b.set_ylim(0.0, 82.0)
    ax_b.set_ylabel("Grading Score (% / QWK x 100)")
    ax_b.set_xlabel("Backbone & Resolution")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                frameon=False, fontsize=7.0, columnspacing=0.8, handletextpad=0.3)

    fig.canvas.draw()
    for ax_p, plbl in [(ax_a, "(a)"), (ax_b, "(b)")]:
        pos = ax_p.get_position()
        fig.text(0.5 * (pos.x0 + pos.x1), 0.02, plbl, ha="center", va="bottom",
                 fontfamily="serif", fontsize=10.0, fontweight="normal")

    return st.save_figure(fig, "fig6_panda_isup_profile")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
