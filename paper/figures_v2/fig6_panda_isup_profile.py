"""Figure 6 — PANDA Per-Class ISUP Grading Profile & Center-Stratified Gains (new).

Two-panel publication figure built from ``results/final_registry.json``:
  - (a) Faceted 2-column small-multiples (MobileNetV2 left, VGG16 right) showing
        per-class ISUP 0-5 F1 progression across 128, 256, and 512 px with a
        clean sequential color ramp, exposing the Gleason 2-4 bottleneck.
  - (b) Two-row horizontal dumbbell progression (128 px -> 512 px) separating
        Macro-F1 (%, top) and native QWK (bottom) across Karolinska and Radboud.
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


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 6 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    runs = st.get_runs(registry)

    fig = plt.figure(figsize=(10.3, 4.1))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.06, right=0.985, top=0.82, bottom=0.17,
        wspace=0.25, width_ratios=[1.28, 0.95],
    )
    inner_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], wspace=0.08)
    ax_a_mnv = fig.add_subplot(inner_a[0, 0])
    ax_a_vgg = fig.add_subplot(inner_a[0, 1], sharey=ax_a_mnv)

    inner_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], hspace=0.38)
    ax_b_f1 = fig.add_subplot(inner_b[0, 0])
    ax_b_qwk = fig.add_subplot(inner_b[1, 0])

    # ------------------------------------------------------------------
    # Panel (a): Faceted Per-Class ISUP 0-5 F1 Profile (MNV2 | VGG16)
    # ------------------------------------------------------------------
    isup_x = np.arange(6, dtype=float)
    res_specs = [
        ("joint", "128 px", "#7FA8C9", "--", "o", True),
        ("256px", "256 px", "#2E75B6", "-.", "s", False),
        ("512px", "512 px", "#08306B", "-", "o", False),
    ]
    res_specs_vgg = [
        ("joint", "128 px", "#F4A582", "--", "o", True),
        ("256px", "256 px", "#E66101", "-.", "s", False),
        ("512px", "512 px", "#A63603", "-", "o", False),
    ]

    for ax_p, enc, rspecs, etitle in [
        (ax_a_mnv, "mobilenet_v2", res_specs, "MobileNetV2"),
        (ax_a_vgg, "vgg16", res_specs_vgg, "VGG16"),
    ]:
        st.box_axes(ax_p, x_grid=True, y_grid=True)
        ax_p.axvspan(1.65, 4.35, color="#EAEAEA", alpha=0.55, zorder=0)
        ax_p.text(3.0, 0.74, "Gleason 2–4\nbottleneck", ha="center", va="top",
                  fontsize=6.6, color="#4D4D4D", bbox=dict(fc=st.BG_WHITE, ec="none", alpha=0.8, pad=0.6))
        for suffix, rlbl, col, ls, mk, hollow in rspecs:
            rid = f"panda_{enc}_{suffix}"
            r = runs.get(rid)
            if not r:
                continue
            f1s = st.run_cls(r).get("per_class_f1") or []
            if len(f1s) != 6:
                continue
            mfc = st.BG_WHITE if hollow else col
            ax_p.plot(isup_x, f1s, color=col, linestyle=ls, marker=mk, mfc=mfc,
                      markersize=4.5, linewidth=1.45, label=rlbl, zorder=3)
        ax_p.set_xticks(isup_x)
        ax_p.set_xticklabels([f"{i}" for i in range(6)], fontsize=7.8)
        ax_p.set_ylim(0.22, 0.78)
        ax_p.set_xlabel("ISUP Prostate Grade")
        ax_p.set_title(etitle, fontsize=8.4, pad=20)
        ax_p.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3,
                    frameon=False, fontsize=6.4, columnspacing=0.6, handlelength=1.4, handletextpad=0.25)

    ax_a_mnv.set_ylabel("Per-Class F1 Score")
    plt.setp(ax_a_vgg.get_yticklabels(), visible=False)

    # ------------------------------------------------------------------
    # Panel (b): Horizontal Dumbbells (128 -> 512 px) for Macro-F1 & QWK
    # ------------------------------------------------------------------
    row_specs = [
        ("Karol. (MNV2)", "karolinska", "mobilenet_v2", st.TAB10[0]),
        ("Karol. (VGG16)", "karolinska", "vgg16", st.TAB10[1]),
        ("Radb. (MNV2)", "radboud", "mobilenet_v2", st.TAB10[0]),
        ("Radb. (VGG16)", "radboud", "vgg16", st.TAB10[1]),
    ]
    ys = np.arange(len(row_specs) - 1, -1, -1, dtype=float)

    for ax_m, met_k, scale_fn, xlabel, xlim, fmt in [
        (ax_b_f1, "macro_f1", st.scale_pct, "Macro-F1 (%)", (27.0, 56.0), "{:.1f}"),
        (ax_b_qwk, "qwk", st.safe_float, "Quadratic Weighted Kappa (QWK)", (0.42, 0.73), "{:.2f}"),
    ]:
        st.box_axes(ax_m, x_grid=True, y_grid=False)
        ax_m.axhline(1.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
        for (rlbl, prov_k, enc, col), yc in zip(row_specs, ys):
            p128 = st.run_stats(runs[f"panda_{enc}_joint"])["provider_stratified"][prov_k]
            p512 = st.run_stats(runs[f"panda_{enc}_512px"])["provider_stratified"][prov_k]
            v0 = scale_fn(p128[met_k])
            v1 = scale_fn(p512[met_k])
            if math.isfinite(v0) and math.isfinite(v1):
                ax_m.plot([v0, v1], [yc, yc], color=col, linewidth=1.8, zorder=2)
                ax_m.scatter([v0], [yc], color=st.BG_WHITE, edgecolors=col, marker="o", s=34, linewidths=1.2, zorder=4)
                ax_m.scatter([v1], [yc], color=col, edgecolors=st.SPINE_BLACK, marker="o", s=38, linewidths=0.45, zorder=4)
                ax_m.text(v0 - (0.6 if met_k == "macro_f1" else 0.008), yc, fmt.format(v0),
                          ha="right", va="center", fontsize=6.4, color="#444444")
                ax_m.text(v1 + (0.6 if met_k == "macro_f1" else 0.008), yc, fmt.format(v1),
                          ha="left", va="center", fontsize=6.4, color=col)
        ax_m.set_yticks(ys)
        ax_m.set_yticklabels([r[0] for r in row_specs], fontsize=7.2)
        ax_m.set_xlim(*xlim)
        ax_m.set_ylim(-0.55, len(row_specs) - 0.45)
        ax_m.set_xlabel(xlabel, fontsize=8.0)

    b_leg = [
        Line2D([0], [0], color="#444444", marker="o", mfc=st.BG_WHITE, ls="none", markersize=5.0, label="128 px"),
        Line2D([0], [0], color="#444444", marker="o", mfc="#444444", ls="none", markersize=5.0, label="512 px"),
    ]
    ax_b_f1.legend(handles=b_leg, loc="lower center", bbox_to_anchor=(0.5, 1.04),
                   ncol=2, frameon=False, fontsize=7.2, columnspacing=1.0, handletextpad=0.3)

    fig.canvas.draw()
    a_center = 0.5 * (ax_a_mnv.get_position().x0 + ax_a_vgg.get_position().x1)
    b_center = 0.5 * (ax_b_f1.get_position().x0 + ax_b_f1.get_position().x1)
    for px, plbl in [(a_center, "(a)"), (b_center, "(b)")]:
        fig.text(px, 0.02, plbl, ha="center", va="bottom",
                 fontfamily="serif", fontsize=10.0, fontweight="normal")

    return st.save_figure(fig, "fig6_panda_isup_profile")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
