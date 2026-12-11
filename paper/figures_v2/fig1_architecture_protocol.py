"""Figure 1 — Modular AIIM Architecture & Controlled Multi-Task Audit Schematic.

Follows the white-box + colored dashed stage-container convention
(``catrian_p9-09.png`` in ``.exemplars/VISUAL_STYLE_SPEC.md``):
  - Pure #FFFFFF background, white compute/protocol nodes with #000000 borders.
  - Four color-coded dashed stage containers with top-center border-breaking
    regular-weight panel labels (a)-(d).
  - Crisp solid forward-pass arrows, dashed gradient/probe paths, and embedded
    Computer Modern mathtext.
  - Generous (>=10-15%) internal padding inside every node box.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from paper.figures_v2 import style_aiim as st
else:
    from . import style_aiim as st


def _draw_stage_container(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    color: str,
    label: str,
) -> None:
    """Draw a colored dashed rounded container with top-center border-breaking label."""
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.25,rounding_size=1.3",
        facecolor=st.BG_WHITE,
        edgecolor=color,
        linewidth=1.15,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h + 0.25,
        label,
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="normal",
        fontfamily="sans-serif",
        color=color,
        bbox=dict(facecolor=st.BG_WHITE, edgecolor="none", pad=1.8),
        zorder=6,
    )


def _draw_white_node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str | None = None,
    *,
    title_size: float = 7.8,
    sub_size: float = 6.7,
    edgecolor: str = st.SPINE_BLACK,
    lw: float = 0.85,
    linestyle: str = "-",
) -> None:
    """Draw a crisp white box with generous padding and non-overlapping centered text."""
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.15,rounding_size=0.7",
        facecolor=st.BG_WHITE,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=3,
    )
    ax.add_patch(rect)
    cx = x + w / 2.0
    cy = y + h / 2.0
    if subtitle:
        n_lines = subtitle.count("\n") + 1
        title_y = cy + h * (0.24 if n_lines > 1 else 0.20)
        sub_y = cy - h * (0.18 if n_lines > 1 else 0.22)
        ax.text(
            cx,
            title_y,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            color=st.SPINE_BLACK,
            zorder=4,
        )
        ax.text(
            cx,
            sub_y,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color="#333333",
            linespacing=1.15,
            zorder=4,
        )
    else:
        ax.text(
            cx,
            cy,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            color=st.SPINE_BLACK,
            zorder=4,
        )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    dashed: bool = False,
    linestyle: str | None = None,
    color: str = st.SPINE_BLACK,
    lw: float = 0.9,
    mutation_scale: float = 9.0,
    rad: float = 0.0,
) -> None:
    ls = linestyle if linestyle is not None else ("--" if dashed else "-")
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=lw,
            linestyle=ls,
            mutation_scale=mutation_scale,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=5,
    )


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 1 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()

    fig, ax = plt.subplots(figsize=(st.FIG_WIDTH, 5.1))
    ax.set_xlim(0.0, 104.0)
    ax.set_ylim(0.0, 58.0)
    ax.axis("off")

    # ------------------------------------------------------------------
    # (a) Multi-Modal Cohort Input (Red dashed zone)
    # ------------------------------------------------------------------
    _draw_stage_container(
        ax, 1.0, 6.4, 22.0, 47.0,
        st.STAGE_COLORS["input"],
        "(a) Cohort Input & Split",
    )

    reg = st.load_final_registry(registry_path)
    siim_matches = st.find_runs(reg, dataset="siim")
    rho_vals = [
        st.safe_float(st.run_disagg(r).get("empty_gt_frac"))
        for _, r in siim_matches
    ]
    rho_vals = [v for v in rho_vals if 0.0 < v < 1.0]
    siim_sub = rf"CXR | Sparse ($\rho={rho_vals[0]:.3f}$)" if rho_vals else r"CXR | Sparse ($\rho$ empty)"

    cohorts = [
        ("TCGA-LGG", "Brain MRI | Binary | Patient"),
        ("PANDA", "Prostate | 6-ISUP | 128\u2013512 px"),
        ("SIIM-ACR", siim_sub),
        ("PanNuke", "19-Tissue | 6-Seg | Patch"),
    ]
    y_top = 42.8
    for idx, (name, sub) in enumerate(cohorts):
        yc = y_top - idx * 8.6
        _draw_white_node(
            ax, 2.1, yc, 19.8, 6.8,
            name, sub, title_size=7.7, sub_size=6.2,
        )

    _draw_white_node(
        ax, 2.1, 8.0, 19.8, 5.8,
        "5-Fold Nested CV",
        "Cohort-aware grouping",
        title_size=7.4, sub_size=6.2,
    )

    # Forward arrow (a) -> (b)
    _arrow(ax, 23.3, 32.5, 25.5, 32.5, lw=1.0)
    ax.text(24.4, 33.9, r"$\mathbf{x}$", ha="center", va="bottom", fontsize=8.5)

    # ------------------------------------------------------------------
    # (b) Shared Encoder, Dual Heads & Skip Ablation (Steel Blue zone)
    # ------------------------------------------------------------------
    _draw_stage_container(
        ax, 25.6, 6.4, 31.4, 47.0,
        st.STAGE_COLORS["arch"],
        "(b) Shared Encoder, Dual Heads & Skip Gate",
    )

    _draw_white_node(
        ax, 27.4, 42.4, 27.8, 7.2,
        r"Shared Encoder $\theta_{\mathrm{enc}}$",
        "VGG16 / MobileNetV2 (hard-shared)",
        title_size=8.0, sub_size=6.8,
    )

    _draw_white_node(
        ax, 27.4, 30.8, 13.0, 7.6,
        "Skip Gate",
        r"$\alpha_{\mathrm{skip}} \in \{0, 1\}$" + "\n(No-Skip)",
        title_size=7.6, sub_size=6.4, linestyle=":",
    )
    _draw_white_node(
        ax, 42.2, 30.8, 13.0, 7.6,
        r"Bottleneck $\mathbf{z}$",
        "Bottleneck features",
        title_size=7.6, sub_size=6.5,
    )

    _arrow(ax, 33.9, 42.2, 33.9, 38.6)
    _arrow(ax, 48.7, 42.2, 48.7, 38.6)

    _draw_white_node(
        ax, 27.4, 19.0, 13.0, 7.6,
        "U-Net Decoder",
        r"Pixel logits $\hat{Y}_{\mathrm{seg}}$",
        title_size=7.6, sub_size=6.6,
    )
    _draw_white_node(
        ax, 42.2, 19.0, 13.0, 7.6,
        "GAP + MLP Head",
        r"Class logits $\hat{y}_{\mathrm{cls}}$",
        title_size=7.6, sub_size=6.6,
    )

    _arrow(ax, 33.9, 30.6, 33.9, 26.8, linestyle=":")
    _arrow(ax, 44.5, 30.6, 37.2, 26.8)
    _arrow(ax, 48.7, 30.6, 48.7, 26.8)

    _draw_white_node(
        ax, 27.4, 7.8, 13.0, 7.8,
        r"$\mathcal{L}_{\mathrm{seg}}$ Loss",
        "Pixel BCE, BCE+Dice,\nFocal-Tversky",
        title_size=7.6, sub_size=5.9,
    )
    _draw_white_node(
        ax, 42.2, 7.8, 13.0, 7.8,
        r"$\mathcal{L}_{\mathrm{cls}}$ Loss",
        "Weighted CE\n(5:1 / sweep)",
        title_size=7.6, sub_size=6.4,
    )

    _arrow(ax, 33.9, 18.8, 33.9, 15.8)
    _arrow(ax, 48.7, 18.8, 48.7, 15.8)

    # Arrows (b) -> (c): dashed gradient probe + solid loss flow
    _arrow(ax, 57.3, 45.6, 60.1, 45.6, dashed=True)
    ax.text(58.7, 46.9, r"$\mathbf{g}$", ha="center", va="bottom", fontsize=8.2)
    _arrow(ax, 57.3, 11.7, 60.1, 11.7, lw=1.0)
    ax.text(58.7, 13.0, r"$\mathcal{L}$", ha="center", va="bottom", fontsize=8.2)

    # ------------------------------------------------------------------
    # (c) Protocol & Gradient Probe Engine (Amber dashed zone)
    # ------------------------------------------------------------------
    _draw_stage_container(
        ax, 60.4, 6.4, 20.4, 47.0,
        st.STAGE_COLORS["protocol"],
        "(c) Protocol & Probe Engine",
    )

    _draw_white_node(
        ax, 61.9, 42.4, 17.4, 7.2,
        "Shared-Enc Probe",
        r"$\cos(\mathbf{g}_{\mathrm{cls}}, \mathbf{g}_{\mathrm{seg}})$, "
        r"$\|\mathbf{g}_{\mathrm{cls}}\|/\|\mathbf{g}_{\mathrm{seg}}\|$",
        title_size=7.7, sub_size=6.5,
    )
    _draw_white_node(
        ax, 61.9, 31.0, 17.4, 7.4,
        "Gradient Routing",
        "Static, GradNorm-P/C,\nPCGrad",
        title_size=7.7, sub_size=6.4,
    )
    _draw_white_node(
        ax, 61.9, 19.6, 17.4, 7.4,
        "Inner-Val / Outer-Test",
        "90/10 split;\n1-shot test",
        title_size=7.5, sub_size=6.4,
    )
    _draw_white_node(
        ax, 61.9, 8.0, 17.4, 7.4,
        "Precision & Stability",
        "bf16 forward +\nfp32 loss/grad",
        title_size=7.5, sub_size=6.4,
    )

    _arrow(ax, 70.6, 42.2, 70.6, 38.6, dashed=True)
    _arrow(ax, 70.6, 30.8, 70.6, 27.2)
    _arrow(ax, 70.6, 19.4, 70.6, 15.6)

    # Forward arrow (c) -> (d)
    _arrow(ax, 81.1, 29.8, 83.7, 29.8, lw=1.0)

    # ------------------------------------------------------------------
    # (d) Controlled Blocks A-E & Disaggregated Audit (Forest Green zone)
    # ------------------------------------------------------------------
    _draw_stage_container(
        ax, 84.0, 6.4, 18.8, 47.0,
        st.STAGE_COLORS["blocks"],
        "(d) Study Phases & Audit",
    )

    blocks = [
        ("1. MTL Transfer", "4 cohorts, 2 encoders"),
        ("2. Overlap Losses", "BCE, BCE+Dice, Focal-Tversky"),
        ("3. Gradient Optimization", "GradNorm & PCGrad vs Static"),
        ("4. PANDA Resolution", "256 → 512 px, providers"),
        ("5. Ablations", "Skip conn., Macenko stain"),
    ]
    by_top = 44.0
    for idx, (btitle, bsub) in enumerate(blocks):
        yb = by_top - idx * 6.9
        _draw_white_node(
            ax, 85.2, yb, 16.4, 5.5,
            btitle, bsub, title_size=6.8, sub_size=5.4,
        )
        if idx < len(blocks) - 1:
            _arrow(ax, 93.4, yb - 0.1, 93.4, yb - 1.3, lw=0.7)

    _arrow(ax, 93.4, by_top - 4 * 6.9 - 0.1, 93.4, 15.0, lw=0.7)
    _draw_white_node(
        ax, 85.2, 8.0, 16.4, 6.8,
        "Disaggregated Audit",
        r"$\overline{D}_{\mathrm{pos}}, \overline{D}_{1}$, 10k boot" + "\nMcNemar / Wilcoxon",
        title_size=7.0, sub_size=5.9,
    )

    # ------------------------------------------------------------------
    # Bottom Icon Legend Strip
    # ------------------------------------------------------------------
    handles = [
        Line2D([0], [0], color=st.SPINE_BLACK, lw=1.0, ls="-", label="Forward / loss flow"),
        Line2D([0], [0], color=st.SPINE_BLACK, lw=1.0, ls="--", label="Gradient probe"),
        Line2D([0], [0], color=st.SPINE_BLACK, lw=1.1, ls=":", label="Skip-gate ablation"),
        patches.Patch(facecolor=st.BG_WHITE, edgecolor=st.SPINE_BLACK, lw=0.85, label="Compute / audit module"),
        patches.Patch(facecolor=st.BG_WHITE, edgecolor=st.STAGE_COLORS["arch"], lw=1.1, ls="--", label="Stage container"),
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=5,
        frameon=True,
        facecolor=st.BG_WHITE,
        edgecolor="#CCCCCC",
        fontsize=7.1,
        handlelength=1.7,
        columnspacing=1.0,
    )

    return st.save_figure(fig, "fig1_architecture_protocol")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
