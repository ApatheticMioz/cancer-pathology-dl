"""Elsevier AIIM Graphical Abstract (11 x 4.4 in, 2.5:1 horizontal banner).

Every quantitative value is loaded at runtime from ``results/final_registry.json``
and ``results/macenko_spectral_audit.json`` — zero hardcoded numbers.
Saved with ``tight=False`` (``bbox_inches=None``) into ``out/`` so the exact
2.5:1 (1328x531 aspect) page ratio is preserved.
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

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from paper.figures_v2 import style_aiim as st
else:
    from . import style_aiim as st


def _siim_summary(registry: dict[str, Any]) -> list[tuple[str, float, float, float]]:
    """Return [(label, dice_all1_pct, dice_pos_pct, norm_ratio)] for SIIM VGG16."""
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
    for lbl, cands, crit in specs:
        _, rdict = st.resolve_run(registry, cands, **crit)
        if rdict is None:
            continue
        dis = st.run_disagg(rdict)
        d1 = st.scale_pct(dis.get("dice_all_empty1"))
        dp = st.scale_pct(dis.get("dice_pos_only"))
        nr = st.safe_float(st.extract_grad_summary(rdict).get("norm_ratio"))
        rows.append((lbl, d1, dp, nr))
    return rows


def _panda_scaling_line(registry: dict[str, Any]) -> str:
    """Summarize PANDA 128 -> 512 px scaling from registry (raw images)."""
    parts = []
    for enc, tag in [("mobilenet_v2", "MNV2"), ("vgg16", "VGG16")]:
        _, r128 = st.resolve_run(
            registry,
            [f"panda_{enc}_joint", f"panda_{enc}_128px", f"panda_{enc}_128", f"panda_{enc}"],
            dataset="panda", encoder=enc, task_mode="joint", seg_loss="default",
            grad_method="static", img_size=128, no_skip_connections=False, no_macenko=True,
        )
        _, r512 = st.resolve_run(
            registry,
            [f"panda_{enc}_512px", f"panda_{enc}_512"],
            dataset="panda", encoder=enc, task_mode="joint", seg_loss="default",
            grad_method="static", img_size=512, no_skip_connections=False, no_macenko=True,
        )
        if r128 and r512:
            a0 = st.scale_pct(st.run_cls(r128).get("accuracy"))
            a1 = st.scale_pct(st.run_cls(r512).get("accuracy"))
            q0 = st.safe_float(st.run_cls(r128).get("qwk"))
            q1 = st.safe_float(st.run_cls(r512).get("qwk"))
            if all(math.isfinite(x) for x in (a0, a1, q0, q1)):
                parts.append(f"{tag}: Acc {a0:.1f}\u2192{a1:.1f}%, QWK {q0:.2f}\u2192{q1:.2f}")
    if parts:
        return "\n".join(parts)
    return "PANDA 128\u2192512 px scaling\n(awaiting registry)"


def _gradopt_line(registry: dict[str, Any]) -> str:
    """Summarize Block C gradient conflict / PCGrad / GradNorm findings."""
    conflicts = []
    for ds in ("panda", "tcga"):
        _, rdict = st.resolve_run(
            registry, [f"{ds}_vgg16_joint", f"{ds}_vgg16"],
            dataset=ds, encoder="vgg16", task_mode="joint", seg_loss="default",
            grad_method="static", no_skip_connections=False, no_macenko=True,
        )
        if rdict and rdict.get("grad_log"):
            cr = st.safe_float(rdict["grad_log"].get("conflict_rate"))
            if math.isfinite(cr):
                conflicts.append(f"{st.DATASET_LABELS[ds]} {cr * 100:.0f}%")
    if conflicts:
        return "Static 5:1 vs GradNorm-P/C & PCGrad\nConflict rate: " + ", ".join(conflicts)
    return "Static 5:1 vs GradNorm-P/C & PCGrad\n(awaiting registry)"


def _macenko_line(registry: dict[str, Any], spectral: dict[str, Any]) -> str:
    """Summarize Macenko spectral distortion & paired Dice delta."""
    strata = spectral.get("strata") or {}
    rad = strata.get("panda_radboud") or {}
    lap_p = st.safe_float((rad.get("laplacian_var") or {}).get("median_rel_pct_change"))
    od_p = st.safe_float((rad.get("od_var_total") or {}).get("median_rel_pct_change"))

    spec_part = (
        f"Radboud Lap +{lap_p:.0f}%, OD +{od_p:.0f}%"
        if (math.isfinite(lap_p) and math.isfinite(od_p))
        else "Spectral audit loaded"
    )
    runs = st.get_runs(registry)
    deltas = []
    for rid in ("pannuke_mobilenet_v2_macenko", "panda_mobilenet_v2_macenko"):
        rdict = runs.get(rid)
        if rdict is None:
            continue
        pr = st.get_paired_record(registry, rid)
        if pr and pr.get("delta_dice_fg") is not None:
            dfg = st.scale_delta_pct(pr["delta_dice_fg"])
            d1 = st.scale_delta_pct(pr.get("delta_dice_all_empty1"))
            if math.isfinite(dfg) and math.isfinite(d1):
                ds_lbl = "PanNuke" if "pannuke" in rid else "PANDA"
                deltas.append(
                    rf"{ds_lbl} $\Delta\overline{{D}}_{{\mathrm{{fg}}}}$ {dfg:+.1f} vs $\Delta\overline{{D}}_1$ {d1:+.1f} pp"
                )
                break
    if deltas:
        return f"{spec_part}\n{deltas[0]}"
    return spec_part


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    accent_col: str,
    title: str,
    body: str,
) -> None:
    card = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.022",
        facecolor=st.BG_WHITE, edgecolor=st.SPINE_BLACK, linewidth=0.85, zorder=2,
    )
    ax.add_patch(card)
    strip = patches.Rectangle(
        (x, y), 0.022, h,
        facecolor=accent_col, edgecolor="none", zorder=3,
    )
    ax.add_patch(strip)
    ax.text(
        x + 0.048, y + h * 0.74, title,
        ha="left", va="center", fontsize=7.8, color=st.SPINE_BLACK, zorder=4,
    )
    ax.text(
        x + 0.048, y + h * 0.31, body,
        ha="left", va="center", fontsize=6.7, color="#333333", linespacing=1.22, zorder=4,
    )


def build(
    registry_path: Path | None = None,
    spectral_path: Path | None = None,
) -> list[Path]:
    """Render the 10.0 x 4.0 in Graphical Abstract and save PDF + PNG."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    spectral = st.load_spectral_audit(spectral_path, registry=registry)

    fig = plt.figure(figsize=(st.FIG_WIDTH, 4.0))
    gs = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.06, right=0.985, top=0.78, bottom=0.14,
        wspace=0.14, width_ratios=[0.95, 1.15, 1.03],
    )

    # Top banner header
    fig.text(
        0.5, 0.94,
        "Disaggregated Multi-Task Evaluation & Gradient Audit in Medical Imaging",
        ha="center", va="center", fontsize=11.0, fontfamily="sans-serif", color=st.SPINE_BLACK,
    )

    # ------------------------------------------------------------------
    # Panel (a): Empty-Mask Illusion & Gradient Restoration (SIIM-ACR)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    st.box_axes(ax_a, x_grid=False, y_grid=True)
    siim_rows = _siim_summary(registry)
    if siim_rows:
        xs = np.arange(len(siim_rows), dtype=float)
        w = 0.34
        d1_vals = [r[1] if math.isfinite(r[1]) else 0.0 for r in siim_rows]
        dp_vals = [r[2] if math.isfinite(r[2]) else 0.0 for r in siim_rows]
        ax_a.bar(xs - w / 2, d1_vals, width=w, color=st.TAB10[0],
                 edgecolor=st.SPINE_BLACK, lw=0.6, label=r"Naive $\overline{D}_1$ (all)", zorder=3)
        ax_a.bar(xs + w / 2, dp_vals, width=w, color=st.TAB10[3],
                 edgecolor=st.SPINE_BLACK, lw=0.6, label=r"True $\overline{D}_+$ (pos)", zorder=3)
        for idx, (lbl, d1, dp, nr) in enumerate(siim_rows):
            if math.isfinite(nr):
                ax_a.text(idx, max(d1, dp) + 3.0, f"ratio {nr:.1f}x",
                          ha="center", va="bottom", fontsize=6.8, color="#333333")
        ax_a.set_xticks(xs)
        ax_a.set_xticklabels([r[0] for r in siim_rows], fontsize=7.5)
        ax_a.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            frameon=False,
            fontsize=6.8,
            columnspacing=0.8,
            handletextpad=0.3,
        )
    else:
        ax_a.text(
            0.5, 0.5,
            "SIIM-ACR: Pixel-BCE vs\nBatch BCE+Dice / Focal-Tversky\n(awaiting final_registry.json)",
            ha="center", va="center", transform=ax_a.transAxes,
            fontsize=7.5, color=st.NULL_GRAY,
        )
    ax_a.set_ylim(0.0, 98.0)
    ax_a.set_ylabel("SIIM-ACR Dice (%)")
    ax_a.set_title("(a) Empty-Mask Illusion & Recovery", fontsize=8.6, pad=22)

    # ------------------------------------------------------------------
    # Panel (b): Controlled Factorial Findings (Blocks A, C, D, E)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")
    ax_b.set_title("(b) Controlled Findings (Blocks A\u2013E)", fontsize=8.6, pad=20)

    _draw_card(
        ax_b, 0.02, 0.685, 0.96, 0.285, st.TAB10[0],
        "Blocks A & C: MTL Transfer & GradOpt",
        _gradopt_line(registry),
    )
    _draw_card(
        ax_b, 0.02, 0.35, 0.96, 0.285, st.TAB10[1],
        "Block D: PANDA Scaling (128 \u2192 512 px)",
        _panda_scaling_line(registry),
    )
    _draw_card(
        ax_b, 0.02, 0.015, 0.96, 0.285, st.TAB10[3],
        "Block E: Macenko Audit & Ablations",
        _macenko_line(registry, spectral),
    )

    # ------------------------------------------------------------------
    # Panel (c): Disaggregated AIIM Audit Protocol
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.0, 1.0)
    ax_c.axis("off")
    ax_c.set_title("(c) Disaggregated Audit Protocol", fontsize=9.2, pad=20)

    outer_c = patches.FancyBboxPatch(
        (0.02, 0.015), 0.96, 0.955,
        boxstyle="round,pad=0.01,rounding_size=0.03",
        facecolor=st.BG_WHITE, edgecolor=st.STAGE_COLORS["blocks"],
        linewidth=1.1, linestyle="--", zorder=1,
    )
    ax_c.add_patch(outer_c)

    pillars = [
        ("1", "Zero-Leakage Splits", "5-fold GroupKFold +\n90/10 inner-val"),
        ("2", "Disaggregated Dice", r"$\overline{D}_1 = \rho q_{\mathrm{empty}} + (1-\rho)\overline{D}_+$"),
        ("3", "Paired Inference", "10k cluster bootstrap +\nMcNemar / Wilcoxon"),
        ("4", "Gradient Probes", r"Shared $\cos(\mathbf{g}_c,\mathbf{g}_s)$ &" + "\nnorm ratio tracking"),
    ]
    y_starts = [0.76, 0.54, 0.31, 0.08]
    for (num, pt, pb), yp in zip(pillars, y_starts):
        badge = patches.FancyBboxPatch(
            (0.062, yp + 0.055), 0.056, 0.072,
            boxstyle="round,pad=0.004,rounding_size=0.015",
            facecolor=st.BG_WHITE, edgecolor=st.STAGE_COLORS["blocks"], linewidth=1.0, zorder=3,
        )
        ax_c.add_patch(badge)
        ax_c.text(0.090, yp + 0.091, num, ha="center", va="center",
                  fontsize=7.6, color=st.STAGE_COLORS["blocks"], zorder=4)
        ax_c.text(0.148, yp + 0.108, pt, ha="left", va="center",
                  fontsize=7.8, color=st.SPINE_BLACK, zorder=4)
        ax_c.text(0.148, yp + 0.032, pb, ha="left", va="center",
                  fontsize=6.8, color="#333333", linespacing=1.15, zorder=4)

    return st.save_figure(fig, "graphical_abstract", tight=False)


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
