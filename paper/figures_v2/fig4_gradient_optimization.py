"""Figure 4 — Block C Multi-Task Gradient Optimization Dynamics (replaces old Table 6).

Three-panel publication figure built from ``results/final_registry.json`` and
per-fold ``grad_log.jsonl``:
  - (a) Paired outer-test deltas vs. Static (5:1) control for Classification
        Accuracy and Disaggregated Foreground Dice (95% bootstrap CIs + * / **).
  - (b) Dynamic GradNorm task-weight trajectories w_seg(t) and w_cls(t)
        across epochs (5-fold mean +/- SD) showing bounded simplex/canonical behavior.
  - (c) Shared-encoder gradient cosine similarity cos(g_cls, g_seg) trajectories
        across epochs with @best conflict rates.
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


def _select_block_c(registry: dict[str, Any]) -> dict[str, list[tuple[str, str, dict[str, Any], str]]]:
    methods = [
        ("Static 5:1", "static", st.NULL_GRAY),
        ("GN-Param", "gradnorm_param", st.TAB10[1]),
        ("GN-Canon", "gradnorm_canon", st.TAB10[4]),
        ("PCGrad", "pcgrad", st.TAB10[0]),
    ]
    out: dict[str, list[tuple[str, str, dict[str, Any], str]]] = {}
    for ds in ("panda", "tcga"):
        items = []
        for mlabel, gmeth, mcol in methods:
            cands = [f"{ds}_vgg16_joint"] if gmeth == "static" else [f"{ds}_vgg16_{gmeth}"]
            rid, rdict = st.resolve_run(
                registry, cands, dataset=ds, encoder="vgg16", task_mode="joint",
                seg_loss="default", grad_method=gmeth, no_skip_connections=False, no_macenko=True,
            )
            if rid and rdict:
                items.append((mlabel, rid, rdict, mcol))
        out[ds] = items
    return out


def _stars(p: float) -> str:
    if not math.isfinite(p):
        return ""
    if p < 1e-3:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 4 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    block_c = _select_block_c(registry)

    fig = plt.figure(figsize=(st.FIG_WIDTH, 4.2))
    outer = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.065, right=0.985, top=0.82, bottom=0.22,
        wspace=0.28, width_ratios=[1.15, 1.0, 1.05],
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    ax_c = fig.add_subplot(outer[0, 2])

    # ------------------------------------------------------------------
    # Panel (a): Paired Outer-Test Deltas vs. Static (5:1) Control
    # ------------------------------------------------------------------
    st.box_axes(ax_a, x_grid=True, y_grid=False)
    ax_a.axvline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)

    rows_a: list[tuple[str, str, dict[str, Any] | None]] = []
    for ds_key, ds_lbl in [("panda", "PANDA"), ("tcga", "TCGA")]:
        for mlabel, rid, rdict, _ in block_c.get(ds_key, []):
            if mlabel == "Static 5:1":
                continue
            rows_a.append((f"{ds_lbl} {mlabel}", rid, st.get_paired_record(registry, rid)))

    y_pos = np.arange(len(rows_a) - 1, -1, -1, dtype=float)
    all_x = [-2.0, 2.5]
    for idx, ((lbl, rid, pc), yc) in enumerate(zip(rows_a, y_pos)):
        if idx == 3:
            ax_a.axhline(yc + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
        if not pc:
            continue
        da = st.scale_delta_pct(pc.get("delta_acc"))
        daci = st.scale_delta_ci_pct(pc.get("delta_acc_ci95"))
        pa = st.safe_float(pc.get("mcnemar_midp"))
        if math.isfinite(da):
            lo_a, hi_a = daci if daci else (da, da)
            all_x.extend([lo_a, hi_a])
            st.plot_ci_errorbar(ax_a, da, yc + 0.15, xerr_bounds=(lo_a, hi_a),
                                color=st.TAB10[0], marker="o", markersize=5.0, zorder=4)
            if hi_a < 0.0:
                ax_a.text(lo_a - 0.12, yc + 0.15, f"{da:+.2f}{_stars(pa)}",
                          va="center", ha="right", fontsize=6.5, color=st.TAB10[0])
            else:
                ax_a.text(hi_a + 0.12, yc + 0.15, f"{da:+.2f}{_stars(pa)}",
                          va="center", ha="left", fontsize=6.5, color=st.TAB10[0])

        dd = st.scale_delta_pct(pc.get("delta_dice_fg"))
        ddci = st.scale_delta_ci_pct(pc.get("delta_dice_fg_ci95"))
        pd = st.safe_float(pc.get("wilcoxon_p_fg"))
        if math.isfinite(dd):
            lo_d, hi_d = ddci if ddci else (dd, dd)
            all_x.extend([lo_d, hi_d])
            st.plot_ci_errorbar(ax_a, dd, yc - 0.15, xerr_bounds=(lo_d, hi_d),
                                color=st.TAB10[3], marker="s", markersize=4.6, zorder=4)
            if hi_d < 0.0:
                ax_a.text(lo_d - 0.12, yc - 0.15, f"{dd:+.2f}{_stars(pd)}",
                          va="center", ha="right", fontsize=6.5, color=st.TAB10[3])
            else:
                ax_a.text(hi_d + 0.12, yc - 0.15, f"{dd:+.2f}{_stars(pd)}",
                          va="center", ha="left", fontsize=6.5, color=st.TAB10[3])

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=7.5)
    ax_a.set_xlim(min(all_x) - 1.45, max(all_x) + 1.55)
    ax_a.set_ylim(-0.6, len(rows_a) - 0.4)
    ax_a.set_xlabel(r"Paired $\Delta$ vs. Static 5:1 (pp)")
    a_leg = [
        Line2D([0], [0], color=st.TAB10[0], marker="o", ls="none", markersize=4.8, label=r"$\Delta$ Acc"),
        Line2D([0], [0], color=st.TAB10[3], marker="s", ls="none", markersize=4.6, label=r"$\Delta \overline{D}_{\mathrm{fg/pos}}$"),
    ]
    ax_a.legend(handles=a_leg, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, frameon=False, fontsize=7.5, columnspacing=1.0, handletextpad=0.3)

    # ------------------------------------------------------------------
    # Panel (b): Dynamic GradNorm Weight Trajectories w_seg(t)
    # ------------------------------------------------------------------
    st.box_axes(ax_b, x_grid=True, y_grid=True)
    ax_b.axhline(1.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.8, zorder=1)
    for ds_key, ls, ds_tag in [("panda", "-", "PANDA"), ("tcga", "--", "TCGA")]:
        for mlabel, rid, _, mcol in block_c.get(ds_key, []):
            if "GN-" not in mlabel:
                continue
            eps, ws_m, ws_s, wc_m, _ = st.load_grad_weights(rid)
            if eps.size == 0:
                continue
            ax_b.plot(eps, ws_m, color=mcol, linestyle=ls, linewidth=1.4,
                      label=f"{ds_tag} {mlabel} ($w_{{\\mathrm{{seg}}}}={ws_m[-1]:.2f}$)", zorder=3)
            ax_b.fill_between(eps, ws_m - ws_s, ws_m + ws_s, color=mcol, alpha=0.14, zorder=2)

    ax_b.set_ylim(0.65, 1.95)
    ax_b.set_xlabel("Epoch")
    ax_b.set_ylabel(r"GradNorm Weight $w_{\mathrm{seg}}$ ($w_{\mathrm{cls}}=2-w_{\mathrm{seg}}$)")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1,
                frameon=False, fontsize=6.8, handlelength=1.8, handletextpad=0.35)

    # ------------------------------------------------------------------
    # Panel (c): Cosine Similarity Trajectories
    # ------------------------------------------------------------------
    st.box_axes(ax_c, x_grid=True, y_grid=True)
    ax_c.axhline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.8, zorder=1)
    min_cos, max_cos = 0.0, 0.35
    for ds_key, ls, ds_tag in [("panda", "-", "PANDA"), ("tcga", "--", "TCGA")]:
        for mlabel, rid, rdict, mcol in block_c.get(ds_key, []):
            epochs, series = st.extract_grad_trajectory(rdict)
            if epochs.size == 0:
                continue
            cs = series.get("mean_cos_sim", np.array([]))
            valid = np.isfinite(cs)
            if not valid.any():
                continue
            min_cos = min(min_cos, float(np.min(cs[valid])))
            max_cos = max(max_cos, float(np.max(cs[valid])))
            ab = st.extract_grad_summary(rdict)
            conf_rate = st.safe_float(ab.get("conflict_rate"))
            c_txt = f" ({conf_rate:.2f})" if math.isfinite(conf_rate) else ""
            short_m = mlabel.replace("Static 5:1", "Static")
            ax_c.plot(epochs[valid], cs[valid], color=mcol, linestyle=ls, linewidth=1.25,
                      marker="o", markersize=2.2, label=f"{ds_tag} {short_m}{c_txt}", zorder=3)

    ax_c.set_ylim(min(-0.04, min_cos - 0.03), max(0.45, max_cos + 0.05))
    ax_c.set_xlabel("Epoch")
    ax_c.set_ylabel(r"$\cos(\mathbf{g}_{\mathrm{cls}}, \mathbf{g}_{\mathrm{seg}})$")
    ax_c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                frameon=False, fontsize=6.4, columnspacing=0.6, handlelength=1.4, handletextpad=0.3)

    fig.canvas.draw()
    for ax_p, plbl in [(ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)")]:
        pos = ax_p.get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1), 0.02, plbl,
            ha="center", va="bottom", fontfamily="serif", fontsize=10.0, fontweight="normal",
        )

    return st.save_figure(fig, "fig4_gradient_optimization")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
