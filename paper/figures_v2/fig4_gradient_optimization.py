"""Figure 4 — Block C Multi-Task Gradient Optimization Dynamics (replaces old Table 6).

Three-panel publication figure built from ``results/final_registry.json`` and
per-fold ``grad_log.jsonl``:
  - (a) Paired outer-test deltas vs. Static (5:1) control for Classification
        Accuracy and Disaggregated Foreground Dice (95% bootstrap CIs + * / **).
  - (b) Dynamic GradNorm task-weight trajectories w_seg(t) across epochs
        (5-fold mean +/- SD) showing bounded simplex/canonical adaptation.
  - (c) De-spaghettied 2-row cohort small-multiples (PANDA top, TCGA-LGG bottom)
        showing 5-fold median +/- IQR shared-encoder cos(g_cls, g_seg) trajectories.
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
        ("GradNorm (Param.)", "gradnorm_param", st.TAB10[1]),
        ("GradNorm (Canon.)", "gradnorm_canon", st.TAB10[4]),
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

    fig = plt.figure(figsize=(10.2, 4.35))
    outer = gridspec.GridSpec(
        1, 3, figure=fig,
        left=0.095, right=0.985, top=0.83, bottom=0.18,
        wspace=0.28, width_ratios=[1.15, 0.96, 1.08],
    )
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    inner_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 2], hspace=0.28)
    ax_c_panda = fig.add_subplot(inner_c[0, 0])
    ax_c_tcga = fig.add_subplot(inner_c[1, 0], sharex=ax_c_panda)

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
                                color=st.TAB10[0], marker="o", markersize=4.8, zorder=4)
            ax_a.text(
                (lo_a - 0.14) if hi_a < 0.0 else (hi_a + 0.14),
                yc + 0.15, f"{da:+.2f}{_stars(pa)}",
                va="center", ha="right" if hi_a < 0.0 else "left",
                fontsize=6.5, color=st.TAB10[0],
            )

        dd = st.scale_delta_pct(pc.get("delta_dice_fg"))
        ddci = st.scale_delta_ci_pct(pc.get("delta_dice_fg_ci95"))
        pd = st.safe_float(pc.get("wilcoxon_p_fg"))
        if math.isfinite(dd):
            lo_d, hi_d = ddci if ddci else (dd, dd)
            all_x.extend([lo_d, hi_d])
            st.plot_ci_errorbar(ax_a, dd, yc - 0.15, xerr_bounds=(lo_d, hi_d),
                                color=st.TAB10[3], marker="s", markersize=4.5, zorder=4)
            ax_a.text(
                (lo_d - 0.14) if hi_d < 0.0 else (hi_d + 0.14),
                yc - 0.15, f"{dd:+.2f}{_stars(pd)}",
                va="center", ha="right" if hi_d < 0.0 else "left",
                fontsize=6.5, color=st.TAB10[3],
            )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=7.4)
    ax_a.set_xlim(min(all_x) - 1.5, max(all_x) + 1.6)
    ax_a.set_ylim(-0.6, len(rows_a) - 0.4)
    ax_a.set_xlabel(r"Paired $\Delta$ vs. Static 5:1 (pp)")
    a_leg = [
        Line2D([0], [0], color=st.TAB10[0], marker="o", ls="none", markersize=4.8, label=r"$\Delta$ Acc"),
        Line2D([0], [0], color=st.TAB10[3], marker="s", ls="none", markersize=4.5, label=r"$\Delta \overline{D}_{\mathrm{fg/pos}}$"),
    ]
    ax_a.legend(handles=a_leg, loc="lower center", bbox_to_anchor=(0.5, 1.02),
                ncol=2, frameon=False, fontsize=7.4, columnspacing=1.0, handletextpad=0.3)

    # ------------------------------------------------------------------
    # Panel (b): Dynamic GradNorm Weight Trajectories w_seg(t)
    # ------------------------------------------------------------------
    st.box_axes(ax_b, x_grid=True, y_grid=True)
    ax_b.axhline(1.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.85, zorder=1)
    ax_b.text(1.0, 1.02, "Equal weight (1:1)", fontsize=6.0, color="#444444", va="bottom", ha="left")
    for ds_key, ls, ds_tag in [("panda", "-", "PANDA"), ("tcga", "--", "TCGA")]:
        for mlabel, rid, _, mcol in block_c.get(ds_key, []):
            if "GradNorm" not in mlabel:
                continue
            eps, ws_m, ws_s, _, _ = st.load_grad_weights(rid)
            if eps.size == 0:
                continue
            # Legend weight matches paper/macros_metrics.tex (\run...Wseg),
            # which is emitted from the registry's final_w_seg field.
            run_dict = st.get_runs(registry).get(rid, {})
            final_ws = st.safe_float((run_dict.get("grad_log") or {}).get("final_w_seg"))
            if not math.isfinite(final_ws):
                final_ws = float(ws_m[-1])
            ax_b.plot(eps, ws_m, color=mcol, linestyle=ls, linewidth=1.4,
                      label=f"{ds_tag} {mlabel} (final $w_{{\\mathrm{{seg}}}}={final_ws:.2f}$)", zorder=3)
            ax_b.fill_between(eps, ws_m - ws_s, ws_m + ws_s, color=mcol, alpha=0.14, zorder=2)

    ax_b.set_ylim(0.65, 1.95)
    ax_b.set_xlabel("Epoch")
    ax_b.set_ylabel(r"GradNorm Weight $w_{\mathrm{seg}}$ ($w_{\mathrm{cls}}=2-w_{\mathrm{seg}}$)")
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1,
                frameon=False, fontsize=6.6, handlelength=1.8, handletextpad=0.35)

    # ------------------------------------------------------------------
    # Panel (c): Cohort-Split 5-Fold Median +/- IQR Cosine Similarity
    # ------------------------------------------------------------------
    for ax_c, ds_key, ds_title in [
        (ax_c_panda, "panda", "PANDA (VGG16)"),
        (ax_c_tcga, "tcga", "TCGA-LGG (VGG16)"),
    ]:
        st.box_axes(ax_c, x_grid=True, y_grid=True)
        ax_c.axhline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.85, zorder=1)
        for mlabel, rid, rdict, mcol in block_c.get(ds_key, []):
            eps, fstats = st.load_grad_trajectory_folds(rid)
            if eps.size > 0:
                cs_m, cs_lo, cs_hi = fstats["mean_cos_sim"]
            else:
                eps, series = st.extract_grad_trajectory(rdict)
                cs_m = series.get("mean_cos_sim", np.array([]))
                cs_lo = cs_hi = None
            if eps.size == 0:
                continue
            valid = np.isfinite(cs_m)
            if not valid.any():
                continue
            ab = st.extract_grad_summary(rdict)
            conf_rate = st.safe_float(ab.get("conflict_rate"))
            c_txt = f" ({conf_rate:.0%})" if math.isfinite(conf_rate) else ""
            short_m = mlabel.replace("Static 5:1", "Static")
            ax_c.plot(eps[valid], cs_m[valid], color=mcol, linestyle="-", linewidth=1.3,
                      label=f"{short_m}{c_txt}", zorder=3)
            if cs_lo is not None and cs_hi is not None:
                ax_c.fill_between(eps[valid], cs_lo[valid], cs_hi[valid], color=mcol, alpha=0.14, zorder=2)

        ax_c.set_ylim(-0.04, 0.44)
        ax_c.set_title(f"{ds_title} (conflict rate in parentheses)", fontsize=7.2, pad=3)
        ax_c.legend(loc="upper right", ncol=2, frameon=True, facecolor=st.BG_WHITE,
                    edgecolor="#DDDDDD", framealpha=0.92, fontsize=5.7,
                    columnspacing=0.55, handlelength=1.1, handletextpad=0.25)

    plt.setp(ax_c_panda.get_xticklabels(), visible=False)
    ax_c_panda.set_ylabel(r"$\cos(\mathbf{g}_c, \mathbf{g}_s)$", fontsize=8.4)
    ax_c_tcga.set_ylabel(r"$\cos(\mathbf{g}_c, \mathbf{g}_s)$", fontsize=8.4)
    ax_c_tcga.set_xlabel("Epoch")

    fig.canvas.draw()
    for ax_p, plbl in [(ax_a, "(a)"), (ax_b, "(b)"), (ax_c_tcga, "(c)")]:
        pos = ax_p.get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1), 0.02, plbl,
            ha="center", va="bottom", fontfamily="serif", fontsize=10.0, fontweight="normal",
        )

    return st.save_figure(fig, "fig4_gradient_optimization")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
