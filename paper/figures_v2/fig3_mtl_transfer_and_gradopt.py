"""Figure 3 — Paired Multi-Task Transfer (Block A) & Gradient Optimization (Block C).

Two-panel publication figure built strictly from ``results/final_registry.json``:
  - (a) Paired MTL transfer Delta_MTL = (joint - cls_only) for accuracy (pp) and
        (joint - seg_only) for disaggregated foreground/positive Dice (pp) across
        all 4 cohorts x 2 encoders with 95% cluster-bootstrap CIs.
  - (b) Block C optimization methods (Static 5:1, GradNorm-Param, GradNorm-Canon,
        PCGrad) on PANDA & TCGA VGG16: outcome metrics (Acc, QWKx100, Disagg.
        Dice) on top, and shared-encoder gradient cosine / conflict trajectory
        across epochs on bottom.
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

_COHORTS = ["tcga", "panda", "siim", "pannuke"]
_ENCODERS = ["vgg16", "mobilenet_v2"]
_ENC_SHORT = {"vgg16": "VGG16", "mobilenet_v2": "MNV2"}


def _baseline_run(
    registry: dict[str, Any],
    dataset: str,
    encoder: str,
    task_mode: str,
) -> tuple[str | None, dict[str, Any] | None]:
    cands = [
        f"{dataset}_{encoder}_{task_mode}",
        f"{dataset}_{encoder}" if task_mode == "joint" else f"{dataset}_{encoder}_{task_mode}",
    ]
    return st.resolve_run(
        registry,
        cands,
        dataset=dataset,
        encoder=encoder,
        task_mode=task_mode,
        seg_loss="default",
        grad_method="static",
        no_skip_connections=False,
        no_macenko=(dataset != "siim"),
    )


def _paired_transfer_delta(
    registry: dict[str, Any],
    joint_id: str | None,
    joint_run: dict[str, Any] | None,
    single_id: str | None,
    single_run: dict[str, Any] | None,
    kind: str,  # "acc" or "dice_fg"
) -> tuple[float, float, float] | None:
    """Compute (delta_pp, ci_lo_pp, ci_hi_pp) for (joint - single)."""
    if joint_id is None or joint_run is None or single_id is None or single_run is None:
        return None

    # 1. Paired comparison stored on single_id (arm=single, control=joint) -> negate
    p_single = st.get_paired_record(registry, single_id)
    if p_single and p_single.get("control") == joint_id:
        val = p_single.get("delta_acc" if kind == "acc" else "delta_dice_fg")
        ci = p_single.get("delta_acc_ci95" if kind == "acc" else "delta_dice_fg_ci95")
        if val is not None and math.isfinite(float(val)):
            d = -st.scale_delta_pct(val)
            if ci is not None:
                return (d, -st.scale_delta_pct(ci[1]), -st.scale_delta_pct(ci[0]))
            return (d, d, d)

    # 2. Paired comparison stored on joint_id (arm=joint, control=single)
    p_joint = st.get_paired_record(registry, joint_id)
    if p_joint and p_joint.get("control") == single_id:
        val = p_joint.get("delta_acc" if kind == "acc" else "delta_dice_fg")
        ci = p_joint.get("delta_acc_ci95" if kind == "acc" else "delta_dice_fg_ci95")
        if val is not None and math.isfinite(float(val)):
            d = st.scale_delta_pct(val)
            if ci is not None:
                return (d, st.scale_delta_pct(ci[0]), st.scale_delta_pct(ci[1]))
            return (d, d, d)

    # 3. Fallback: unpaired mean difference + fold SE approximation
    if kind == "acc":
        vj = st.scale_pct(st.run_cls(joint_run).get("accuracy"))
        vs = st.scale_pct(st.run_cls(single_run).get("accuracy"))
        sdj = st.scale_pct(st.run_cls(joint_run).get("sd_accuracy"))
        sds = st.scale_pct(st.run_cls(single_run).get("sd_accuracy"))
    else:
        dj, ds = st.run_disagg(joint_run), st.run_disagg(single_run)
        key = "dice_pos_only" if dj.get("dice_pos_only") is not None else "dice_fg_present"
        vj = st.scale_pct(dj.get(key))
        vs = st.scale_pct(ds.get(key))
        sdj = st.scale_pct(dj.get(f"sd_{key}"))
        sds = st.scale_pct(ds.get(f"sd_{key}"))

    if not (math.isfinite(vj) and math.isfinite(vs)):
        return None
    d = vj - vs
    kj = max(1, int(st.run_stats(joint_run).get("n_folds_completed", 5)))
    ks = max(1, int(st.run_stats(single_run).get("n_folds_completed", 5)))
    if math.isfinite(sdj) and math.isfinite(sds):
        se = math.sqrt((sdj ** 2) / kj + (sds ** 2) / ks)
        return (d, d - 1.96 * se, d + 1.96 * se)
    return (d, d, d)


def _select_block_c_runs(
    registry: dict[str, Any],
) -> dict[str, list[tuple[str, str, dict[str, Any], str]]]:
    """Return {dataset: [(method_label, run_id, run_dict, color), ...]} for VGG16."""
    methods = [
        ("Static", "static", st.NULL_GRAY),
        ("GN-P", "gradnorm_param", st.TAB10[1]),
        ("GN-C", "gradnorm_canon", st.TAB10[4]),
        ("PCGrad", "pcgrad", st.TAB10[0]),
    ]
    out: dict[str, list[tuple[str, str, dict[str, Any], str]]] = {}
    for ds in ("panda", "tcga"):
        items = []
        for mlabel, gmeth, mcol in methods:
            cands = (
                [f"{ds}_vgg16_joint", f"{ds}_vgg16"]
                if gmeth == "static"
                else [f"{ds}_vgg16_{gmeth}"]
            )
            rid, rdict = st.resolve_run(
                registry,
                cands,
                dataset=ds,
                encoder="vgg16",
                task_mode="joint",
                seg_loss="default",
                grad_method=gmeth,
                no_skip_connections=False,
                no_macenko=True,
            )
            if rid is not None and rdict is not None:
                items.append((mlabel, rid, rdict, mcol))
        out[ds] = items
    return out


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 3 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)

    fig = plt.figure(figsize=(12.2, 5.4))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.055, right=0.985, top=0.87, bottom=0.18,
        wspace=0.23, width_ratios=[1.0, 1.32],
    )
    ax_a = fig.add_subplot(outer[0, 0])
    inner_b = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0, 1], hspace=0.68, height_ratios=[1.05, 1.05],
    )
    ax_b_top = fig.add_subplot(inner_b[0, 0])
    ax_b_bot = fig.add_subplot(inner_b[1, 0])

    # ------------------------------------------------------------------
    # Panel (a): Paired MTL Transfer Delta_MTL across 4 cohorts x 2 encoders
    # ------------------------------------------------------------------
    st.box_axes(ax_a, x_grid=False, y_grid=True)
    ax_a.axhline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.9, zorder=1)

    x_ticks, x_labels = [], []
    any_a = False
    pos_idx = 0
    for c_idx, ds in enumerate(_COHORTS):
        if c_idx > 0:
            ax_a.axvline(pos_idx - 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.9, zorder=1)
        for enc in _ENCODERS:
            j_id, j_run = _baseline_run(registry, ds, enc, "joint")
            c_id, c_run = _baseline_run(registry, ds, enc, "cls_only")
            s_id, s_run = _baseline_run(registry, ds, enc, "seg_only")

            d_acc = _paired_transfer_delta(registry, j_id, j_run, c_id, c_run, "acc")
            d_seg = _paired_transfer_delta(registry, j_id, j_run, s_id, s_run, "dice_fg")
            mk = st.ENCODER_MARKERS[enc]

            if d_acc is not None:
                any_a = True
                st.plot_ci_errorbar(
                    ax_a, pos_idx - 0.16, d_acc[0], d_acc[1], d_acc[2],
                    color=st.TAB10[0], marker=mk, markersize=5.5, zorder=4,
                )
            if d_seg is not None:
                any_a = True
                st.plot_ci_errorbar(
                    ax_a, pos_idx + 0.16, d_seg[0], d_seg[1], d_seg[2],
                    color=st.TAB10[3], marker=mk, markersize=5.5, zorder=4,
                )

            x_ticks.append(pos_idx)
            x_labels.append(f"{st.DATASET_LABELS[ds]} ({_ENC_SHORT[enc]})")
            pos_idx += 1

    ax_a.set_xticks(x_ticks)
    ax_a.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=7.4)
    ax_a.set_xlim(-0.6, len(x_ticks) - 0.4)
    ax_a.set_ylabel(r"Paired MTL Transfer $\Delta_{\mathrm{MTL}}$ (pp)")

    if any_a:
        leg_handles = [
            Line2D([0], [0], color=st.TAB10[0], marker="o", ls="none", markersize=5.2,
                   label=r"$\Delta$ Acc (joint $-$ cls_only)"),
            Line2D([0], [0], color=st.TAB10[3], marker="o", ls="none", markersize=5.2,
                   label=r"$\Delta \overline{D}_{\mathrm{fg}}$ (joint $-$ seg_only)"),
            Line2D([0], [0], color=st.SPINE_BLACK, marker="o", ls="none", markersize=5.0,
                   label="VGG16"),
            Line2D([0], [0], color=st.SPINE_BLACK, marker="s", ls="none", markersize=5.0,
                   label="MobileNetV2"),
        ]
        ax_a.legend(
            handles=leg_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
            frameon=False,
            fontsize=7.2,
            columnspacing=1.0,
            handletextpad=0.35,
        )
    else:
        ax_a.set_ylim(-10.0, 10.0)
        ax_a.text(
            0.5, 0.52, "Awaiting Block A paired MTL runs\nin final_registry.json",
            ha="center", va="center", transform=ax_a.transAxes,
            fontsize=8.2, color=st.NULL_GRAY,
        )

    # ------------------------------------------------------------------
    # Panel (b) Top: Block C Optimization Outcomes (PANDA & TCGA VGG16)
    # ------------------------------------------------------------------
    st.box_axes(ax_b_top, x_grid=False, y_grid=True)
    st.box_axes(ax_b_bot, x_grid=True, y_grid=True)

    block_c = _select_block_c_runs(registry)
    panda_c = block_c.get("panda", [])
    tcga_c = block_c.get("tcga", [])

    if panda_c or tcga_c:
        bar_x = []
        bar_labels = []
        cursor = 0
        width = 0.25

        for mlabel, rid, rdict, _ in panda_c:
            cls_s = st.run_cls(rdict)
            dis_s = st.run_disagg(rdict)
            acc_v = st.scale_pct(cls_s.get("accuracy"))
            dfg_v = st.scale_pct(dis_s.get("dice_fg_present"))
            qwk_v = st.scale_pct(cls_s.get("qwk"))

            for val, offset, col, ci_k in [
                (acc_v, -width, st.TAB10[0], "acc"),
                (dfg_v, 0.0, st.TAB10[1], "dice_fg"),
                (qwk_v, width, st.TAB10[2], "qwk"),
            ]:
                if math.isfinite(val):
                    ci = st.scale_ci_pct(st.get_ci(rdict, ci_k))
                    elo = max(0.0, val - ci[0]) if ci else 0.0
                    ehi = max(0.0, ci[1] - val) if ci else 0.0
                    ax_b_top.bar(
                        cursor + offset, val, width=width, color=col,
                        edgecolor=st.SPINE_BLACK, linewidth=0.5, zorder=3,
                    )
                    if ci:
                        ax_b_top.errorbar(
                            cursor + offset, val, yerr=[[elo], [ehi]],
                            fmt="none", ecolor=st.SPINE_BLACK, elinewidth=0.75, capsize=1.8, zorder=4,
                        )
            bar_x.append(cursor)
            bar_labels.append(f"PANDA\n{mlabel}")
            cursor += 1

        if panda_c and tcga_c:
            ax_b_top.axvline(cursor - 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=1.0, zorder=1)

        for mlabel, rid, rdict, _ in tcga_c:
            cls_s = st.run_cls(rdict)
            dis_s = st.run_disagg(rdict)
            acc_v = st.scale_pct(cls_s.get("accuracy"))
            dpos_v = st.scale_pct(dis_s.get("dice_pos_only"))

            for val, offset, col, ci_k in [
                (acc_v, -width * 0.55, st.TAB10[0], "acc"),
                (dpos_v, width * 0.55, st.TAB10[1], "dice_fg"),
            ]:
                if math.isfinite(val):
                    ci = st.scale_ci_pct(st.get_ci(rdict, ci_k))
                    elo = max(0.0, val - ci[0]) if ci else 0.0
                    ehi = max(0.0, ci[1] - val) if ci else 0.0
                    ax_b_top.bar(
                        cursor + offset, val, width=width, color=col,
                        edgecolor=st.SPINE_BLACK, linewidth=0.5, zorder=3,
                    )
                    if ci:
                        ax_b_top.errorbar(
                            cursor + offset, val, yerr=[[elo], [ehi]],
                            fmt="none", ecolor=st.SPINE_BLACK, elinewidth=0.75, capsize=1.8, zorder=4,
                        )
            bar_x.append(cursor)
            bar_labels.append(f"TCGA\n{mlabel}")
            cursor += 1

        ax_b_top.set_xticks(bar_x)
        ax_b_top.set_xticklabels(bar_labels, rotation=0, ha="center", fontsize=6.9)
        ax_b_top.set_ylim(0.0, 105.0)
        b_top_handles = [
            plt.Rectangle((0, 0), 1, 1, fc=st.TAB10[0], ec=st.SPINE_BLACK, lw=0.5, label="Accuracy (%)"),
            plt.Rectangle((0, 0), 1, 1, fc=st.TAB10[1], ec=st.SPINE_BLACK, lw=0.5, label=r"Disagg. $\overline{D}_{\mathrm{fg}}$ (%)"),
            plt.Rectangle((0, 0), 1, 1, fc=st.TAB10[2], ec=st.SPINE_BLACK, lw=0.5, label=r"QWK ($\times 100$, PANDA)"),
        ]
        ax_b_top.legend(
            handles=b_top_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=3,
            frameon=False,
            fontsize=7.0,
            columnspacing=1.0,
            handletextpad=0.35,
        )
    else:
        ax_b_top.text(
            0.5, 0.5, "Awaiting Block C optimization runs",
            ha="center", va="center", transform=ax_b_top.transAxes,
            fontsize=8.0, color=st.NULL_GRAY,
        )
    ax_b_top.set_ylabel("Metric (%)")

    # ------------------------------------------------------------------
    # Panel (b) Bottom: Cosine Similarity / Conflict Trajectory (per_epoch)
    # ------------------------------------------------------------------
    ax_b_bot.axhline(0.0, color=st.SPINE_BLACK, linestyle="--", linewidth=0.8, zorder=1)
    plotted_b_bot = False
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
            plotted_b_bot = True
            min_cos = min(min_cos, float(np.min(cs[valid])))
            max_cos = max(max_cos, float(np.max(cs[valid])))
            conf_rate = st.safe_float((rdict.get("grad_log") or {}).get("conflict_rate"))
            c_txt = f" ({conf_rate * 100:.0f}%)" if math.isfinite(conf_rate) else ""
            ax_b_bot.plot(
                epochs[valid], cs[valid],
                color=mcol, linestyle=ls, linewidth=1.35, marker="o", markersize=2.6,
                label=f"{ds_tag} {mlabel}{c_txt}", zorder=3,
            )

    if plotted_b_bot:
        ax_b_bot.set_ylim(min(-0.04, min_cos - 0.04), max(0.45, max_cos + 0.06))
        ax_b_bot.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.03),
            ncol=4,
            frameon=False,
            fontsize=6.0,
            columnspacing=0.65,
            handlelength=1.4,
            handletextpad=0.3,
        )
    else:
        ax_b_bot.set_ylim(-0.5, 0.5)
        ax_b_bot.text(
            0.5, 0.5, "Awaiting grad_log per_epoch trajectories",
            ha="center", va="center", transform=ax_b_bot.transAxes,
            fontsize=8.0, color=st.NULL_GRAY,
        )
    ax_b_bot.set_xlabel("Epoch")
    ax_b_bot.set_ylabel(r"$\cos(\mathbf{g}_{\mathrm{cls}}, \mathbf{g}_{\mathrm{seg}})$")

    # Align (a) and (b) at the exact same figure y baseline
    fig.canvas.draw()
    for ax_p, plbl in [(ax_a, "(a)"), (ax_b_bot, "(b)")]:
        pos = ax_p.get_position()
        fig.text(
            0.5 * (pos.x0 + pos.x1), 0.025, plbl,
            ha="center", va="bottom", fontfamily="serif", fontsize=9.0, fontweight="normal",
        )

    return st.save_figure(fig, "fig3_mtl_transfer_and_gradopt")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
