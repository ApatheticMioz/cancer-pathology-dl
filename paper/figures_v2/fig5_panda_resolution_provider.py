"""Figure 5 — PANDA Resolution Scaling & Absent-Class Dice Inflation (replaces Table 7).

Two-panel publication figure built from ``results/final_registry.json``:
  - (a) Resolution scaling (128 -> 256 -> 512 px) across MobileNetV2 and VGG16
        for Accuracy (%), QWK, and present-foreground Dice (%) with 95% CIs.
  - (b) Absent-class channel-credit inflation (D_1 vs D_fg vs D_0) across
        resolutions alongside Karolinska vs. Radboud stratification at 512 px.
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

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from paper.figures_v2 import style_aiim as st
else:
    from . import style_aiim as st

_RESOLUTIONS = [128, 256, 512]
_ENCODERS = ["vgg16", "mobilenet_v2"]


def _panda_joint_by_res(registry: dict[str, Any]) -> dict[tuple[str, int], tuple[str, dict[str, Any]]]:
    found: dict[tuple[str, int], tuple[str, dict[str, Any]]] = {}
    for enc in _ENCODERS:
        for res in _RESOLUTIONS:
            cands = [f"panda_{enc}_{res}px"] if res != 128 else [f"panda_{enc}_joint"]
            rid, rdict = st.resolve_run(
                registry, cands, dataset="panda", encoder=enc, task_mode="joint",
                seg_loss="default", grad_method="static", img_size=res,
                no_skip_connections=False, no_macenko=True,
            )
            if rid and rdict:
                found[(enc, res)] = (rid, rdict)
    return found


def _pad_ylim(ax: plt.Axes, lows: list[float], highs: list[float], pad_frac: float = 0.24) -> None:
    vals = [v for v in lows + highs if math.isfinite(v)]
    if not vals:
        return
    vmin, vmax = min(vals), max(vals)
    span = max(vmax - vmin, 0.05 if vmax <= 1.0 else 5.0)
    ax.set_ylim(vmin - span * pad_frac, vmax + span * pad_frac)


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 5 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    by_res = _panda_joint_by_res(registry)

    fig = plt.figure(figsize=(st.FIG_WIDTH, 4.2))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.065, right=0.985, top=0.83, bottom=0.23,
        wspace=0.23, width_ratios=[0.95, 1.38],
    )
    inner_a = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0, 0], hspace=0.14)
    ax_acc = fig.add_subplot(inner_a[0, 0])
    ax_qwk = fig.add_subplot(inner_a[1, 0], sharex=ax_acc)
    ax_dfg = fig.add_subplot(inner_a[2, 0], sharex=ax_acc)

    inner_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.30, width_ratios=[1.15, 1.05])
    ax_b_inf = fig.add_subplot(inner_b[0, 0])
    ax_b_prv = fig.add_subplot(inner_b[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Resolution scaling 128 -> 256 -> 512 px
    # ------------------------------------------------------------------
    x_pos = np.arange(len(_RESOLUTIONS), dtype=float)
    for ax_m, ylabel in [(ax_acc, "Accuracy (%)"), (ax_qwk, "QWK"), (ax_dfg, r"$\overline{D}_{\mathrm{fg}}$ (%)")]:
        st.box_axes(ax_m, x_grid=True, y_grid=True)
        ax_m.set_ylabel(ylabel, fontsize=8.4)

    enc_colors = {"vgg16": st.TAB10[1], "mobilenet_v2": st.TAB10[0]}
    bounds_acc: tuple[list[float], list[float]] = ([], [])
    bounds_qwk: tuple[list[float], list[float]] = ([], [])
    bounds_dfg: tuple[list[float], list[float]] = ([], [])

    for enc in _ENCODERS:
        xs_e, accs, acc_lo, acc_hi = [], [], [], []
        qwks, qwk_lo, qwk_hi = [], [], []
        dfgs, dfg_lo, dfg_hi = [], [], []
        for idx, res in enumerate(_RESOLUTIONS):
            pair = by_res.get((enc, res))
            if pair is None:
                continue
            _, rdict = pair
            cls_s, dis_s = st.run_cls(rdict), st.run_disagg(rdict)
            a_v = st.scale_pct(cls_s.get("accuracy"))
            q_v = st.safe_float(cls_s.get("qwk"))
            d_v = st.scale_pct(dis_s.get("dice_fg_present"))

            xs_e.append(float(idx) + (-0.04 if enc == "vgg16" else 0.04))
            accs.append(a_v)
            aci = st.scale_ci_pct(st.get_ci(rdict, "acc"))
            acc_lo.append(aci[0] if aci else a_v)
            acc_hi.append(aci[1] if aci else a_v)

            qwks.append(q_v)
            qsd = st.safe_float(cls_s.get("sd_qwk"))
            qwk_lo.append(q_v - qsd if math.isfinite(qsd) else q_v)
            qwk_hi.append(q_v + qsd if math.isfinite(qsd) else q_v)

            dfgs.append(d_v)
            dci = st.scale_ci_pct(st.get_ci(rdict, "dice_fg"))
            dfg_lo.append(dci[0] if dci else d_v)
            dfg_hi.append(dci[1] if dci else d_v)

        if xs_e:
            col, mk, lbl = enc_colors[enc], st.ENCODER_MARKERS[enc], st.ENCODER_LABELS[enc]
            bounds_acc[0].extend(acc_lo); bounds_acc[1].extend(acc_hi)
            bounds_qwk[0].extend(qwk_lo); bounds_qwk[1].extend(qwk_hi)
            bounds_dfg[0].extend(dfg_lo); bounds_dfg[1].extend(dfg_hi)
            for ax_m, vals, lo, hi in [(ax_acc, accs, acc_lo, acc_hi), (ax_qwk, qwks, qwk_lo, qwk_hi), (ax_dfg, dfgs, dfg_lo, dfg_hi)]:
                st.plot_ci_errorbar(ax_m, xs_e, vals, lo, hi, color=col, marker=mk, markersize=5.0,
                                    linestyle="-", label=lbl if ax_m is ax_acc else None)

    _pad_ylim(ax_acc, *bounds_acc)
    _pad_ylim(ax_qwk, *bounds_qwk)
    _pad_ylim(ax_dfg, *bounds_dfg)
    ax_acc.legend(loc="lower center", bbox_to_anchor=(0.5, 1.05), ncol=2, frameon=False, fontsize=7.6)
    plt.setp(ax_acc.get_xticklabels(), visible=False)
    plt.setp(ax_qwk.get_xticklabels(), visible=False)
    ax_dfg.set_xticks(x_pos)
    ax_dfg.set_xticklabels([f"{r} px" for r in _RESOLUTIONS], fontsize=8.0)
    ax_dfg.set_xlim(-0.35, len(_RESOLUTIONS) - 0.65)
    ax_dfg.set_xlabel("Input Resolution")

    # ------------------------------------------------------------------
    # Panel (b) Left: Absent-Class Channel-Credit Inflation
    # ------------------------------------------------------------------
    st.box_axes(ax_b_inf, x_grid=False, y_grid=True)
    inf_items = sorted(by_res.items(), key=lambda kv: (kv[0][1], kv[0][0]))
    xi = np.arange(len(inf_items), dtype=float)
    w = 0.25
    for key, lbl, col, off in [
        ("dice_all_empty1", r"$\overline{D}_1$ (e=1)", st.TAB10[0], -w),
        ("dice_fg_present", r"$\overline{D}_{\mathrm{fg}}$ (fg)", st.TAB10[3], 0.0),
        ("dice_all_empty0", r"$\overline{D}_0$ (e=0)", st.TAB10[4], w),
    ]:
        vals = [st.scale_pct(st.run_disagg(rdict).get(key)) for _, (_, rdict) in inf_items]
        ax_b_inf.bar(xi + off, vals, width=w, color=col, edgecolor=st.SPINE_BLACK, linewidth=0.5, label=lbl, zorder=3)
    for k in range(len(inf_items) - 1):
        ax_b_inf.axvline(k + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.8, zorder=1)
    ax_b_inf.set_xticks(xi)
    ax_b_inf.set_xticklabels([f"{'V16' if e == 'vgg16' else 'MNV2'} {r}" for (e, r), _ in inf_items],
                             rotation=30, ha="right", fontsize=7.4)
    ax_b_inf.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
                    fontsize=6.8, columnspacing=0.6, handletextpad=0.25)
    ax_b_inf.set_ylim(0.0, 102.0)
    ax_b_inf.set_ylabel("Dice Score (%)")
    ax_b_inf.set_title("Absent-Class Inflation", fontsize=8.8, pad=22)

    # ------------------------------------------------------------------
    # Panel (b) Right: Provider Stratification (512 px)
    # ------------------------------------------------------------------
    st.box_axes(ax_b_prv, x_grid=False, y_grid=True)
    groups_x, groups_lbl = [], []
    g_idx, w_p = 0, 0.20
    m_specs = [
        ("acc", "Acc", st.TAB10[0], -1.5 * w_p),
        ("qwk", r"QWK$\times$100", st.TAB10[2], -0.5 * w_p),
        ("dice_fg", r"$\overline{D}_{\mathrm{fg}}$", st.TAB10[1], 0.5 * w_p),
        ("dice_e1", r"$\overline{D}_1$", st.TAB10[3], 1.5 * w_p),
    ]
    first_group = True
    for enc, short_enc in [("vgg16", "V16"), ("mobilenet_v2", "MNV2")]:
        _, rdict = by_res[(enc, 512)]
        ps = st.run_stats(rdict)["provider_stratified"]
        for prov_key, prov_name in [("karolinska", "Karol."), ("radboud", "Radb.")]:
            pdat = ps[prov_key]
            vals_map = {
                "acc": st.scale_pct(pdat["accuracy"]),
                "qwk": st.scale_pct(pdat["qwk"]),
                "dice_fg": st.scale_pct(pdat["dice_fg_present"]),
                "dice_e1": st.scale_pct(pdat["dice_all_empty1"]),
            }
            for mkey, mlbl, mcol, moff in m_specs:
                v = vals_map[mkey]
                ax_b_prv.bar(g_idx + moff, v, width=w_p, color=mcol, edgecolor=st.SPINE_BLACK,
                             linewidth=0.5, label=mlbl if first_group else None, zorder=3)
                if mkey in ("dice_fg", "dice_e1"):
                    ax_b_prv.text(g_idx + moff, v + 1.5, f"{v:.0f}", ha="center", va="bottom",
                                  fontsize=5.8, color=st.SPINE_BLACK, zorder=5)
            first_group = False
            groups_x.append(g_idx)
            groups_lbl.append(f"{prov_name} ({short_enc} 512)")
            g_idx += 1
    for k in range(len(groups_x) - 1):
        ax_b_prv.axvline(k + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.8, zorder=1)
    ax_b_prv.set_xticks(groups_x)
    ax_b_prv.set_xticklabels(groups_lbl, rotation=30, ha="right", fontsize=7.4)
    ax_b_prv.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False,
                    fontsize=6.6, columnspacing=0.5, handletextpad=0.22)
    ax_b_prv.set_ylim(0.0, 102.0)
    ax_b_prv.set_ylabel("Score (%)")
    ax_b_prv.set_title("Provider Stratification (512 px)", fontsize=8.8, pad=22)

    fig.canvas.draw()
    pos_dfg = ax_dfg.get_position()
    fig.text(0.5 * (pos_dfg.x0 + pos_dfg.x1), 0.02, "(a)", ha="center", va="bottom",
             fontfamily="serif", fontsize=10.0, fontweight="normal")
    b_center = 0.5 * (ax_b_inf.get_position().x0 + ax_b_prv.get_position().x1)
    fig.text(b_center, 0.02, "(b)", ha="center", va="bottom",
             fontfamily="serif", fontsize=10.0, fontweight="normal")

    return st.save_figure(fig, "fig5_panda_resolution_provider")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
