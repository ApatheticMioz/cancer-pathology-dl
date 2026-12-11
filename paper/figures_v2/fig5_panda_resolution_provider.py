"""Figure 5 — PANDA Resolution Scaling & Absent-Class Dice Inflation (replaces Table 7).

Two-panel publication figure built from ``results/final_registry.json``:
  - (a) Resolution scaling (128 -> 256 -> 512 px) across MobileNetV2 and VGG16
        for Accuracy (%, 95% CI), QWK (+/- 1 SD), and present-foreground Dice (%, 95% CI).
  - (b) Left: Connected range/dot progression (D_0 -> D_fg -> D_1) across
        resolutions replacing the 18-bar wall.
        Right: Two-row provider slopegraph at 512 px (Karolinska -> Radboud)
        with native QWK (top) rising while Dice D_1 / D_fg (bottom) fall.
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

    fig = plt.figure(figsize=(10.4, 4.4))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.065, right=0.985, top=0.81, bottom=0.19,
        wspace=0.22, width_ratios=[0.95, 1.48],
    )
    inner_a = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0, 0], hspace=0.14)
    ax_acc = fig.add_subplot(inner_a[0, 0])
    ax_qwk = fig.add_subplot(inner_a[1, 0], sharex=ax_acc)
    ax_dfg = fig.add_subplot(inner_a[2, 0], sharex=ax_acc)

    inner_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.30, width_ratios=[1.12, 1.0])
    ax_b_inf = fig.add_subplot(inner_b[0, 0])
    inner_b_prv = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=inner_b[0, 1], hspace=0.18, height_ratios=[0.9, 1.2])
    ax_b_qwk = fig.add_subplot(inner_b_prv[0, 0])
    ax_b_dice = fig.add_subplot(inner_b_prv[1, 0], sharex=ax_b_qwk)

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
                st.plot_ci_errorbar(ax_m, xs_e, vals, lo, hi, color=col, marker=mk, markersize=4.8,
                                    linestyle="-", label=lbl if ax_m is ax_acc else None)

    _pad_ylim(ax_acc, *bounds_acc)
    _pad_ylim(ax_qwk, *bounds_qwk)
    _pad_ylim(ax_dfg, *bounds_dfg)
    ax_acc.legend(loc="lower center", bbox_to_anchor=(0.5, 1.05), ncol=2, frameon=False, fontsize=7.5)
    plt.setp(ax_acc.get_xticklabels(), visible=False)
    plt.setp(ax_qwk.get_xticklabels(), visible=False)
    ax_dfg.set_xticks(x_pos)
    ax_dfg.set_xticklabels([f"{r} px" for r in _RESOLUTIONS], fontsize=8.0)
    ax_dfg.set_xlim(-0.35, len(_RESOLUTIONS) - 0.65)
    ax_dfg.set_xlabel("Input Resolution")

    # ------------------------------------------------------------------
    # Panel (b) Left: Connected Dot Range (D_0 -> D_fg -> D_1)
    # ------------------------------------------------------------------
    st.box_axes(ax_b_inf, x_grid=False, y_grid=True)
    inf_order = [("mobilenet_v2", 128), ("mobilenet_v2", 256), ("mobilenet_v2", 512),
                 ("vgg16", 128), ("vgg16", 256), ("vgg16", 512)]
    inf_items = [(k, by_res[k]) for k in inf_order if k in by_res]
    xi = np.arange(len(inf_items), dtype=float)

    for idx, ((enc, res), (_, rdict)) in enumerate(inf_items):
        dis = st.run_disagg(rdict)
        d0 = st.scale_pct(dis.get("dice_all_empty0"))
        dfg = st.scale_pct(dis.get("dice_fg_present"))
        d1 = st.scale_pct(dis.get("dice_all_empty1"))
        ax_b_inf.plot([idx, idx], [d0, d1], color="#B0B0B0", linewidth=2.0, zorder=2)
        ax_b_inf.scatter([idx], [d1], color=st.TAB10[0], marker="s", s=34, edgecolors=st.SPINE_BLACK, lw=0.45,
                         label=r"$\overline{D}_{1}$ (empty=1)" if idx == 0 else None, zorder=4)
        ax_b_inf.scatter([idx], [dfg], color=st.TAB10[3], marker="o", s=36, edgecolors=st.SPINE_BLACK, lw=0.45,
                         label=r"$\overline{D}_{\mathrm{fg}}$ (fg)" if idx == 0 else None, zorder=4)
        ax_b_inf.scatter([idx], [d0], color=st.TAB10[4], marker="D", s=30, edgecolors=st.SPINE_BLACK, lw=0.45,
                         label=r"$\overline{D}_{0}$ (empty=0)" if idx == 0 else None, zorder=4)

    ax_b_inf.axvline(2.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.95, zorder=1)
    ax_b_inf.set_xticks(xi)
    ax_b_inf.set_xticklabels([f"{'VGG16' if e == 'vgg16' else 'MNV2'}\n{r}px" for (e, r), _ in inf_items], fontsize=6.6)
    ax_b_inf.set_xlim(-0.55, len(inf_items) - 0.45)
    ax_b_inf.set_ylim(24.0, 82.0)
    ax_b_inf.set_ylabel("Dice (%)")
    ax_b_inf.set_xlabel("Backbone & Resolution")
    ax_b_inf.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
                    fontsize=6.6, columnspacing=0.55, handletextpad=0.2)
    ax_b_inf.set_title("Absent-Class Inflation", fontsize=8.6, pad=22)

    # ------------------------------------------------------------------
    # Panel (b) Right: Two-Row Native-Unit Provider Slopegraph (512 px)
    # ------------------------------------------------------------------
    st.box_axes(ax_b_qwk, x_grid=True, y_grid=True)
    st.box_axes(ax_b_dice, x_grid=True, y_grid=True)

    for enc, short_enc, col, mk in [
        ("vgg16", "VGG16", st.TAB10[1], "o"),
        ("mobilenet_v2", "MNV2", st.TAB10[0], "s"),
    ]:
        if (enc, 512) not in by_res:
            continue
        ps = st.run_stats(by_res[(enc, 512)][1])["provider_stratified"]
        qk = st.safe_float(ps["karolinska"]["qwk"])
        qr = st.safe_float(ps["radboud"]["qwk"])
        ax_b_qwk.plot([0.0, 1.0], [qk, qr], color=col, marker=mk, markersize=4.8, linewidth=1.6, label=short_enc, zorder=3)
        y_off_k = 0.008 if enc == "vgg16" else -0.012
        y_off_r = -0.012 if enc == "vgg16" else 0.008
        ax_b_qwk.text(-0.06, qk + y_off_k, f"{qk:.2f}", ha="right", va="center", fontsize=6.4, color=col)
        ax_b_qwk.text(1.06, qr + y_off_r, f"{qr:.2f}", ha="left", va="center", fontsize=6.4, color=col)

        d1_k = st.scale_pct(ps["karolinska"]["dice_all_empty1"])
        d1_r = st.scale_pct(ps["radboud"]["dice_all_empty1"])
        df_k = st.scale_pct(ps["karolinska"]["dice_fg_present"])
        df_r = st.scale_pct(ps["radboud"]["dice_fg_present"])

        ax_b_dice.plot([0.0, 1.0], [d1_k, d1_r], color=col, linestyle="-", marker=mk, markersize=4.8, linewidth=1.5,
                       label=rf"{short_enc} $\overline{{D}}_1$" if enc == "vgg16" else None, zorder=3)
        ax_b_dice.plot([0.0, 1.0], [df_k, df_r], color=col, linestyle="--", marker=mk, mfc=st.BG_WHITE, markersize=4.6,
                       linewidth=1.35, zorder=3)

        if enc == "vgg16":
            ax_b_dice.text(-0.06, d1_k, f"{d1_k:.0f}%", ha="right", va="center", fontsize=6.4, color=col)
            ax_b_dice.text(1.06, d1_r, f"{d1_r:.0f}%", ha="left", va="center", fontsize=6.4, color=col)
            ax_b_dice.text(-0.06, df_k, f"{df_k:.0f}%", ha="right", va="center", fontsize=6.4, color=col)
            ax_b_dice.text(1.06, df_r, f"{df_r:.0f}%", ha="left", va="center", fontsize=6.4, color=col)

    ax_b_qwk.set_ylim(0.57, 0.72)
    ax_b_qwk.set_ylabel("QWK", fontsize=8.4)
    plt.setp(ax_b_qwk.get_xticklabels(), visible=False)
    ax_b_qwk.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False,
                    fontsize=6.8, columnspacing=0.8, handletextpad=0.3)
    ax_b_qwk.set_title("Provider Stratification (512 px)", fontsize=8.6, pad=22)

    ax_b_dice.set_ylim(34.0, 96.0)
    ax_b_dice.set_ylabel("Dice (%)", fontsize=8.4)
    ax_b_dice.set_xticks([0.0, 1.0])
    ax_b_dice.set_xticklabels(["Karolinska\n(3-class)", "Radboud\n(6-class)"], fontsize=7.4)
    ax_b_dice.set_xlim(-0.34, 1.34)
    d_leg = [
        Line2D([0], [0], color="#444444", ls="-", lw=1.4, label=r"$\overline{D}_{1}$ (empty=1)"),
        Line2D([0], [0], color="#444444", ls="--", lw=1.3, label=r"$\overline{D}_{\mathrm{fg}}$ (fg)"),
    ]
    ax_b_dice.legend(handles=d_leg, loc="upper right", frameon=True, facecolor=st.BG_WHITE,
                     edgecolor="#DDDDDD", fontsize=6.1, handlelength=1.4, handletextpad=0.3)

    fig.canvas.draw()
    pos_dfg = ax_dfg.get_position()
    fig.text(0.5 * (pos_dfg.x0 + pos_dfg.x1), 0.02, "(a)", ha="center", va="bottom",
             fontfamily="serif", fontsize=10.0, fontweight="normal")
    b_center = 0.5 * (ax_b_inf.get_position().x0 + ax_b_dice.get_position().x1)
    fig.text(b_center, 0.02, "(b)", ha="center", va="bottom",
             fontfamily="serif", fontsize=10.0, fontweight="normal")

    return st.save_figure(fig, "fig5_panda_resolution_provider")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
