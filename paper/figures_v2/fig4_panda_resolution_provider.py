"""Figure 4 — PANDA Resolution Scaling, Absent-Class Dice Inflation & Provider Stratification.

Two-panel publication figure built strictly from ``results/final_registry.json``:
  - (a) Resolution scaling (128 -> 256 -> 512 px) across MobileNetV2 and VGG16
        (Blocks A + D) for Accuracy (%), QWK, and dice_fg_present (%).
  - (b) Absent-Class channel-credit inflation (dice_all_empty1 vs dice_fg_present
        vs dice_all_empty0) paired with Karolinska vs Radboud stratification from
        ``provider_stratified``.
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
    """Map (encoder, img_size) -> (run_id, run_dict) for PANDA raw joint static runs."""
    found: dict[tuple[str, int], tuple[str, dict[str, Any]]] = {}
    for enc in _ENCODERS:
        for res in _RESOLUTIONS:
            cands = [
                f"panda_{enc}_{res}px",
                f"panda_{enc}_{res}",
                f"panda_{enc}_res{res}",
            ]
            if res == 128:
                cands.extend([f"panda_{enc}_joint", f"panda_{enc}"])
            rid, rdict = st.resolve_run(
                registry,
                cands,
                dataset="panda",
                encoder=enc,
                task_mode="joint",
                seg_loss="default",
                grad_method="static",
                img_size=res,
                no_skip_connections=False,
                no_macenko=True,
            )
            if rid is not None and rdict is not None:
                found[(enc, res)] = (rid, rdict)
    return found


def _extract_provider_metrics(pblk: dict[str, Any]) -> dict[str, float]:
    """Extract normalized provider metrics supporting nested or flat dict schemas."""
    if not isinstance(pblk, dict):
        return {}
    cls_p = pblk.get("classification") if isinstance(pblk.get("classification"), dict) else pblk
    dis_p = pblk.get("disaggregated") if isinstance(pblk.get("disaggregated"), dict) else pblk
    return {
        "acc": st.scale_pct(cls_p.get("accuracy") if cls_p.get("accuracy") is not None else cls_p.get("acc")),
        "qwk": st.scale_pct(cls_p.get("qwk")),  # QWK scaled x100 for shared % axis
        "dice_fg": st.scale_pct(
            dis_p.get("dice_fg_present") if dis_p.get("dice_fg_present") is not None else dis_p.get("dice_fg")
        ),
        "dice_all1": st.scale_pct(dis_p.get("dice_all_empty1")),
    }


def _collect_provider_runs(
    registry: dict[str, Any],
    by_res: dict[tuple[str, int], tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    """Pick representative 512px (or highest res) PANDA runs with ``provider_stratified``."""
    out: list[tuple[str, dict[str, Any]]] = []
    for enc, short_enc in [("vgg16", "V16"), ("mobilenet_v2", "MNV2")]:
        for res in reversed(_RESOLUTIONS):
            pair = by_res.get((enc, res))
            if pair is None:
                continue
            _, rdict = pair
            ps = rdict.get("provider_stratified") or st.run_stats(rdict).get("provider_stratified")
            if isinstance(ps, dict) and (ps.get("karolinska") or ps.get("radboud")):
                out.append((f"{short_enc} {res}", ps))
                break
    if not out:
        for rid, rdict in st.find_runs(registry, dataset="panda"):
            ps = rdict.get("provider_stratified") or st.run_stats(rdict).get("provider_stratified")
            if isinstance(ps, dict) and (ps.get("karolinska") or ps.get("radboud")):
                cfg = st.run_cfg(rdict)
                enc_s = "V16" if cfg.get("encoder") == "vgg16" else "MNV2"
                out.append((f"{enc_s} {cfg.get('img_size', '?')}", ps))
    return out[:2]


def _pad_ylim(ax: plt.Axes, lows: list[float], highs: list[float], pad_frac: float = 0.22) -> None:
    vals = [v for v in lows + highs if math.isfinite(v)]
    if not vals:
        return
    vmin, vmax = min(vals), max(vals)
    span = max(vmax - vmin, 0.05 if vmax <= 1.0 else 5.0)
    ax.set_ylim(vmin - span * pad_frac, vmax + span * pad_frac)


def build(registry_path: Path | None = None) -> list[Path]:
    """Render Figure 4 and save PDF + PNG into ``paper/figures_v2/out/``."""
    st.apply_aiim_style()
    registry = st.load_final_registry(registry_path)
    by_res = _panda_joint_by_res(registry)

    fig = plt.figure(figsize=(12.2, 5.2))
    outer = gridspec.GridSpec(
        1, 2, figure=fig,
        left=0.058, right=0.985, top=0.84, bottom=0.22,
        wspace=0.24, width_ratios=[0.95, 1.35],
    )
    inner_a = gridspec.GridSpecFromSubplotSpec(
        3, 1, subplot_spec=outer[0, 0], hspace=0.14,
    )
    ax_acc = fig.add_subplot(inner_a[0, 0])
    ax_qwk = fig.add_subplot(inner_a[1, 0], sharex=ax_acc)
    ax_dfg = fig.add_subplot(inner_a[2, 0], sharex=ax_acc)

    inner_b = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0, 1], wspace=0.32, width_ratios=[1.15, 1.0],
    )
    ax_b_inf = fig.add_subplot(inner_b[0, 0])
    ax_b_prv = fig.add_subplot(inner_b[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Resolution scaling 128 -> 256 -> 512 px
    # ------------------------------------------------------------------
    x_pos = np.arange(len(_RESOLUTIONS), dtype=float)
    for ax_m, ylabel in [
        (ax_acc, "Accuracy (%)"),
        (ax_qwk, "QWK"),
        (ax_dfg, r"$\overline{D}_{\mathrm{fg}}$ (%)"),
    ]:
        st.box_axes(ax_m, x_grid=True, y_grid=True)
        ax_m.set_ylabel(ylabel, fontsize=8.2)

    enc_colors = {"vgg16": st.TAB10[1], "mobilenet_v2": st.TAB10[0]}
    any_a = False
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
            cls_s = st.run_cls(rdict)
            dis_s = st.run_disagg(rdict)

            a_v = st.scale_pct(cls_s.get("accuracy"))
            q_v = st.safe_float(cls_s.get("qwk"))
            d_v = st.scale_pct(dis_s.get("dice_fg_present"))

            if any(math.isfinite(v) for v in (a_v, q_v, d_v)):
                any_a = True
                xs_e.append(float(idx) + (-0.04 if enc == "vgg16" else 0.04))

                accs.append(a_v)
                aci = st.scale_ci_pct(st.get_ci(rdict, "acc"))
                if aci:
                    acc_lo.append(aci[0])
                    acc_hi.append(aci[1])
                else:
                    sd = st.scale_pct(cls_s.get("sd_accuracy"))
                    acc_lo.append(a_v - sd if math.isfinite(sd) else a_v)
                    acc_hi.append(a_v + sd if math.isfinite(sd) else a_v)

                qwks.append(q_v)
                qsd = st.safe_float(cls_s.get("sd_qwk"))
                qwk_lo.append(q_v - qsd if math.isfinite(qsd) else q_v)
                qwk_hi.append(q_v + qsd if math.isfinite(qsd) else q_v)

                dfgs.append(d_v)
                dci = st.scale_ci_pct(st.get_ci(rdict, "dice_fg"))
                if dci:
                    dfg_lo.append(dci[0])
                    dfg_hi.append(dci[1])
                else:
                    dsd = st.scale_pct(dis_s.get("sd_dice_fg_present"))
                    dfg_lo.append(d_v - dsd if math.isfinite(dsd) else d_v)
                    dfg_hi.append(d_v + dsd if math.isfinite(dsd) else d_v)

        if xs_e:
            col = enc_colors[enc]
            mk = st.ENCODER_MARKERS[enc]
            lbl = st.ENCODER_LABELS[enc]
            bounds_acc[0].extend(acc_lo)
            bounds_acc[1].extend(acc_hi)
            bounds_qwk[0].extend(qwk_lo)
            bounds_qwk[1].extend(qwk_hi)
            bounds_dfg[0].extend(dfg_lo)
            bounds_dfg[1].extend(dfg_hi)

            for ax_m, vals, lo, hi in [
                (ax_acc, accs, acc_lo, acc_hi),
                (ax_qwk, qwks, qwk_lo, qwk_hi),
                (ax_dfg, dfgs, dfg_lo, dfg_hi),
            ]:
                arr = np.asarray(vals, dtype=float)
                mask = np.isfinite(arr)
                if mask.any():
                    st.plot_ci_errorbar(
                        ax_m,
                        np.asarray(xs_e)[mask],
                        arr[mask],
                        np.asarray(lo)[mask],
                        np.asarray(hi)[mask],
                        color=col,
                        marker=mk,
                        markersize=5.2,
                        linestyle="-",
                        label=lbl if ax_m is ax_acc else None,
                    )

    if any_a:
        _pad_ylim(ax_acc, *bounds_acc)
        _pad_ylim(ax_qwk, *bounds_qwk)
        _pad_ylim(ax_dfg, *bounds_dfg)
        ax_acc.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.05),
            ncol=2,
            frameon=False,
            fontsize=7.6,
            columnspacing=1.2,
            handletextpad=0.4,
        )
    else:
        ax_qwk.text(
            0.5, 0.5, "Awaiting PANDA Blocks A + D",
            ha="center", va="center", transform=ax_qwk.transAxes,
            fontsize=8.0, color=st.NULL_GRAY,
        )

    plt.setp(ax_acc.get_xticklabels(), visible=False)
    plt.setp(ax_qwk.get_xticklabels(), visible=False)
    ax_dfg.set_xticks(x_pos)
    ax_dfg.set_xticklabels([f"{r} px" for r in _RESOLUTIONS], fontsize=7.8)
    ax_dfg.set_xlim(-0.35, len(_RESOLUTIONS) - 0.65)
    ax_dfg.set_xlabel("Input Resolution")

    # ------------------------------------------------------------------
    # Panel (b) Left: Absent-Class Channel-Credit Inflation
    # ------------------------------------------------------------------
    st.box_axes(ax_b_inf, x_grid=False, y_grid=True)
    inf_items = sorted(by_res.items(), key=lambda kv: (kv[0][1], kv[0][0]))
    if inf_items:
        xi = np.arange(len(inf_items), dtype=float)
        w = 0.25
        bars_spec = [
            ("dice_all_empty1", r"$\overline{D}_1$ (e=1)", st.TAB10[0], -w),
            ("dice_fg_present", r"$\overline{D}_{\mathrm{fg}}$ (fg)", st.TAB10[3], 0.0),
            ("dice_all_empty0", r"$\overline{D}_0$ (e=0)", st.TAB10[4], w),
        ]
        for key, lbl, col, off in bars_spec:
            vals = [
                st.scale_pct(st.run_disagg(rdict).get(key))
                for _, (_, rdict) in inf_items
            ]
            vals_clean = [v if math.isfinite(v) else 0.0 for v in vals]
            ax_b_inf.bar(
                xi + off, vals_clean, width=w, color=col,
                edgecolor=st.SPINE_BLACK, linewidth=0.5, label=lbl, zorder=3,
            )
        for k in range(len(inf_items) - 1):
            ax_b_inf.axvline(k + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.8, zorder=1)
        ax_b_inf.set_xticks(xi)
        ax_b_inf.set_xticklabels(
            [f"{'V16' if e == 'vgg16' else 'MNV2'} {r}" for (e, r), _ in inf_items],
            rotation=30, ha="right", fontsize=7.2,
        )
        ax_b_inf.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            frameon=False,
            fontsize=6.5,
            columnspacing=0.65,
            handletextpad=0.25,
        )
    else:
        ax_b_inf.text(
            0.5, 0.5, "Awaiting PANDA\nDice metrics",
            ha="center", va="center", transform=ax_b_inf.transAxes,
            fontsize=8.0, color=st.NULL_GRAY,
        )
    ax_b_inf.set_ylim(0.0, 104.0)
    ax_b_inf.set_ylabel("Dice Score (%)")
    ax_b_inf.set_title("Absent-Class Inflation", fontsize=8.5, pad=22)

    # ------------------------------------------------------------------
    # Panel (b) Right: Provider Stratification (Karolinska vs Radboud)
    # ------------------------------------------------------------------
    st.box_axes(ax_b_prv, x_grid=False, y_grid=True)
    prov_runs = _collect_provider_runs(registry, by_res)
    if prov_runs:
        groups_x = []
        groups_lbl = []
        g_idx = 0
        w = 0.24
        m_specs = [
            ("acc", "Acc (%)", st.TAB10[0], -w),
            ("qwk", r"QWK ($\times 100$)", st.TAB10[2], 0.0),
            ("dice_fg", r"$\overline{D}_{\mathrm{fg}}$ (%)", st.TAB10[1], w),
        ]
        first_group = True
        for run_lbl, ps in prov_runs:
            for prov_key, prov_name in [("karolinska", "Karol."), ("radboud", "Radb.")]:
                pm = _extract_provider_metrics(ps.get(prov_key, {}))
                if not pm:
                    continue
                for mkey, mlbl, mcol, moff in m_specs:
                    val = pm.get(mkey, float("nan"))
                    if math.isfinite(val):
                        ax_b_prv.bar(
                            g_idx + moff, val, width=w, color=mcol,
                            edgecolor=st.SPINE_BLACK, linewidth=0.5,
                            label=mlbl if first_group else None, zorder=3,
                        )
                first_group = False
                groups_x.append(g_idx)
                groups_lbl.append(f"{prov_name} ({run_lbl})")
                g_idx += 1
        for k in range(len(groups_x) - 1):
            ax_b_prv.axvline(k + 0.5, color=st.DIVIDER_GRAY, linestyle=":", linewidth=0.8, zorder=1)
        ax_b_prv.set_xticks(groups_x)
        ax_b_prv.set_xticklabels(groups_lbl, rotation=30, ha="right", fontsize=7.2)
        ax_b_prv.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=3,
            frameon=False,
            fontsize=6.5,
            columnspacing=0.65,
            handletextpad=0.25,
        )
    else:
        ax_b_prv.text(
            0.5, 0.5, "Provider stratification\n(Karolinska vs Radboud)\nawaiting registry data",
            ha="center", va="center", transform=ax_b_prv.transAxes,
            fontsize=7.8, color=st.NULL_GRAY,
        )
    ax_b_prv.set_ylim(0.0, 104.0)
    ax_b_prv.set_ylabel("Score (%)")
    ax_b_prv.set_title("Provider Stratification", fontsize=8.5, pad=22)

    # Align (a) and (b) at the exact same figure y baseline
    fig.canvas.draw()
    pos_dfg = ax_dfg.get_position()
    fig.text(
        0.5 * (pos_dfg.x0 + pos_dfg.x1), 0.025, "(a)",
        ha="center", va="bottom", fontfamily="serif", fontsize=9.0, fontweight="normal",
    )
    b_center = 0.5 * (ax_b_inf.get_position().x0 + ax_b_prv.get_position().x1)
    fig.text(
        b_center, 0.025, "(b)",
        ha="center", va="bottom", fontfamily="serif", fontsize=9.0, fontweight="normal",
    )

    return st.save_figure(fig, "fig4_panda_resolution_provider")


if __name__ == "__main__":
    for p in build():
        print(f"Saved: {p} ({p.stat().st_size} bytes)")
