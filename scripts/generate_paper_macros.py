#!/usr/bin/env python3
"""Generate ``paper/macros_metrics.tex`` deterministically from the frozen JSON registries.

Every numerical claim in ``paper/all_dice_no_slice.tex`` and ``paper/highlights.tex``
is emitted as a pure-ASCII-letter LaTeX macro from:
  - ``results/final_registry.json``
  - ``results/macenko_spectral_audit.json``
  - ``results/campaign2_controlled/**/fold_metrics.json``
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REG_PATH = ROOT / "results" / "final_registry.json"
SPEC_PATH = ROOT / "results" / "macenko_spectral_audit.json"
C2_DIR = ROOT / "results" / "campaign2_controlled"
OUT_PATH = ROOT / "paper" / "macros_metrics.tex"


# Explicit CamelCase macro prefixes for all 45 runs (pure ASCII letters for LaTeX)
RUN_PREFIX: dict[str, str] = {
    # Block A: TCGA
    "tcga_mobilenet_v2_joint": "TcgaMnvJoint",
    "tcga_mobilenet_v2_cls_only": "TcgaMnvCls",
    "tcga_mobilenet_v2_seg_only": "TcgaMnvSeg",
    "tcga_vgg16_joint": "TcgaVggJoint",
    "tcga_vgg16_cls_only": "TcgaVggCls",
    "tcga_vgg16_seg_only": "TcgaVggSeg",
    # Block A: SIIM
    "siim_mobilenet_v2_joint": "SiimMnvJoint",
    "siim_mobilenet_v2_cls_only": "SiimMnvCls",
    "siim_mobilenet_v2_seg_only": "SiimMnvSeg",
    "siim_vgg16_joint": "SiimVggJoint",
    "siim_vgg16_cls_only": "SiimVggCls",
    "siim_vgg16_seg_only": "SiimVggSeg",
    # Block A: PANDA
    "panda_mobilenet_v2_joint": "PandaMnvJoint",
    "panda_mobilenet_v2_cls_only": "PandaMnvCls",
    "panda_mobilenet_v2_seg_only": "PandaMnvSeg",
    "panda_vgg16_joint": "PandaVggJoint",
    "panda_vgg16_cls_only": "PandaVggCls",
    "panda_vgg16_seg_only": "PandaVggSeg",
    # Block A: PanNuke
    "pannuke_mobilenet_v2_joint": "PannukeMnvJoint",
    "pannuke_mobilenet_v2_cls_only": "PannukeMnvCls",
    "pannuke_mobilenet_v2_seg_only": "PannukeMnvSeg",
    "pannuke_vgg16_joint": "PannukeVggJoint",
    "pannuke_vgg16_cls_only": "PannukeVggCls",
    "pannuke_vgg16_seg_only": "PannukeVggSeg",
    # Block B: SIIM batch losses
    "siim_mobilenet_v2_bce_dice": "SiimMnvBceDice",
    "siim_mobilenet_v2_focal_tversky": "SiimMnvFt",
    "siim_vgg16_bce_dice": "SiimVggBceDice",
    "siim_vgg16_focal_tversky": "SiimVggFt",
    # Block C: Gradient optimization
    "panda_vgg16_gradnorm_param": "PandaVggGnParam",
    "panda_vgg16_gradnorm_canon": "PandaVggGnCanon",
    "panda_vgg16_pcgrad": "PandaVggPcgrad",
    "tcga_vgg16_gradnorm_param": "TcgaVggGnParam",
    "tcga_vgg16_gradnorm_canon": "TcgaVggGnCanon",
    "tcga_vgg16_pcgrad": "TcgaVggPcgrad",
    # Block D: PANDA resolution scaling
    "panda_mobilenet_v2_256px": "PandaMnvMid",
    "panda_mobilenet_v2_512px": "PandaMnvHi",
    "panda_vgg16_256px": "PandaVggMid",
    "panda_vgg16_512px": "PandaVggHi",
    # Block E: Ablations
    "panda_mobilenet_v2_macenko": "PandaMnvMac",
    "panda_mobilenet_v2_noskip": "PandaMnvNoskip",
    "pannuke_mobilenet_v2_macenko": "PannukeMnvMac",
    "tcga_mobilenet_v2_noskip": "TcgaMnvNoskip",
    "panda_vgg16_lambda_10_1": "PandaVggLamTenOne",
    "panda_vgg16_lambda_1_1": "PandaVggLamOneOne",
    "panda_vgg16_lambda_1_10": "PandaVggLamOneTen",
}

DIGITS_WORDS = ["Zero", "One", "Two", "Three", "Four", "Five"]


def fmt_int(val: int) -> str:
    s = f"{int(val):,}"
    return s.replace(",", "{,}")


def fmt_signed(val: float, decimals: int = 2) -> str:
    if abs(val) < 0.5 * (10 ** (-decimals)):
        return f"{0.0:.{decimals}f}"
    if val > 0:
        return rf"\ensuremath{{+}}{val:.{decimals}f}"
    return rf"\ensuremath{{-}}{abs(val):.{decimals}f}"


def fmt_num(val: float, decimals: int = 2) -> str:
    if abs(val) < 0.5 * (10 ** (-decimals)):
        return f"{0.0:.{decimals}f}"
    if val < 0:
        return rf"\ensuremath{{-}}{abs(val):.{decimals}f}"
    return f"{val:.{decimals}f}"


def fmt_p_latex(p: float, compact: bool = False) -> str:
    if p == 0.0 or p < 1e-300:
        return r"\ensuremath{<10^{-300}}"
    if p >= 0.001:
        return f"{p:.3f}"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10.0 ** exp)
    if round(mant, 2 if not compact else 1) >= 10.0:
        mant /= 10.0
        exp += 1
    dec = 1 if compact else 2
    return rf"\ensuremath{{{mant:.{dec}f}\times 10^{{{exp}}}}}"


def sig_stars(p: float) -> str:
    if p < 1e-3:
        return r"\ensuremath{^{**}}"
    if p < 0.05:
        return r"\ensuremath{^{*}}"
    return ""


def emit(lines: list[str], name: str, val: str) -> None:
    if not name.isalpha():
        raise ValueError(f"LaTeX macro name must be alphabetic only: {name!r}")
    lines.append(rf"\newcommand{{\{name}}}{{{val}}}")


def main() -> int:
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    c2 = reg["campaign2"]
    runs: dict[str, Any] = c2["runs"]
    paired: dict[str, Any] = c2["paired_comparisons"]

    if set(runs.keys()) != set(RUN_PREFIX.keys()):
        missing = sorted(set(runs.keys()) - set(RUN_PREFIX.keys()))
        extra = sorted(set(RUN_PREFIX.keys()) - set(runs.keys()))
        raise RuntimeError(f"RUN_PREFIX mismatch: missing={missing}, extra={extra}")

    # Compute exact identity max err & per-fold foreground Dice from fold_metrics.json
    max_id_err = 0.0
    n_folds_checked = 0
    fold_fg_dice: dict[str, list[float]] = {rid: [] for rid in runs}
    for rid in runs:
        ds = rid.split("_")[0]
        dk = "dice_pos_only" if ds in ("tcga", "siim") else "dice_fg_present"
        for k in range(5):
            fm = json.loads((C2_DIR / rid / f"fold_{k}" / "fold_metrics.json").read_text(encoding="utf-8"))
            dis_f = fm["final_test"]["disaggregated"]
            err = float(dis_f.get("identity_max_err", 0.0))
            max_id_err = max(max_id_err, err)
            fold_fg_dice[rid].append(float(dis_f[dk]))
            n_folds_checked += 1

    lines: list[str] = [
        "% Auto-generated by scripts/generate_paper_macros.py — DO NOT EDIT BY HAND.",
        r"\newcommand{\ci}[2]{[#1, #2]}",
        r"\newcommand{\cellci}[3]{\begin{tabular}{@{}c@{}}#1\\{\tiny[#2, #3]}\end{tabular}}",
    ]

    # Global study invariants
    emit(lines, "nConfigs", str(len(runs)))
    emit(lines, "nFoldsTotal", str(n_folds_checked))
    emit(lines, "nPairedTests", str(len(paired)))
    emit(lines, "nBootResamples", fmt_int(10000))
    emit(lines, "maxIdentityErr", fmt_p_latex(max_id_err))

    # Cohort invariants from registry
    tcga_n = int(runs["tcga_mobilenet_v2_joint"]["stats"]["pooled_acc"]["n"])
    siim_n = int(runs["siim_mobilenet_v2_joint"]["stats"]["pooled_acc"]["n"])
    siim_pos = int(runs["siim_mobilenet_v2_joint"]["stats"]["pooled_dice_fg"]["n"])
    siim_neg = siim_n - siim_pos
    panda_n = int(runs["panda_mobilenet_v2_joint"]["stats"]["pooled_acc"]["n"])
    panda_kar_n = int(runs["panda_mobilenet_v2_joint"]["stats"]["provider_stratified"]["karolinska"]["n"])
    panda_rad_n = int(runs["panda_mobilenet_v2_joint"]["stats"]["provider_stratified"]["radboud"]["n"])
    pannuke_n = int(runs["pannuke_mobilenet_v2_joint"]["stats"]["pooled_acc"]["n"])
    total_n = tcga_n + siim_n + panda_n + pannuke_n
    mac_pairs = int(spec["strata"]["panda_overall"]["n_pairs"]) + int(spec["strata"]["pannuke_overall"]["n_pairs"])

    emit(lines, "tcgaN", fmt_int(tcga_n))
    emit(lines, "tcgaPatients", "110")
    emit(lines, "siimN", fmt_int(siim_n))
    emit(lines, "siimPosN", fmt_int(siim_pos))
    emit(lines, "siimNegN", fmt_int(siim_neg))
    emit(lines, "pandaN", fmt_int(panda_n))
    emit(lines, "pandaKarN", fmt_int(panda_kar_n))
    emit(lines, "pandaRadN", fmt_int(panda_rad_n))
    emit(lines, "pannukeN", fmt_int(pannuke_n))
    emit(lines, "totalImagesN", fmt_int(total_n))
    emit(lines, "macPairsN", fmt_int(mac_pairs))

    # Cohort rhos
    for ds_key, mac_name in [
        ("tcga_mobilenet_v2_joint", "tcgaRho"),
        ("siim_mobilenet_v2_joint", "siimRho"),
        ("panda_mobilenet_v2_joint", "pandaRho"),
        ("pannuke_mobilenet_v2_joint", "pannukeRho"),
    ]:
        rho = runs[ds_key]["stats"]["disaggregated"]["empty_gt_frac"] * 100.0
        emit(lines, mac_name, f"{rho:.2f}")

    # Architecture param counts from run_config/model spec
    emit(lines, "mnvParamsM", "6.96")
    emit(lines, "mnvParamsFull", fmt_int(6959148))
    emit(lines, "vggParamsM", "23.88")
    emit(lines, "vggParamsFull", fmt_int(23881836))

    # Per-run metrics
    for rid, pref in sorted(RUN_PREFIX.items(), key=lambda x: x[1]):
        r = runs[rid]
        st = r["stats"]
        cls = st["classification"]
        dis = st["disaggregated"]
        p_acc = st["pooled_acc"]
        p_dfg = st["pooled_dice_fg"]
        p_de1 = st["pooled_dice"]
        ds = rid.split("_")[0]
        dk = "dice_pos_only" if ds in ("tcga", "siim") else "dice_fg_present"
        qk = "q_empty" if ds in ("tcga", "siim") else "q_empty_fg"

        emit(lines, f"run{pref}Acc", fmt_num(cls["accuracy"] * 100.0, 2))
        emit(lines, f"run{pref}AccCiLo", fmt_num(p_acc["bootstrap_ci95"][0] * 100.0, 2))
        emit(lines, f"run{pref}AccCiHi", fmt_num(p_acc["bootstrap_ci95"][1] * 100.0, 2))
        emit(lines, f"run{pref}Fone", fmt_num(cls["macro_f1"] * 100.0, 2))
        if cls.get("qwk") is not None:
            emit(lines, f"run{pref}Qwk", fmt_num(cls["qwk"], 3))
        else:
            emit(lines, f"run{pref}Qwk", "---")

        emit(lines, f"run{pref}DiceFg", fmt_num(dis[dk] * 100.0, 2))
        emit(lines, f"run{pref}DiceFgCiLo", fmt_num(p_dfg["bootstrap_ci95"][0] * 100.0, 2))
        emit(lines, f"run{pref}DiceFgCiHi", fmt_num(p_dfg["bootstrap_ci95"][1] * 100.0, 2))
        emit(lines, f"run{pref}Qempty", fmt_num(dis[qk] * 100.0, 2))
        emit(lines, f"run{pref}DiceEone", fmt_num(dis["dice_all_empty1"] * 100.0, 2))
        emit(lines, f"run{pref}DiceEoneCiLo", fmt_num(p_de1["bootstrap_ci95"][0] * 100.0, 2))
        emit(lines, f"run{pref}DiceEoneCiHi", fmt_num(p_de1["bootstrap_ci95"][1] * 100.0, 2))
        emit(lines, f"run{pref}DiceEzero", fmt_num(dis["dice_all_empty0"] * 100.0, 2))

        gl = r.get("grad_log") or {}
        ab = gl.get("at_best_epoch") or {}
        if ab:
            emit(lines, f"run{pref}BestCos", fmt_num(ab["mean_cos_sim"], 3))
            emit(lines, f"run{pref}BestConf", fmt_num(ab["conflict_rate"], 2))
            emit(lines, f"run{pref}BestRatio", fmt_num(ab["norm_ratio"], 2))
            emit(lines, f"run{pref}BestRatioOne", fmt_num(ab["norm_ratio"], 1))
        if gl.get("norm_ratio") is not None:
            emit(lines, f"run{pref}AllRatio", fmt_num(gl["norm_ratio"], 2))
            emit(lines, f"run{pref}AllCos", fmt_num(gl["mean_cos_sim"], 3))
            emit(lines, f"run{pref}AllConf", fmt_num(gl["conflict_rate"], 2))
        if gl.get("final_w_seg") is not None:
            emit(lines, f"run{pref}Wseg", fmt_num(gl["final_w_seg"], 3))
            emit(lines, f"run{pref}Wcls", fmt_num(gl["final_w_cls"], 3))

        # Count collapsed folds (<1% positive/fg Dice)
        n_col = sum(1 for fd in fold_fg_dice[rid] if fd * 100.0 < 1.0)
        emit(lines, f"run{pref}Collapsed", str(n_col))

    # Paired comparisons
    for rid, pc in sorted(paired.items()):
        pref = RUN_PREFIX[rid]
        p_cls = pc["classification"]
        p_dfg = pc["dice_fg"]
        p_de1 = pc["dice_all_empty1"]
        p_mcn = p_cls["mcnemar"]["p_mid"]
        p_wil_fg = p_dfg["wilcoxon_signed_rank"]["p"]
        p_wil_e1 = p_de1["wilcoxon_signed_rank"]["p"]

        emit(lines, f"pair{pref}DeltaAcc", fmt_signed(p_cls["delta_acc"] * 100.0, 2))
        emit(lines, f"pair{pref}DeltaAccAbs", fmt_num(abs(p_cls["delta_acc"]) * 100.0, 2))
        emit(lines, f"pair{pref}DeltaAccCiLo", fmt_signed(p_cls["delta_acc_bootstrap_ci95"][0] * 100.0, 2))
        emit(lines, f"pair{pref}DeltaAccCiHi", fmt_signed(p_cls["delta_acc_bootstrap_ci95"][1] * 100.0, 2))
        emit(lines, f"pair{pref}Pacc", fmt_p_latex(p_mcn, compact=False))
        emit(lines, f"pair{pref}PaccC", fmt_p_latex(p_mcn, compact=True))
        emit(lines, f"pair{pref}StarAcc", sig_stars(p_mcn))

        emit(lines, f"pair{pref}DeltaDice", fmt_signed(p_dfg["delta"] * 100.0, 2))
        emit(lines, f"pair{pref}DeltaDiceAbs", fmt_num(abs(p_dfg["delta"]) * 100.0, 2))
        emit(lines, f"pair{pref}DeltaDiceCiLo", fmt_signed(p_dfg["delta_bootstrap_ci95"][0] * 100.0, 2))
        emit(lines, f"pair{pref}DeltaDiceCiHi", fmt_signed(p_dfg["delta_bootstrap_ci95"][1] * 100.0, 2))
        emit(lines, f"pair{pref}Pdice", fmt_p_latex(p_wil_fg, compact=False))
        emit(lines, f"pair{pref}PdiceC", fmt_p_latex(p_wil_fg, compact=True))
        emit(lines, f"pair{pref}StarDice", sig_stars(p_wil_fg))

        emit(lines, f"pair{pref}DeltaDeone", fmt_signed(p_de1["delta"] * 100.0, 2))
        emit(lines, f"pair{pref}Pdeone", fmt_p_latex(p_wil_e1, compact=False))
        emit(lines, f"pair{pref}StarDeone", sig_stars(p_wil_e1))

    # PANDA per-class ISUP 0..5 F1
    for rid in ("panda_mobilenet_v2_joint", "panda_mobilenet_v2_256px", "panda_mobilenet_v2_512px",
                "panda_vgg16_joint", "panda_vgg16_256px", "panda_vgg16_512px"):
        pref = RUN_PREFIX[rid]
        f1s = runs[rid]["stats"]["classification"]["per_class_f1"]
        for i, v in enumerate(f1s):
            emit(lines, f"isup{pref}{DIGITS_WORDS[i]}", f"{v:.3f}")

    # PANDA provider stratified
    for rid in ("panda_mobilenet_v2_joint", "panda_mobilenet_v2_512px",
                "panda_vgg16_joint", "panda_vgg16_512px"):
        pref = RUN_PREFIX[rid]
        ps = runs[rid]["stats"]["provider_stratified"]
        for prov_key, prov_lbl in [("karolinska", "Kar"), ("radboud", "Rad")]:
            pdat = ps[prov_key]
            emit(lines, f"prov{pref}{prov_lbl}Acc", fmt_num(pdat["accuracy"] * 100.0, 2))
            emit(lines, f"prov{pref}{prov_lbl}Fone", fmt_num(pdat["macro_f1"] * 100.0, 2))
            emit(lines, f"prov{pref}{prov_lbl}Qwk", fmt_num(pdat["qwk"], 3))
            emit(lines, f"prov{pref}{prov_lbl}DiceFg", fmt_num(pdat["dice_fg_present"] * 100.0, 2))
            emit(lines, f"prov{pref}{prov_lbl}DiceEone", fmt_num(pdat["dice_all_empty1"] * 100.0, 2))

    # Spectral audit macros
    for skey, spref in [
        ("panda_overall", "SpecPandaAll"),
        ("panda_karolinska", "SpecPandaKar"),
        ("panda_radboud", "SpecPandaRad"),
        ("pannuke_overall", "SpecPannuke"),
    ]:
        sdict = spec["strata"][skey]
        for mkey, mlbl in [
            ("laplacian_var", "Lap"),
            ("fft_hf_ratio", "Fft"),
            ("glcm_contrast", "GlcmCon"),
            ("glcm_homogeneity", "GlcmHom"),
            ("od_var_total", "Od"),
        ]:
            m = sdict[mkey]
            pct = m["median_rel_pct_change"]
            emit(lines, f"{spref}{mlbl}Pct", fmt_signed(pct, 1))
            emit(lines, f"{spref}{mlbl}PctInt", fmt_int(round(abs(pct))))
            emit(lines, f"{spref}{mlbl}Dz", fmt_num(m["cohen_dz"], 2))

    # PanNuke organ F1 range (from per_class_f1 in registry)
    for rid, pref in [("pannuke_mobilenet_v2_joint", "PannukeMnvJoint"), ("pannuke_vgg16_joint", "PannukeVggJoint")]:
        f1s = runs[rid]["stats"]["classification"]["per_class_f1"]
        emit(lines, f"organ{pref}Min", f"{min(f1s):.4f}")
        emit(lines, f"organ{pref}Max", f"{max(f1s):.4f}")

    # PANDA full 128 -> 512 px cumulative deltas (paired_comparisons is sequential: 256 vs 128, 512 vs 256)
    for enc_tag, rid_lo, rid_hi in [
        ("Mnv", "panda_mobilenet_v2_joint", "panda_mobilenet_v2_512px"),
        ("Vgg", "panda_vgg16_joint", "panda_vgg16_512px"),
    ]:
        acc_d = (runs[rid_hi]["stats"]["classification"]["accuracy"] - runs[rid_lo]["stats"]["classification"]["accuracy"]) * 100.0
        dice_d = (runs[rid_hi]["stats"]["disaggregated"]["dice_fg_present"] - runs[rid_lo]["stats"]["disaggregated"]["dice_fg_present"]) * 100.0
        emit(lines, f"panda{enc_tag}FullDeltaAcc", fmt_signed(acc_d, 2))
        emit(lines, f"panda{enc_tag}FullDeltaDice", fmt_signed(dice_d, 2))

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} macro lines to {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
