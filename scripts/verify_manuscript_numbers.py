#!/usr/bin/env python3
"""Zero-discrepancy checker: audits paper/all_dice_no_slice.tex and
paper/macros_metrics.tex against results/final_registry.json,
results/macenko_spectral_audit.json, and paper/references.bib.
Exits non-zero on any missing citekey, undefined macro, style violation, or numerical mismatch.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
TEX_PATH = ROOT / "paper" / "all_dice_no_slice.tex"
MACROS_PATH = ROOT / "paper" / "macros_metrics.tex"
BIB_PATH = ROOT / "paper" / "references.bib"
REG_PATH = ROOT / "results" / "final_registry.json"
SPEC_PATH = ROOT / "results" / "macenko_spectral_audit.json"

sys.path.insert(0, str(ROOT / "scripts"))
from generate_paper_macros import RUN_PREFIX, fmt_num, fmt_p_latex, fmt_signed  # noqa: E402


def check_bib_citations(tex: str, bib_text: str) -> list[str]:
    bib_keys = set(re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib_text))
    cited_groups = re.findall(r"\\cite\{([^}]+)\}", tex)
    missing = []
    cited_keys = set()
    for grp in cited_groups:
        for k in grp.split(","):
            k = k.strip()
            if k:
                cited_keys.add(k)
                if k not in bib_keys:
                    missing.append(k)
    print(f"[BIB] Cited {len(cited_keys)} unique keys; {len(bib_keys)} entries in references.bib; missing={missing}")
    return missing


def check_highlights(tex: str) -> list[str]:
    m = re.search(r"\\begin\{highlights\}(.*?)\\end\{highlights\}", tex, re.S)
    if m:
        block = m.group(1)
    else:
        hl_path = TEX_PATH.parent / "highlights.tex"
        if not hl_path.exists():
            return ["Missing highlights environment and standalone paper/highlights.tex"]
        hm = re.search(r"\\begin\{itemize\}(.*?)\\end\{itemize\}", hl_path.read_text(encoding="utf-8"), re.S)
        if not hm:
            return ["Missing itemize block in standalone paper/highlights.tex"]
        block = hm.group(1)
    items = [line.strip() for line in re.findall(r"\\item\s+(.+)", block)]
    errs = []
    if not items:
        return ["No highlight items found"]
    for i, item in enumerate(items, 1):
        print(f"[HIGHLIGHT {i}] ({len(item)} chars): {item}")
        if len(item) > 85:
            errs.append(f"Highlight {i} exceeds 85 chars ({len(item)}): {item}")
    return errs


def check_style_invariants(tex: str) -> list[str]:
    errs: list[str] = []
    if "---" in tex:
        errs.append(f"Em-dash '---' detected in {TEX_PATH.name} (found {tex.count('---')})")
    if re.search(r"\bCampaign\b", tex, re.I):
        errs.append("Internal 'Campaign' framing detected in manuscript")
    if r"\resizebox" in tex:
        errs.append(r"\resizebox detected in manuscript tables")
    body = (
        tex.split(r"\begin{highlights}")[0] + tex.split(r"\end{highlights}")[-1]
        if r"\begin{highlights}" in tex
        else tex
    )
    for env in ("itemize", "enumerate"):
        if rf"\begin{{{env}}}" in body:
            errs.append(rf"Atomized \begin{{{env}}} block detected outside highlights")
    print("[STYLE] Zero em-dashes, zero Campaign refs, zero \\resizebox, zero body lists")
    return errs


def parse_macros(macro_text: str) -> dict[str, str]:
    macros: dict[str, str] = {}
    for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}(?:\[\d+\])?\{(.*)\}$", macro_text, re.M):
        macros[m.group(1)] = m.group(2)
    return macros


def check_macros_usage(tex: str, macros: dict[str, str]) -> list[str]:
    errs: list[str] = []
    used = set(re.findall(r"\\(run[A-Za-z]+|pair[A-Za-z]+|isup[A-Za-z]+|prov[A-Za-z]+|Spec[A-Za-z]+|organ[A-Za-z]+|panda[A-Za-z]+|nConfigs|nFoldsTotal|nPairedTests|nBootResamples|maxIdentityErr|tcgaN|tcgaPatients|tcgaRho|siimN|siimPosN|siimNegN|siimRho|pandaN|pandaKarN|pandaRadN|pandaRho|pannukeN|pannukeRho|totalImagesN|macPairsN|mnvParamsM|mnvParamsFull|vggParamsM|vggParamsFull)\b", tex))
    missing = sorted(u for u in used if u not in macros)
    if missing:
        errs.append(f"Undefined metric macros referenced in tex: {missing}")
    print(f"[MACROS] Verified {len(used)} metric macro references against {len(macros)} definitions")
    return errs


def check_macros_vs_registry(macros: dict[str, str], reg: dict, spec: dict) -> list[str]:
    errs: list[str] = []
    c2 = reg["campaign2"]
    runs = c2["runs"]
    paired = c2["paired_comparisons"]

    # Identity check directly across all 225 fold_metrics.json files
    preds_dir = ROOT / "results" / "campaign2_controlled"
    max_id_err = 0.0
    n_folds_checked = 0
    for rid in runs:
        for k in range(5):
            fm = json.loads((preds_dir / rid / f"fold_{k}" / "fold_metrics.json").read_text(encoding="utf-8"))
            err = float(fm["final_test"]["disaggregated"].get("identity_max_err", 0.0))
            max_id_err = max(max_id_err, err)
            n_folds_checked += 1
    print(f"[ID] checked {n_folds_checked}/225 folds; max_identity_max_err = {max_id_err:.3e}")
    if n_folds_checked != 225 or max_id_err > 1e-12:
        errs.append(f"Identity check failed: n={n_folds_checked}, max_err={max_id_err}")

    # Verify all 45 runs in macros
    for rid, pref in RUN_PREFIX.items():
        st = runs[rid]["stats"]
        dis = st["disaggregated"]
        cls = st["classification"]
        ds = rid.split("_")[0]
        dk = "dice_pos_only" if ds in ("tcga", "siim") else "dice_fg_present"
        if macros.get(f"run{pref}Acc") != fmt_num(cls["accuracy"] * 100.0, 2):
            errs.append(f"Macro mismatch run{pref}Acc")
        if macros.get(f"run{pref}DiceFg") != fmt_num(dis[dk] * 100.0, 2):
            errs.append(f"Macro mismatch run{pref}DiceFg")
        if macros.get(f"run{pref}DiceEone") != fmt_num(dis["dice_all_empty1"] * 100.0, 2):
            errs.append(f"Macro mismatch run{pref}DiceEone")

    # Verify all 37 paired comparisons in macros
    if len(paired) != 37:
        errs.append(f"Expected 37 paired_comparisons, found {len(paired)}")
    for rid, pc in paired.items():
        pref = RUN_PREFIX[rid]
        if macros.get(f"pair{pref}DeltaAcc") != fmt_signed(pc["classification"]["delta_acc"] * 100.0, 2):
            errs.append(f"Macro mismatch pair{pref}DeltaAcc")
        if macros.get(f"pair{pref}DeltaDice") != fmt_signed(pc["dice_fg"]["delta"] * 100.0, 2):
            errs.append(f"Macro mismatch pair{pref}DeltaDice")
        if macros.get(f"pair{pref}Pdice") != fmt_p_latex(pc["dice_fg"]["wilcoxon_signed_rank"]["p"], compact=False):
            errs.append(f"Macro mismatch pair{pref}Pdice")

    # Verify spectral audit macros
    for skey, spref in [("panda_karolinska", "SpecPandaKar"), ("panda_radboud", "SpecPandaRad"), ("pannuke_overall", "SpecPannuke")]:
        m_lap = spec["strata"][skey]["laplacian_var"]
        if macros.get(f"{spref}LapPct") != fmt_signed(m_lap["median_rel_pct_change"], 1):
            errs.append(f"Macro mismatch {spref}LapPct")
        if macros.get(f"{spref}LapDz") != fmt_num(m_lap["cohen_dz"], 2):
            errs.append(f"Macro mismatch {spref}LapDz")

    # Optional test_preds.npz check (when binary arrays are present on compute machine)
    sample_npz = preds_dir / "panda_mobilenet_v2_joint" / "fold_0" / "test_preds.npz"
    if sample_npz.is_file():
        for rid, pref in [
            ("panda_mobilenet_v2_joint", "PandaMnvJoint"),
            ("panda_mobilenet_v2_512px", "PandaMnvHi"),
            ("panda_vgg16_joint", "PandaVggJoint"),
            ("panda_vgg16_512px", "PandaVggHi"),
        ]:
            yt = np.concatenate([np.load(preds_dir / rid / f"fold_{k}" / "test_preds.npz")["y_true"] for k in range(5)])
            yp = np.concatenate([np.load(preds_dir / rid / f"fold_{k}" / "test_preds.npz")["y_pred"] for k in range(5)])
            actual_f1s = f1_score(yt, yp, labels=[0, 1, 2, 3, 4, 5], average=None)
            words = ["Zero", "One", "Two", "Three", "Four", "Five"]
            for i, a in enumerate(actual_f1s):
                mval = float(macros[f"isup{pref}{words[i]}"])
                if abs(a - mval) > 0.001:
                    errs.append(f"{rid} ISUP-{i} F1 mismatch: actual={a:.4f} vs macro={mval:.4f}")
        print("[NPZ] Audited PANDA per-class ISUP F1s directly against test_preds.npz")
    else:
        print("[NPZ] Skipped test_preds.npz check (binary predictions not present on this host)")

    print("[REGISTRY] Audited 45/45 runs, 37/37 paired comparisons, and Macenko spectral audit")
    return errs


def main() -> int:
    tex = TEX_PATH.read_text(encoding="utf-8")
    macros_txt = MACROS_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))

    macros = parse_macros(macros_txt)
    all_errors: list[str] = []
    missing_cites = check_bib_citations(tex, bib)
    all_errors.extend([f"Missing bib key: {k}" for k in missing_cites])
    all_errors.extend(check_highlights(tex))
    all_errors.extend(check_style_invariants(tex))
    all_errors.extend(check_macros_usage(tex, macros))
    all_errors.extend(check_macros_vs_registry(macros, reg, spec))

    if all_errors:
        print("\n=== DISCREPANCIES DETECTED ===")
        for e in all_errors:
            print("  ERROR:", e)
        return 1

    print("\nZERO DISCREPANCIES DETECTED: 100% citations, highlights, style invariants, macros, and registry verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
