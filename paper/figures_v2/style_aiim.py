"""Shared AIIM / Elsevier visual style, helpers, and runtime registry loaders.

Follows `.exemplars/VISUAL_STYLE_SPEC.md` strictly:
  - Pure #FFFFFF background, ALWAYS 4-sided boxed axes on quantitative charts.
  - Two-font discipline: DejaVu Sans inside figures (7.5-9.5 pt), Computer
    Modern serif mathtext for embedded math, regular-weight serif (a)/(b)/(c).
  - Matplotlib tab10 categorical palette.
  - Dual output: vector PDF (600 dpi) and raster PNG (300 dpi) in ``out/``.
  - Zero hardcoded quantitative values: schema-agnostic runtime loaders for
    ``results/final_registry.json`` and ``results/macenko_spectral_audit.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PACKAGE_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = PACKAGE_DIR.parents[1]
OUT_DIR: Path = PACKAGE_DIR / "out"
REGISTRY_PATH: Path = REPO_ROOT / "results" / "final_registry.json"
SPECTRAL_AUDIT_PATH: Path = REPO_ROOT / "results" / "macenko_spectral_audit.json"

# ---------------------------------------------------------------------------
# Color palettes & markers (VISUAL_STYLE_SPEC.md §1)
# ---------------------------------------------------------------------------

TAB10: list[str] = [
    "#1F77B4",  # blue
    "#FF7F0E",  # orange
    "#2CA02C",  # green
    "#D62728",  # red
    "#9467BD",  # purple
    "#8C564B",  # brown
]

DATASET_COLORS: dict[str, str] = {
    "tcga": TAB10[0],     # #1F77B4
    "panda": TAB10[1],    # #FF7F0E
    "siim": TAB10[2],     # #2CA02C
    "pannuke": TAB10[3],  # #D62728
}

DATASET_LABELS: dict[str, str] = {
    "tcga": "TCGA-LGG",
    "panda": "PANDA",
    "siim": "SIIM-ACR",
    "pannuke": "PanNuke",
}

ENCODER_MARKERS: dict[str, str] = {
    "vgg16": "o",
    "mobilenet_v2": "s",
}

ENCODER_LABELS: dict[str, str] = {
    "vgg16": "VGG16",
    "mobilenet_v2": "MNV2",
}

# Stage container dashed border colors (catrian_p9-09.png convention)
STAGE_COLORS: dict[str, str] = {
    "input": "#D62728",     # red
    "arch": "#2E75B6",      # steel blue
    "protocol": "#ED7D31",  # amber/orange
    "blocks": "#548235",    # forest green
}

# Qualitative overlay palette (zenk_p19-19.png convention)
OVERLAY_GT_COLOR = "#2E5BFF"
OVERLAY_PRED_COLOR = "#E05A47"
OVERLAY_MULTICLASS_COLORS: list[str] = [
    "#2E5BFF",  # class 1
    "#E05A47",  # class 2
    "#8AC926",  # class 3
    "#F77F00",  # class 4
    "#9467BD",  # class 5
]

# Neutrals
BG_WHITE = "#FFFFFF"
SPINE_BLACK = "#000000"
GRID_GRAY = "#DCDCDC"
DIVIDER_GRAY = "#A6A6A6"
REF_GRAY = "#BFBFBF"
NULL_GRAY = "#7F7F7F"

PDF_DPI = 600
PNG_DPI = 300
FIG_WIDTH = 10.0


# ---------------------------------------------------------------------------
# Matplotlib rcParams & axis helpers
# ---------------------------------------------------------------------------

def apply_aiim_style() -> None:
    """Apply the locked AIIM/Elsevier rcParams contract (idempotent)."""
    rc = matplotlib.rcParams
    rc["figure.facecolor"] = BG_WHITE
    rc["axes.facecolor"] = BG_WHITE
    rc["savefig.facecolor"] = BG_WHITE

    rc["font.family"] = "sans-serif"
    rc["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
    # STIX math keeps the serif look but embeds proper ToUnicode mappings so
    # text extractors (pdftotext) recover "ρ = 77.7%" instead of "½ = 77:7%".
    rc["mathtext.fontset"] = "stix"

    # Calibrated for FIG_WIDTH = 10.0 in scaled to ~6.6 in LaTeX \textwidth (0.66x)
    rc["font.size"] = 9.2
    rc["axes.titlesize"] = 9.8
    rc["axes.titleweight"] = "normal"
    rc["axes.labelsize"] = 9.5
    rc["axes.labelweight"] = "normal"
    rc["xtick.labelsize"] = 8.4
    rc["ytick.labelsize"] = 8.4
    rc["legend.fontsize"] = 8.2

    # ALWAYS 4-sided boxed axes on quantitative charts (never despine)
    rc["axes.spines.top"] = True
    rc["axes.spines.right"] = True
    rc["axes.spines.bottom"] = True
    rc["axes.spines.left"] = True
    rc["axes.edgecolor"] = SPINE_BLACK
    rc["axes.linewidth"] = 0.8
    rc["axes.axisbelow"] = True

    rc["xtick.direction"] = "out"
    rc["ytick.direction"] = "out"
    rc["xtick.major.size"] = 3.5
    rc["ytick.major.size"] = 3.5
    rc["xtick.major.width"] = 0.7
    rc["ytick.major.width"] = 0.7

    rc["grid.color"] = GRID_GRAY
    rc["grid.linestyle"] = "-"
    rc["grid.linewidth"] = 0.6

    rc["legend.frameon"] = True
    rc["legend.facecolor"] = BG_WHITE
    rc["legend.framealpha"] = 0.92
    rc["legend.edgecolor"] = "#CCCCCC"
    rc["legend.fancybox"] = False

    rc["lines.linewidth"] = 1.5
    rc["pdf.fonttype"] = 42
    rc["ps.fonttype"] = 42
    rc["savefig.dpi"] = PDF_DPI


def box_axes(
    ax: matplotlib.axes.Axes,
    *,
    x_grid: bool = False,
    y_grid: bool = True,
    edgecolor: str = SPINE_BLACK,
    lw: float = 0.8,
) -> matplotlib.axes.Axes:
    """Enforce 4-sided boxed spines and subtle solid light-gray gridlines."""
    ax.set_facecolor(BG_WHITE)
    for side in ("top", "right", "bottom", "left"):
        sp = ax.spines[side]
        sp.set_visible(True)
        sp.set_color(edgecolor)
        sp.set_linewidth(lw)

    ax.grid(False)
    if x_grid and y_grid:
        ax.grid(True, axis="both", linestyle="-", color=GRID_GRAY, linewidth=0.6, zorder=0)
    elif y_grid:
        ax.grid(True, axis="y", linestyle="-", color=GRID_GRAY, linewidth=0.6, zorder=0)
    elif x_grid:
        ax.grid(True, axis="x", linestyle="-", color=GRID_GRAY, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    return ax


def load_fold_fg_dice(run_id: str) -> list[float]:
    """Return 5 outer-fold foreground/positive Dice scores (in [0, 100]) from fold_metrics.json."""
    ds = run_id.split("_")[0]
    dk = "dice_pos_only" if ds in ("tcga", "siim") else "dice_fg_present"
    c2_dir = REPO_ROOT / "results" / "campaign2_controlled" / run_id
    vals: list[float] = []
    for k in range(5):
        p = c2_dir / f"fold_{k}" / "fold_metrics.json"
        if not p.is_file():
            continue
        fm = json.loads(p.read_text(encoding="utf-8"))
        v = safe_float((fm.get("final_test") or {}).get("disaggregated", {}).get(dk))
        if math.isfinite(v):
            vals.append(scale_pct(v))
    return vals


def load_grad_weights(run_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate 5-fold epoch-wise (w_seg, w_cls) mean and std from grad_log.jsonl."""
    c2_dir = REPO_ROOT / "results" / "campaign2_controlled" / run_id
    by_ep_seg: dict[int, list[float]] = {}
    by_ep_cls: dict[int, list[float]] = {}
    for k in range(5):
        p = c2_dir / f"fold_{k}" / "grad_log.jsonl"
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ep = rec.get("epoch")
            ws, wc = rec.get("w_seg"), rec.get("w_cls")
            if ep is not None and ws is not None and wc is not None:
                by_ep_seg.setdefault(int(ep), []).append(float(ws))
                by_ep_cls.setdefault(int(ep), []).append(float(wc))
    if not by_ep_seg:
        empty = np.array([], dtype=float)
        return np.array([], dtype=int), empty, empty, empty, empty
    eps = sorted(by_ep_seg.keys())
    ep_arr = np.asarray(eps, dtype=int)
    ws_mean = np.asarray([float(np.mean(by_ep_seg[e])) for e in eps], dtype=float)
    ws_sd = np.asarray([float(np.std(by_ep_seg[e])) for e in eps], dtype=float)
    wc_mean = np.asarray([float(np.mean(by_ep_cls[e])) for e in eps], dtype=float)
    wc_sd = np.asarray([float(np.std(by_ep_cls[e])) for e in eps], dtype=float)
    return ep_arr, ws_mean, ws_sd, wc_mean, wc_sd


def load_grad_trajectory_folds(
    run_id: str,
    *,
    min_folds: int = 2,
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Aggregate 5-fold epoch-wise median and IQR (q25, q75) from grad_log.jsonl.

    Returns ``(epochs, stats)`` where ``stats[key] = (median, q25, q75)`` for
    ``norm_ratio``, ``mean_cos_sim``, and ``conflict_rate``.
    """
    c2_dir = REPO_ROOT / "results" / "campaign2_controlled" / run_id
    buckets: dict[str, dict[int, list[float]]] = {
        "norm_ratio": {},
        "mean_cos_sim": {},
        "conflict_rate": {},
    }
    for k in range(5):
        p = c2_dir / f"fold_{k}" / "grad_log.jsonl"
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ep = rec.get("epoch")
            if ep is None:
                continue
            ep_i = int(ep)
            nr = rec.get("norm_ratio")
            if nr is None:
                nc, ns = rec.get("mean_norm_cls"), rec.get("mean_norm_seg")
                if nc is not None and ns is not None and float(ns) > 0:
                    nr = float(nc) / float(ns)
            if nr is not None and math.isfinite(float(nr)):
                buckets["norm_ratio"].setdefault(ep_i, []).append(float(nr))
            for key in ("mean_cos_sim", "conflict_rate"):
                val = rec.get(key)
                if val is not None and math.isfinite(float(val)):
                    buckets[key].setdefault(ep_i, []).append(float(val))

    all_eps = sorted(set().union(*(b.keys() for b in buckets.values())))
    valid_eps = [
        e for e in all_eps
        if max((len(buckets[k].get(e, [])) for k in buckets), default=0) >= min_folds
    ]
    if not valid_eps:
        return np.array([], dtype=int), {}

    ep_arr = np.asarray(valid_eps, dtype=int)
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, ep_map in buckets.items():
        med, q25, q75 = [], [], []
        for e in valid_eps:
            vals = ep_map.get(e, [])
            if vals:
                arr = np.asarray(vals, dtype=float)
                med.append(float(np.median(arr)))
                q25.append(float(np.percentile(arr, 25)))
                q75.append(float(np.percentile(arr, 75)))
            else:
                med.append(float("nan"))
                q25.append(float("nan"))
                q75.append(float("nan"))
        out[key] = (np.asarray(med), np.asarray(q25), np.asarray(q75))
    return ep_arr, out


def add_panel_label(
    ax: matplotlib.axes.Axes,
    label: str,
    y_offset: float = -0.22,
    x_pos: float = 0.5,
    fontsize: float = 10.0,
) -> matplotlib.text.Text:
    """Place a regular-weight serif panel label ``(a)`` centered below an axis."""
    return ax.text(
        x_pos,
        y_offset,
        label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontfamily="serif",
        fontsize=fontsize,
        fontweight="normal",
        color=SPINE_BLACK,
    )


def plot_ci_errorbar(
    ax: matplotlib.axes.Axes,
    x: np.ndarray | list[float] | float,
    y: np.ndarray | list[float] | float,
    lo: np.ndarray | list[float] | float | None = None,
    hi: np.ndarray | list[float] | float | None = None,
    *,
    xerr_bounds: tuple[Any, Any] | None = None,
    color: str = SPINE_BLACK,
    marker: str = "o",
    markersize: float = 5.5,
    capsize: float = 3.0,
    elinewidth: float = 1.0,
    linestyle: str = "none",
    label: str | None = None,
    zorder: int = 4,
    mfc: str | None = None,
) -> Any:
    """Plot point(s) with asymmetric 95% CI whiskers safely clipped >= 0."""
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    y_arr = np.atleast_1d(np.asarray(y, dtype=float))

    yerr = None
    if lo is not None and hi is not None:
        lo_arr = np.atleast_1d(np.asarray(lo, dtype=float))
        hi_arr = np.atleast_1d(np.asarray(hi, dtype=float))
        err_lo = np.where(np.isfinite(lo_arr), np.maximum(0.0, y_arr - lo_arr), 0.0)
        err_hi = np.where(np.isfinite(hi_arr), np.maximum(0.0, hi_arr - y_arr), 0.0)
        yerr = np.vstack([err_lo, err_hi])

    xerr = None
    if xerr_bounds is not None:
        x_lo = np.atleast_1d(np.asarray(xerr_bounds[0], dtype=float))
        x_hi = np.atleast_1d(np.asarray(xerr_bounds[1], dtype=float))
        ex_lo = np.where(np.isfinite(x_lo), np.maximum(0.0, x_arr - x_lo), 0.0)
        ex_hi = np.where(np.isfinite(x_hi), np.maximum(0.0, x_hi - x_arr), 0.0)
        xerr = np.vstack([ex_lo, ex_hi])

    return ax.errorbar(
        x_arr,
        y_arr,
        yerr=yerr,
        xerr=xerr,
        fmt=marker,
        color=color,
        mfc=mfc if mfc is not None else color,
        mec=color,
        markersize=markersize,
        ecolor=color,
        elinewidth=elinewidth,
        capsize=capsize,
        linestyle=linestyle,
        label=label,
        zorder=zorder,
    )


def save_figure(
    fig: matplotlib.figure.Figure,
    name: str,
    out_dir: Path = OUT_DIR,
    tight: bool = True,
) -> list[Path]:
    """Save figure as vector PDF (600 dpi) and raster PNG (300 dpi) into ``out/``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{name}.pdf"
    png_path = out_dir / f"{name}.png"
    bbox = "tight" if tight else None
    pad = 0.06 if tight else 0.0
    fig.savefig(pdf_path, format="pdf", dpi=PDF_DPI, bbox_inches=bbox, pad_inches=pad)
    fig.savefig(png_path, format="png", dpi=PNG_DPI, bbox_inches=bbox, pad_inches=pad)
    plt.close(fig)
    return [pdf_path, png_path]


# ---------------------------------------------------------------------------
# Runtime JSON loaders & schema-agnostic Campaign II adapters
# ---------------------------------------------------------------------------

def load_final_registry(path: Path | None = None) -> dict[str, Any]:
    """Load ``results/final_registry.json`` safely (returns empty dict if missing)."""
    p = Path(path) if path is not None else REGISTRY_PATH
    if not p.is_file():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def load_spectral_audit(
    path: Path | None = None,
    registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load ``results/macenko_spectral_audit.json`` (or embedded registry copy)."""
    p = Path(path) if path is not None else SPECTRAL_AUDIT_PATH
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    if registry and isinstance(registry.get("macenko_spectral_audit"), dict):
        return registry["macenko_spectral_audit"]
    return {}


def get_runs(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the Campaign II runs mapping under either top-level or nested schema."""
    if isinstance(registry.get("runs"), dict):
        return registry["runs"]
    c2 = registry.get("campaign2")
    if isinstance(c2, dict) and isinstance(c2.get("runs"), dict):
        return c2["runs"]
    return {}


def get_paired_comparisons(registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return top-level/campaign2 paired_comparisons mapping if present."""
    if isinstance(registry.get("paired_comparisons"), dict):
        return registry["paired_comparisons"]
    c2 = registry.get("campaign2")
    if isinstance(c2, dict) and isinstance(c2.get("paired_comparisons"), dict):
        return c2["paired_comparisons"]
    return {}


def run_cfg(run_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized config metadata for a run across registry schema variants."""
    merged: dict[str, Any] = {}
    folds = run_dict.get("folds")
    if isinstance(folds, dict) and folds:
        first_k = sorted(folds.keys(), key=lambda x: int(x) if str(x).isdigit() else 999)[0]
        f0 = folds[first_k]
        if isinstance(f0, dict) and isinstance(f0.get("metrics"), dict):
            merged.update(f0["metrics"])
    rc = run_dict.get("run_config")
    if isinstance(rc, dict):
        merged.update(rc)
    for k in (
        "run_id",
        "control_id",
        "dataset",
        "encoder",
        "task_mode",
        "seg_loss",
        "grad_method",
        "img_size",
        "lambda_seg",
        "lambda_cls",
        "no_macenko",
        "no_skip_connections",
        "lr",
        "seed",
        "status",
    ):
        if k in run_dict and run_dict[k] is not None:
            merged[k] = run_dict[k]
    return merged


def run_stats(run_dict: dict[str, Any]) -> dict[str, Any]:
    """Return the stats container (supports nested ``run['stats']`` or flat ``run``)."""
    st = run_dict.get("stats")
    return st if isinstance(st, dict) else run_dict


def run_cls(run_dict: dict[str, Any]) -> dict[str, Any]:
    return run_stats(run_dict).get("classification") or {}


def run_disagg(run_dict: dict[str, Any]) -> dict[str, Any]:
    return run_stats(run_dict).get("disaggregated") or {}


def _valid_ci_pair(val: Any) -> tuple[float, float] | None:
    if isinstance(val, (list, tuple)) and len(val) >= 2:
        try:
            lo, hi = float(val[0]), float(val[1])
        except (TypeError, ValueError):
            return None
        if math.isfinite(lo) and math.isfinite(hi):
            return (lo, hi)
    return None


def get_ci(run_dict: dict[str, Any], metric: str) -> tuple[float, float] | None:
    """Resolve 95% bootstrap CI ``(lo, hi)`` for ``metric`` across schema variants."""
    st = run_stats(run_dict)
    for container in (run_dict.get("bootstrap_95ci"), st.get("bootstrap_95ci")):
        if isinstance(container, dict):
            pair = _valid_ci_pair(container.get(metric))
            if pair is not None:
                return pair

    key_map = {
        "dice_all_empty1": ("pooled_dice",),
        "dice_fg": ("pooled_dice_fg",),
        "dice_pos_only": ("pooled_dice_fg",),
        "dice_fg_present": ("pooled_dice_fg",),
        "acc": ("pooled_acc",),
        "accuracy": ("pooled_acc",),
    }
    for pkey in key_map.get(metric, ()):
        blk = st.get(pkey)
        if isinstance(blk, dict):
            pair = _valid_ci_pair(blk.get("bootstrap_ci95") or blk.get("bootstrap_95ci"))
            if pair is not None:
                return pair
    return None


def get_paired_record(
    registry: dict[str, Any],
    run_id: str,
) -> dict[str, Any] | None:
    """Return normalized paired comparison dict for ``run_id`` vs its control.

    Normalized keys:
      ``control``, ``delta_acc``, ``delta_acc_ci95``, ``mcnemar_midp``,
      ``delta_dice_fg``, ``delta_dice_fg_ci95``, ``wilcoxon_p_fg``,
      ``delta_dice_all_empty1``, ``delta_dice_all_empty1_ci95``,
      ``wilcoxon_p_all1``.
    """
    runs = get_runs(registry)
    r = runs.get(run_id, {})
    pvc = r.get("paired_vs_control")
    if isinstance(pvc, dict) and pvc:
        return {
            "control": pvc.get("control") or run_cfg(r).get("control_id"),
            "delta_acc": pvc.get("delta_acc"),
            "delta_acc_ci95": _valid_ci_pair(pvc.get("delta_acc_ci95") or pvc.get("acc_ci95")),
            "mcnemar_midp": pvc.get("mcnemar_midp"),
            "delta_dice_fg": pvc.get("delta_dice_fg"),
            "delta_dice_fg_ci95": _valid_ci_pair(
                pvc.get("delta_dice_fg_ci95") or pvc.get("dice_fg_ci95")
            ),
            "wilcoxon_p_fg": pvc.get("wilcoxon_p_fg") or pvc.get("wilcoxon_p"),
            "delta_dice_all_empty1": pvc.get("delta_dice_all_empty1"),
            "delta_dice_all_empty1_ci95": _valid_ci_pair(
                pvc.get("delta_dice_all_empty1_ci95") or pvc.get("dice_all_empty1_ci95")
            ),
            "wilcoxon_p_all1": pvc.get("wilcoxon_p_all1") or pvc.get("wilcoxon_p"),
        }

    cp = get_paired_comparisons(registry).get(run_id)
    if not isinstance(cp, dict) or "no matched" in str(cp.get("verdict", "")):
        return None
    cls_blk = cp.get("classification") or {}
    mc = cls_blk.get("mcnemar") or {}
    dfg = cp.get("dice_fg") or {}
    d1 = cp.get("dice_all_empty1") or {}
    return {
        "control": cp.get("control"),
        "delta_acc": cls_blk.get("delta_acc"),
        "delta_acc_ci95": _valid_ci_pair(cls_blk.get("delta_acc_bootstrap_ci95")),
        "mcnemar_midp": mc.get("p_mid"),
        "delta_dice_fg": dfg.get("delta"),
        "delta_dice_fg_ci95": _valid_ci_pair(dfg.get("delta_bootstrap_ci95")),
        "wilcoxon_p_fg": (dfg.get("wilcoxon_signed_rank") or {}).get("p"),
        "delta_dice_all_empty1": d1.get("delta"),
        "delta_dice_all_empty1_ci95": _valid_ci_pair(d1.get("delta_bootstrap_ci95")),
        "wilcoxon_p_all1": (d1.get("wilcoxon_signed_rank") or {}).get("p"),
    }


def _cfg_matches(cfg: dict[str, Any], criteria: dict[str, Any]) -> bool:
    for k, target in criteria.items():
        if target is None:
            continue
        val = cfg.get(k)
        if isinstance(target, bool):
            if bool(val) != target:
                return False
        elif isinstance(target, (int, float)) and not isinstance(target, bool):
            try:
                if val is None or abs(float(val) - float(target)) > 1e-6:
                    return False
            except (TypeError, ValueError):
                return False
        else:
            if str(val).lower() != str(target).lower():
                return False
    return True


def find_runs(
    registry: dict[str, Any],
    *,
    prefer_complete: bool = True,
    **criteria: Any,
) -> list[tuple[str, dict[str, Any]]]:
    """Find ``(run_id, run_dict)`` pairs matching ``run_config`` criteria."""
    runs = get_runs(registry)
    matches: list[tuple[str, dict[str, Any]]] = []
    for rid, rdict in sorted(runs.items()):
        cfg = run_cfg(rdict)
        if _cfg_matches(cfg, criteria):
            matches.append((rid, rdict))
    if prefer_complete and matches:
        complete = [m for m in matches if m[1].get("status") == "complete"]
        if complete:
            return complete
    return matches


def resolve_run(
    registry: dict[str, Any],
    id_candidates: list[str] | tuple[str, ...] = (),
    **criteria: Any,
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve a single run by candidate IDs first, then by ``run_config`` criteria."""
    runs = get_runs(registry)
    for cid in id_candidates:
        if cid in runs:
            return cid, runs[cid]
    matches = find_runs(registry, **criteria)
    if matches:
        return matches[0]
    return None, None


def extract_grad_summary(run_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract best-epoch or overall gradient summary from ``run['grad_log']``."""
    glog = run_dict.get("grad_log")
    if not isinstance(glog, dict) or not glog:
        return {}
    at_best = glog.get("at_best_epoch")
    if isinstance(at_best, dict) and at_best:
        return at_best

    per_ep = glog.get("per_epoch")
    folds = run_dict.get("folds")
    if isinstance(per_ep, dict) and per_ep and isinstance(folds, dict) and folds:
        best_epochs = []
        for fval in folds.values():
            be = (fval.get("metrics") or {}).get("best_epoch")
            if be is not None:
                try:
                    best_epochs.append(int(be))
                except (TypeError, ValueError):
                    pass
        if best_epochs:
            target_ep = str(int(round(float(np.median(best_epochs)))))
            if target_ep in per_ep and isinstance(per_ep[target_ep], dict):
                return per_ep[target_ep]
    return glog


def extract_grad_trajectory(run_dict: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return sorted epochs and arrays from ``grad_log['per_epoch']``."""
    glog = run_dict.get("grad_log") or {}
    per_ep = glog.get("per_epoch")
    if not isinstance(per_ep, dict) or not per_ep:
        return np.array([], dtype=int), {}

    epochs_sorted = sorted(
        (int(k), v) for k, v in per_ep.items() if str(k).isdigit() and isinstance(v, dict)
    )
    if not epochs_sorted:
        return np.array([], dtype=int), {}

    ep_arr = np.array([e for e, _ in epochs_sorted], dtype=int)
    keys = (
        "mean_cos_sim",
        "conflict_rate",
        "mean_norm_cls",
        "mean_norm_seg",
        "norm_ratio",
        "w_seg",
        "w_cls",
    )
    series: dict[str, np.ndarray] = {}
    for k in keys:
        vals = []
        for _, rec in epochs_sorted:
            v = rec.get(k)
            if v is None and k == "norm_ratio":
                nc, ns = rec.get("mean_norm_cls"), rec.get("mean_norm_seg")
                if nc is not None and ns is not None and float(ns) > 0:
                    v = float(nc) / float(ns)
            vals.append(float(v) if v is not None else float("nan"))
        series[k] = np.asarray(vals, dtype=float)
    return ep_arr, series


def safe_float(val: Any) -> float:
    """Convert to float or NaN safely."""
    if val is None:
        return float("nan")
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def scale_pct(val: Any) -> float:
    """Convert metric in [0, 1] (or already pct) to percentage [0, 100]."""
    f = safe_float(val)
    if math.isnan(f):
        return f
    return f * 100.0 if abs(f) <= 1.0001 else f


def scale_delta_pct(val: Any) -> float:
    """Convert signed delta in [-1, 1] to percentage points."""
    f = safe_float(val)
    if math.isnan(f):
        return f
    return f * 100.0 if abs(f) <= 1.0001 else f


def scale_ci_pct(ci: tuple[float, float] | None) -> tuple[float, float] | None:
    if ci is None:
        return None
    return (scale_pct(ci[0]), scale_pct(ci[1]))


def scale_delta_ci_pct(ci: tuple[float, float] | None) -> tuple[float, float] | None:
    if ci is None:
        return None
    return (scale_delta_pct(ci[0]), scale_delta_pct(ci[1]))


apply_aiim_style()
