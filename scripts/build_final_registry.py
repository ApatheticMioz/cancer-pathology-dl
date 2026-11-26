#!/usr/bin/env python3
"""build_final_registry.py — merge every completed study into ONE authoritative,
checksummed registry plus a human-readable summary for the paper writer.

Inputs (all optional; the builder degrades gracefully while Campaign II is
still running — a smoke build over a mock tree is supported for unit checks):

  1. results/campaign1_reconciled.json          (scripts/reconcile_campaign1.py)
  2. results/macenko_spectral_audit.json        (scripts/macenko_spectral_audit.py)
  3. results/campaign2_controlled/<run_id>/fold_<k>/
       fold_metrics.json  test_preds.npz  run_config.json  grad_log.jsonl
       epoch_log.jsonl  (summary.json at run level)

Statistical protocol (fixes all prior single-CI / unpaired flaws):

  * Per run: fold-level mean +/- SD across the 5 outer folds, PLUS a
    pooled outer-fold bootstrap: all outer-test cases are pooled across the
    5 folds and resampled 10,000 times AT CLUSTER LEVEL — TCGA clusters are
    patient_id (derived from the case-id "TCGA_<P>_<S>_<ST>_<path>" form),
    image/patch-level datasets (PANDA / SIIM / PanNuke) cluster at sample
    level (case_id). A case can never appear twice in one resample.
  * Paired significance of every Campaign II ablation/mitigation run vs its
    declared control_id (matched on (dataset, encoder, fold) so the two arms
    share the exact outer-test set):
       - 10,000-resample paired bootstrap CI of Delta on per-sample metrics
         (resampling the shared cluster units of the arm run; the control
         values at the same cluster indices are included/excluded together)
       - Exact McNemar test on classification predictions (y_pred arm/ctrl vs
         y_true) with mid-p correction
       - Paired Wilcoxon signed-rank on per-sample dice_fg and dice_all_empty1
  * Checksums: sha256 of every consumed input artifact, plus a sha256 of the
    registry payload itself (stable key order), recorded in the registry.

Outputs:
  results/final_registry.json          (machine-readable, checksummed)
  results/final_summary_for_writer.md  (human-readable summary tables)

Usage:
  venv/bin/python scripts/build_final_registry.py
  venv/bin/python scripts/build_final_registry.py --mock-dir <tmp>  # smoke/unit
  venv/bin/python scripts/build_final_registry.py --max-bootstrap 200  # fast CI
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn import metrics as skm

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
C2_DEFAULT = RESULTS / "campaign2_controlled"
PANDA_TRAIN_CSV = ROOT / "data" / "PANDA" / "train.csv"
N_BOOT_DEFAULT = 10_000
ALPHA = 0.05
_PANDA_PROVIDER_CACHE: dict[tuple[Path, int], dict[str, str]] = {}

# ---------------------------------------------------------------------------
# checksums
# ---------------------------------------------------------------------------

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def rel(p: Path) -> str:
    """Path relative to ROOT if possible, else absolute (mock trees live outside)."""
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)



def load_json(path: Path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------
# campaign2 discovery & validation
# ---------------------------------------------------------------------------

def fold_metrics_valid(p: Path) -> bool:
    if not p.is_file():
        return False
    try:
        m = load_json(p)
    except Exception:
        return False
    ft = m.get("final_test") or {}
    return (
        m.get("status") == "completed"
        and "dice" in ft
        and all(np.isfinite(float(ft.get(k, np.nan))) for k in ("loss", "acc", "dice"))
        and (ft.get("n_test", 0) or 0) > 0
    )


def discover_runs(c2dir: Path) -> list[Path]:
    if not c2dir.is_dir():
        return []
    return sorted(p for p in c2dir.iterdir() if p.is_dir())


# ---------------------------------------------------------------------------
# clustering
# ---------------------------------------------------------------------------

def patient_of_tcga_case_id(cid: str) -> str:
    """TCGA_CS_4941_19960909_1 -> TCGA_CS_4941  (barcode patient level)."""
    parts = str(cid).split("_")
    if len(parts) >= 3 and parts[0] == "TCGA":
        return "_".join(parts[:3])
    return str(cid)


def cluster_ids(
    dataset: str,
    case_ids: np.ndarray,
    groups: np.ndarray | None = None,
) -> np.ndarray:
    case_ids = np.asarray(case_ids, dtype=object)
    if groups is not None:
        g_arr = np.asarray(groups, dtype=object)
        if (
            g_arr.size == case_ids.size
            and g_arr.size > 0
            and all(g is not None and str(g) != "" for g in g_arr)
        ):
            return np.array([str(g) for g in g_arr])
    if dataset == "tcga":
        return np.array([patient_of_tcga_case_id(c) for c in case_ids])
    # image/patch-level datasets cluster at sample level (case_id)
    return np.array([str(c) for c in case_ids])


# ---------------------------------------------------------------------------
# bootstrap CIs
# ---------------------------------------------------------------------------

def _ci(x: np.ndarray) -> tuple[float, float]:
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))


def _resample_cluster_means(
    cluster_sums: np.ndarray,
    cluster_sizes: np.ndarray,
    n_boot: int,
    seed: int = 42,
    block: int = 1024,
) -> np.ndarray:
    """Mean of cluster-resampled units: resample cluster IDs with replacement;
    each resample's statistic = sum(chosen cluster sums) / sum(chosen sizes).
    Block-wise for memory bounds (block x k float matrix per block)."""
    k = cluster_sums.size
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for s in range(0, n_boot, block):
        e = min(s + block, n_boot)
        chosen = rng.integers(0, k, size=(e - s, k))
        out[s:e] = cluster_sums[chosen].sum(axis=1) / np.maximum(1, cluster_sizes[chosen].sum(axis=1))
    return out


def _cluster_units(values: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster sums and sizes of `values` (assumed aligned with clusters)."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    k = uniq.size
    csum = np.bincount(inv, weights=values, minlength=k)
    clen = np.bincount(inv, minlength=k).astype(np.float64)
    return csum, clen


def cluster_bootstrap_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int,
    seed: int = 42,
) -> tuple[float, float]:
    """Mean of `values` under cluster-level resampling (10k by default)."""
    if values.size == 0:
        return (float("nan"), float("nan"))
    csum, clen = _cluster_units(values, clusters)
    if csum.size <= 1:
        return (float(values.mean()), float(values.mean()))
    return _ci(_resample_cluster_means(csum, clen, n_boot, seed))


def paired_bootstrap_ci_delta(
    a: np.ndarray,
    c: np.ndarray,
    clusters: np.ndarray,
    n_boot: int,
    seed: int = 42,
) -> tuple[float, float]:
    """Paired bootstrap CI of mean(a - c): resample cluster units of the
    (identical-order) arm sample; control values at the same indices travel
    with them, so each resample keeps strict pairing."""
    n = min(a.size, c.size)
    if n == 0:
        return (float("nan"), float("nan"))
    d = (a - c)[:n]
    csum, clen = _cluster_units(d, clusters[:n])
    if csum.size <= 1:
        return (float(d.mean()), float(d.mean()))
    return _ci(_resample_cluster_means(csum, clen, n_boot, seed))


# ---------------------------------------------------------------------------
# exact McNemar (with mid-p correction)
# ---------------------------------------------------------------------------

def mcnemar_exact_midp(b: int, c: int) -> tuple[float, float]:
    """b = flipped arm->correct vs control-wrong, c = flipped control->correct.
    Exact two-sided binomial test with mid-p correction under H0: b~Bin(b+c, 0.5)."""
    n = int(b) + int(c)
    if n == 0:
        return (float("nan"), float("nan"))
    p_two_sided = float(stats.binomtest(int(b), n, 0.5, alternative="two-sided").pvalue)
    p_mid = p_two_sided - 0.5 * float(stats.binom.pmf(int(b), n, 0.5))
    return (p_two_sided, float(max(0.0, p_mid)))


# ---------------------------------------------------------------------------
# per-run analysis
# ---------------------------------------------------------------------------

def _load_fold_preds(fold_dir: Path) -> dict | None:
    npz_path = fold_dir / "test_preds.npz"
    if not npz_path.is_file():
        return None
    z = np.load(npz_path, allow_pickle=True)
    return {
        "y_true": np.asarray(z["y_true"]),
        "y_pred": np.asarray(z["y_pred"]),
        "dice_fg": (np.asarray(z["per_sample_dice_fg"], dtype=np.float64)
                    if "per_sample_dice_fg" in z else None),
        "dice_all1": np.asarray(z["per_sample_dice_all1"], dtype=np.float64),
        "dice_all0": np.asarray(z["per_sample_dice_all0"], dtype=np.float64),
        "empty_gt": np.asarray(z["empty_gt"], dtype=bool),
        "empty_pred": np.asarray(z["empty_pred"], dtype=bool),
        "case_ids": np.asarray(z["case_ids"], dtype=object),
        "groups": (np.asarray(z["groups"], dtype=object)
                   if "groups" in z else None),
    }


def _load_grad_log(fold_dir: Path) -> list[dict]:
    gpath = fold_dir / "grad_log.jsonl"
    if not gpath.is_file():
        return []
    records = []
    for line in gpath.read_text().splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _mean_finite(vals: list) -> float | None:
    arr = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    return float(np.mean(arr)) if arr else None


def _mean_sd_finite(vals: list) -> tuple[float | None, float | None]:
    arr = [float(v) for v in vals if v is not None and np.isfinite(float(v))]
    if not arr:
        return None, None
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)


def summarize_grad_logs(
    grad_logs_by_fold: dict[int, list[dict]],
    folds: dict[int, dict],
) -> dict | None:
    """Summarize grad_log.jsonl per epoch, at best_epoch, and overall across completed folds."""
    all_recs: list[dict] = []
    best_recs: list[dict] = []
    by_epoch: dict[int, list[dict]] = {}
    final_w_seg_vals: list[float] = []
    final_w_cls_vals: list[float] = []

    for k in sorted(grad_logs_by_fold):
        recs = grad_logs_by_fold[k]
        if not recs:
            continue
        all_recs.extend(recs)
        for rec in recs:
            ep = int(rec.get("epoch", 0))
            by_epoch.setdefault(ep, []).append(rec)
        last = recs[-1]
        fm = (folds.get(k, {}).get("metrics") or {})
        ws = last.get("w_seg", fm.get("final_w_seg"))
        wc = last.get("w_cls", fm.get("final_w_cls"))
        if ws is not None:
            final_w_seg_vals.append(float(ws))
        if wc is not None:
            final_w_cls_vals.append(float(wc))

        best_ep = fm.get("best_epoch")
        best_rec = None
        if best_ep is not None:
            try:
                best_ep_i = int(best_ep)
                for rec in recs:
                    if rec.get("epoch") is not None and int(rec.get("epoch")) == best_ep_i:
                        best_rec = rec
                        break
            except (TypeError, ValueError):
                best_rec = None
        best_recs.append(best_rec if best_rec is not None else last)

    if not all_recs:
        return None

    def _agg_block(recs: list[dict]) -> dict:
        m_cls = _mean_finite([r.get("mean_norm_cls") for r in recs])
        m_seg = _mean_finite([r.get("mean_norm_seg") for r in recs])
        n_ratio = _mean_finite([r.get("norm_ratio") for r in recs])
        if n_ratio is None and m_cls is not None and m_seg is not None and m_seg > 0.0:
            n_ratio = float(m_cls / m_seg)
        return {
            "mean_cos_sim": _mean_finite([r.get("mean_cos_sim") for r in recs]),
            "conflict_rate": _mean_finite([r.get("conflict_rate") for r in recs]),
            "mean_norm_cls": m_cls,
            "mean_norm_seg": m_seg,
            "norm_ratio": n_ratio,
        }

    overall = _agg_block(all_recs)
    overall["n_records"] = len(all_recs)
    overall["final_w_seg"] = _mean_finite(final_w_seg_vals)
    overall["final_w_cls"] = _mean_finite(final_w_cls_vals)
    overall["at_best_epoch"] = _agg_block(best_recs)

    per_epoch = {}
    for ep in sorted(by_epoch):
        erecs = by_epoch[ep]
        eblock = _agg_block(erecs)
        eblock["n_folds"] = len(erecs)
        eblock["w_seg"] = _mean_finite([r.get("w_seg") for r in erecs])
        eblock["w_cls"] = _mean_finite([r.get("w_cls") for r in erecs])
        per_epoch[str(ep)] = eblock

    overall["per_epoch"] = per_epoch
    return overall


def _aggregate_classification(
    folds: dict[int, dict],
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    dataset: str,
) -> dict:
    fold_cls = [
        (folds[k]["metrics"].get("final_test") or {}).get("classification") or {}
        for k in sorted(folds)
    ]
    mean_acc, sd_acc = _mean_sd_finite([c.get("accuracy") for c in fold_cls])
    mean_mf1, sd_mf1 = _mean_sd_finite([c.get("macro_f1") for c in fold_cls])
    mean_wf1, sd_wf1 = _mean_sd_finite([c.get("weighted_f1") for c in fold_cls])
    mean_qwk, sd_qwk = _mean_sd_finite([c.get("qwk") for c in fold_cls])

    pcf_lists = [c["per_class_f1"] for c in fold_cls if c.get("per_class_f1")]
    mean_pcf = (
        [float(x) for x in np.mean(np.asarray(pcf_lists, dtype=np.float64), axis=0)]
        if pcf_lists
        else None
    )

    pooled_acc = pooled_mf1 = pooled_wf1 = pooled_qwk = None
    pooled_pcf = pooled_cm = None

    if y_true_all.size > 0 and y_pred_all.size == y_true_all.size:
        n_cls_from_pcf = len(mean_pcf) if mean_pcf else 0
        n_cls = max(
            n_cls_from_pcf,
            int(y_true_all.max(initial=0)) + 1,
            int(y_pred_all.max(initial=0)) + 1,
            2,
        )
        labels = list(range(n_cls))
        pooled_acc = float((y_true_all == y_pred_all).mean())
        pcf = skm.f1_score(y_true_all, y_pred_all, labels=labels, average=None, zero_division=0)
        pooled_pcf = [float(x) for x in np.asarray(pcf, dtype=np.float64)]
        pooled_mf1 = float(np.mean(pooled_pcf)) if pooled_pcf else 0.0
        pooled_wf1 = float(
            skm.f1_score(y_true_all, y_pred_all, labels=labels, average="weighted", zero_division=0)
        )
        pooled_cm = skm.confusion_matrix(y_true_all, y_pred_all, labels=labels).astype(int).tolist()

        is_ordinal = (dataset == "panda") or any(c.get("qwk") is not None for c in fold_cls)
        if is_ordinal:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    q = float(skm.cohen_kappa_score(y_true_all, y_pred_all, weights="quadratic"))
                pooled_qwk = q if math.isfinite(q) else None
            except ValueError:
                pooled_qwk = None

    return {
        "accuracy": pooled_acc if pooled_acc is not None else mean_acc,
        "mean_accuracy": mean_acc,
        "sd_accuracy": sd_acc,
        "macro_f1": pooled_mf1 if pooled_mf1 is not None else mean_mf1,
        "mean_macro_f1": mean_mf1,
        "sd_macro_f1": sd_mf1,
        "weighted_f1": pooled_wf1 if pooled_wf1 is not None else mean_wf1,
        "mean_weighted_f1": mean_wf1,
        "sd_weighted_f1": sd_wf1,
        "per_class_f1": pooled_pcf if pooled_pcf is not None else mean_pcf,
        "mean_per_class_f1": mean_pcf,
        "qwk": pooled_qwk if pooled_qwk is not None else mean_qwk,
        "mean_qwk": mean_qwk,
        "sd_qwk": sd_qwk,
        "confusion_matrix": pooled_cm,
    }


def _aggregate_disaggregated(
    folds: dict[int, dict],
    vd: np.ndarray,
    vd0: np.ndarray,
    vf: np.ndarray,
    vegt: np.ndarray,
    vepred: np.ndarray,
) -> dict:
    fold_dis = [
        (folds[k]["metrics"].get("final_test") or {}).get("disaggregated") or {}
        for k in sorted(folds)
    ]
    pooled_vals: dict[str, float | None] = {}
    if vd.size > 0 and vegt.size == vd.size and vepred.size == vd.size:
        n_egt = int(vegt.sum())
        n_pos = int((~vegt).sum())
        pooled_vals["dice_all_empty1"] = float(vd.mean())
        pooled_vals["dice_all_empty0"] = float(vd0.mean()) if vd0.size == vd.size else None
        pooled_vals["empty_gt_frac"] = float(n_egt / vd.size)
        pooled_vals["empty_pred_frac"] = float(vepred.sum() / vd.size)
        q_emp = float((vegt & vepred).sum() / n_egt) if n_egt > 0 else None
        is_multiclass_fg = any("dice_fg_present" in d or "q_empty_fg" in d for d in fold_dis)
        if is_multiclass_fg:
            pooled_vals["q_empty_fg"] = q_emp
            pooled_vals["q_empty"] = None
            pooled_vals["dice_pos_only"] = None
            vf_fin = vf[np.isfinite(vf)] if vf.size > 0 else np.asarray([], dtype=np.float64)
            pooled_vals["dice_fg_present"] = float(vf_fin.mean()) if vf_fin.size > 0 else None
        else:
            pooled_vals["q_empty"] = q_emp
            pooled_vals["dice_pos_only"] = float(vd[~vegt].mean()) if n_pos > 0 else None
            pooled_vals["q_empty_fg"] = None
            pooled_vals["dice_fg_present"] = None

    out: dict = {}
    keys = (
        "dice_all_empty1",
        "dice_all_empty0",
        "dice_pos_only",
        "q_empty",
        "empty_gt_frac",
        "empty_pred_frac",
        "dice_fg_present",
        "q_empty_fg",
    )
    for key in keys:
        mean_k, sd_k = _mean_sd_finite([d.get(key) for d in fold_dis])
        pval = pooled_vals.get(key)
        out[key] = pval if pval is not None else mean_k
        out[f"mean_{key}"] = mean_k
        out[f"sd_{key}"] = sd_k
    return out


def load_panda_provider_map(csv_path: Path | None = None) -> dict[str, str]:
    """Lazily load PANDA image_id -> data_provider mapping (no-op if missing)."""
    path = csv_path if csv_path is not None else PANDA_TRAIN_CSV
    if not path.is_file():
        return {}
    key = (path, path.stat().st_mtime_ns)
    if key in _PANDA_PROVIDER_CACHE:
        return _PANDA_PROVIDER_CACHE[key]
    mapping: dict[str, str] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = (row.get("image_id") or "").strip()
            prov = (row.get("data_provider") or "").strip().lower()
            if img_id and prov:
                mapping[img_id] = prov
    _PANDA_PROVIDER_CACHE[key] = mapping
    return mapping


def _lookup_panda_provider(cid: object, id_to_provider: dict[str, str]) -> str | None:
    """Resolve a PANDA case_id (stem, filename, or *_image) to its provider."""
    s = str(cid).strip()
    if not s:
        return None
    for cand in (s, Path(s).stem):
        if cand in id_to_provider:
            return id_to_provider[cand]
        if cand.endswith("_image"):
            base = cand[:-6]
            if base in id_to_provider:
                return id_to_provider[base]
    return None


def _compute_provider_stratified(
    case_ids_all: list,
    yt_all: np.ndarray,
    yp_all: np.ndarray,
    vf_aligned: np.ndarray,
    vd: np.ndarray,
    vd0: np.ndarray,
    id_to_provider: dict[str, str],
    n_cls: int,
) -> dict[str, dict]:
    """Partition pooled PANDA outer-test predictions into karolinska/radboud metrics."""
    provs = np.array([_lookup_panda_provider(c, id_to_provider) or "" for c in case_ids_all], dtype=object)
    labels = list(range(max(2, int(n_cls))))
    out: dict[str, dict] = {}
    for prov in ("karolinska", "radboud"):
        mask = provs == prov
        n = int(mask.sum())
        if n == 0:
            continue
        yt_p = yt_all[mask]
        yp_p = yp_all[mask]
        acc_p = float((yt_p == yp_p).mean())
        pcf_p = skm.f1_score(yt_p, yp_p, labels=labels, average=None, zero_division=0)
        mf1_p = float(np.mean(np.asarray(pcf_p, dtype=np.float64)))
        qwk_p: float | None = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                q = float(skm.cohen_kappa_score(yt_p, yp_p, weights="quadratic"))
            if math.isfinite(q):
                qwk_p = q
        except ValueError:
            qwk_p = None
        vf_p = vf_aligned[mask]
        vf_fin = vf_p[np.isfinite(vf_p)]
        out[prov] = {
            "n": n,
            "accuracy": acc_p,
            "macro_f1": mf1_p,
            "qwk": qwk_p,
            "dice_fg_present": float(vf_fin.mean()) if vf_fin.size > 0 else None,
            "dice_all_empty1": float(vd[mask].mean()),
            "dice_all_empty0": float(vd0[mask].mean()),
        }
    return out


def run_metrics_from_folds(
    folds: dict[int, dict],
    npz: dict[int, dict],
    n_boot: int,
    id_to_provider: dict[str, str] | None = None,
) -> dict:
    """Fold-level mean+/-SD and pooled cluster bootstrap for one campaign2 run."""
    fold_dice = [folds[k]["metrics"]["final_test"]["dice"]
                 for k in sorted(folds)
                 if "dice" in (folds[k]["metrics"].get("final_test") or {})]
    fold_acc = [folds[k]["metrics"]["final_test"]["acc"]
                for k in sorted(folds)
                if "acc" in (folds[k]["metrics"].get("final_test") or {})]
    mean_best_ep, sd_best_ep = _mean_sd_finite(
        [folds[k]["metrics"].get("best_epoch") for k in sorted(folds)]
    )

    out: dict = {
        "n_folds_completed": len(folds),
        "fold_dice": {str(k): folds[k]["metrics"]["final_test"].get("dice") for k in sorted(folds)},
        "fold_acc": {str(k): folds[k]["metrics"]["final_test"].get("acc") for k in sorted(folds)},
        "mean_dice": float(np.mean(fold_dice)) if fold_dice else None,
        "sd_dice": float(np.std(fold_dice, ddof=1)) if len(fold_dice) > 1 else 0.0,
        "mean_acc": float(np.mean(fold_acc)) if fold_acc else None,
        "sd_acc": float(np.std(fold_acc, ddof=1)) if len(fold_acc) > 1 else 0.0,
        "mean_best_epoch": mean_best_ep,
        "sd_best_epoch": sd_best_ep,
    }

    dataset = "unknown"
    for k in sorted(folds):
        ds_k = (folds[k].get("metrics") or {}).get("dataset")
        if ds_k:
            dataset = ds_k
            break

    # pooled outer-test cases across folds, with cluster ids
    vals_d1, vals_d0, vals_fg, vals_fg_aligned, vals_acc = [], [], [], [], []
    vals_yt, vals_yp, vals_egt, vals_epred = [], [], [], []
    clusters_all, clusters_fg, case_ids_all = [], [], []
    case_n = 0
    for k in sorted(npz):
        z = npz[k]
        ds = (folds.get(k, {}).get("metrics", {}) or {}).get("dataset", dataset)
        cids = z["case_ids"]
        clu_k = list(cluster_ids(ds, cids, z.get("groups"))) if len(cids) else []
        vals_d1 += list(z["dice_all1"])
        vals_d0 += list(z["dice_all0"])
        if z["dice_fg"] is not None:
            vals_fg += list(z["dice_fg"])
            vals_fg_aligned += list(z["dice_fg"])
            clusters_fg += clu_k
        else:
            vals_fg_aligned += [float("nan")] * len(z["dice_all1"])
        vals_yt += list(z["y_true"])
        vals_yp += list(z["y_pred"])
        vals_egt += list(z["empty_gt"])
        vals_epred += list(z["empty_pred"])
        vals_acc += list((z["y_true"] == z["y_pred"]).astype(float))
        case_ids_all += list(cids)
        case_n += len(cids)
        clusters_all += clu_k

    clu = np.asarray(clusters_all)
    vd = np.asarray(vals_d1, dtype=np.float64)
    vd0 = np.asarray(vals_d0, dtype=np.float64)
    vf = np.asarray(vals_fg, dtype=np.float64)
    vf_aligned = np.asarray(vals_fg_aligned, dtype=np.float64)
    vegt = np.asarray(vals_egt, dtype=bool)
    vepred = np.asarray(vals_epred, dtype=bool)
    yt_all = np.asarray(vals_yt, dtype=np.int64)
    yp_all = np.asarray(vals_yp, dtype=np.int64)

    if vals_d1:
        lo, hi = cluster_bootstrap_ci(vd, clu, n_boot)
        out["pooled_dice"] = {"n": int(case_n), "mean": float(vd.mean()),
                              "bootstrap_ci95": [lo, hi]}
        if vals_fg:
            clu_fg = np.asarray(clusters_fg)
            mask = np.isfinite(vf)
            if mask.any():
                lo, hi = cluster_bootstrap_ci(vf[mask], clu_fg[mask], n_boot)
                out["pooled_dice_fg"] = {
                    "n": int(mask.sum()),
                    "mean": float(vf[mask].mean()),
                    "bootstrap_ci95": [lo, hi],
                }
            else:
                out["pooled_dice_fg"] = None
        if vals_acc:
            va = np.asarray(vals_acc, dtype=np.float64)
            lo, hi = cluster_bootstrap_ci(va, clu, n_boot)
            out["pooled_acc"] = {"n": int(va.size), "mean": float(va.mean()),
                                 "bootstrap_ci95": [lo, hi]}

    out["classification"] = _aggregate_classification(folds, yt_all, yp_all, dataset)
    out["disaggregated"] = _aggregate_disaggregated(folds, vd, vd0, vf, vegt, vepred)

    if dataset == "panda":
        prov_map = load_panda_provider_map() if id_to_provider is None else id_to_provider
        if prov_map and case_ids_all and vd.size == len(case_ids_all):
            n_cls = len(out["classification"].get("per_class_f1") or []) or max(
                int(yt_all.max(initial=0)) + 1,
                int(yp_all.max(initial=0)) + 1,
                2,
            )
            prov_strat = _compute_provider_stratified(
                case_ids_all, yt_all, yp_all, vf_aligned, vd, vd0, prov_map, n_cls
            )
            if prov_strat:
                out["provider_stratified"] = prov_strat

    return out


def _paired_metric_comparison(
    arm_vals: np.ndarray,
    ctrl_vals: np.ndarray,
    clusters: np.ndarray,
    n_boot: int,
) -> dict | None:
    """Compute paired mean/delta/Wilcoxon/bootstrap CI on finite matched entries."""
    if arm_vals.size == 0 or arm_vals.size != ctrl_vals.size:
        return None
    valid = np.isfinite(arm_vals) & np.isfinite(ctrl_vals)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return None
    a = arm_vals[valid]
    c = ctrl_vals[valid]
    cluv = clusters[valid]
    diff = a - c
    nd = int((diff != 0).sum())
    w_res = None
    if nd >= 10:
        st, p = stats.wilcoxon(a, c)
        w_res = {
            "n_nonzero_diff": nd,
            "stat": float(st),
            "p": float(p),
            "significant_at_0.05": bool(p <= ALPHA),
        }
    lo, hi = paired_bootstrap_ci_delta(a, c, cluv, n_boot)
    return {
        "n_valid": n_valid,
        "mean_arm": float(a.mean()),
        "mean_control": float(c.mean()),
        "delta": float(diff.mean()),
        "wilcoxon_signed_rank": w_res,
        "delta_bootstrap_ci95": [lo, hi],
    }


def paired_comparison(run_a: dict, npz_a: dict[int, dict],
                      run_c: dict, npz_c: dict[int, dict], n_boot: int) -> dict:
    """Strictly paired comparison of arm vs control on matched outer-test cases."""
    ds = run_a.get("dataset")
    if ds is None:
        ds = (run_a.get("run_config") or {}).get("dataset")
    if ds is None:
        for k in sorted((run_a.get("folds") or {})):
            fm = (run_a["folds"][k].get("metrics") or {})
            if fm.get("dataset"):
                ds = fm["dataset"]
                break
    ds = ds or "unknown"
    arm_id = (run_a.get("run_config") or {}).get("run_id") or run_a.get("run_id")
    ctrl_id = (run_c.get("run_config") or {}).get("run_id") or run_c.get("run_id")
    out: dict = {"arm": arm_id, "control": ctrl_id,
                 "matched_pairs_by_fold": {}}
    a_all: dict[str, list] = {
        "dice_fg_a": [], "dice_fg_c": [],
        "dice_all1_a": [], "dice_all1_c": [],
        "acc": [], "y_pred_a": [], "y_pred_c": [], "y_true": [],
        "clusters": [],
    }
    n_pairs = 0
    for k in sorted(set(npz_a) & set(npz_c)):
        za, zc = npz_a[k], npz_c[k]
        n = min(len(za["case_ids"]), len(zc["case_ids"]))
        same_order = np.array_equal(
            np.asarray(za["case_ids"], dtype=object)[:n],
            np.asarray(zc["case_ids"], dtype=object)[:n])
        out["matched_pairs_by_fold"][str(k)] = {"n": int(n), "identical_case_order": bool(same_order)}
        if not same_order:
            continue
        n_pairs += n
        if za["dice_fg"] is not None and zc["dice_fg"] is not None:
            a_all["dice_fg_a"] += list(za["dice_fg"][:n])
            a_all["dice_fg_c"] += list(zc["dice_fg"][:n])
        a_all["dice_all1_a"] += list(za["dice_all1"][:n])
        a_all["dice_all1_c"] += list(zc["dice_all1"][:n])
        a_all["y_pred_a"] += list(za["y_pred"][:n])
        a_all["y_pred_c"] += list(zc["y_pred"][:n])
        a_all["y_true"] += list(za["y_true"][:n])
        a_all["acc"] += list((za["y_true"][:n] == za["y_pred"][:n]).astype(float))
        g_slice = za["groups"][:n] if za.get("groups") is not None else None
        a_all["clusters"] += list(
            cluster_ids(ds, np.asarray(za["case_ids"], dtype=object)[:n], g_slice)
        )

    if n_pairs == 0:
        out["verdict"] = "no matched cases (npz missing or order mismatch)"
        return out

    clu = np.asarray(a_all["clusters"])
    out["n_matched"] = n_pairs

    # 1) classification: McNemar (per-sample flips between the two arms' preds)
    ya, yc, yt = (np.asarray(a_all["y_pred_a"]), np.asarray(a_all["y_pred_c"]),
                  np.asarray(a_all["y_true"]))
    correct_a = ya == yt
    correct_c = yc == yt
    b = int((correct_a & ~correct_c).sum())   # arm saves
    c = int((~correct_a & correct_c).sum())   # control saves
    mcc, mcp = mcnemar_exact_midp(b, c)
    acc_a = float(correct_a.mean())
    acc_c = float(correct_c.mean())
    lo, hi = paired_bootstrap_ci_delta(
        np.asarray(a_all["acc"]), np.asarray((yt == yc).astype(float)), clu, n_boot)
    out["classification"] = {
        "acc_arm": acc_a, "acc_control": acc_c, "delta_acc": acc_a - acc_c,
        "delta_acc_bootstrap_ci95": [lo, hi],
        "mcnemar": {"b_arm_saves": b, "c_control_saves": c,
                    "p_two_sided_binom": mcc, "p_mid": mcp,
                    "significant_at_0.05": (mcp <= ALPHA) if not np.isnan(mcp) else None},
    }

    # 2) dice_fg paired Wilcoxon + bootstrap (finite pairs only; NaNs excluded)
    df_a = np.asarray(a_all["dice_fg_a"], dtype=np.float64)
    df_c = np.asarray(a_all["dice_fg_c"], dtype=np.float64)
    if df_a.size == n_pairs and df_c.size == n_pairs:
        res_fg = _paired_metric_comparison(df_a, df_c, clu, n_boot)
        if res_fg is not None:
            out["dice_fg"] = res_fg

    # 3) dice_all_empty1 paired Wilcoxon + bootstrap
    d1_a = np.asarray(a_all["dice_all1_a"], dtype=np.float64)
    d1_c = np.asarray(a_all["dice_all1_c"], dtype=np.float64)
    if d1_a.size == n_pairs and d1_c.size == n_pairs:
        res_d1 = _paired_metric_comparison(d1_a, d1_c, clu, n_boot)
        if res_d1 is not None:
            out["dice_all_empty1"] = res_d1
    return out


# ---------------------------------------------------------------------------
# mock tree (smoke / unit test)
# ---------------------------------------------------------------------------

def build_mock_campaign2(dirn: Path, n_cases: int = 40) -> list[str]:
    """Create a minimal but structurally complete campaign2 tree:
    two runs (control + arm sharing dataset/encoder) x 2 folds x n_cases,
    plus fold_metrics/run_config/npz/grad/epoch artifacts."""
    dirn = Path(dirn)
    rng = np.random.default_rng(0)
    run_ids = ["mock_tcga_vgg16_joint", "mock_tcga_vgg16_pcgrad"]
    controls = {"mock_tcga_vgg16_joint": None, "mock_tcga_vgg16_pcgrad": "mock_tcga_vgg16_joint"}
    made = []
    for run_id in run_ids:
        is_arm = controls[run_id] is not None
        for fold in range(2):
            fdir = dirn / run_id / f"fold_{fold}"
            fdir.mkdir(parents=True, exist_ok=True)
            n = n_cases
            case_ids = [f"TCGA_TMO_{1000 + fold * 100 + (i // 4)}_9999_{i:02d}" for i in range(n)]
            # GT labels are a deterministic function of case_id so the two
            # "matched" runs share the EXACT same (case_id, y_true) set, as
            # required for paired comparisons (model outputs still vary per run).
            def _bit(c: str) -> int:
                return int(hashlib.sha256(c.encode()).hexdigest(), 16) % 100
            y_true = np.array([_bit(c) % 2 for c in case_ids], dtype=np.int64)
            y_pred = np.where(rng.random(n) < (0.6 if is_arm else 0.55), y_true,
                              1 - y_true)
            dice_fg = np.clip(rng.normal(0.45 + 0.10 * is_arm, 0.15, size=n), 0, 1)
            empty_gt = np.array([_bit(c) % 10 < 3 for c in case_ids], dtype=bool)
            empty_pred = rng.random(n) < 0.3
            dice_all1 = np.where(empty_gt, np.where(empty_pred, 1.0, 0.0), dice_fg)
            dice_all0 = np.where(empty_gt, 0.0, dice_fg)
            per_sample_dice_fg = np.where(empty_gt, np.nan, dice_fg)
            z = {"y_true": y_true.astype(np.int64), "y_pred": y_pred.astype(np.int64),
                 "y_prob": rng.random((n, 2)).astype(np.float32),
                 "per_sample_dice_all1": dice_all1.astype(np.float32),
                 "per_sample_dice_all0": dice_all0.astype(np.float32),
                 "per_sample_dice_fg": per_sample_dice_fg.astype(np.float32),
                 "empty_gt": empty_gt, "empty_pred": empty_pred,
                 "case_ids": np.array(case_ids, dtype=object),
                 "groups": np.array([f"TCGA_TMO_{c.split('_')[2]}" for c in case_ids], dtype=object)}
            np.savez(fdir / "test_preds.npz", **z)
            pcf = [float(x) for x in skm.f1_score(y_true, y_pred, labels=[0, 1], average=None, zero_division=0)]
            n_egt = int(empty_gt.sum())
            n_pgt = n - n_egt
            q_emp = float((empty_gt & empty_pred).sum() / n_egt) if n_egt > 0 else None
            d_pos = float(dice_all1[~empty_gt].mean()) if n_pgt > 0 else None
            d1_mean = float(dice_all1.mean())
            egt_frac = float(n_egt / n)
            ft = {
                "loss": 1.1,
                "acc": float((y_true == y_pred).mean()),
                "dice": d1_mean,
                "n_test": n,
                "classification": {
                    "accuracy": float((y_true == y_pred).mean()),
                    "macro_f1": float(np.mean(pcf)),
                    "weighted_f1": float(skm.f1_score(y_true, y_pred, labels=[0, 1], average="weighted", zero_division=0)),
                    "per_class_f1": pcf,
                    "confusion_matrix": skm.confusion_matrix(y_true, y_pred, labels=[0, 1]).astype(int).tolist(),
                    "qwk": None,
                },
                "disaggregated": {
                    "n_empty_gt": n_egt,
                    "n_pos_gt": n_pgt,
                    "empty_gt_frac": egt_frac,
                    "empty_pred_frac": float(empty_pred.mean()),
                    "q_empty": q_emp,
                    "dice_all_empty1": d1_mean,
                    "dice_all_empty0": float(dice_all0.mean()),
                    "dice_pos_only": d_pos,
                    "identity_max_err": (
                        abs(d1_mean - (egt_frac * q_emp + (1.0 - egt_frac) * d_pos))
                        if (0.0 < egt_frac < 1.0 and q_emp is not None and d_pos is not None)
                        else None
                    ),
                },
            }
            fm = {"run_id": run_id, "dataset": "tcga", "encoder": "vgg16",
                  "fold": fold, "k_folds": 2, "status": "completed",
                  "task_mode": "joint",
                  "grad_method": "static" if not is_arm else "pcgrad",
                  "lambda_seg": 5.0, "lambda_cls": 1.0,
                  "final_w_seg": 5.0, "final_w_cls": 1.0,
                  "img_size": 224, "batch_size": 32, "grad_accum": 1, "seed": 42,
                  "deterministic": True, "n_inner_train": 800, "n_inner_val": 90,
                  "n_outer_test": n, "best_monitor": 1.0, "best_epoch": 5,
                  "final_test": ft, "test_npz": str(fdir / "test_preds.npz")}
            (fdir / "fold_metrics.json").write_text(json.dumps(fm, indent=1))
            (fdir / "run_config.json").write_text(json.dumps({
                "campaign": "campaign2_controlled", "run_id": run_id,
                "control_id": controls[run_id], "dataset": "tcga", "encoder": "vgg16",
                "fold": fold, "k_folds": 2, "task_mode": "joint",
                "seg_loss": "default", "grad_method": fm["grad_method"],
                "eval_protocol": "inner_val_outer_test", "lambda_seg": 5.0,
                "lambda_cls": 1.0, "img_size": 224, "batch_size": 32, "grad_accum": 1,
                "epochs": 40, "patience": 8, "lr": 1e-4, "seed": 42,
                "deterministic": True, "no_macenko": False, "no_skip_connections": False}, indent=1))
            grad_rows = []
            for e in range(1, 4):
                n_cls = float(rng.uniform(0.5, 2.0))
                n_seg = float(rng.uniform(1.0, 4.0))
                grad_rows.append(json.dumps({
                    "dataset": "tcga", "encoder": "vgg16", "fold": fold,
                    "epoch": e, "mean_cos_sim": float(rng.normal(0, 0.3)),
                    "conflict_rate": float(rng.random()), "n_probes": 20,
                    "mean_norm_cls": n_cls, "mean_norm_seg": n_seg,
                    "norm_ratio": n_cls / n_seg, "w_seg": 5.0, "w_cls": 1.0,
                }) + "\n")
            (fdir / "grad_log.jsonl").write_text("".join(grad_rows))
            (fdir / "epoch_log.jsonl").write_text(
                "".join(json.dumps({"epoch": e, "val_loss": 1.0 / (e + 1)}) + "\n"
                        for e in range(1, 6)))
            made.append(f"{run_id}/fold_{fold}")
    (dirn / "mock_README").write_text("synthetic smoke tree for build_final_registry unit checks\n")
    return made


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-dir", type=Path, default=C2_DEFAULT)
    ap.add_argument(
        "--reconciled",
        type=Path,
        default=None,
        help="Optional legacy Campaign I reconciled JSON (omitted by default).",
    )
    ap.add_argument("--spectral", type=Path, default=RESULTS / "macenko_spectral_audit.json")
    ap.add_argument("--out", type=Path, default=RESULTS / "final_registry.json")
    ap.add_argument("--md-out", type=Path, default=RESULTS / "final_summary_for_writer.md")
    ap.add_argument("--max-bootstrap", type=int, default=N_BOOT_DEFAULT)
    ap.add_argument("--mock-dir", type=Path, default=None,
                    help="build a synthetic campaign2 tree here first (smoke/unit test)")
    args = ap.parse_args()
    t0 = time.time()
    n_boot = max(20, args.max_bootstrap)

    inputs: dict[str, Path] = {}
    if args.mock_dir:
        args.mock_dir.mkdir(parents=True, exist_ok=True)
        made = build_mock_campaign2(args.mock_dir)
        print(f"[registry] mock tree built at {args.mock_dir} ({len(made)} fold dirs)")
        c2dir = args.mock_dir
    else:
        c2dir = args.campaign_dir

    checksums: dict[str, str] = {}

    # ---- optional upstream inputs ----
    reconciled = None
    if args.reconciled is not None and args.reconciled.is_file():
        reconciled = load_json(args.reconciled)
        checksums[rel(args.reconciled)] = sha256_file(args.reconciled)
    spectral = None
    if args.spectral.is_file():
        spectral = load_json(args.spectral)
        checksums[rel(args.spectral)] = sha256_file(args.spectral)

    # ---- campaign2 runs ----
    run_dirs = discover_runs(c2dir)
    runs_out: dict[str, dict] = {}
    npz_cache: dict[str, dict[int, dict]] = {}
    grad_log_cache: dict[str, dict[int, list[dict]]] = {}
    for rd in run_dirs:
        run_id = rd.name
        fold_dirs = sorted((p for p in rd.glob("fold_*") if p.is_dir()),
                           key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1)
        runs_out[run_id] = {"run_dir": rel(rd),
                            "folds": {}, "npz": {}, "grad_logs": {}, "status": "incomplete"}
        rcfg = rd / "run_config.json"
        if rcfg.is_file():
            runs_out[run_id]["run_config"] = load_json(rcfg)
            checksums[rel(rcfg)] = sha256_file(rcfg)
        for fd in fold_dirs:
            try:
                k = int(fd.name.split("_")[-1])
            except ValueError:
                continue
            fm_path = fd / "fold_metrics.json"
            if not fold_metrics_valid(fm_path):
                continue
            fm = load_json(fm_path)
            runs_out[run_id]["folds"][k] = {"metrics": fm,
                                            "dir": rel(fd)}
            checksums[rel(fm_path)] = sha256_file(fm_path)
            # run_config lives at the fold level (src/campaign2.py writes it per fold)
            fcfg = fd / "run_config.json"
            if fcfg.is_file():
                checksums[rel(fcfg)] = sha256_file(fcfg)
                if "run_config" not in runs_out[run_id]:
                    runs_out[run_id]["run_config"] = load_json(fcfg)
            elog = fd / "epoch_log.jsonl"
            if elog.is_file():
                checksums[rel(elog)] = sha256_file(elog)
            glog = fd / "grad_log.jsonl"
            if glog.is_file():
                checksums[rel(glog)] = sha256_file(glog)
                runs_out[run_id]["grad_logs"][k] = _load_grad_log(fd)
            z = _load_fold_preds(fd)
            if z is not None:
                npz_path = fd / "test_preds.npz"
                if npz_path.is_file():
                    checksums[rel(npz_path)] = sha256_file(npz_path)
                runs_out[run_id]["npz"][k] = z
        n_ok = len(runs_out[run_id]["folds"])
        cfg = runs_out[run_id].get("run_config")
        k_folds = int((cfg or {}).get("k_folds") or 5)
        runs_out[run_id]["status"] = (
            "complete" if (n_ok == k_folds and len(runs_out[run_id]["npz"]) == k_folds) else
            ("partial" if n_ok else "no_completed_folds"))
        runs_out[run_id]["k_folds"] = k_folds

    # ---- per-run analysis ----
    prov_arg: dict[str, str] | None = {} if args.mock_dir is not None else None
    for run_id, r in runs_out.items():
        npz_cache[run_id] = r.pop("npz", {})
        grad_log_cache[run_id] = r.pop("grad_logs", {})
        if r["folds"]:
            r["stats"] = run_metrics_from_folds(
                r["folds"], npz_cache[run_id], n_boot, id_to_provider=prov_arg
            )
        gsum = summarize_grad_logs(grad_log_cache[run_id], r["folds"])
        if gsum is not None:
            r["grad_log"] = gsum

    # ---- paired comparisons vs declared controls ----
    comparisons: dict[str, dict] = {}
    for run_id, r in runs_out.items():
        ctrl_id = None
        cfg = r.get("run_config")
        if isinstance(cfg, dict):
            ctrl_id = cfg.get("control_id")
        if not ctrl_id or ctrl_id not in runs_out:
            continue
        if r["status"] != "complete" or runs_out[ctrl_id]["status"] != "complete":
            continue
        comparisons[run_id] = paired_comparison(
            r, npz_cache[run_id], runs_out[ctrl_id], npz_cache[ctrl_id], n_boot)

    # ---- assemble registry ----
    inputs_meta: dict[str, str | None] = {
        "macenko_spectral_audit": (rel(args.spectral) if spectral else None),
        "campaign2_dir": rel(c2dir) if c2dir != C2_DEFAULT else str(c2dir),
    }
    if reconciled is not None:
        inputs_meta["campaign1_reconciled"] = rel(args.reconciled)

    registry: dict = {
        "campaign": "final_registry",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "schema_version": 2,
        "bootstrap": {"n_resamples": n_boot,
                      "clustering": "TCGA: patient_id (TCGA_XXX_NNNN); PANDA/SIIM/PanNuke: sample case_id",
                      "paired_tests": ["exact McNemar (mid-p) on y_pred arm vs control",
                                       "paired Wilcoxon signed-rank on dice_fg / dice_all_empty1",
                                       "paired cluster bootstrap CI of Delta (10k)"]},
        "inputs": inputs_meta,
        **({"campaign1": reconciled} if reconciled is not None else {}),
        "macenko_spectral_audit": spectral,
        "campaign2": {
            "n_runs_found": len(run_dirs),
            "n_complete": sum(1 for r in runs_out.values() if r["status"] == "complete"),
            "n_partial": sum(1 for r in runs_out.values() if r["status"] == "partial"),
            "runs": runs_out,
            "paired_comparisons": comparisons,
        },
        "input_checksums_sha256": dict(sorted(checksums.items())),
    }
    registry["registry_sha256"] = sha256_obj(registry)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(registry, indent=2, default=str))
    print(f"[registry] wrote {args.out} ({args.out.stat().st_size // 1024} KB) "
          f"in {time.time() - t0:.1f}s; sha256={registry['registry_sha256'][:16]}...")

    write_md(args.md_out, registry, n_boot)
    print(f"[registry] wrote {args.md_out}")

    c2 = registry["campaign2"]
    print(f"[registry] campaign2: {c2['n_runs_found']} runs found, "
          f"{c2['n_complete']} complete, {c2['n_partial']} partial, "
          f"{len(c2['paired_comparisons'])} paired comparisons")
    return 0


# ---------------------------------------------------------------------------
# markdown summary for the writer
# ---------------------------------------------------------------------------

def _fmt(val, spec: str = ".4f") -> str:
    """Format numeric value safely, returning ``'n/a'`` for None or non-finite."""
    if val is None:
        return "n/a"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(f):
        return "n/a"
    return format(f, spec)


def _ci_pair(ci) -> tuple[float, float]:
    """Safely unpack a 2-element CI list/tuple, falling back to (nan, nan)."""
    if isinstance(ci, (list, tuple)) and len(ci) >= 2:
        return (ci[0], ci[1])
    return (float("nan"), float("nan"))


def _fmt_ci(val, ci, spec: str = ".4f") -> str:
    """Format ``mean [lo, hi]`` safely, omitting CI bracket when unavailable."""
    m = _fmt(val, spec)
    lo, hi = _ci_pair(ci)
    lo_s, hi_s = _fmt(lo, spec), _fmt(hi, spec)
    if lo_s == "n/a" or hi_s == "n/a":
        return m
    return f"{m} [{lo_s}, {hi_s}]"


def _run_meta(run_id: str, r: dict) -> dict[str, object]:
    """Extract uniform dataset/encoder/mode/ablation metadata for one run."""
    cfg = r.get("run_config") if isinstance(r.get("run_config"), dict) else {}
    folds = r.get("folds") if isinstance(r.get("folds"), dict) else {}
    first_fm: dict = {}
    for k in sorted(folds):
        fm = (folds[k] or {}).get("metrics") or {}
        if fm:
            first_fm = fm
            break
    ds = cfg.get("dataset") or first_fm.get("dataset") or run_id.split("_")[0]
    enc = cfg.get("encoder") or (
        "mobilenet_v2" if "mobilenet_v2" in run_id else ("vgg16" if "vgg16" in run_id else "n/a")
    )
    mode = cfg.get("task_mode") or first_fm.get("task_mode") or "n/a"
    seg_loss = cfg.get("seg_loss") or "default"
    grad_method = cfg.get("grad_method") or first_fm.get("grad_method") or "static"
    img_size = cfg.get("img_size") or first_fm.get("img_size")
    if img_size is None and ds == "panda":
        img_size = 128
    return {
        "dataset": ds,
        "encoder": enc,
        "task_mode": mode,
        "seg_loss": seg_loss,
        "grad_method": grad_method,
        "img_size": img_size,
        "control_id": cfg.get("control_id"),
    }


def _run_metrics_cells(r: dict) -> dict[str, str]:
    """Extract null-safe formatted summary cells for one Campaign II run."""
    st = r.get("stats") or {}
    cls_s = st.get("classification") or {}
    dis_s = st.get("disaggregated") or {}
    pa = st.get("pooled_acc") or {}
    pd = st.get("pooled_dice") or {}
    fgi = st.get("pooled_dice_fg") or {}
    glog = r.get("grad_log") or {}
    gbest = glog.get("at_best_epoch") or {}

    acc_val = pa.get("mean") if pa.get("mean") is not None else st.get("mean_acc")
    fg_val = fgi.get("mean")
    if fg_val is None:
        fg_val = dis_s.get("dice_fg_present")
    if fg_val is None:
        fg_val = dis_s.get("dice_pos_only")
    q_emp = dis_s.get("q_empty")
    if q_emp is None:
        q_emp = dis_s.get("q_empty_fg")
    d1_val = dis_s.get("dice_all_empty1")
    if d1_val is None:
        d1_val = pd.get("mean") if pd.get("mean") is not None else st.get("mean_dice")

    return {
        "acc_ci": _fmt_ci(acc_val, pa.get("bootstrap_ci95")),
        "macro_f1": _fmt(cls_s.get("macro_f1")),
        "qwk": _fmt(cls_s.get("qwk")),
        "dice_fg_ci": _fmt_ci(fg_val, fgi.get("bootstrap_ci95")),
        "q_empty": _fmt(q_emp),
        "dice_e1": _fmt(d1_val),
        "best_cos": _fmt(gbest.get("mean_cos_sim"), ".3f"),
        "best_conf": _fmt(gbest.get("conflict_rate"), ".2f"),
        "all_cos": _fmt(glog.get("mean_cos_sim"), ".3f"),
        "all_conf": _fmt(glog.get("conflict_rate"), ".2f"),
        "final_w_seg": _fmt(glog.get("final_w_seg"), ".3f"),
        "final_w_cls": _fmt(glog.get("final_w_cls"), ".3f"),
        "best_ep": _fmt(st.get("mean_best_epoch"), ".1f"),
    }


def _fmt_paired_metric(cp: dict | None, kind: str, is_control: bool = False) -> str:
    """Format one paired delta cell ``Δ [lo, hi] (p=...)`` safely."""
    if is_control:
        return "— (control)"
    if not cp:
        return "—"
    if "no matched" in cp.get("verdict", ""):
        return str(cp["verdict"])
    if kind == "acc":
        cls = cp.get("classification") or {}
        mc = cls.get("mcnemar") or {}
        lo, hi = _ci_pair(cls.get("delta_acc_bootstrap_ci95"))
        return (
            f"{_fmt(cls.get('delta_acc'), '+.4f')} [{_fmt(lo, '+.4f')}, {_fmt(hi, '+.4f')}] "
            f"(p={_fmt(mc.get('p_mid'), '.2e')})"
        )
    blk = cp.get(kind) or {}
    w = blk.get("wilcoxon_signed_rank") or {}
    lo, hi = _ci_pair(blk.get("delta_bootstrap_ci95"))
    return (
        f"{_fmt(blk.get('delta'), '+.4f')} [{_fmt(lo, '+.4f')}, {_fmt(hi, '+.4f')}] "
        f"(p={_fmt(w.get('p'), '.2e')})"
    )


def _fmt_paired_joint_summary(cp: dict | None, is_control: bool = False) -> str:
    """Compact paired summary (Δacc + Δdice_fg) for Block A vs joint control."""
    if is_control:
        return "— (control)"
    if not cp:
        return "—"
    if "no matched" in cp.get("verdict", ""):
        return str(cp["verdict"])
    return f"Δacc {_fmt_paired_metric(cp, 'acc')}; Δdice_fg {_fmt_paired_metric(cp, 'dice_fg')}"


def _append_block_a_md(L: list[str], runs: dict[str, dict], comps: dict[str, dict]) -> None:
    block_a_ids = [
        f"{ds}_{enc}_{mode}"
        for ds in ("tcga", "siim", "panda", "pannuke")
        for enc in ("mobilenet_v2", "vgg16")
        for mode in ("joint", "cls_only", "seg_only")
    ]
    present = [rid for rid in block_a_ids if rid in runs]
    if not present:
        return
    L.append("\n### Block A — Core Multi-Task vs Single-Task Matrix (24 configs)\n")
    L.append(
        "| dataset | encoder | task_mode | status | Acc (95% CI) | Macro-F1 | QWK | "
        "Dice_pos/fg (95% CI) | q_empty | Dice_empty1 | @best cos_sim | conflict_rate | "
        "Paired Δ vs joint (95% CI, p) |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rid in present:
        r = runs[rid]
        meta = _run_meta(rid, r)
        c = _run_metrics_cells(r)
        is_ctrl = meta["task_mode"] == "joint" or meta["control_id"] is None
        p_txt = _fmt_paired_joint_summary(comps.get(rid), is_control=is_ctrl)
        L.append(
            f"| {meta['dataset']} | {meta['encoder']} | {meta['task_mode']} | {r.get('status')} "
            f"| {c['acc_ci']} | {c['macro_f1']} | {c['qwk']} "
            f"| {c['dice_fg_ci']} | {c['q_empty']} | {c['dice_e1']} "
            f"| {c['best_cos']} | {c['best_conf']} | {p_txt} |"
        )


def _append_block_b_md(L: list[str], runs: dict[str, dict], comps: dict[str, dict]) -> None:
    block_b_arms = [
        f"siim_{enc}_{loss}"
        for enc in ("mobilenet_v2", "vgg16")
        for loss in ("bce_dice", "focal_tversky")
    ]
    if not any(rid in runs for rid in block_b_arms):
        return
    ordered = [
        rid
        for enc in ("mobilenet_v2", "vgg16")
        for rid in (f"siim_{enc}_joint", f"siim_{enc}_bce_dice", f"siim_{enc}_focal_tversky")
        if rid in runs
    ]
    L.append("\n### Block B — SIIM Empty-Slice Loss Ablations vs Joint Controls\n")
    L.append(
        "| run_id | encoder | seg_loss | control | status | Acc (95% CI) | Macro-F1 | "
        "Dice_pos/fg (95% CI) | q_empty | Dice_empty1 | Δacc vs joint [95% CI] (p) | "
        "Δdice_fg vs joint [95% CI] (p) | Δdice_empty1 vs joint [95% CI] (p) |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rid in ordered:
        r = runs[rid]
        meta = _run_meta(rid, r)
        c = _run_metrics_cells(r)
        is_ctrl = rid.endswith("_joint")
        cp = comps.get(rid)
        L.append(
            f"| {rid} | {meta['encoder']} | {meta['seg_loss']} | {meta['control_id']} | {r.get('status')} "
            f"| {c['acc_ci']} | {c['macro_f1']} | {c['dice_fg_ci']} | {c['q_empty']} | {c['dice_e1']} "
            f"| {_fmt_paired_metric(cp, 'acc', is_ctrl)} "
            f"| {_fmt_paired_metric(cp, 'dice_fg', is_ctrl)} "
            f"| {_fmt_paired_metric(cp, 'dice_all_empty1', is_ctrl)} |"
        )


def _append_block_c_md(L: list[str], runs: dict[str, dict], comps: dict[str, dict]) -> None:
    block_c_arms = [
        f"{ds}_vgg16_{gm}"
        for ds in ("panda", "tcga")
        for gm in ("gradnorm_param", "gradnorm_canon", "pcgrad")
    ]
    if not any(rid in runs for rid in block_c_arms):
        return
    ordered = [
        rid
        for ds in ("panda", "tcga")
        for rid in (
            f"{ds}_vgg16_joint",
            f"{ds}_vgg16_gradnorm_param",
            f"{ds}_vgg16_gradnorm_canon",
            f"{ds}_vgg16_pcgrad",
        )
        if rid in runs
    ]
    L.append("\n### Block C — Optimization Dynamics vs Static Joint Controls\n")
    L.append(
        "| run_id | dataset | grad_method | control | status | Acc (95% CI) | Macro-F1 | QWK | "
        "Dice_pos/fg (95% CI) | final_w_seg | final_w_cls | cos_sim (all / @best) | "
        "conflict_rate (all / @best) | Δacc [95% CI] (p) | Δdice_fg [95% CI] (p) |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rid in ordered:
        r = runs[rid]
        meta = _run_meta(rid, r)
        c = _run_metrics_cells(r)
        is_ctrl = rid.endswith("_joint")
        cp = comps.get(rid)
        L.append(
            f"| {rid} | {meta['dataset']} | {meta['grad_method']} | {meta['control_id']} | {r.get('status')} "
            f"| {c['acc_ci']} | {c['macro_f1']} | {c['qwk']} | {c['dice_fg_ci']} "
            f"| {c['final_w_seg']} | {c['final_w_cls']} "
            f"| {c['all_cos']} / {c['best_cos']} | {c['all_conf']} / {c['best_conf']} "
            f"| {_fmt_paired_metric(cp, 'acc', is_ctrl)} "
            f"| {_fmt_paired_metric(cp, 'dice_fg', is_ctrl)} |"
        )


def _append_block_d_md(L: list[str], runs: dict[str, dict], comps: dict[str, dict]) -> None:
    block_d_arms = [
        f"panda_{enc}_{sz}px"
        for enc in ("mobilenet_v2", "vgg16")
        for sz in (256, 512)
    ]
    if not any(rid in runs for rid in block_d_arms):
        return
    ordered = [
        rid
        for enc in ("mobilenet_v2", "vgg16")
        for rid in (f"panda_{enc}_joint", f"panda_{enc}_256px", f"panda_{enc}_512px")
        if rid in runs
    ]
    L.append("\n### Block D — PANDA Resolution Scaling (128 → 256 → 512 px)\n")
    L.append(
        "| run_id | encoder | img_size | control | status | Acc (95% CI) | Macro-F1 | QWK | "
        "Dice_pos/fg (95% CI) | q_empty | Dice_empty1 | Δacc vs control [95% CI] (p) | "
        "Δdice_fg vs control [95% CI] (p) |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rid in ordered:
        r = runs[rid]
        meta = _run_meta(rid, r)
        c = _run_metrics_cells(r)
        is_ctrl = rid.endswith("_joint")
        cp = comps.get(rid)
        L.append(
            f"| {rid} | {meta['encoder']} | {meta['img_size']} | {meta['control_id']} | {r.get('status')} "
            f"| {c['acc_ci']} | {c['macro_f1']} | {c['qwk']} | {c['dice_fg_ci']} "
            f"| {c['q_empty']} | {c['dice_e1']} "
            f"| {_fmt_paired_metric(cp, 'acc', is_ctrl)} "
            f"| {_fmt_paired_metric(cp, 'dice_fg', is_ctrl)} |"
        )


def _append_block_e_md(L: list[str], runs: dict[str, dict], comps: dict[str, dict]) -> None:
    specs = [
        ("panda_mobilenet_v2_joint", "baseline (raw)"),
        ("panda_mobilenet_v2_macenko", "macenko"),
        ("panda_mobilenet_v2_noskip", "no_skip_connections"),
        ("pannuke_mobilenet_v2_joint", "baseline (raw)"),
        ("pannuke_mobilenet_v2_macenko", "macenko"),
        ("tcga_mobilenet_v2_joint", "baseline (raw)"),
        ("tcga_mobilenet_v2_noskip", "no_skip_connections"),
        ("panda_vgg16_joint", "baseline (λ=5:1)"),
        ("panda_vgg16_lambda_1_1", "λ_seg:λ_cls = 1:1"),
        ("panda_vgg16_lambda_10_1", "λ_seg:λ_cls = 10:1"),
        ("panda_vgg16_lambda_1_10", "λ_seg:λ_cls = 1:10"),
    ]
    arm_ids = {rid for rid, lbl in specs if not lbl.startswith("baseline")}
    if not any(rid in runs for rid in arm_ids):
        return
    L.append("\n### Block E — Macenko, No-Skip & Loss-Ratio Ablations vs Matched Controls\n")
    L.append(
        "| run_id | dataset | encoder | ablation | control | status | Acc (95% CI) | "
        "Macro-F1 | QWK | Dice_pos/fg (95% CI) | q_empty | Dice_empty1 | "
        "Δacc [95% CI] (p) | Paired Δdice_fg [95% CI] (p) | Naive Δdice_empty1 [95% CI] (p) |"
    )
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rid, abl_lbl in specs:
        if rid not in runs:
            continue
        r = runs[rid]
        meta = _run_meta(rid, r)
        c = _run_metrics_cells(r)
        is_ctrl = abl_lbl.startswith("baseline")
        cp = comps.get(rid)
        L.append(
            f"| {rid} | {meta['dataset']} | {meta['encoder']} | {abl_lbl} | {meta['control_id']} | {r.get('status')} "
            f"| {c['acc_ci']} | {c['macro_f1']} | {c['qwk']} | {c['dice_fg_ci']} "
            f"| {c['q_empty']} | {c['dice_e1']} "
            f"| {_fmt_paired_metric(cp, 'acc', is_ctrl)} "
            f"| {_fmt_paired_metric(cp, 'dice_fg', is_ctrl)} "
            f"| {_fmt_paired_metric(cp, 'dice_all_empty1', is_ctrl)} |"
        )


def _append_panda_provider_md(L: list[str], runs: dict[str, dict]) -> None:
    rows: list[str] = []
    for rid in sorted(runs):
        r = runs[rid]
        st = r.get("stats") or {}
        pstrat = st.get("provider_stratified") or {}
        if not pstrat:
            continue
        for prov in ("karolinska", "radboud"):
            ps = pstrat.get(prov)
            if not ps:
                continue
            rows.append(
                f"| {rid} | {prov} | {ps.get('n', 'n/a')} "
                f"| {_fmt(ps.get('accuracy'))} "
                f"| {_fmt(ps.get('macro_f1'))} "
                f"| {_fmt(ps.get('qwk'))} "
                f"| {_fmt(ps.get('dice_fg_present'))} "
                f"| {_fmt(ps.get('dice_all_empty1'))} "
                f"| {_fmt(ps.get('dice_all_empty0'))} |"
            )
    if not rows:
        return
    L.append("\n### PANDA Provider-Stratified Breakdown (Karolinska vs Radboud)\n")
    L.append("| run_id | provider | n | Accuracy | Macro-F1 | QWK | Dice_fg_present | Dice_empty1 | Dice_empty0 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    L.extend(rows)


def write_md(out: Path, reg: dict, n_boot: int) -> None:
    L: list[str] = []
    L.append("# Final registry — summary for the paper writer\n")
    L.append(f"_Generated {reg['generated']} · schema v{reg['schema_version']} · "
             f"registry sha256 `{reg['registry_sha256']}`_  \n"
             f"Inference protocol: pooled outer-fold **cluster-level** bootstrap "
             f"({n_boot:,} resamples; TCGA by patient_id, image-level datasets by "
             f"sample) + fold-level mean±SD + **paired** tests vs declared "
             f"`control_id` (exact McNemar, paired Wilcoxon, paired bootstrap Δ CI).\n")

    # ---- campaign1 ----
    c1 = reg.get("campaign1")
    if c1:
        L.append("\n## Campaign I (reconciled)\n")
        m = c1.get("kfold_campaigns_meta", {})
        L.append(f"- k-fold campaigns: **{m.get('n_campaigns')}** "
                 f"({m.get('n_campaigns_with_per_fold_archive')} with per-fold per-slice archives)")
        L.append(f"- single-split run dirs with per-slice dice: {m.get('single_split_runs_with_per_slice_dice')}")
        b = c1.get("bundle_cross_check", {})
        n_id = sum(1 for v in b.get("c1_vs_kfold_campaign", {}).values()
                   if v.get("byte_identical") is True)
        L.append(f"- kfold_*.json bundles byte-identical across archives: {n_id}/{len(b.get('c1_vs_kfold_campaign', {}))}")
        tv = c1.get("absent_class_theorem_verification", {})
        if tv.get("verdict"):
            L.append(f"- **Absent-class theorem:** {tv['verdict']}")
        f32 = c1.get("run03_vs_run20_forensics", {})
        if f32:
            ss = f32.get("single_split", {})
            L.append(f"- **Runs 03 vs 20 forensics:** args identical = {f32.get('args_identical_between_bundles')}; "
                     f"single-split max|Δdice|={_fmt(ss.get('max_abs_dice_diff'), '.4g')} "
                     f"(n_empty_pred_diff={ss.get('n_empty_pred_diff')}), "
                     f"5-fold per-slice archives: "
                     + ", ".join(
                        f"fold{fr['fold']} r={_fmt(fr.get('dice_corr'), '.6f')}"
                        for fr in f32.get("folds_5x", [])))
        L.append("\n| collapsed PANDA k-fold run | ρ (empty-GT) | q_empty | dice_all_empty1 | dice_pos_only |")
        L.append("|---|---|---|---|---|")
        for fam, v in c1.get("kfold_campaigns", {}).items():
            if v.get("bundle", {}).get("args", {}).get("datasets") != ["panda"]:
                continue
            folds = [x for x in v.get("folds", {}).values()
                     if isinstance(x, dict) and "dice_all_empty1" in x]
            if not folds:
                continue
            n_all = sum(x["n"] for x in folds)
            if sum(x["empty_pred_frac"] * x["n"] for x in folds) / n_all < 0.99:
                continue
            rho = sum(x["empty_gt_frac"] * x["n"] for x in folds) / n_all
            d1 = sum(x["dice_all_empty1"] * x["n"] for x in folds) / n_all
            dpos = sum(x["dice_pos_only"] * (x["n"] - x["n_empty_gt"]) for x in folds) / max(1, n_all - sum(x["n_empty_gt"] for x in folds))
            qe = sum(x["q_empty"] * x["n_empty_gt"] for x in folds) / max(1, sum(x["n_empty_gt"] for x in folds))
            L.append(f"| {fam.replace('kfold_', '')} | {_fmt(rho)} | {_fmt(qe)} | {_fmt(d1)} | {_fmt(dpos)} |")

    # ---- macenko ----
    sp = reg.get("macenko_spectral_audit")
    if sp:
        L.append("\n## Macenko spectral/texture audit\n")
        L.append(f"Pairs: PANDA {sp['n_pairs']['panda']}, PanNuke {sp['n_pairs']['pannuke']} · "
                 f"native dims {sp['native_dimensions']} · resized-for-parity: {sp['pairs_resized_for_resolution_parity']}\n")
        L.append("| stratum | n | metric | raw mean | mac mean | med rel % | Wilcoxon p | d_z |")
        L.append("|---|---|---|---|---|---|---|---|")
        for sname, s in sp.get("strata", {}).items():
            for m, v in s.items():
                if m == "n_pairs":
                    continue
                p = v.get("wilcoxon_p")
                ps = _fmt(p, ".1e")
                rel_v = v.get("median_rel_pct_change")
                L.append(f"| {sname} | {v.get('n')} | {m} | {_fmt(v.get('raw_mean'), '.4g')} | {_fmt(v.get('mac_mean'), '.4g')} "
                         f"| {rel_v if rel_v is None else round(rel_v, 2)} | {ps} | {_fmt(v.get('cohen_dz'), '.3f')} |")

    # ---- campaign2 ----
    c2 = reg.get("campaign2", {})
    runs = c2.get("runs") or {}
    comps = c2.get("paired_comparisons") or {}
    L.append("\n## Campaign II (controlled, inner_val_outer_test)\n")
    L.append(f"Runs: {c2.get('n_runs_found')} found · {c2.get('n_complete')} complete (5/5 folds) · "
             f"{c2.get('n_partial')} partial\n")

    if runs:
        _append_block_a_md(L, runs, comps)
        _append_block_b_md(L, runs, comps)
        _append_block_c_md(L, runs, comps)
        _append_block_d_md(L, runs, comps)
        _append_block_e_md(L, runs, comps)
        _append_panda_provider_md(L, runs)

        L.append("\n### All Campaign II Runs (full matrix)\n")
        L.append(
            "| run_id | control | status | best_ep | dice (fold mean±SD) | acc | macro_f1 | qwk | "
            "pooled dice [95% CI] | pooled dice_fg [95% CI] | all cos_sim (conflict) | @best cos_sim (conflict) |"
        )
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for run_id in sorted(runs):
            r = runs[run_id]
            st = r.get("stats") or {}
            pd = st.get("pooled_dice") or {}
            fgi = st.get("pooled_dice_fg") or {}
            cls_s = st.get("classification") or {}
            c = _run_metrics_cells(r)
            ctrl = (r.get("run_config") or {}).get("control_id")
            if st:
                L.append(
                    f"| {run_id} | {ctrl} | {r.get('status')} | {c['best_ep']} "
                    f"| {_fmt(st.get('mean_dice'))}±{_fmt(st.get('sd_dice'))} "
                    f"| {_fmt(st.get('mean_acc'))} "
                    f"| {_fmt(cls_s.get('macro_f1'))} "
                    f"| {_fmt(cls_s.get('qwk'))} "
                    f"| {_fmt_ci(pd.get('mean'), pd.get('bootstrap_ci95'))} "
                    f"| {_fmt_ci(fgi.get('mean'), fgi.get('bootstrap_ci95'))} "
                    f"| {c['all_cos']} ({c['all_conf']}) "
                    f"| {c['best_cos']} ({c['best_conf']}) |"
                )
            else:
                L.append(
                    f"| {run_id} | {ctrl} | {r.get('status')} | — | — | — | — | — | — | — | — | — |"
                )

    if comps:
        L.append("\n### Paired comparisons vs declared controls\n")
        L.append("| arm | control | Δacc [95% CI] | McNemar p (mid-p) | Δdice_fg [95% CI] | Wilcoxon p (fg) | Δdice_empty1 [95% CI] | Wilcoxon p (e1) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for run_id in sorted(comps):
            cp = comps[run_id]
            if "no matched" in cp.get("verdict", ""):
                L.append(f"| {run_id} | {cp.get('control')} | {cp.get('verdict')} | — | — | — | — | — |")
                continue
            cls = cp.get("classification") or {}
            mc = cls.get("mcnemar") or {}
            cls_lo, cls_hi = _ci_pair(cls.get("delta_acc_bootstrap_ci95"))
            dfg = cp.get("dice_fg") or {}
            dfg_lo, dfg_hi = _ci_pair(dfg.get("delta_bootstrap_ci95"))
            wfg = dfg.get("wilcoxon_signed_rank") or {}
            de1 = cp.get("dice_all_empty1") or {}
            de1_lo, de1_hi = _ci_pair(de1.get("delta_bootstrap_ci95"))
            we1 = de1.get("wilcoxon_signed_rank") or {}
            arm_lbl = cp.get("arm") or run_id
            ctrl_lbl = cp.get("control") or (runs.get(run_id, {}).get("run_config") or {}).get("control_id")
            L.append(
                f"| {arm_lbl} | {ctrl_lbl} "
                f"| {_fmt(cls.get('delta_acc'))} [{_fmt(cls_lo)}, {_fmt(cls_hi)}] "
                f"| {_fmt(mc.get('p_mid'), '.2e')} (b={mc.get('b_arm_saves', 'n/a')}, c={mc.get('c_control_saves', 'n/a')}) "
                f"| {_fmt(dfg.get('delta'))} [{_fmt(dfg_lo)}, {_fmt(dfg_hi)}] "
                f"| {_fmt(wfg.get('p'), '.2e')} "
                f"| {_fmt(de1.get('delta'))} [{_fmt(de1_lo)}, {_fmt(de1_hi)}] "
                f"| {_fmt(we1.get('p'), '.2e')} |"
            )

    # ---- checksums ----
    n_ck = len(reg.get("input_checksums_sha256", {}))
    L.append(f"\n## Integrity\n{n_ck} input artifacts checksummed (sha256). "
             f"Registry self-hash: `{reg['registry_sha256']}`\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
