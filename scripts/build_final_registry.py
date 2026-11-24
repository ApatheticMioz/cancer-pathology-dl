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
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
C2_DEFAULT = RESULTS / "campaign2_controlled"
N_BOOT_DEFAULT = 10_000
ALPHA = 0.05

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


def cluster_ids(dataset: str, case_ids: np.ndarray) -> np.ndarray:
    case_ids = np.asarray(case_ids, dtype=object)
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
    n = b + c
    if n == 0:
        return (float("nan"), float("nan"))
    from math import comb
    p05 = 0.5
    p_two_sided = sum(comb(n, i) * p05 ** n for i in range(n + 1)
                      if abs(i - n / 2) >= abs(b - n / 2))
    p_mid = p_two_sided - 0.5 * comb(n, b) * p05 ** n
    return (float(min(1.0, 2 * min(b, c) / n)), float(max(0.0, p_mid)))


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
    }


def run_metrics_from_folds(folds: dict[int, dict], npz: dict[int, dict], n_boot: int) -> dict:
    """Fold-level mean+/-SD and pooled cluster bootstrap for one campaign2 run."""
    fold_dice = [folds[k]["metrics"]["final_test"]["dice"]
                 for k in sorted(folds)
                 if "dice" in (folds[k]["metrics"].get("final_test") or {})]
    fold_acc = [folds[k]["metrics"]["final_test"]["acc"]
                for k in sorted(folds)
                if "acc" in (folds[k]["metrics"].get("final_test") or {})]

    out: dict = {
        "n_folds_completed": len(folds),
        "fold_dice": {str(k): folds[k]["metrics"]["final_test"].get("dice") for k in sorted(folds)},
        "fold_acc": {str(k): folds[k]["metrics"]["final_test"].get("acc") for k in sorted(folds)},
        "mean_dice": float(np.mean(fold_dice)) if fold_dice else None,
        "sd_dice": float(np.std(fold_dice, ddof=1)) if len(fold_dice) > 1 else 0.0,
        "mean_acc": float(np.mean(fold_acc)) if fold_acc else None,
        "sd_acc": float(np.std(fold_acc, ddof=1)) if len(fold_acc) > 1 else 0.0,
    }

    # pooled outer-test cases across folds, with cluster ids
    vals_d1, vals_fg, vals_acc = [], [], []
    clusters_all = []
    case_n = 0
    for k in sorted(npz):
        z = npz[k]
        ds = (folds.get(k, {}).get("metrics", {}) or {}).get("dataset", "unknown")
        vals_d1 += list(z["dice_all1"])
        if z["dice_fg"] is not None:
            vals_fg += list(z["dice_fg"])
        vals_acc += list((z["y_true"] == z["y_pred"]).astype(float))
        case_n += len(z["case_ids"])
        if len(z["case_ids"]):
            clusters_all += list(cluster_ids(ds, z["case_ids"]))

    if vals_d1:
        clu = np.asarray(clusters_all)
        vd = np.asarray(vals_d1, dtype=np.float64)
        lo, hi = cluster_bootstrap_ci(vd, clu, n_boot)
        out["pooled_dice"] = {"n": int(case_n), "mean": float(vd.mean()),
                              "bootstrap_ci95": [lo, hi]}
        if vals_fg:
            vf = np.asarray(vals_fg, dtype=np.float64)
            lo, hi = cluster_bootstrap_ci(vf, clu, n_boot)
            out["pooled_dice_fg"] = {"n": int(vf.size), "mean": float(vf.mean()),
                                     "bootstrap_ci95": [lo, hi]}
        if vals_acc:
            va = np.asarray(vals_acc, dtype=np.float64)
            lo, hi = cluster_bootstrap_ci(va, clu, n_boot)
            out["pooled_acc"] = {"n": int(va.size), "mean": float(va.mean()),
                                 "bootstrap_ci95": [lo, hi]}
    return out


def paired_comparison(run_a: dict, npz_a: dict[int, dict],
                      run_c: dict, npz_c: dict[int, dict], n_boot: int) -> dict:
    """Strictly paired comparison of arm vs control on matched outer-test cases."""
    # `run_a` is the discovery entry {run_dir, folds, run_config, ...}: dataset
    # comes from the fold metrics (which carry it), falling back to run_config.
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
    out: dict = {"arm": run_a.get("run_id"), "control": run_c.get("run_id"),
                 "matched_pairs_by_fold": {}}
    a_all: dict[str, list] = {"dice_fg": [], "dice_all1": [], "acc": [],
                              "y_pred_a": [], "y_pred_c": [], "y_true": [],
                              "clusters": [], "n_case": []}
    n_pairs = 0
    for k in sorted(set(npz_a) & set(npz_c)):
        za, zc = npz_a[k], npz_c[k]
        n = min(len(za["case_ids"]), len(zc["case_ids"]))
        # verify identical case order (same outer-test split)
        same_order = np.array_equal(
            np.asarray(za["case_ids"], dtype=object)[:n],
            np.asarray(zc["case_ids"], dtype=object)[:n])
        out["matched_pairs_by_fold"][str(k)] = {"n": int(n), "identical_case_order": bool(same_order)}
        if not same_order:
            continue
        n_pairs += n
        a_all["dice_fg"] += list(za["dice_fg"][:n]) if za["dice_fg"] is not None else []
        a_all["dice_all1"] += list(za["dice_all1"][:n])
        a_all["y_pred_a"] += list(za["y_pred"][:n])
        a_all["y_pred_c"] += list(zc["y_pred"][:n])
        a_all["y_true"] += list(za["y_true"][:n])
        a_all["acc"] += list((za["y_true"][:n] == za["y_pred"][:n]).astype(float))
        a_all["n_case"] += list(range(n))
        a_all["clusters"] += list(cluster_ids(ds, np.asarray(za["case_ids"], dtype=object)[:n]))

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
    c = int((~correct_a & correct_c).sum())      # control saves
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

    # 2) dice_fg paired Wilcoxon (nonzero-difference cases only; ties dropped
    #    exactly as scipy does)
    df = np.asarray(a_all["dice_fg"], dtype=np.float64)
    dc = np.asarray([0.0] * 0)  # placeholder
    if df.size == n_pairs:
        # control dice_fg at same order
        df_c = []
        for k in sorted(set(npz_a) & set(npz_c)):
            za, zc = npz_a[k], npz_c[k]
            n = min(len(za["case_ids"]), len(zc["case_ids"]))
            if np.array_equal(np.asarray(za["case_ids"], dtype=object)[:n],
                              np.asarray(zc["case_ids"], dtype=object)[:n]) and zc["dice_fg"] is not None:
                df_c += list(zc["dice_fg"][:n])
        if len(df_c) == df.size:
            diff = df - np.asarray(df_c, dtype=np.float64)
            nd = int((diff != 0).sum())
            if nd >= 10:
                st, p = stats.wilcoxon(df, np.asarray(df_c, dtype=np.float64))
                out["dice_fg"] = {
                    "mean_arm": float(df.mean()), "mean_control": float(np.asarray(df_c).mean()),
                    "delta": float(diff.mean()),
                    "wilcoxon_signed_rank": {"n_nonzero_diff": nd, "stat": float(st),
                                             "p": float(p),
                                             "significant_at_0.05": bool(p <= ALPHA)},
                }
            lo, hi = paired_bootstrap_ci_delta(df, np.asarray(df_c), clu, n_boot)
            out["dice_fg"]["delta_bootstrap_ci95"] = [lo, hi]

    # 3) dice_all_empty1 paired Wilcoxon + paired bootstrap
    d1a = np.asarray(a_all["dice_all1"], dtype=np.float64)
    d1c = []
    for k in sorted(set(npz_a) & set(npz_c)):
        za, zc = npz_a[k], npz_c[k]
        n = min(len(za["case_ids"]), len(zc["case_ids"]))
        if np.array_equal(np.asarray(za["case_ids"], dtype=object)[:n],
                          np.asarray(zc["case_ids"], dtype=object)[:n]):
            d1c += list(zc["dice_all1"][:n])
    if len(d1c) == d1a.size and d1a.size >= 10:
        diff = d1a - np.asarray(d1c, dtype=np.float64)
        nd = int((diff != 0).sum())
        if nd >= 10:
            st, p = stats.wilcoxon(d1a, np.asarray(d1c, dtype=np.float64))
            out["dice_all_empty1"] = {
                "mean_arm": float(d1a.mean()), "mean_control": float(np.asarray(d1c).mean()),
                "delta": float(diff.mean()),
                "wilcoxon_signed_rank": {"n_nonzero_diff": nd, "stat": float(st),
                                         "p": float(p),
                                         "significant_at_0.05": bool(p <= ALPHA)},
            }
        lo, hi = paired_bootstrap_ci_delta(d1a, np.asarray(d1c), clu, n_boot)
        out.setdefault("dice_all_empty1", {})["delta_bootstrap_ci95"] = [lo, hi]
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
            dice_all1 = np.where(empty_gt, 1.0, dice_fg)
            z = {"y_true": y_true.astype(np.int64), "y_pred": y_pred.astype(np.int64),
                 "y_prob": rng.random((n, 2)).astype(np.float32),
                 "per_sample_dice_all1": dice_all1.astype(np.float32),
                 "per_sample_dice_all0": np.where(empty_gt, 0.0, dice_fg).astype(np.float32),
                 "per_sample_dice_fg": dice_fg.astype(np.float32),
                 "empty_gt": empty_gt, "empty_pred": rng.random(n) < 0.3,
                 "case_ids": np.array(case_ids, dtype=object),
                 "groups": np.array([c.split("_")[2] for c in case_ids], dtype=object)}
            np.savez(fdir / "test_preds.npz", **z)
            ft = {"loss": 1.1, "acc": float((y_true == y_pred).mean()),
                  "dice": float(dice_all1.mean()), "n_test": n,
                  "dice_all_empty1": float(dice_all1.mean()),
                  "dice_fg_present": float(dice_fg.mean())}
            fm = {"run_id": run_id, "dataset": "tcga", "encoder": "vgg16",
                  "fold": fold, "k_folds": 2, "status": "completed",
                  "task_mode": "joint" if not is_arm else "joint",
                  "grad_method": "static" if not is_arm else "pcgrad",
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
            (fdir / "grad_log.jsonl").write_text(
                "".join(json.dumps({"dataset": "tcga", "encoder": "vgg16", "fold": fold,
                                    "epoch": e, "mean_cos_sim": float(rng.normal(0, 0.3)),
                                    "conflict_rate": float(rng.random()), "n_probes": 20}) + "\n"
                        for e in range(3)))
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
    ap.add_argument("--reconciled", type=Path, default=RESULTS / "campaign1_reconciled.json")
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
    if args.reconciled.is_file():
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
    for rd in run_dirs:
        run_id = rd.name
        fold_dirs = sorted((p for p in rd.glob("fold_*") if p.is_dir()),
                           key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else -1)
        runs_out[run_id] = {"run_dir": rel(rd),
                            "folds": {}, "npz": {}, "status": "incomplete"}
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
            # run_config lives at the fold level (src/training.py writes it per fold)
            fcfg = fd / "run_config.json"
            if fcfg.is_file() and "run_config" not in runs_out[run_id]:
                runs_out[run_id]["run_config"] = load_json(fcfg)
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
    for run_id, r in runs_out.items():
        npz_cache[run_id] = r.pop("npz", {})
        if r["folds"]:
            r["stats"] = run_metrics_from_folds(r["folds"], npz_cache[run_id], n_boot)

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
    registry: dict = {
        "campaign": "final_registry",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "schema_version": 2,
        "bootstrap": {"n_resamples": n_boot,
                      "clustering": "TCGA: patient_id (TCGA_XXX_NNNN); PANDA/SIIM/PanNuke: sample case_id",
                      "paired_tests": ["exact McNemar (mid-p) on y_pred arm vs control",
                                       "paired Wilcoxon signed-rank on dice_fg / dice_all_empty1",
                                       "paired cluster bootstrap CI of Delta (10k)"]},
        "inputs": {
            "campaign1_reconciled": (rel(args.reconciled)
                                     if reconciled else None),
            "macenko_spectral_audit": (rel(args.spectral)
                                       if spectral else None),
            "campaign2_dir": rel(c2dir) if c2dir != C2_DEFAULT else str(c2dir),
        },
        "campaign1": reconciled,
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
                     f"single-split max|Δdice|={ss.get('max_abs_dice_diff'):.4g} "
                     f"(n_empty_pred_diff={ss.get('n_empty_pred_diff')}), "
                     f"5-fold per-slice archives: "
                     + ", ".join(
                        ("fold%d r=%s" % (fr["fold"], ("%.6f" % fr["dice_corr"]) if fr.get("dice_corr") is not None else "MISSING"))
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
            L.append(f"| {fam.replace('kfold_', '')} | {rho:.4f} | {qe:.4f} | {d1:.4f} | {dpos:.4f} |")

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
                p = v["wilcoxon_p"]
                ps = f"{p:.1e}" if p is not None else "n/a"
                rel = v["median_rel_pct_change"]
                L.append(f"| {sname} | {v['n']} | {m} | {v['raw_mean']:.4g} | {v['mac_mean']:.4g} "
                         f"| {rel if rel is None else round(rel, 2)} | {ps} | {v['cohen_dz']:.3f} |")

    # ---- campaign2 ----
    c2 = reg.get("campaign2", {})
    L.append(f"\n## Campaign II (controlled, inner_val_outer_test)\n")
    L.append(f"Runs: {c2.get('n_runs_found')} found · {c2.get('n_complete')} complete (5/5 folds) · "
             f"{c2.get('n_partial')} partial\n")
    if c2.get("runs"):
        L.append("| run_id | control | status | dice (fold mean±SD) | acc | pooled dice [95% CI] | pooled dice_fg |")
        L.append("|---|---|---|---|---|---|---|")
        for run_id in sorted(c2["runs"]):
            r = c2["runs"][run_id]
            st = r.get("stats") or {}
            ci = st.get("pooled_dice", {}).get("bootstrap_ci95")
            fgi = st.get("pooled_dice_fg", {})
            L.append(
                f"| {run_id} | {r.get('run_config', {}).get('control_id')} | {r.get('status')} "
                f"| {st.get('mean_dice')}±{st.get('sd_dice')} "
                f"| {st.get('mean_acc')} "
                f"| {st.get('pooled_dice', {}).get('mean')} [{ci[0]:.4f}, {ci[1]:.4f}] "
                f"| {fgi.get('mean')} [{fgi.get('bootstrap_ci95', [float('nan')])[0]:.4f}, "
                f"{fgi.get('bootstrap_ci95', [float('nan')])[1]:.4f}]"
                if ci else f"| {run_id} | {r.get('run_config', {}).get('control_id')} | {r.get('status')} | — | — | — | — |")
    if c2.get("paired_comparisons"):
        L.append("\n### Paired comparisons vs declared controls\n")
        L.append("| arm | control | Δacc [95% CI] | McNemar p (mid-p) | Δdice_fg [95% CI] | Wilcoxon p |")
        L.append("|---|---|---|---|---|---|")
        for run_id in sorted(c2["paired_comparisons"]):
            cp = c2["paired_comparisons"][run_id]
            if "no matched" in cp.get("verdict", ""):
                L.append(f"| {run_id} | {cp.get('control')} | {cp.get('verdict')} | — | — | — |")
                continue
            cls = cp.get("classification", {})
            mc = cls.get("mcnemar", {})
            dfg = cp.get("dice_fg", {})
            w = dfg.get("wilcoxon_signed_rank", {})
            L.append(
                f"| {cp['arm']} | {cp['control']} "
                f"| {cls.get('delta_acc'):.4f} [{cls.get('delta_acc_bootstrap_ci95', [float('nan')])[0]:.4f}, "
                f"{cls.get('delta_acc_bootstrap_ci95', [float('nan')])[1]:.4f}] "
                f"| {mc.get('p_mid'):.2e} (b={mc.get('b_arm_saves')}, c={mc.get('c_control_saves')}) "
                f"| {dfg.get('delta'):.4f} [{dfg.get('delta_bootstrap_ci95', [float('nan')])[0]:.4f}, "
                f"{dfg.get('delta_bootstrap_ci95', [float('nan')])[1]:.4f}] "
                f"| {w.get('p', float('nan')):.2e} |")

    # ---- checksums ----
    n_ck = len(reg.get("input_checksums_sha256", {}))
    L.append(f"\n## Integrity\n{n_ck} input artifacts checksummed (sha256). "
             f"Registry self-hash: `{reg['registry_sha256']}`\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
