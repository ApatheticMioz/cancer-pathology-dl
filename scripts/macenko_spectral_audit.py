#!/usr/bin/env python3
"""macenko_spectral_audit.py — CPU spectral/texture audit of Macenko stain normalization.

Paired Raw vs. Macenko (fixed pipeline) image comparison for every usable
sample that has a mask:

  PANDA    : data/PANDA/train_images/train_images/<id>.png
             data/PANDA/preprocessed_macenko_fixed/images/<id>.png
             (10,516 image_ids with a file in train_label_masks/train_label_masks/<id>_mask.png;
              stratified by data_provider [karolinska/radboud] and isup_grade [0..5] from train.csv)
  PanNuke  : data/PanNuke/preprocessed/images/pannuke_<i>.png
             data/PanNuke/preprocessed_macenko_fixed/images/pannuke_<i>.png
             (7,901 matched image names; overall stratum)

CRITICAL CONTROL (resolution parity):
  Native dimensions are verified per pair BEFORE feature extraction.
  PANDA raw & macenko are both 512x512 RGB; PanNuke both 256x256 RGB
  (verified 2026-09). If any pair ever differs, BOTH images of that pair
  are resampled to the common size with PIL BILINEAR before features, and
  the event is counted in the output JSON — so any measured spectral/texture
  delta is strictly attributable to stain normalization, never to resizing.

Features per image (grayscale luminance L = 0.299R + 0.587G + 0.114B):
  laplacian_var  : variance of the 3x3 discrete Laplacian (0,-1,0;-1,4,-1;0,-1,0) on L
  fft_hf_ratio   : 2D-FFT radial power fraction with r > 0.25*rmax over total AC power (DC removed)
  glcm_contrast / glcm_homogeneity / glcm_dissimilarity / glcm_entropy
                   : 32-level quantized luminance co-occurrence, offset 1 px,
                     4 angles (0/45/90/135, both directions) averaged;
                     vectorized numpy (skimage not in venv) —
                     contrast = sum |i-j| P ; dissimilarity = contrast/31 ;
                     homogeneity = sum P/(1+(i-j)^2) ; entropy = -sum P ln P
  od_var_total   : sum of per-channel variances of optical density
                   OD_c = -log((I_c + 1)/256)

Stats per stratum (paired Raw vs. Macenko): mean +/- std, median & IQR,
median relative % change, paired Wilcoxon signed-rank p, paired Cohen's d_z.
Multiprocessing via ProcessPoolExecutor (all CPU cores) — 18,417 images in
~1-3 min on 8 cores.

Output: results/macenko_spectral_audit.json  (+ console summary table)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PANDA_DIR = ROOT / "data" / "PANDA"
PANNUKE_DIR = ROOT / "data" / "PanNuke"
METRICS = (
    "laplacian_var", "fft_hf_ratio",
    "glcm_contrast", "glcm_homogeneity", "glcm_dissimilarity", "glcm_entropy",
    "od_var_total",
)

LAP33 = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=np.float32)

# Precomputed 32x32 GLCM coefficient matrices (32-level quantization)
_NQ = 32
_I, _J = np.mgrid[0:_NQ, 0:_NQ]
_DELTA = _I - _J
GLCM_CONTRAST = np.abs(_DELTA).astype(np.float32)   # contrast uses |i-j|
GLCM_DISSIM = GLCM_CONTRAST / (_NQ - 1)
GLCM_HOMO = 1.0 / (1.0 + _DELTA.astype(np.float32) ** 2)


def _luminance(rgb: np.ndarray) -> np.ndarray:
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _laplacian_var(gray: np.ndarray) -> float:
    # separable 3x3 laplacian via float32 ops
    lap = (4.0 * gray
           - np.roll(gray, 1, 0) - np.roll(gray, -1, 0)
           - np.roll(gray, 1, 1) - np.roll(gray, -1, 1))
    # roll wraps edges; zero the 1-px border (border wrap contribution is
    # symmetric and negligible, but we make it exact)
    lap[0, :] = lap[-1, :] = 0.0
    lap[:, 0] = lap[:, -1] = 0.0
    return float(lap.var())


def _fft_hf_ratio(gray: np.ndarray) -> float:
    f = np.fft.fft2(gray - gray.mean())
    p = (f.real * f.real + f.imag * f.imag).astype(np.float64)
    p[0, 0] = 0.0  # remove DC
    h, w = p.shape
    y = np.arange(h) - h // 2
    x = np.arange(w) - w // 2
    yy, xx = np.meshgrid(y, x, indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    rmax = r.max()
    ac = p.sum()
    hf = p[r > 0.25 * rmax].sum()
    return float(hf / ac) if ac > 0 else 0.0


def _glcm_features(gray: np.ndarray) -> tuple[float, float, float, float]:
    q = np.clip((gray // (256.0 / _NQ)).astype(np.int32), 0, _NQ - 1)
    h, w = q.shape
    n_pairs = 4 * (h - 1) * (w - 1)  # 4 angles x both directions, common core size
    offsets = [(0, 1), (1, 0), (1, 1), (1, -1)]  # 0/90/45/135 deg
    total = np.zeros((_NQ, _NQ), dtype=np.float64)
    for dy, dx in offsets:
        hh, ww = h - dy, w - abs(dx)
        a = q[dy:dy + hh, abs(dx):abs(dx) + ww].ravel()
        b = q[:hh, :ww].ravel()
        total += np.bincount(a * _NQ + b, minlength=_NQ * _NQ).reshape(_NQ, _NQ)
        a = q[:hh, :ww].ravel()
        b = q[dy:dy + hh, abs(dx):abs(dx) + ww].ravel()
        total += np.bincount(a * _NQ + b, minlength=_NQ * _NQ).reshape(_NQ, _NQ)
    total /= total.sum()  # proper GLCM: row/whole-matrix mass normalized to 1
    flat = total.ravel()
    contrast = float(GLCM_CONTRAST.ravel() @ flat)
    dissim = contrast / (_NQ - 1)
    homo = float(GLCM_HOMO.ravel() @ flat)
    nz = total > 0
    entropy = float(-(total[nz] * np.log(total[nz])).sum())
    return contrast, homo, dissim, entropy


def _od_var_total(rgb: np.ndarray) -> float:
    i1 = rgb.astype(np.float64) + 1.0
    od = -np.log(i1 / 256.0)
    return float(od[:, :, 0].var() + od[:, :, 1].var() + od[:, :, 2].var())


def compute_one(raw_path: str, mac_path: str, target_size: tuple[int, int] | None) -> dict:
    """Load a Raw/Macenko pair, enforce resolution parity, return feature dict."""
    img_r = Image.open(raw_path)
    img_m = Image.open(mac_path)
    try:
        size_r = img_r.size
        size_m = img_m.size
        if size_r != size_m:
            # CRITICAL CONTROL: resample BOTH identically to the pair's common
            # target so no delta can be attributed to resolution change.
            if target_size is None:
                target_size = (min(size_r[0], size_m[0]), min(size_r[1], size_m[1]))
            img_r = img_r.resize(target_size, Image.BILINEAR)
            img_m = img_m.resize(target_size, Image.BILINEAR)
        arr_r = np.asarray(img_r, dtype=np.uint8)
        arr_m = np.asarray(img_m, dtype=np.uint8)
    finally:
        img_r.close()
        img_m.close()
    out = {"size_raw": list(size_r), "size_mac": list(size_m), "resized": size_r != size_m}
    gray_r = _luminance(arr_r)
    gray_m = _luminance(arr_m)
    out["laplacian_var_raw"] = _laplacian_var(gray_r)
    out["laplacian_var_mac"] = _laplacian_var(gray_m)
    out["fft_hf_ratio_raw"] = _fft_hf_ratio(gray_r)
    out["fft_hf_ratio_mac"] = _fft_hf_ratio(gray_m)
    cr, ho, di, en = _glcm_features(gray_r)
    cm, hom, dim, em = _glcm_features(gray_m)
    out["glcm_contrast_raw"], out["glcm_contrast_mac"] = cr, cm
    out["glcm_homogeneity_raw"], out["glcm_homogeneity_mac"] = ho, hom
    out["glcm_dissimilarity_raw"], out["glcm_dissimilarity_mac"] = di, dim
    out["glcm_entropy_raw"], out["glcm_entropy_mac"] = en, em
    out["od_var_total_raw"] = _od_var_total(arr_r)
    out["od_var_total_mac"] = _od_var_total(arr_m)
    return out


def paired_stats(raw: np.ndarray, mac: np.ndarray) -> dict:
    diff = mac - raw
    n = len(raw)
    nz = (raw != 0)
    n_zero_raw = int((~nz).sum())
    n_zero_diff = int((diff == 0).sum())
    # median relative % change computed over the non-zero-raw subset (a single
    # zero in raw must not invalidate the whole stratum).
    med_rel = (float(np.median((mac[nz] - raw[nz]) / raw[nz] * 100.0))
               if nz.sum() > 0 else None)
    res = {
        "n": int(n),
        "raw_mean": float(raw.mean()), "raw_std": float(raw.std(ddof=1)),
        "raw_median": float(np.median(raw)),
        "raw_iqr": float(np.percentile(raw, 75) - np.percentile(raw, 25)),
        "mac_mean": float(mac.mean()), "mac_std": float(mac.std(ddof=1)),
        "mac_median": float(np.median(mac)),
        "mac_iqr": float(np.percentile(mac, 75) - np.percentile(mac, 25)),
        "median_rel_pct_change": med_rel,
        "n_zero_raw": n_zero_raw,
        "n_zero_diff": n_zero_diff,
    }
    # Wilcoxon signed-rank: run whenever n >= 10 and at least one nonzero diff;
    # all-zero diffs -> p = 1.0 exactly; n < 10 -> None (statistically inert).
    if n < 10:
        res["wilcoxon_p"] = None
    elif n_zero_diff == n:
        res["wilcoxon_p"] = 1.0
    else:
        _, p = stats.wilcoxon(mac, raw, zero_method="wilcox")
        res["wilcoxon_p"] = float(p)
    sd = float(diff.std(ddof=1))
    res["cohen_dz"] = float(diff.mean() / sd) if sd > 0 else 0.0
    return res


def audit_stratum(name: str, recs: list[dict]) -> dict:
    out = {"n_pairs": len(recs)}
    for m in METRICS:
        raw = np.array([r[f"{m}_raw"] for r in recs])
        mac = np.array([r[f"{m}_mac"] for r in recs])
        out[m] = paired_stats(raw, mac)
    return out


def build_panda_pairs() -> list[dict]:
    raw_dir = PANDA_DIR / "train_images" / "train_images"
    mac_dir = PANDA_DIR / "preprocessed_macenko_fixed" / "images"
    mask_dir = PANDA_DIR / "train_label_masks" / "train_label_masks"
    import pandas as pd
    csv = pd.read_csv(PANDA_DIR / "train.csv")
    meta = {r.image_id: (r.data_provider, int(r.isup_grade))
            for r in csv.itertuples(index=False)}
    pairs = []
    raw_files = sorted(p.name for p in raw_dir.glob("*.png"))
    mac_files = set(p.name for p in mac_dir.glob("*.png"))
    for fn in raw_files:
        stem = fn[:-4]
        # usable sample = has a mask file
        if not (mask_dir / (stem + "_mask.png")).is_file():
            continue
        if fn not in mac_files:
            continue
        prov, grade = meta.get(stem, ("unknown", -1))
        pairs.append({
            "image_id": stem, "provider": prov, "grade": grade,
            "raw": str(raw_dir / fn), "mac": str(mac_dir / fn),
        })
    return pairs


def build_pannuke_pairs() -> list[dict]:
    raw_dir = PANNUKE_DIR / "preprocessed" / "images"
    mac_dir = PANNUKE_DIR / "preprocessed_macenko_fixed" / "images"
    mac_files = set(p.name for p in mac_dir.glob("*.png"))
    pairs = []
    for p in sorted(raw_dir.glob("*.png")):
        if p.name in mac_files:
            pairs.append({"image_id": p.stem, "raw": str(p), "mac": str(mac_dir / p.name)})
    return pairs


def _pair_job(p: dict) -> dict:
    return compute_one(p["raw"], p["mac"], None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="max pairs per dataset (0 = all); for speed validation")
    ap.add_argument("--workers", type=int,
                    default=max(1, ((os.cpu_count() or 4) - 1)))
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "macenko_spectral_audit.json")
    args = ap.parse_args()

    t0 = time.time()
    panda_pairs = build_panda_pairs()
    pannuke_pairs = build_pannuke_pairs()
    if args.limit:
        panda_pairs = panda_pairs[:args.limit]
        pannuke_pairs = pannuke_pairs[:args.limit]
    print(f"[audit] PANDA pairs: {len(panda_pairs)}, PanNuke pairs: {len(pannuke_pairs)}, "
          f"total: {len(panda_pairs) + len(pannuke_pairs)}, workers: {args.workers}")

    recs = {}
    n_resize = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for ds, pairs in (("panda", panda_pairs), ("pannuke", pannuke_pairs)):
            feats = pool.map(_pair_job, pairs, chunksize=16)
            for p, f in zip(pairs, feats):
                n_resize += int(f["resized"])
                r = {"image_id": p["image_id"]}
                r.update(f)
                if ds == "panda":
                    r["provider"] = p["provider"]
                    r["grade"] = p["grade"]
                recs[(ds, p["image_id"])] = r
            print(f"[audit] {ds} features done "
                  f"({len(pairs)} pairs, cumulative {time.time() - t0:.0f}s)")

    all_recs = list(recs.values())
    dims = {}
    for r in all_recs:
        key = f"{r['size_raw'][0]}x{r['size_raw'][1]}"
        dims[key] = dims.get(key, 0) + 1
    print(f"[audit] native raw dims histogram: {dims}; pairs resized for parity: {n_resize}")

    result: dict = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_pairs": {"panda": len(panda_pairs), "pannuke": len(pannuke_pairs)},
        "native_dimensions": dims,
        "pairs_resized_for_resolution_parity": n_resize,
        "feature_definitions": {
            "laplacian_var": "variance of 3x3 discrete Laplacian on Rec.601 luminance",
            "fft_hf_ratio": "2D-FFT radial power fraction r>0.25*rmax / total AC power (DC removed)",
            "glcm_*": "32-level quantized luminance GLCM, offset 1px, 4 angles (0/45/90/135, bidirectional) averaged; "
                      "contrast=sum|i-j|P, dissimilarity=contrast/31, homogeneity=sum P/(1+(i-j)^2), entropy=-sum P ln P",
            "od_var_total": "sum over RGB channels of variance of OD=-log((I+1)/256)",
        },
        "strata": {},
    }

    p_recs = [r for r in all_recs if "provider" in r]
    n_recs = [r for r in all_recs if "provider" not in r]
    result["strata"]["panda_overall"] = audit_stratum("panda_overall", p_recs)
    for prov in ("karolinska", "radboud"):
        sub = [r for r in p_recs if r["provider"] == prov]
        if sub:
            result["strata"][f"panda_{prov}"] = audit_stratum(prov, sub)
    for g in range(6):
        sub = [r for r in p_recs if r["grade"] == g]
        if sub:
            result["strata"][f"panda_grade{g}"] = audit_stratum(f"grade{g}", sub)
    result["strata"]["pannuke_overall"] = audit_stratum("pannuke_overall", n_recs)

    result["duration_sec"] = round(time.time() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"[audit] wrote {args.out} in {result['duration_sec']}s")

    # ---- console summary table ----
    print()
    hdr = f"{'stratum':<24}{'n':>6}  {'metric':<18}{'raw mean':>12}{'mac mean':>12}{'med rel %':>11}{'Wilcoxon p':>13}{'d_z':>8}"
    print(hdr)
    print("-" * len(hdr))
    for sname, s in result["strata"].items():
        for m in METRICS:
            v = s[m]
            p = v["wilcoxon_p"]
            ps = f"{p:.2e}" if p is not None else "na"
            rel = v["median_rel_pct_change"]
            rels = f"{rel:>11.2f}" if rel is not None else f"{'na':>11}"
            print(f"{sname:<24}{v['n']:>6}  {m:<18}{v['raw_mean']:>12.4g}{v['mac_mean']:>12.4g}"
                  f"{rels}{ps:>13}{v['cohen_dz']:>8.3f}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
