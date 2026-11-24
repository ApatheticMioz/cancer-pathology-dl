#!/usr/bin/env python3
"""Build bit-exact offline pre-resized image/mask caches for fast CPU DataLoading.

Eliminates redundant full-resolution PNG decoding every epoch by pre-resizing:
  1. SIIM (1024x1024 -> 224x224): ``data/SIIM/preprocessed_224/{images,masks}``
  2. PANDA (512x512 -> 128x128): ``data/PANDA/preprocessed_128/{images_raw,images_macenko,masks}``

Images are resized with ``cv2.INTER_LINEAR`` and masks with ``cv2.INTER_NEAREST``
to match Albumentations ``A.Resize(img_size, img_size)`` bit-for-bit.
PANDA BGR-encoded RGB masks have their label channel extracted via
``arr.max(axis=2)`` before resizing and are saved as single-channel ``L`` PNGs
containing exact integer Gleason label values ``{0..5}``.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resize_siim_pair(task: tuple[str, str, str, str]) -> int:
    src_img, dst_img, src_msk, dst_msk = task
    if not (os.path.exists(dst_img) and os.path.exists(dst_msk)):
        im = np.array(Image.open(src_img).convert("L"))
        im_224 = cv2.resize(im, (224, 224), interpolation=cv2.INTER_LINEAR)
        Image.fromarray(im_224, mode="L").save(dst_img, format="PNG")

        m = np.array(Image.open(src_msk).convert("L"))
        m_224 = cv2.resize(m, (224, 224), interpolation=cv2.INTER_NEAREST)
        Image.fromarray(m_224, mode="L").save(dst_msk, format="PNG")
    return 1


def _resize_panda_item(task: tuple[str, str, str]) -> int:
    src, dst, kind = task
    if os.path.exists(dst):
        return 1
    if kind == "mask":
        arr = np.array(Image.open(src))
        lbl = arr.max(axis=2) if arr.ndim == 3 else arr
        lbl_128 = cv2.resize(lbl.astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST)
        Image.fromarray(lbl_128, mode="L").save(dst, format="PNG")
    else:
        im = np.array(Image.open(src).convert("RGB"))
        im_128 = cv2.resize(im, (128, 128), interpolation=cv2.INTER_LINEAR)
        Image.fromarray(im_128, mode="RGB").save(dst, format="PNG")
    return 1


def build_siim_224(workers: int) -> dict:
    root = REPO_ROOT / "data" / "SIIM"
    pre = root / "preprocessed"
    out = root / "preprocessed_224"
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(pre / "index.csv")
    tasks = []
    for _, row in df.iterrows():
        iname = Path(str(row["image_path"])).name
        mname = Path(str(row["mask_path"])).name
        tasks.append((
            str(pre / "images" / iname),
            str(out / "images" / iname),
            str(pre / "masks" / mname),
            str(out / "masks" / mname),
        ))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        done = sum(ex.map(_resize_siim_pair, tasks, chunksize=64))

    manifest = {
        "dataset": "siim",
        "img_size": 224,
        "image_interpolation": "cv2.INTER_LINEAR",
        "mask_interpolation": "cv2.INTER_NEAREST",
        "count": int(done),
    }
    (out / "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_panda_128(workers: int) -> dict:
    root = REPO_ROOT / "data" / "PANDA"
    raw_src = root / "train_images" / "train_images"
    if not raw_src.is_dir():
        raw_src = root / "train_images"
    mac_src = root / "preprocessed_macenko" / "images"
    msk_src = root / "train_label_masks" / "train_label_masks"
    if not msk_src.is_dir():
        msk_src = root / "train_label_masks"

    out = root / "preprocessed_128"
    for sub in ("images_raw", "images_macenko", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str, str]] = []
    for p in sorted(raw_src.iterdir()):
        if p.is_file():
            tasks.append((str(p), str(out / "images_raw" / p.name), "img"))
    for p in sorted(mac_src.iterdir()):
        if p.is_file():
            tasks.append((str(p), str(out / "images_macenko" / p.name), "img"))
    for p in sorted(msk_src.iterdir()):
        if p.is_file():
            tasks.append((str(p), str(out / "masks" / p.name), "mask"))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        done = sum(ex.map(_resize_panda_item, tasks, chunksize=64))

    manifest = {
        "dataset": "panda",
        "img_size": 128,
        "image_interpolation": "cv2.INTER_LINEAR",
        "mask_interpolation": "cv2.INTER_NEAREST",
        "mask_channel_extraction": "arr.max(axis=2)",
        "total_files": int(done),
        "raw_count": len(list((out / "images_raw").iterdir())),
        "macenko_count": len(list((out / "images_macenko").iterdir())),
        "mask_count": len(list((out / "masks").iterdir())),
    }
    (out / "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    workers = min(8, os.cpu_count() or 4)
    siim_info = build_siim_224(workers)
    print("SIIM 224 cache:", siim_info)
    panda_info = build_panda_128(workers)
    print("PANDA 128 cache:", panda_info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
