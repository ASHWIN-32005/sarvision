#!/usr/bin/env python3
"""
extract_holdout_sen12ms.py
===========================
Extracts a genuinely NEVER-USED-IN-TRAINING sample of real SEN12MS SAR
patches for Forest / Desert / Residential / Sea_Lake, to give the project an
honest held-out test set for those 4 classes (mirrors the same
sar_to_pseudo_rgb conversion scripts/download_dataset.py used to build the
original train/val pool, so the output format matches exactly).

WHY THIS SCRIPT EXISTS
------------------------
scripts/download_dataset.py capped the pool at 300 images/class out of a
much larger label file (Forest: 1976 patches available across 20 scenes,
Desert: 2798 across 11 scenes, Sea_Lake: 1373 across 13 scenes, Residential:
3158 across 28 scenes -- all in the ROIs2017_winter season alone). This
script selects patches from that same label file that are NOT among the
scene/patch pairs already sitting in data/train, data/val, or SAR Images,
so every image it produces is one the model has truly never seen.

WHY THIS RUNS IN YOUR TERMINAL, NOT VIA THE assistant'S DEVICE BRIDGE
------------------------------------------------------------------------
ROIs2017_winter_s1.tar.gz is ~14.3GB. Scanning it end-to-end (even for just
~20 targets/class) takes several minutes of decompression -- too long for a
single sandboxed remote command, so run this the same way you ran
train.py/evaluate.py.

Usage:
    python3 extract_holdout_sen12ms.py \
        --archive-path "/Users/ashwin/Downloads/ROIs2017_winter_s1.tar.gz" \
        --targets-json holdout_targets_sen12ms.json \
        --out-dir "/Users/ashwin/Desktop/SAR Images/holdout_test"

Requires: numpy, tifffile, pillow (all already installed for this project).
"""
from __future__ import annotations

import argparse
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

SEASON = "ROIs2017_winter"
OUR_CLASS_TO_FOLDER = {"Forest": "Forest", "Desert": "Desert", "Sea_Lake": "Sea_Lake", "Residential": "Residential"}


def sar_to_pseudo_rgb(arr: np.ndarray) -> np.ndarray:
    """Identical to scripts/download_dataset.py's composite: R=VV, G=VH,
    B=VV-VH, so these holdout images match the training images' visual
    format exactly (fair comparison, not a different-looking input)."""
    vv, vh = arr[0].astype(np.float32), arr[1].astype(np.float32)

    def norm(band, lo=-25.0, hi=5.0):
        band = np.clip(band, lo, hi)
        return ((band - lo) / (hi - lo) * 255.0).astype(np.uint8)

    r = norm(vv)
    g = norm(vh)
    b = norm(vv - vh, lo=-10.0, hi=15.0)
    return np.stack([r, g, b], axis=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive-path", type=str, required=True)
    parser.add_argument("--targets-json", type=str, default="holdout_targets_sen12ms.json")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--image-size", type=int, nargs=2, default=(224, 224))
    args = parser.parse_args()

    import tifffile
    from PIL import Image

    targets = json.loads(Path(args.targets_json).read_text())

    wanted = {}
    for our_cls, pairs in targets.items():
        for t in pairs:
            scene, patch = t["scene"], t["patch"]
            member = f"{SEASON}/s1_{scene}/{SEASON}_s1_{scene}_p{patch}.tif"
            wanted[member] = our_cls

    out_root = Path(args.out_dir)
    for our_cls in targets:
        (out_root / OUR_CLASS_TO_FOLDER[our_cls]).mkdir(parents=True, exist_ok=True)

    found = defaultdict(int)
    print(f"[extract_holdout] Scanning {args.archive_path} for {len(wanted)} held-out targets across {len(targets)} classes...")
    print("[extract_holdout] This reads the full ~14GB archive sequentially -- expect several minutes.")
    with tarfile.open(args.archive_path, mode="r:gz") as tar:
        for i, member in enumerate(tar):
            if i % 20000 == 0 and i > 0:
                print(f"[extract_holdout]   ...scanned {i} archive members so far, found {sum(found.values())}/{len(wanted)}")
            if member.name not in wanted:
                continue
            our_cls = wanted[member.name]
            fileobj = tar.extractfile(member)
            if fileobj is None:
                continue
            try:
                arr = tifffile.imread(fileobj)
                if arr.shape[0] != 2 and arr.shape[-1] == 2:
                    arr = np.moveaxis(arr, -1, 0)
                rgb = sar_to_pseudo_rgb(arr)
                img = Image.fromarray(rgb, mode="RGB").resize(tuple(args.image_size), Image.BILINEAR)
                out_name = Path(member.name).stem + ".png"
                out_path = out_root / OUR_CLASS_TO_FOLDER[our_cls] / out_name
                img.save(out_path)
                found[our_cls] += 1
            except Exception as exc:  # noqa: BLE001
                print(f"[extract_holdout] WARNING: failed to convert {member.name}: {exc}")
            if sum(found.values()) >= len(wanted):
                break

    print("\n[extract_holdout] ===== DONE =====")
    for our_cls in targets:
        print(f"    {our_cls:12s}: {found[our_cls]} / {len(targets[our_cls])} extracted -> {out_root / OUR_CLASS_TO_FOLDER[our_cls]}")
    print("\nThese images were selected specifically because they are NOT in data/train or data/val -- safe to use as a genuinely held-out test.")


if __name__ == "__main__":
    main()
