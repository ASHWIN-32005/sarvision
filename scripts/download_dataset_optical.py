"""
scripts/download_dataset_optical.py
=====================================
Real Sentinel-2 OPTICAL companion to scripts/download_dataset.py's SAR
extraction -- built for the "model must support optical images too" request.

WHY THIS SCRIPT, AND WHY IT REUSES download_dataset.py DIRECTLY
------------------------------------------------------------------
SEN12MS (Schmitt, Hughes & Zhu, TU Munich, CC-BY 4.0) is a PAIRED dataset:
every one of its patches has both a real Sentinel-1 SAR file (already used
by download_dataset.py for this project's Forest/Desert/Residential/
Sea_Lake SAR training data) and a real Sentinel-2 optical file for the
EXACT SAME scene and patch ID. This script imports load_scene_patch_map()
and select_patches() UNCHANGED from download_dataset.py and calls them with
the identical MAX_PER_CLASS/TRAIN_FRACTION/SEED already used for the SAR
extraction (300 per class, 80/20, seed 42 -- confirmed against
models/dataset_report.json's existing 240/60 train/val counts), so this
produces the IDENTICAL (scene, patch) selection -- the optical crops below
are the real, paired, same-location companions to the SAR crops already in
data/train/<Class>/, not a different/looser sampling.

Archive naming and the Sentinel-2 band order/indices used here (13 bands,
B01..B12 with B8A after B08; true-color RGB = bands B04,B03,B02 = 0-indexed
positions 3,2,1) are per SEN12MS's own archive convention, cross-checked
against the torchgeo project's SEN12MS dataset loader
(torchgeo/datasets/sen12ms.py), not guessed.

WHY --archive-path IS REQUIRED (no auto-download)
-----------------------------------------------------
Exactly like the SAR archive, TUM's dataserv.ub.tum.de host that serves
ROIs2017_winter_s2.tar.gz is blocked from this restrictive sandboxed
environment (confirmed: direct download attempts fail here). This is the
SAME blocker download_dataset.py already documents and already required a
manual browser download to work around. Fetch the file with real internet
access from:
    https://dataserv.ub.tum.de/s/m1474000
(file: ROIs2017_winter_s2.tar.gz -- note "_s2", not "_s1") and run:
    python scripts/download_dataset_optical.py --archive-path /path/to/ROIs2017_winter_s2.tar.gz

By default this only extracts Desert (the one class this project has zero
real optical data for -- EuroSAT-RGB, already used for the other 6 classes,
has no desert category). Pass --classes Desert Forest Residential Sea/Lake
to also regenerate the other 3 SEN12MS-derived classes' optical companions
for full self-consistency with their SAR counterparts, though EuroSAT
already covers those 3 with more real images (2000-2400 each) than SEN12MS
can (240 each).

Output: data/train_optical/<Class>/ and data/val_optical/<Class>/, using
the SAME class folder names as the EuroSAT extraction, so both real
sources merge into one real optical training set per class at train time.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

# Reuse the SAR script's already-proven, already-tested selection logic
# UNCHANGED, so the (scene, patch) list below is provably identical to the
# one used for the existing SAR crops -- not re-derived or re-guessed.
from download_dataset import (  # noqa: E402
    SEASON, MAX_PER_CLASS, TRAIN_FRACTION, SEED, IGBP_TO_OUR_CLASS,
    FOLDER_NAME_FOR_CLASS, ensure_labels_file, load_scene_patch_map, select_patches,
)

OPTICAL_TRAIN_DIR = Path(config.DATA_DIR) / "train_optical"
OPTICAL_VAL_DIR = Path(config.DATA_DIR) / "val_optical"

# SEN12MS Sentinel-2 files stack all 13 bands in this order (confirmed via
# torchgeo's sen12ms.py loader): B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,
# B10,B11,B12. True-color RGB is B04(red),B03(green),B02(blue) = 0-indexed
# positions 3, 2, 1.
RGB_BAND_INDICES = (3, 2, 1)


def s2_to_true_color_rgb(arr: np.ndarray) -> np.ndarray:
    """arr: (13, H, W) or (H, W, 13) raw Sentinel-2 reflectance-scaled
    uint16 values. Returns an (H, W, 3) uint8 true-color composite.

    SEN12MS stores raw digital-number reflectance (roughly 0-10000+ for
    bright targets), not pre-stretched 0-255 imagery, so a per-image
    2nd/98th-percentile contrast stretch is applied per channel -- the
    standard, documented way to render a viewable true-color image from
    raw Sentinel-2 DN values (this is a display-only contrast adjustment,
    not a change to which real pixels/bands are used).
    """
    if arr.shape[0] == 13:
        arr = np.moveaxis(arr, 0, -1)  # -> (H, W, 13)
    rgb = arr[..., RGB_BAND_INDICES].astype(np.float32)

    out = np.zeros_like(rgb, dtype=np.uint8)
    for c in range(3):
        band = rgb[..., c]
        lo, hi = np.percentile(band, [2, 98])
        if hi <= lo:
            hi = lo + 1.0
        stretched = np.clip((band - lo) / (hi - lo) * 255.0, 0, 255)
        out[..., c] = stretched.astype(np.uint8)
    return out


def extract_and_convert_optical(archive_path: Path, selection: dict, classes_wanted: set) -> dict:
    import tifffile
    from PIL import Image

    wanted = {}  # member_name -> (our_class, split)
    for our_cls, splits in selection.items():
        if our_cls not in classes_wanted:
            continue
        for split, pairs in splits.items():
            for scene, patch in pairs:
                member = f"{SEASON}/s2_{scene}/{SEASON}_s2_{scene}_p{patch}.tif"
                wanted[member] = (our_cls, split)

    for our_cls in classes_wanted:
        for split, out_root in (("train", OPTICAL_TRAIN_DIR), ("val", OPTICAL_VAL_DIR)):
            (out_root / FOLDER_NAME_FOR_CLASS[our_cls]).mkdir(parents=True, exist_ok=True)

    found = defaultdict(lambda: defaultdict(int))
    print(f"[download_dataset_optical] Scanning {archive_path.name} for {len(wanted)} selected optical patches...")
    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            our_cls, split = wanted[member.name]
            fileobj = tar.extractfile(member)
            if fileobj is None:
                continue
            try:
                arr = tifffile.imread(fileobj)
                rgb = s2_to_true_color_rgb(arr)
                img = Image.fromarray(rgb, mode="RGB").resize(
                    (config.IMAGE_SIZE[0], config.IMAGE_SIZE[1]), Image.BILINEAR
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[download_dataset_optical] WARNING: failed to convert {member.name}: {exc}")
                continue

            scene_patch = member.name.rsplit("/", 1)[-1].replace(".tif", "")
            out_root = OPTICAL_TRAIN_DIR if split == "train" else OPTICAL_VAL_DIR
            out_path = out_root / FOLDER_NAME_FOR_CLASS[our_cls] / f"sen12ms_optical_{scene_patch}.png"
            img.save(out_path)
            found[our_cls][split] += 1

    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive-path", type=str, required=True,
                         help=f"Path to a pre-downloaded {SEASON}_s2.tar.gz (manual download required -- see module docstring).")
    parser.add_argument("--labels-path", type=str,
                         default=str(Path(__file__).resolve().parent / "sen12ms_labels" / "single_label_IGBPsimple_ClsNum.txt"))
    parser.add_argument("--classes", nargs="+", default=["Desert"],
                         choices=list(IGBP_TO_OUR_CLASS.values()),
                         help="Which SEN12MS-derived classes to extract optical companions for. Default: Desert only "
                              "(the one class with no real optical data from EuroSAT).")
    parser.add_argument("--max-per-class", type=int, default=MAX_PER_CLASS)
    parser.add_argument("--train-fraction", type=float, default=TRAIN_FRACTION)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    archive_path = Path(args.archive_path)
    if not archive_path.is_file():
        print(f"[download_dataset_optical] ERROR: --archive-path {archive_path} does not exist.")
        sys.exit(1)

    labels_path = ensure_labels_file(Path(args.labels_path))
    scene_patch_map = load_scene_patch_map(labels_path)
    selection = select_patches(scene_patch_map, args.max_per_class, args.train_fraction, args.seed)

    classes_wanted = set(args.classes)
    found = extract_and_convert_optical(archive_path, selection, classes_wanted)

    print("\n[download_dataset_optical] ===== FINAL REPORT =====")
    print(f"Source: SEN12MS ({SEASON} season, real Sentinel-2 optical, CC-BY 4.0) -- same (scene, patch) pairs as the existing SAR crops.")
    for our_cls in classes_wanted:
        n_train = found[our_cls]["train"]
        n_val = found[our_cls]["val"]
        print(f"    {our_cls:12s}: {n_train} train + {n_val} val = {n_train + n_val} real optical images "
              f"-> data/train_optical/{FOLDER_NAME_FOR_CLASS[our_cls]}/, data/val_optical/{FOLDER_NAME_FOR_CLASS[our_cls]}/")


if __name__ == "__main__":
    main()
