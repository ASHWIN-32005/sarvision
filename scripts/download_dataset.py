"""
scripts/download_dataset.py
============================
Automated acquisition of REAL Sentinel-1 SAR training data for the 7-class
land-cover model, sourced from SEN12MS (Schmitt, Hughes & Zhu, TU Munich,
CC-BY 4.0): https://mediatum.ub.tum.de/1474000

WHY THIS DATASET
-----------------
SEN12MS is the only public, no-login, real Sentinel-1 SAR archive we could
find that ships an already-vetted per-patch land-cover label for every one
of its 180,662 patches (the "simplified IGBP" scheme, see
https://github.com/schmitt-muc/SEN12MS, defined in Schmitt & Wu 2021,
ISPRS Ann. V-2-2021, table 2). Every other real-SAR option investigated
for this project was hosted behind a login wall (Kaggle, IEEE DataPort),
hosted on a domain unreachable from network-restricted environments
(HuggingFace, Zenodo, Google Drive, AWS/Azure buckets), or was PyTorch-only
self-supervised weights with no per-patch classification labels at all
(SSL4EO-S12, SoftCon).

CLASS MAPPING (scientifically defensible subset only)
-------------------------------------------------------
The simplified-IGBP scheme has 10 classes. Only 4 of them correspond
cleanly to one of our 7 project classes:

    IGBP-simple class          -> our class      Justification
    ------------------------------------------------------------------
    1  Forest                  -> Forest          direct match
    9  Barren                  -> Desert          barren/sparse-veg land
    10 Water Bodies             -> Sea/Lake        closest single-class fit
    7  Urban and built-up       -> Residential     closest single-class fit

The remaining 3 project classes are NOT obtainable from this (or, as far
as our research found, any other public) SAR/land-cover dataset, and this
script does NOT fabricate labels for them:

    Highway     - no global land-cover scheme (IGBP, CORINE, ESA WorldCover)
                  labels "highway" as a whole-patch class; roads are a
                  sub-pixel linear feature, essentially never the dominant
                  cover of a satellite patch.
    Industrial  - IGBP-simple only provides one merged "Urban and built-up"
                  class; splitting it into Residential vs. Industrial would
                  require additional data (e.g. zoning/building-use
                  registries) that no public SAR-labeled dataset provides.
    River       - IGBP-simple only provides one merged "Water Bodies" class;
                  splitting it into River vs. Sea/Lake would require
                  additional hydrography data not present in the labels.

This script prints an explicit availability report every time it runs so
this limitation is never silently hidden.

WHAT THIS SCRIPT DOES
-----------------------
1. Downloads (or reuses) the official single-label file from the SEN12MS
   GitHub toolbox (small, ~6MB, no login).
2. Picks ONE season (winter, the smallest SAR archive at 13.4GB, still
   containing thousands of patches per target class) and, from its labels,
   selects up to --max-per-class patches per available class, splitting by
   SCENE (not by individual patch) into train/val so spatially-adjacent
   patches never leak across the split.
3. Extracts *only* the selected members from the season's *_s1.tar.gz
   archive (does not fully unpack the archive).
4. Converts each 2-band (VV, VH) 16-bit SAR GeoTIFF into a 224x224x3 PNG
   using a fixed, documented pseudo-RGB composite (R=VV, G=VH, B=VV-VH),
   so it drops straight into the existing preprocessing/training pipeline.
5. Writes the result into data/train/<Class>/ and data/val/<Class>/.

NETWORK NOTE
-------------
Step 1 (labels) needs only raw.githubusercontent.com, which is reachable
from virtually any environment. Step 3 needs the ~13.4GB SEN12MS archive
itself; TUM's dataserv.ub.tum.de host is blocked by some restrictive
network policies (it was blocked in the sandbox this project was built
in). If --archive-path is not supplied, this script attempts a direct
HTTP download; if that fails, fetch the archive through any browser with
real internet access (no login required) from:
    https://dataserv.ub.tum.de/s/m1474000
(file: ROIs2017_winter_s1.tar.gz) and re-run with --archive-path pointing
at the downloaded file.

Usage:
    python scripts/download_dataset.py --archive-path /path/to/ROIs2017_winter_s1.tar.gz
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

SEASON = "ROIs2017_winter"
LABELS_URL = (
    "https://raw.githubusercontent.com/schmitt-muc/SEN12MS/master/"
    "labels/single_label_IGBPsimple_ClsNum.txt"
)
# Best-effort direct-download URL for the season archive (Nextcloud public
# share convention). May not work from every network; see NETWORK NOTE above.
ARCHIVE_DOWNLOAD_URL = (
    f"https://dataserv.ub.tum.de/s/m1474000/download?files={SEASON}_s1.tar.gz"
)

# IGBP-simple class number -> our project class name.
IGBP_TO_OUR_CLASS = {
    1: "Forest",
    9: "Desert",
    10: "Sea/Lake",
    7: "Residential",
}
IGBP_NAME = {1: "Forest", 9: "Barren", 10: "Water Bodies", 7: "Urban and built-up"}

UNAVAILABLE_CLASSES = {
    "Highway": (
        "No global land-cover scheme (IGBP, CORINE, ESA WorldCover, ...) "
        "labels 'highway' as a whole-patch class -- roads are a sub-pixel "
        "linear feature, not a dominant land-cover class."
    ),
    "Industrial": (
        "SEN12MS/IGBP only provides one merged 'Urban and built-up' class; "
        "cannot be reliably split into Residential vs. Industrial without "
        "additional (unavailable) zoning/building-use data."
    ),
    "River": (
        "SEN12MS/IGBP only provides one merged 'Water Bodies' class; cannot "
        "be reliably split into River vs. Sea/Lake without additional "
        "(unavailable) hydrography data."
    ),
}

FOLDER_NAME_FOR_CLASS = {cls: cls.replace("/", "_") for cls in config.CLASS_NAMES}

MAX_PER_CLASS = 300
TRAIN_FRACTION = 0.8
SEED = 42

PATCH_RE = re.compile(rf"^{SEASON}_s2_(\d+)_p(\d+)\.tif: (\d+)$")


def ensure_labels_file(labels_path: Path) -> Path:
    if labels_path.exists():
        print(f"[download_dataset] Using cached labels file: {labels_path}")
        return labels_path
    print(f"[download_dataset] Downloading SEN12MS labels from {LABELS_URL}")
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(LABELS_URL, labels_path)
    return labels_path


def load_scene_patch_map(labels_path: Path):
    """Returns {igbp_class: {scene_id: [patch_id, ...]}} restricted to SEASON
    and to classes we can map to one of our 7 project classes."""
    scene_patch_map = defaultdict(lambda: defaultdict(list))
    with open(labels_path) as f:
        for line in f:
            m = PATCH_RE.match(line.strip())
            if not m:
                continue
            scene, patch, cls = m.group(1), m.group(2), int(m.group(3))
            if cls not in IGBP_TO_OUR_CLASS:
                continue
            scene_patch_map[cls][scene].append(patch)
    return scene_patch_map


def select_patches(scene_patch_map, max_per_class: int, train_fraction: float, seed: int):
    """Scene-disjoint selection: every scene is assigned to train OR val (never
    both) so spatially-adjacent patches never leak across the split. Returns
    dict: our_class -> {"train": [(scene, patch), ...], "val": [...]}."""
    rng = random.Random(seed)

    all_scenes = sorted({s for m in scene_patch_map.values() for s in m})
    rng.shuffle(all_scenes)
    n_train_scenes = max(1, int(len(all_scenes) * train_fraction))
    train_scenes = set(all_scenes[:n_train_scenes])
    val_scenes = set(all_scenes[n_train_scenes:])

    selection = {}
    for igbp_cls, our_cls in IGBP_TO_OUR_CLASS.items():
        scenes = scene_patch_map.get(igbp_cls, {})
        train_pairs = [(s, p) for s, plist in scenes.items() if s in train_scenes for p in plist]
        val_pairs = [(s, p) for s, plist in scenes.items() if s in val_scenes for p in plist]
        rng.shuffle(train_pairs)
        rng.shuffle(val_pairs)

        n_train_target = int(max_per_class * train_fraction)
        n_val_target = max_per_class - n_train_target
        selection[our_cls] = {
            "train": train_pairs[:n_train_target],
            "val": val_pairs[:n_val_target],
        }
    return selection


def download_archive(url: str, dest: Path) -> bool:
    print(f"[download_dataset] Attempting direct download from {url}")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[download_dataset] Direct download failed ({exc}).")
        print(
            "[download_dataset] This host is blocked from some restrictive "
            "network environments. Fetch it via a browser with real internet "
            f"access from https://dataserv.ub.tum.de/s/m1474000 "
            f"(file: {SEASON}_s1.tar.gz) and re-run with --archive-path."
        )
        return False


def sar_to_pseudo_rgb(arr: np.ndarray) -> np.ndarray:
    """arr: (2, H, W) float array of Sentinel-1 sigma-nought dB values
    (VV, VH). Returns a (H, W, 3) uint8 pseudo-RGB composite:
        R = VV, G = VH, B = VV - VH (a standard SAR dual-pol visualization
    that highlights the VV/VH contrast used to distinguish smooth water,
    rough vegetation, and man-made double-bounce returns)."""
    vv, vh = arr[0].astype(np.float32), arr[1].astype(np.float32)

    def norm(band, lo=-25.0, hi=5.0):
        band = np.clip(band, lo, hi)
        return ((band - lo) / (hi - lo) * 255.0).astype(np.uint8)

    r = norm(vv)
    g = norm(vh)
    b = norm(vv - vh, lo=-10.0, hi=15.0)
    return np.stack([r, g, b], axis=-1)


def extract_and_convert(archive_path: Path, selection: dict, out_root: Path):
    import tifffile
    from PIL import Image

    wanted = {}  # member_name -> (our_class, split)
    for our_cls, splits in selection.items():
        for split, pairs in splits.items():
            for scene, patch in pairs:
                member = f"{SEASON}/s1_{scene}/{SEASON}_s1_{scene}_p{patch}.tif"
                wanted[member] = (our_cls, split)

    for our_cls in selection:
        for split in ("train", "val"):
            out_dir = out_root / split / FOLDER_NAME_FOR_CLASS[our_cls]
            out_dir.mkdir(parents=True, exist_ok=True)

    found = defaultdict(lambda: defaultdict(int))
    print(f"[download_dataset] Scanning {archive_path.name} for {len(wanted)} selected patches...")
    with tarfile.open(archive_path, mode="r:gz") as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            our_cls, split = wanted[member.name]
            fileobj = tar.extractfile(member)
            if fileobj is None:
                continue
            try:
                arr = tifffile.imread(fileobj)  # shape (2, H, W) or (H, W, 2)
                if arr.shape[0] != 2 and arr.shape[-1] == 2:
                    arr = np.moveaxis(arr, -1, 0)
                rgb = sar_to_pseudo_rgb(arr)
                img = Image.fromarray(rgb, mode="RGB").resize(
                    config.IMAGE_SIZE, Image.BILINEAR
                )
                out_name = Path(member.name).stem + ".png"
                out_path = out_root / split / FOLDER_NAME_FOR_CLASS[our_cls] / out_name
                img.save(out_path)
                found[our_cls][split] += 1
            except Exception as exc:  # noqa: BLE001
                print(f"[download_dataset] WARNING: failed to convert {member.name}: {exc}")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive-path", type=str, default=None,
                         help=f"Path to a pre-downloaded {SEASON}_s1.tar.gz. If omitted, "
                              "a direct download is attempted.")
    parser.add_argument("--labels-path", type=str,
                         default=str(Path(__file__).resolve().parent / "sen12ms_labels" / "single_label_IGBPsimple_ClsNum.txt"))
    parser.add_argument("--max-per-class", type=int, default=MAX_PER_CLASS)
    parser.add_argument("--train-fraction", type=float, default=TRAIN_FRACTION)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--keep-existing", action="store_true",
                         help="Do not wipe existing images for the 4 available classes before writing new ones.")
    args = parser.parse_args()

    labels_path = ensure_labels_file(Path(args.labels_path))
    scene_patch_map = load_scene_patch_map(labels_path)

    print(f"\n[download_dataset] Patch availability in {SEASON} (before capping):")
    for igbp_cls, our_cls in IGBP_TO_OUR_CLASS.items():
        scenes = scene_patch_map.get(igbp_cls, {})
        total = sum(len(v) for v in scenes.values())
        print(f"    {our_cls:12s} <- IGBP '{IGBP_NAME[igbp_cls]}': {total} patches across {len(scenes)} scenes")

    selection = select_patches(scene_patch_map, args.max_per_class, args.train_fraction, args.seed)

    if args.archive_path:
        archive_path = Path(args.archive_path)
        if not archive_path.is_file():
            print(f"[download_dataset] ERROR: --archive-path {archive_path} does not exist.")
            sys.exit(1)
    else:
        archive_path = Path(config.DATA_DIR) / f"{SEASON}_s1.tar.gz"
        if not archive_path.is_file():
            ok = download_archive(ARCHIVE_DOWNLOAD_URL, archive_path)
            if not ok:
                sys.exit(1)

    if not args.keep_existing:
        import shutil
        for our_cls in selection:
            for split in ("train", "val"):
                d = Path(config.DATA_DIR) / split / FOLDER_NAME_FOR_CLASS[our_cls]
                if d.is_dir():
                    shutil.rmtree(d)

    found = extract_and_convert(archive_path, selection, Path(config.DATA_DIR))

    report = {
        "source_dataset": "SEN12MS (Schmitt, Hughes & Zhu, TU Munich, CC-BY 4.0)",
        "season_used": SEASON,
        "available_classes": {},
        "unavailable_classes": UNAVAILABLE_CLASSES,
    }
    print("\n[download_dataset] ===== FINAL REPORT =====")
    print(f"Source dataset : SEN12MS ({SEASON} season, real Sentinel-1 SAR, CC-BY 4.0)")
    print("Classes AVAILABLE (real SAR data, scientifically-mapped labels):")
    for our_cls in IGBP_TO_OUR_CLASS.values():
        n_train = found[our_cls]["train"]
        n_val = found[our_cls]["val"]
        print(f"    {our_cls:12s}: {n_train} train + {n_val} val = {n_train + n_val} images")
        report["available_classes"][our_cls] = {"train": n_train, "val": n_val}
    print("Classes UNAVAILABLE (no fabricated data written):")
    for cls, reason in UNAVAILABLE_CLASSES.items():
        print(f"    {cls:12s}: {reason}")

    report_path = Path(config.MODELS_DIR) / "dataset_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[download_dataset] Report saved to {report_path}")


if __name__ == "__main__":
    main()
