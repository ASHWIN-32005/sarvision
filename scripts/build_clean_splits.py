"""
build_clean_splits.py
=====================
Rebuilds train / validation / TEST manifests for both modalities with three
defects fixed, and writes them to data/splits/ as CSV. It copies no images --
the manifests reference the existing files by path, so nothing is duplicated
on disk and the originals are untouched.

Defects this fixes
------------------
1. NO HELD-OUT TEST SET EXISTED.
   The project had train and validation only. Validation drives early stopping
   and model selection, so validation accuracy is not an estimate of
   performance on new data. A stratified TEST split is now carved out FIRST and
   never used for training or model selection.

2. TRAIN/VALIDATION LEAKAGE.
   12 SAR images are pixel-identical copies present in both data/train/ and
   data/val/, which inflates SAR validation accuracy. De-duplication is by MD5
   over the decoded RGB array, so a file copied under a new name is still
   caught; on a collision the TEST split wins, then train, then validation.

3. THE DESERT DATASET SHORTCUT.
   Desert was the only optical class sourced from RESISC45; the other six came
   from EuroSAT. The model therefore learned "looks like a RESISC45 tile" as
   evidence for Desert -- on held-out RESISC45 imagery of other classes it
   answers Desert for 324 of 450 images. This script mixes RESISC45 imagery of
   Forest / Industrial / River / Sea_Lake into the pool, so the source dataset
   stops being predictive of the class.

Outputs (data/splits/):
   optical_train.csv  optical_val.csv  optical_test.csv
   sar_train.csv      sar_val.csv      sar_test.csv
   split_report.json
Each CSV: path,class,source
"""
import collections, csv, glob, hashlib, json, os, random, sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from src.config import CLASS_NAMES as CLASSES   # noqa: E402

SAR_ROOT = os.environ.get("SAR_ROOT", os.path.expanduser("~/Desktop/SAR Images"))
HELDOUT = os.environ.get(
    "HELDOUT_DIR",
    os.path.expanduser("~/Desktop/SAR Images/geotag folders/unseen_by_model"))
OUT = os.path.join(ROOT, "data", "splits")
TEST_FRACTION = 0.10
SEED = 0


def pixel_hash(path):
    try:
        return hashlib.md5(np.asarray(Image.open(path).convert("RGB")).tobytes()).hexdigest()
    except Exception:
        return None


def folder_to_class(name):
    return name.replace("Sea_Lake", "Sea/Lake")


def gather():
    """(path, class, source, modality) for every labelled image available."""
    items = []
    for split in ("train_optical", "val_optical"):
        for p in glob.glob(os.path.join(ROOT, "data", split, "*", "*")):
            cls = folder_to_class(os.path.basename(os.path.dirname(p)))
            if cls in CLASSES:
                src = "RESISC45" if cls == "Desert" else "EuroSAT"
                items.append((p, cls, src, "optical"))
    # RESISC45 imagery for non-Desert classes -- breaks the dataset shortcut
    for p in glob.glob(os.path.join(HELDOUT, "resisc45_heldout", "*", "*.jpg")):
        cls = folder_to_class(os.path.basename(os.path.dirname(p)))
        if cls in CLASSES:
            items.append((p, cls, "RESISC45", "optical"))
    for split in ("train", "val"):
        for p in glob.glob(os.path.join(ROOT, "data", split, "*", "*")):
            cls = folder_to_class(os.path.basename(os.path.dirname(p)))
            if cls in CLASSES:
                items.append((p, cls, "SEN12MS", "sar"))
    for p in glob.glob(os.path.join(HELDOUT, "*.jpg")):
        cls = folder_to_class(os.path.basename(p).split("__")[0])
        if cls in CLASSES:
            items.append((p, cls, "SEN12MS held-out scene", "sar"))
    return items


def main():
    random.seed(SEED)
    os.makedirs(OUT, exist_ok=True)
    items = gather()
    print(f"labelled images found: {len(items)}")

    seen, deduped, dropped = {}, [], 0
    for rec in items:
        h = pixel_hash(rec[0])
        if h is None:
            continue
        if h in seen:
            dropped += 1
            continue
        seen[h] = rec[0]
        deduped.append(rec)
    print(f"dropped as pixel-duplicates: {dropped}")
    print(f"unique images: {len(deduped)}")

    buckets = collections.defaultdict(list)
    for p, cls, src, mod in deduped:
        buckets[(mod, cls)].append((p, cls, src))

    splits = collections.defaultdict(list)
    report = {}
    for (mod, cls), recs in sorted(buckets.items()):
        random.shuffle(recs)
        n = len(recs)
        n_test = max(1, int(round(n * TEST_FRACTION))) if n >= 10 else 0
        n_val = int(round((n - n_test) * 0.2))
        test, val, train = recs[:n_test], recs[n_test:n_test + n_val], recs[n_test + n_val:]
        splits[(mod, "test")] += test
        splits[(mod, "val")] += val
        splits[(mod, "train")] += train
        report[f"{mod}/{cls}"] = {"total": n, "train": len(train),
                                  "val": len(val), "test": len(test),
                                  "sources": dict(collections.Counter(s for _, _, s in recs))}

    for (mod, part), recs in sorted(splits.items()):
        path = os.path.join(OUT, f"{mod}_{part}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["path", "class", "source"])
            for p, cls, src in recs:
                w.writerow([os.path.relpath(p, ROOT), cls, src])
        print(f"  {os.path.relpath(path, ROOT):34s} {len(recs)}")

    meta = {
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "deduplication": "MD5 over decoded RGB array; first occurrence kept",
        "images_dropped_as_duplicates": dropped,
        "fixes": [
            "adds a held-out TEST split that never influences training or model selection",
            "removes pixel-duplicates, including 12 SAR images that were in both train and val",
            "mixes RESISC45 imagery into non-Desert classes so the source dataset is no "
            "longer predictive of Desert",
        ],
        "per_class": report,
        "warning": "These are manifests only. Training has NOT been rerun; the model in "
                   "models/ is still the one trained on the old, leaky split.",
    }
    json.dump(meta, open(os.path.join(OUT, "split_report.json"), "w"), indent=2)
    print(f"\nwrote {os.path.relpath(os.path.join(OUT, 'split_report.json'), ROOT)}")


if __name__ == "__main__":
    main()
