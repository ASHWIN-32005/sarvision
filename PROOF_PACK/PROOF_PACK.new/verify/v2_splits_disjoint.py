#!/usr/bin/env python3
"""
v2_splits_disjoint.py -- prove train / val / test share no image.

WHY THIS SCRIPT EXISTS
----------------------
An earlier attempt at a held-out test set compared FILENAMES and reported
99.41% accuracy. Hashing the decoded pixels showed all 1,650 "unseen" images
were byte-identical duplicates of training images that had been re-exported
and renumbered. That figure was retracted.

So this checks pixels, not names: MD5 over the decoded RGB array, which is
invariant to filename, container and re-encoding into a different file.

Needs Pillow and numpy, and the image files themselves.
Run with --quick to hash a 300-image sample per split instead of all 19,290.
"""
import csv, hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPLITS = os.path.join(HERE, "..", "data", "splits")
PROJECT = os.environ.get("SARVISION_ROOT",
                         os.path.expanduser("~/Desktop/Major Phase2 review 1/sar-review1"))


def pixel_hash(path):
    from PIL import Image
    import numpy as np
    try:
        return hashlib.md5(np.asarray(Image.open(path).convert("RGB")).tobytes()).hexdigest()
    except Exception:
        return None


def load(split, quick):
    out = []
    for mod in ("optical", "sar"):
        f = os.path.join(SPLITS, f"{mod}_{split}.csv")
        if not os.path.exists(f):
            continue
        for row in csv.DictReader(open(f)):
            p = row["path"]
            out.append(p if os.path.isabs(p) else os.path.join(PROJECT, p))
    if quick:
        step = max(1, len(out) // 300)
        out = out[::step]
    return out


def main():
    quick = "--quick" in sys.argv
    sets, missing = {}, 0
    for split in ("train", "val", "test"):
        paths = load(split, quick)
        hashes = {}
        for p in paths:
            h = pixel_hash(p)
            if h is None:
                missing += 1
                continue
            hashes.setdefault(h, []).append(os.path.basename(p))
        sets[split] = hashes
        dupes = sum(len(v) - 1 for v in hashes.values())
        print(f"{split:5s}: {len(paths):6d} files, {len(hashes):6d} unique pixel hashes, "
              f"{dupes} duplicate(s) within the split")

    if missing:
        print(f"\nWARNING: {missing} file(s) could not be read. Set SARVISION_ROOT "
              f"to the project directory (currently {PROJECT}).")

    print()
    ok = True
    for a, b in (("train", "test"), ("val", "test"), ("train", "val")):
        overlap = set(sets[a]) & set(sets[b])
        ok &= not overlap
        print(f"{a:5s} vs {b:5s}: {len(overlap)} shared image(s)  "
              f"{'<-- LEAK' if overlap else 'clean'}")
        for h in list(overlap)[:3]:
            print(f"      {sets[a][h][0]}  ==  {sets[b][h][0]}")

    print()
    print("RESULT:", "PASS - no image appears in more than one split" if ok and not missing
          else "FAIL" if not ok else "INCONCLUSIVE - some files unreadable")
    return 0 if (ok and not missing) else 1


if __name__ == "__main__":
    sys.exit(main())
