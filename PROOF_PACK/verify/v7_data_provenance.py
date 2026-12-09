#!/usr/bin/env python3
"""
v7_data_provenance.py -- where every training image came from, and the
source-dataset confound this exposes.

Reads the split CSVs, which record a `source` column per image, and reports
the class x source matrix. This is the check that makes a dataset shortcut
visible instead of leaving it to be discovered by an examiner.

Standard library only.
"""
import csv, collections, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, "..", "data", "splits")


def load(split):
    rows = []
    for mod in ("optical", "sar"):
        p = os.path.join(S, f"{mod}_{split}.csv")
        if os.path.exists(p):
            rows += list(csv.DictReader(open(p)))
    return rows


def main():
    splits = {s: load(s) for s in ("train", "val", "test")}
    classes = sorted({r["class"] for r in splits["train"]})
    sources = sorted({r["source"] for rs in splits.values() for r in rs})

    print("IMAGES PER CLASS, PER SPLIT")
    print(f"{'class':14s}" + "".join(f"{s:>8s}" for s in splits) + f"{'total':>8s}")
    for c in classes:
        counts = [sum(1 for r in splits[s] if r["class"] == c) for s in splits]
        print(f"{c:14s}" + "".join(f"{n:8d}" for n in counts) + f"{sum(counts):8d}")
    print(f"{'ALL':14s}" + "".join(f"{len(splits[s]):8d}" for s in splits)
          + f"{sum(len(v) for v in splits.values()):8d}")

    print()
    print("SOURCE DATASET x CLASS  (training split)")
    print(f"{'class':14s}" + "".join(f"{s[:14]:>16s}" for s in sources))
    confounded = []
    for c in classes:
        row = []
        for s in sources:
            row.append(sum(1 for r in splits["train"]
                           if r["class"] == c and r["source"] == s))
        print(f"{c:14s}" + "".join(f"{n:16d}" for n in row))
        total = sum(row)
        if total:
            top = max(row) / total
            present = [sources[i] for i, n in enumerate(row) if n]
            if "EuroSAT" not in present:
                confounded.append((c, present, top))

    print()
    print("SOURCE CONFOUND -- READ THIS")
    if confounded:
        for c, present, top in confounded:
            print(f"  '{c}' contains NO EuroSAT images at all. Its sources are: "
                  f"{', '.join(present)}.")
        print()
        print("  Every other class is predominantly EuroSAT. That means a model")
        print("  could separate these classes partly by SOURCE-DATASET artefacts")
        print("  -- sensor, resolution, compression, colour processing -- rather")
        print("  than by land cover.")
        print()
        print("  This is NOT fixed by the split rebuild. The split rebuild made")
        print("  train/val/test pixel-disjoint and created a real test set; it")
        print("  could not remove this confound, because EuroSAT has no Desert")
        print("  class to draw from.")
        print()
        print("  Consequence: treat the per-class score for any class listed")
        print("  above as an UPPER BOUND. A near-perfect score there is weak")
        print("  evidence of land-cover understanding.")
    else:
        print("  No class is missing the dominant source dataset.")

    print()
    print("RESULT: reported, not asserted -- the matrix above is computed from")
    print("        the split CSVs' own source column.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
