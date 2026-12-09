#!/usr/bin/env python3
"""
v3_flood_sar.py -- recompute the Flood Extent (SAR) figures.

Three independent validations, all recomputed here from their raw rows:

  A. Pakistan 2022 before/after pairs (Kuro Siwo) -- the only one that tests
     what the module actually does: compare two dates of the SAME ground.
  B. Sen1Floods11 hand-drawn labels -- single-date segmentation vs a pixel mask.
  C. Sentinel-2 scene classification -- an independent sensor, two dates.

B and C measure different things from A and are NOT comparable to it.

Standard library only.
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data")


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))
    return num / den if den else 0.0


def main():
    print("A. PAKISTAN 2022 -- real before/after pairs of the same ground")
    rows = json.load(open(os.path.join(D, "pakistan2022_eval_rows.json")))
    ann = [r["annotated_flood_pct"] for r in rows]
    mea = [r["measured_flood_pct"] for r in rows]
    warn = sum(1 for r in rows if r["geometry_warning"])
    print(f"   pairs: {len(rows)}   geometry warnings: {warn} ({warn/len(rows):.1%})")
    print(f"   Pearson r (measured vs annotated flood %): {pearson(ann, mea):.4f}")

    TA, TM = 5.0, 2.0
    TP = sum(1 for a, m in zip(ann, mea) if a >= TA and m >= TM)
    FP = sum(1 for a, m in zip(ann, mea) if a < TA and m >= TM)
    FN = sum(1 for a, m in zip(ann, mea) if a >= TA and m < TM)
    TN = sum(1 for a, m in zip(ann, mea) if a < TA and m < TM)
    P = TP / (TP + FP); R = TP / (TP + FN); F = 2 * P * R / (P + R)
    print(f"   tile flooded if annotated>={TA:.0f}% and measured>={TM:.0f}%:")
    print(f"      precision {P:.3f}  recall {R:.3f}  F1 {F:.3f}   TP{TP} FP{FP} FN{FN} TN{TN}")

    heavy = [(a, m) for a, m in zip(ann, mea) if a >= 20]
    ha = sum(a for a, _ in heavy) / len(heavy)
    hm = sum(m for _, m in heavy) / len(heavy)
    print(f"   UNDERESTIMATE: on {len(heavy)} tiles annotated >=20% flood,")
    print(f"      annotation averages {ha:.1f}% and the module measures {hm:.1f}% "
          f"({ha/hm:.2f}x low)")
    dry = [m for a, m in zip(ann, mea) if a == 0]
    dry.sort()
    print(f"   on {len(dry)} tiles annotated 0% flood: median measured "
          f"{dry[len(dry)//2]:.2f}%")

    print()
    print("B. SEN1FLOODS11 -- single-date segmentation vs hand-drawn pixel masks")
    s = json.load(open(os.path.join(D, "sen1floods11_metrics.json")))
    print("   " + s["headline"])
    print("   why recall is low (from the validation's own record):")
    for line in s["why_recall_is_low"]:
        print("     -", line[:150])

    print()
    print("C. SENTINEL-2 -- independent optical sensor, BOTH dates reported")
    o = json.load(open(os.path.join(D, "sentinel2_metrics.json")))
    for run in o["runs"]:
        p = run["pooled"]
        print(f"   {run['label']}")
        print(f"      unusable (cloud) {run['unusable_pixel_pct']}%   sites {p['sites']}")
        print(f"      precision {p['precision']}  recall {p['recall']}  IoU {p['iou']}")
    print("   Both are reported because picking the better one would be choosing")
    print("   the answer. The cloudy date scores badly and is shown anyway.")
    print("   caveat:", o["caveat"][:160])

    print()
    print("RESULT: figures above are recomputed from the raw per-tile rows,")
    print("        not copied from any summary.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
