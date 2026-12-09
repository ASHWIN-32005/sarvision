#!/usr/bin/env python3
"""
v4_flood_photo.py -- recompute the photograph flood detector's figures.

Reads the per-image water percentages recorded when the detector was run over
120 real AIDER photographs (60 flooded, 60 not) and recomputes the decision
metrics from them, including the threshold sweep. The stored summary is then
checked against what was just recomputed.

Standard library only.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(HERE, "..", "data", "photo_detector_metrics.json")


def main():
    m = json.load(open(M))
    per = m["per_image"]
    flooded = [r["water_pct"] for r in per if r["label"] == 1]
    dry = [r["water_pct"] for r in per if r["label"] == 0]

    print(f"flooded photos     n={len(flooded):3d}  mean water {sum(flooded)/len(flooded):6.2f}% of frame")
    print(f"not-flooded photos n={len(dry):3d}  mean water {sum(dry)/len(dry):6.2f}% of frame")
    print()
    print(f"{'threshold':>9s} {'P':>7s} {'R':>7s} {'F1':>7s}   TP  FP  FN  TN")
    best = None
    for t in range(5, 75, 5):
        TP = sum(1 for v in flooded if v >= t)
        FP = sum(1 for v in dry if v >= t)
        FN = len(flooded) - TP
        TN = len(dry) - FP
        P = TP / (TP + FP) if TP + FP else 0.0
        R = TP / (TP + FN) if TP + FN else 0.0
        F = 2 * P * R / (P + R) if P + R else 0.0
        print(f"{t:8d}% {P:7.3f} {R:7.3f} {F:7.3f} {TP:4d}{FP:4d}{FN:4d}{TN:4d}")
        if best is None or F > best[3]:
            best = (t, P, R, F)
    t, P, R, F = best
    print()
    print(f"best: threshold {t}%  precision {P:.3f}  recall {R:.3f}  F1 {F:.3f}")
    ok = (t == m["best_threshold_pct"]
          and abs(P - m["precision"]) < 5e-4
          and abs(R - m["recall"]) < 5e-4
          and abs(F - m["f1"]) < 5e-4)
    print("stored summary matches recomputation:", ok)
    print()
    print("WHAT THIS NUMBER IS NOT")
    print("  It is a decision about the WHOLE PHOTOGRAPH, not pixel accuracy.")
    print("  No pixel masks exist for these images, so how closely the")
    print("  highlighted region matches the real water is NOT measured.")
    print("  The detector is a water segmenter, not a trained flood model.")
    print()
    print("RESULT:", "PASS" if ok else "FAIL - stored summary disagrees with the raw values")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
