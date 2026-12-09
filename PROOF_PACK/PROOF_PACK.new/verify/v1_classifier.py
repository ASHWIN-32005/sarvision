#!/usr/bin/env python3
"""
v1_classifier.py -- recompute the classifier's headline numbers.

Reads ONLY the raw confusion matrix in the evaluation report and recomputes
accuracy and macro-F1 from it, ignoring the accuracy fields sitting beside it.
If the report had been edited by hand, these would disagree.

Standard library only. No TensorFlow, no model file, no GPU.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "..", "data", "evaluation_report_dual_clean.json")


def main() -> int:
    r = json.load(open(REPORT))
    cm = r["confusion_matrix"]
    classes = r["confusion_matrix_class_order"]
    n = len(classes)

    total = sum(sum(row) for row in cm)
    correct = sum(cm[i][i] for i in range(n))
    acc = correct / total

    f1s = []
    print(f"{'class':14s} {'n':>5s} {'precision':>10s} {'recall':>8s} {'F1':>8s}")
    for i, c in enumerate(classes):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(n)) - tp
        fn = sum(cm[i]) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        f1s.append(f1)
        print(f"{c:14s} {sum(cm[i]):5d} {p:10.4f} {rc:8.4f} {f1:8.4f}")
    macro = sum(f1s) / n

    print()
    print(f"test images in matrix : {total}   (report n_test {r['n_test']})")
    print(f"accuracy  recomputed  : {acc:.6f}   reported {r['test_accuracy']:.6f}")
    print(f"macro-F1  recomputed  : {macro:.6f}   reported {r['macro_f1']:.6f}")

    ok = (total == r["n_test"]
          and abs(acc - r["test_accuracy"]) < 1e-9
          and abs(macro - r["macro_f1"]) < 1e-9)
    print()
    print("RESULT:", "PASS - every reported figure recomputes exactly" if ok
          else "FAIL - the report does not match its own confusion matrix")
    print()
    print("Training mode:", r["training_mode"],
          "- the ResNet50 backbone was FROZEN; only the classifier head was")
    print("trained. This scores below a full fine-tune and that is stated in")
    print("the report's own 'note' field:")
    print(" ", r["note"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
