#!/usr/bin/env python3
"""
epoch_table.py -- the training log as a readable table, not a CSV.

Writes models/training_epochs_dual_clean.md (opens in any editor, pastes into
a report) and prints the same thing to the terminal.
"""
import csv, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "models", "training_log_dual_clean.csv")
REP = os.path.join(ROOT, "models", "evaluation_report_dual_clean.json")
OUT = os.path.join(ROOT, "models", "training_epochs_dual_clean.md")


def main():
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(LOG))]
    rep = json.load(open(REP))
    best = min(range(len(rows)), key=lambda i: rows[i]["val_loss"])

    L = []
    L.append("# Training run — epoch by epoch\n")
    L.append(f"**{len(rows)} of {len(rows)} epochs completed.** "
             f"Weights kept from epoch **{best+1}** (lowest validation loss).\n")
    L.append("| setting | value |")
    L.append("|---|---|")
    L.append(f"| epochs run | **{len(rows)} / {len(rows)}** |")
    L.append(f"| best epoch | **{best+1}** |")
    L.append(f"| best validation loss | {rows[best]['val_loss']:.5f} |")
    L.append("| backbone | ResNet50, ImageNet weights, frozen |")
    L.append("| head | Dense(256, relu, L2 1e-4) -> Dropout(0.4) -> Dense(7, softmax) |")
    L.append("| optimizer | Adam, lr 1e-3, halved on plateau (factor 0.5, patience 4) |")
    L.append(f"| training images | {rep['n_train']} |")
    L.append(f"| validation images | {rep['n_val']} |")
    L.append(f"| test images (held out) | {rep['n_test']} |")
    L.append(f"| **test accuracy** | **{rep['test_accuracy']*100:.2f}%** |")
    L.append(f"| **test macro-F1** | **{rep['macro_f1']*100:.2f}%** |")
    L.append("")
    L.append("| epoch | train acc | train loss | val acc | val loss | |")
    L.append("|---:|---:|---:|---:|---:|---|")
    for i, r in enumerate(rows):
        mark = " **best** " if i == best else ""
        L.append(f"| {i+1} | {r['accuracy']:.4f} | {r['loss']:.4f} | "
                 f"{r['val_accuracy']:.4f} | {r['val_loss']:.5f} |{mark}|")
    L.append("")
    L.append(f"Figure: `models/training_curve_dual_clean.png`")
    L.append(f"Raw log: `models/training_log_dual_clean.csv`")

    text = "\n".join(L)
    open(OUT, "w").write(text + "\n")
    print(text)
    print(f"\n-> wrote {os.path.relpath(OUT, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
