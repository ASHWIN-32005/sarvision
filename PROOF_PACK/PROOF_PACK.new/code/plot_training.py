#!/usr/bin/env python3
"""
plot_training.py -- turn the training log into a figure for a report or viva.

A CSV is evidence; a curve is what a reader actually looks at. This draws
accuracy and loss against epoch, marks the epoch whose weights were kept, and
annotates where the learning rate was reduced.

    python scripts/plot_training.py
    -> models/training_curve_dual_clean.png
"""
import csv, json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "models", "training_log_dual_clean.csv")
REPORT = os.path.join(ROOT, "models", "evaluation_report_dual_clean.json")
OUT = os.path.join(ROOT, "models", "training_curve_dual_clean.png")


def main():
    rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(LOG))]
    rep = json.load(open(REPORT))
    ep = [int(r["epoch"]) + 1 for r in rows]
    best = min(range(len(rows)), key=lambda i: rows[i]["val_loss"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle(
        f"SARVision — ResNet50 land-cover classifier, {len(rows)} epochs "
        f"(test accuracy {rep['test_accuracy']*100:.2f}%)",
        fontsize=13, fontweight="bold")

    ax1.plot(ep, [r["accuracy"] for r in rows], label="training", lw=2, color="#1d4ed8")
    ax1.plot(ep, [r["val_accuracy"] for r in rows], label="validation", lw=2, color="#0e7490")
    ax1.axvline(best + 1, color="#b91c1c", ls="--", lw=1.4)
    ax1.annotate(f"weights kept: epoch {best+1}",
                 xy=(best + 1, rows[best]["val_accuracy"]),
                 xytext=(best + 1 - 26, 0.925), color="#b91c1c", fontsize=9,
                 ha="left",
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1,
                                 connectionstyle="arc3,rad=-0.15"))
    ax1.axhline(rep["test_accuracy"], color="#64748b", ls=":", lw=1.3)
    # Sit the label under the line and clear of the validation curve, which
    # runs along almost the same value.
    ax1.text(len(rows) * 0.52, rep["test_accuracy"] - 0.013,
             f"held-out test {rep['test_accuracy']*100:.2f}%",
             fontsize=9, color="#334155",
             bbox=dict(fc="white", ec="#cbd5e1", lw=0.6, pad=2.2))
    ax1.set_xlabel("epoch"); ax1.set_ylabel("accuracy")
    ax1.set_title("Accuracy", fontsize=11); ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(alpha=0.25); ax1.set_ylim(0.88, 1.005)

    ax2.plot(ep, [r["loss"] for r in rows], label="training", lw=2, color="#1d4ed8")
    ax2.plot(ep, [r["val_loss"] for r in rows], label="validation", lw=2, color="#0e7490")
    ax2.axvline(best + 1, color="#b91c1c", ls="--", lw=1.4)
    ax2.plot([best + 1], [rows[best]["val_loss"]], "o", color="#b91c1c", ms=7)
    ax2.annotate(f"best val_loss {rows[best]['val_loss']:.5f}",
                 xy=(best + 1, rows[best]["val_loss"]),
                 xytext=(best + 1 - 34, rows[best]["val_loss"] + 0.085), fontsize=9,
                 color="#b91c1c",
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.1))
    if "learning_rate" in rows[0]:
        drops = [i for i in range(1, len(rows))
                 if rows[i]["learning_rate"] < rows[i - 1]["learning_rate"] * 0.9]
        for i, d in enumerate(drops):
            ax2.axvline(d + 1, color="#f59e0b", lw=1, alpha=0.65,
                        label="learning rate halved" if i == 0 else None)
    ax2.set_xlabel("epoch"); ax2.set_ylabel("loss")
    ax2.set_title("Loss", fontsize=11); ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(alpha=0.25)

    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.savefig(OUT, dpi=170)
    print(f"wrote {os.path.relpath(OUT, ROOT)}")
    print(f"  {len(rows)} epochs, best epoch {best+1}, "
          f"test accuracy {rep['test_accuracy']*100:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
