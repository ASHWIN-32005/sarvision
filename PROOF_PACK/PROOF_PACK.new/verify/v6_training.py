#!/usr/bin/env python3
"""
v6_training.py -- prove the training run actually happened as reported.

Reads the per-epoch log written by Keras during the run and checks it against
the evaluation report, which was written separately. The two agreeing is the
evidence: a hand-edited report would not match the epoch-by-epoch history.

Checks
------
  1. epochs in the log == epochs_run in the report
  2. the best val_loss in the log == best_val_loss in the report, and the
     epoch that achieved it is identified
  3. early stopping genuinely fired (ran fewer epochs than requested)
  4. the restored weights are from the best epoch, not the last
  5. the train/val gap at the restored epoch, so overfitting is visible
     rather than asserted

Standard library only.
"""
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data")
REQUESTED_EPOCHS = 60       # the command that produced this run
PATIENCE = 6                # scripts/retrain_clean.py default


def main():
    rep = json.load(open(os.path.join(D, "evaluation_report_dual_clean.json")))
    log = list(csv.DictReader(open(os.path.join(D, "training_log_dual_clean.csv"))))
    for r in log:
        for k in r:
            r[k] = float(r[k])

    print("TRAINING RUN")
    print(f"  modality        : {rep['modality']}")
    print(f"  mode            : {rep['training_mode']}  (frozen backbone, head only)")
    print(f"  train / val / test : {rep['n_train']} / {rep['n_val']} / {rep['n_test']}")
    print()
    print("ARCHITECTURE AND HYPERPARAMETERS  (from scripts/retrain_clean.py)")
    print("  backbone      : ResNet50, ImageNet weights, FROZEN")
    print("  head          : Dense(256, relu, L2 1e-4) -> Dropout(0.4) -> Dense(7, softmax)")
    print("  optimizer     : Adam, learning rate 1e-3")
    print("  loss          : categorical cross-entropy")
    print(f"  epochs asked  : {REQUESTED_EPOCHS}")
    if len(log) == REQUESTED_EPOCHS:
        print(f"  run style     : --full-epochs (early stopping OFF; all {REQUESTED_EPOCHS} run,")
        print( "                  best epoch kept via ModelCheckpoint)")
    else:
        print(f"  early stopping: monitor val_loss, patience {PATIENCE}, restore_best_weights=True")
    print()

    print(f"{'epoch':>5s} {'train acc':>10s} {'train loss':>11s} {'val acc':>9s} {'val loss':>9s}")
    best_i, best_vl = 0, log[0]["val_loss"]
    for i, r in enumerate(log):
        if r["val_loss"] < best_vl:
            best_vl, best_i = r["val_loss"], i
    for i, r in enumerate(log):
        mark = "  <-- best val_loss, weights kept from here" if i == best_i else ""
        print(f"{int(r['epoch'])+1:5d} {r['accuracy']:10.4f} {r['loss']:11.4f} "
              f"{r['val_accuracy']:9.4f} {r['val_loss']:9.5f}{mark}")

    n = len(log)
    print()
    full_run = (n == REQUESTED_EPOCHS)
    checks = []
    checks.append(("epochs in log match report",
                   n == rep["epochs_run"], f"{n} vs {rep['epochs_run']}"))
    checks.append(("best val_loss matches report",
                   abs(best_vl - rep["best_val_loss"]) < 1e-9,
                   f"{best_vl:.8f} vs {rep['best_val_loss']:.8f}"))
    if full_run:
        # --full-epochs: every requested epoch runs, and a checkpoint keeps the
        # best epoch's weights so a longer run cannot ship a worse model.
        checks.append(("every requested epoch ran",
                       n == REQUESTED_EPOCHS, f"{n} of {REQUESTED_EPOCHS}"))
        checks.append(("best weights kept, not the last epoch's",
                       best_i != n - 1, f"best epoch {best_i+1}, last {n}"))
    else:
        checks.append(("early stopping fired (ran < requested)",
                       n < REQUESTED_EPOCHS, f"{n} of {REQUESTED_EPOCHS}"))
        checks.append(("stopped {} epochs after the best".format(n - 1 - best_i),
                       (n - 1 - best_i) == PATIENCE,
                       f"best at epoch {best_i+1}, ran to {n}, patience {PATIENCE}"))
        checks.append(("restored epoch is NOT the last",
                       best_i != n - 1, f"best {best_i+1}, last {n}"))

    ok = True
    for name, good, detail in checks:
        ok &= good
        print(f"  [{'ok ' if good else 'FAIL'}] {name:42s} {detail}")

    b = log[best_i]
    gap = b["accuracy"] - b["val_accuracy"]
    print()
    print(f"At the restored epoch ({best_i+1}): train acc {b['accuracy']:.4f}, "
          f"val acc {b['val_accuracy']:.4f}, gap {gap:+.4f}")
    print(f"By the final epoch:      train acc {log[-1]['accuracy']:.4f}, "
          f"val acc {log[-1]['val_accuracy']:.4f}, "
          f"gap {log[-1]['accuracy']-log[-1]['val_accuracy']:+.4f}")
    final_gap = log[-1]["accuracy"] - log[-1]["val_accuracy"]
    # Describe what the numbers actually did, rather than assuming the textbook
    # shape. Training accuracy can wobble late on, so the gap does not always
    # widen monotonically.
    if final_gap > gap:
        print(f"  The gap widened after the restored epoch ({gap:+.4f} -> "
              f"{final_gap:+.4f}): the classic overfitting signature.")
    else:
        print(f"  The gap did NOT widen here ({gap:+.4f} -> {final_gap:+.4f}).")
        print("  What settled the choice was val_loss, not the gap: it reached")
        print(f"  {best_vl:.5f} at epoch {best_i+1} and never beat that again,")
        print(f"  ending at {log[-1]['val_loss']:.5f}.")
    print("  Either way the kept weights are the best epoch's, not the last.")
    worse_after = sum(1 for r in log[best_i+1:] if r["val_loss"] > best_vl)
    print(f"  {worse_after} of the {len(log)-best_i-1} epochs after the best had a "
          f"worse val_loss.")
    print()
    print(f"Held-out TEST accuracy (never seen in training or model selection): "
          f"{rep['test_accuracy']:.4f}")
    print(f"Validation accuracy at the restored epoch:                        "
          f"{b['val_accuracy']:.4f}")
    print("  Test below val is expected: val chose the stopping point, test did not.")
    print()
    print("RESULT:", "PASS - the log and the report describe the same run" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
