#!/usr/bin/env python3
"""
v8_cross_source.py -- does the classifier generalise ACROSS sensors?

THE QUESTION
------------
Training data comes from several sources. EuroSAT and RESISC45 are optical;
SEN12MS is Sentinel-1 SAR. If the model learned land cover, holding out one
source of a class should hurt only mildly: it has the same class from other
sources to learn from. If it learned "optical forest" and "SAR forest" as
unrelated things, holding out a source should destroy that source entirely.

THE TEST
--------
For each (class, source) pair: drop every training image of that class from
that source, retrain the head, and measure recall on exactly those held-out
test images. The backbone is frozen, so this runs on cached features.

Needs the project (cached features + Keras). Run from inside it:

    cd "<project>/sar-review1"
    source venv/bin/activate
    python3 "<proof pack>/verify/v8_cross_source.py"
"""
import csv, os, sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
ROOT = os.environ.get("SARVISION_ROOT", os.getcwd())
sys.path.insert(0, ROOT)

PAIRS = [("Desert", "SEN12MS"), ("Forest", "SEN12MS"),
         ("Sea/Lake", "SEN12MS"), ("River", "SEN12MS")]
EPOCHS = 25


def main():
    import numpy as np
    try:
        from src.config import CLASS_NAMES as CLASSES
        import keras
    except Exception as exc:
        print("Run this from inside the project with its venv active. ", exc)
        return 2

    def rows(split):
        out = []
        for mod in ("optical", "sar"):
            f = os.path.join(ROOT, "data", "splits", f"{mod}_{split}.csv")
            if os.path.exists(f):
                out += list(csv.DictReader(open(f)))
        return out

    tr, te = rows("train"), rows("test")
    ftr = os.path.join(ROOT, "models", "_features_dual_train.npz")
    fte = os.path.join(ROOT, "models", "_features_dual_test.npz")
    if not (os.path.exists(ftr) and os.path.exists(fte)):
        print("Cached features missing. Run retrain_clean.py --mode head once first.")
        return 2
    Xtr = np.load(ftr)["x"].astype("float32")
    Xte = np.load(fte)["x"].astype("float32")

    idx = {c: i for i, c in enumerate(CLASSES)}
    ytr = np.array([idx[r["class"]] for r in tr], dtype="int32")
    src_tr = np.array([r["source"] for r in tr]); src_te = np.array([r["source"] for r in te])
    cls_tr = np.array([r["class"] for r in tr]); cls_te = np.array([r["class"] for r in te])

    def head():
        keras.utils.set_random_seed(42)
        m = keras.Sequential([
            keras.layers.Input((Xtr.shape[1],)),
            keras.layers.Dense(256, activation="relu",
                               kernel_regularizer=keras.regularizers.l2(1e-4)),
            keras.layers.Dropout(0.4),
            keras.layers.Dense(len(CLASSES), activation="softmax")])
        m.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return m

    print("Hold out one source of one class, retrain, test on that source.\n")
    print(f"{'class':10s} {'source held out':16s} {'dropped':>8s} {'kept':>6s} "
          f"{'recall on unseen':>17s} {'n':>4s}")
    results = []
    for cls, held in PAIRS:
        keep = ~((cls_tr == cls) & (src_tr == held))
        dropped = int(((cls_tr == cls) & (src_tr == held)).sum())
        kept = int((cls_tr == cls).sum()) - dropped
        m = head()
        m.fit(Xtr[keep], ytr[keep], epochs=EPOCHS, batch_size=256, verbose=0)
        sel = (cls_te == cls) & (src_te == held)
        if sel.sum() == 0:
            continue
        acc = float((m.predict(Xte[sel], verbose=0).argmax(1) == idx[cls]).mean())
        results.append((cls, held, acc, int(sel.sum())))
        print(f"{cls:10s} {held:16s} {dropped:8d} {kept:6d} "
              f"{acc*100:16.1f}% {int(sel.sum()):4d}")

    print()
    collapsed = [r for r in results if r[2] < 0.5]
    print("WHAT THIS MEANS")
    if collapsed:
        names = ", ".join(f"{c}" for c, _, _, _ in collapsed)
        print(f"  {len(collapsed)} of {len(results)} classes collapse below 50% recall when")
        print(f"  one source is held out: {names}.")
        print()
        print("  SEN12MS is Sentinel-1 SAR; EuroSAT and RESISC45 are optical. So")
        print("  holding out SEN12MS removes a class's SAR examples while leaving")
        print("  its optical ones. The collapse means the frozen ImageNet backbone")
        print("  does NOT produce features that transfer between SAR and optical:")
        print("  the model learns 'optical forest' and 'SAR forest' separately.")
        print()
        print("  CONSEQUENCE. The deployed model saw every source during training,")
        print("  so its 98% test accuracy is valid for data like its training data.")
        print("  It is NOT evidence the model would handle a new sensor. Do not")
        print("  claim sensor-independence.")
        print()
        print("  The documented Desert source confound is one instance of this")
        print("  general weakness, not a separate defect.")
    else:
        print("  Every class survives losing a source: features transfer across sensors.")
    print()
    print("  Caveat: held-out test counts are small (10-70 images). These are")
    print("  directional, not precise.")
    print()
    print("RESULT: reported, not asserted.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
