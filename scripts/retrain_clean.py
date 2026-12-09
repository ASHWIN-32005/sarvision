"""
retrain_clean.py
================
Retrains the dual-modality classifier on the corrected splits written by
scripts/build_clean_splits.py, and evaluates on the held-out TEST split that
training never sees.

WHY THIS IS A SEPARATE SCRIPT YOU RUN YOURSELF
----------------------------------------------
The saved model fine-tunes ResNet50 from conv3_block4 onward -- about 104
trainable layers, not just the classifier head. On ~16,000 images at 224x224
that is hours of compute on a GPU and days on CPU. It cannot be run from an
assistant session: a remote shell call is capped at a few minutes and
background processes do not survive between calls. So this script is written
to be run by you, in one of:

  * Google Colab with a GPU runtime  (upload data/splits/ + data/, ~1-2 h)
  * your own Mac, overnight          (slower; use --epochs 12 to bound it)

What it fixes relative to the original training
-----------------------------------------------
  * trains on a de-duplicated split with no train/val overlap
  * never touches the TEST split, so the reported number is a real estimate
    of performance on new data
  * the optical pool now mixes RESISC45 into Forest / Industrial / River /
    Sea_Lake, so "looks like a RESISC45 tile" is no longer evidence for Desert

Usage
-----
    python scripts/retrain_clean.py --modality dual --epochs 25
    python scripts/retrain_clean.py --modality sar  --epochs 25

Writes models/sar_resnet50_<modality>_clean.keras and
models/evaluation_report_<modality>_clean.json. It does NOT overwrite your
existing models; compare, then switch over deliberately.
"""
import argparse, csv, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src.config import CLASS_NAMES as CLASSES   # noqa: E402
from src.preprocessing import preprocess        # noqa: E402

SPLITS = os.path.join(ROOT, "data", "splits")


def read_split(name):
    path = os.path.join(SPLITS, f"{name}.csv")
    if not os.path.isfile(path):
        raise SystemExit(f"missing {path} -- run scripts/build_clean_splits.py first")
    rows = list(csv.DictReader(open(path)))
    return [(os.path.join(ROOT, r["path"]), r["class"]) for r in rows]


def make_sequence(keras, rows, batch, shuffle, desc):
    """Streams batches from disk. Loading all 16k images at 224x224x3 float32
    would need ~9.6 GB of RAM, so nothing is held in memory beyond one batch."""
    idx = {c: i for i, c in enumerate(CLASSES)}

    class Seq(keras.utils.Sequence):
        def __init__(self):
            super().__init__()
            self.rows = list(rows)
            self.batch = batch
            self.shuffle = shuffle
            self.order = np.arange(len(self.rows))
            if shuffle:
                np.random.shuffle(self.order)

        def __len__(self):
            return int(np.ceil(len(self.rows) / self.batch))

        def __getitem__(self, i):
            sel = self.order[i * self.batch:(i + 1) * self.batch]
            x = np.zeros((len(sel), 224, 224, 3), dtype=np.float32)
            y = np.zeros(len(sel), dtype=np.int32)
            for k, j in enumerate(sel):
                path, cls = self.rows[j]
                x[k] = preprocess(path)[1][0]
                y[k] = idx[cls]
            return x, y

        def on_epoch_end(self):
            if self.shuffle:
                np.random.shuffle(self.order)

        @property
        def labels(self):
            return np.array([idx[c] for _, c in self.rows], dtype=np.int32)

    print(f"  {desc}: {len(rows)} images, {int(np.ceil(len(rows)/batch))} batches")
    return Seq()


def build(unfreeze_from="conv3_block4_1_conv"):
    import keras
    from keras import layers
    base = keras.applications.ResNet50(include_top=False, weights="imagenet",
                                       input_shape=(224, 224, 3))
    base.trainable = True
    hit = False
    for l in base.layers:
        if l.name == unfreeze_from:
            hit = True
        l.trainable = hit
    n = sum(1 for l in base.layers if l.trainable)
    print(f"trainable backbone layers: {n} of {len(base.layers)}")
    inp = keras.Input(shape=(224, 224, 3), name="sar_image")
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4), name="fc_256")(x)
    x = layers.Dropout(0.4, name="dropout")(x)
    out = layers.Dense(len(CLASSES), activation="softmax",
                       name="land_cover_predictions")(x)
    m = keras.Model(inp, out, name="sar_resnet50_classifier")
    m.compile(optimizer=keras.optimizers.Adam(1e-4),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def cache_features(keras, rows, tag, batch):
    """One forward pass through the frozen backbone, saved to disk.

    With the backbone frozen its output never changes between epochs, so
    computing it once turns a multi-hour-per-epoch job into seconds per epoch.
    This is what makes a CPU-only retrain practical."""
    import numpy as np
    cache = os.path.join(ROOT, "models", f"_features_{tag}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"  {tag}: reusing cached features {d['x'].shape}")
        return d["x"], d["y"]
    base = keras.applications.ResNet50(include_top=False, weights="imagenet",
                                       input_shape=(224, 224, 3), pooling="avg")
    base.trainable = False
    idx = {c: i for i, c in enumerate(CLASSES)}
    feats = np.zeros((len(rows), 2048), dtype=np.float32)
    y = np.zeros(len(rows), dtype=np.int32)
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        x = np.concatenate([preprocess(p)[1] for p, _ in chunk], 0)
        feats[s:s + len(chunk)] = base.predict(x, verbose=0)
        for k, (_, cls) in enumerate(chunk):
            y[s + k] = idx[cls]
        print(f"  {tag}: {min(s + batch, len(rows))}/{len(rows)}", end="\r")
    print(f"  {tag}: {len(rows)} images -> features {feats.shape}   ")
    np.savez_compressed(cache, x=feats, y=y)
    return feats, y


def build_head(keras):
    """The same head as the full model, on top of cached 2048-d features."""
    from keras import layers
    inp = keras.Input(shape=(2048,), name="pooled_features")
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4), name="fc_256")(inp)
    x = layers.Dropout(0.4, name="dropout")(x)
    out = layers.Dense(len(CLASSES), activation="softmax",
                       name="land_cover_predictions")(x)
    m = keras.Model(inp, out, name="sar_resnet50_head")
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def assemble_full_model(keras, head):
    """Glue the trained head back onto a frozen ResNet50 so the saved file is a
    drop-in replacement for the app's existing model."""
    from keras import layers
    # Prefer the frozen backbone already inside the previously saved model.
    # It holds the same ImageNet weights, and reusing it means assembling the
    # model needs no network access -- which matters on a machine that cannot
    # reach the Keras weight host.
    base = None
    prev = os.path.join(ROOT, "models", "sar_resnet50_dual_clean.keras")
    if os.path.exists(prev):
        try:
            import sys as _sys
            _sys.path.insert(0, ROOT)
            from src.model import _load_keras_compat
            old_model = _load_keras_compat(prev)
            for lyr in old_model.layers:
                if isinstance(lyr, keras.Model) and "resnet" in lyr.name.lower():
                    base = lyr
                    break
            if base is not None:
                print(f"  reused the frozen backbone from {os.path.basename(prev)} "
                      f"(no download needed)")
        except Exception as exc:
            print(f"  could not reuse the saved backbone ({type(exc).__name__}); "
                  f"falling back to downloading ImageNet weights")
            base = None
    if base is None:
        base = keras.applications.ResNet50(include_top=False, weights="imagenet",
                                           input_shape=(224, 224, 3))
    base.trainable = False
    inp = keras.Input(shape=(224, 224, 3), name="sar_image")
    x = base(inp, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    for name in ("fc_256", "dropout", "land_cover_predictions"):
        x = head.get_layer(name)(x)
    return keras.Model(inp, x, name="sar_resnet50_classifier")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", choices=["dual", "sar", "optical"], default="dual")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed. Fixed by default so the run is "
                         "reproducible: re-running with the same seed gives "
                         "the same numbers, which is what lets anyone check "
                         "the reported result.")
    ap.add_argument("--full-epochs", action="store_true",
                    help="Run every requested epoch instead of stopping early. "
                         "The BEST epoch's weights are still what gets saved, via "
                         "a checkpoint -- running longer must not mean shipping a "
                         "more overfitted model. Use when a fixed epoch count is "
                         "required; it does not make the model better.")
    ap.add_argument("--mode", choices=["finetune", "head"], default="finetune",
                    help="finetune: unfreeze from conv3_block4 (matches the current "
                         "model, needs a GPU - hours). head: freeze the whole backbone, "
                         "cache its features once, then train only the classifier head "
                         "(CPU-friendly - roughly one forward pass over the data, then "
                         "seconds per epoch).")
    a = ap.parse_args()

    mods = ["sar", "optical"] if a.modality == "dual" else [a.modality]
    train = sum((read_split(f"{m}_train") for m in mods), [])
    val = sum((read_split(f"{m}_val") for m in mods), [])
    test = sum((read_split(f"{m}_test") for m in mods), [])
    print(f"train {len(train)}  val {len(val)}  test {len(test)}  (test is never seen)")

    import keras

    # Seed everything before a weight is created, so the head's initialisation
    # and the shuffling are both reproducible.
    keras.utils.set_random_seed(a.seed)
    print(f"random seed: {a.seed}")

    if a.mode == "head":
        print("\nmode: head-only (frozen backbone, cached features)")
        Xtr, ytr = cache_features(keras, train, f"{a.modality}_train", a.batch)
        Xva, yva = cache_features(keras, val, f"{a.modality}_val", a.batch)
        Xte, yte = cache_features(keras, test, f"{a.modality}_test", a.batch)
        head = build_head(keras)
        log = os.path.join(ROOT, "models", f"training_log_{a.modality}_clean.csv")
        # Adam at a constant 1e-3 oscillates once the head is near its optimum:
        # on a 60-epoch run, training accuracy peaked at epoch 23 and ENDED
        # LOWER, with val_loss swinging 0.039 across the last 20 epochs. Decay
        # the rate when val_loss stalls so the later epochs settle instead of
        # bouncing, which is what makes a long run worth running.
        cbs = [keras.callbacks.CSVLogger(log),
               keras.callbacks.ReduceLROnPlateau(
                   monitor="val_loss", factor=0.5, patience=4,
                   min_lr=1e-6, verbose=1)]
        ckpt = None
        if a.full_epochs:
            # Early stopping is off, so every requested epoch runs. A checkpoint
            # keeps the best epoch's weights and they are reloaded afterwards,
            # so the saved model is still the best one rather than the last.
            ckpt = os.path.join(ROOT, "models", f"_best_{a.modality}.weights.h5")
            cbs.append(keras.callbacks.ModelCheckpoint(
                ckpt, monitor="val_loss", save_best_only=True,
                save_weights_only=True, verbose=0))
        else:
            cbs.append(keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=a.patience,
                restore_best_weights=True, verbose=1))
        hist = head.fit(Xtr, ytr, validation_data=(Xva, yva),
                        epochs=a.epochs, batch_size=256,
                        callbacks=cbs, verbose=2)
        if ckpt and os.path.exists(ckpt):
            head.load_weights(ckpt)
            best_ep = int(min(range(len(hist.history["val_loss"])),
                              key=lambda i: hist.history["val_loss"][i])) + 1
            print(f"ran all {a.epochs} epochs; restored the best, epoch {best_ep}")
            os.remove(ckpt)
        model = assemble_full_model(keras, head)
        out_model = os.path.join(ROOT, "models", f"sar_resnet50_{a.modality}_clean.keras")
        model.save(out_model)
        print(f"saved {os.path.relpath(out_model, ROOT)}")
        probs = head.predict(Xte, batch_size=256, verbose=0)
        finish(a, train, val, test, hist, probs, yte, log)
        return

    tr_seq = make_sequence(keras, train, a.batch, True, "train")
    va_seq = make_sequence(keras, val, a.batch, False, "val")

    model = build()
    log = os.path.join(ROOT, "models", f"training_log_{a.modality}_clean.csv")
    hist = model.fit(
        tr_seq, validation_data=va_seq,
        epochs=a.epochs,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=a.patience,
                                          restore_best_weights=True, verbose=1),
            keras.callbacks.CSVLogger(log),
        ], verbose=1)

    out_model = os.path.join(ROOT, "models", f"sar_resnet50_{a.modality}_clean.keras")
    model.save(out_model)
    print(f"saved {os.path.relpath(out_model, ROOT)}")

    te_seq = make_sequence(keras, test, a.batch, False, "test")
    probs = model.predict(te_seq, verbose=1)
    finish(a, train, val, test, hist, probs, te_seq.labels, log)


def finish(a, train, val, test, hist, probs, yte, log):
    import numpy as np
    pred = probs.argmax(1)
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    for t_, p_ in zip(yte, pred):
        cm[t_, p_] += 1
    acc = float((pred == yte).mean())
    per_class, f1s = {}, []
    for i, c in enumerate(CLASSES):
        tp = int(cm[i, i]); fp = int(cm[:, i].sum()) - tp; fn = int(cm[i, :].sum()) - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        if cm[i].sum():
            f1s.append(f1)
        per_class[c] = {"support": int(cm[i].sum()), "precision": pr, "recall": rc, "f1": f1}
    report = {
        "what_this_measures": "Accuracy on a held-out TEST split never used for "
                              "training or model selection.",
        "modality": a.modality, "training_mode": a.mode,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "test_accuracy": acc, "macro_f1": float(np.mean(f1s)),
        "epochs_run": len(hist.history["loss"]),
        "best_val_loss": float(min(hist.history["val_loss"])),
        "per_class": per_class, "confusion_matrix": cm.tolist(),
        "confusion_matrix_class_order": CLASSES,
        "splits_from": "data/splits/ (see split_report.json)",
        "note": ("head-only: the ResNet50 backbone is frozen ImageNet, only the "
                 "classifier head was trained. Expect this to score below a full "
                 "fine-tune, but it is trained and evaluated on clean splits."
                 if a.mode == "head" else
                 "full fine-tune from conv3_block4, matching the original model."),
    }
    rp = os.path.join(ROOT, "models", f"evaluation_report_{a.modality}_clean.json")
    json.dump(report, open(rp, "w"), indent=2)
    print(f"\nTEST accuracy {acc*100:.2f}%   macro-F1 {np.mean(f1s)*100:.2f}%")
    for c in CLASSES:
        d = per_class[c]
        if d["support"]:
            print(f"  {c:12s} n={d['support']:4d}  P {d['precision']*100:5.1f}%  "
                  f"R {d['recall']*100:5.1f}%  F1 {d['f1']*100:5.1f}%")
    print(f"\nwrote {os.path.relpath(rp, ROOT)} and {os.path.relpath(log, ROOT)}")


if __name__ == "__main__":
    main()
