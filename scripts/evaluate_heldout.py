"""
evaluate_heldout.py
===================
Evaluates models/sar_resnet50_dual.keras on imagery that is provably absent
from training, and writes models/evaluation_report_heldout.json plus
models/confusion_matrix_heldout.png.

DISJOINTNESS IS CHECKED BY PIXEL CONTENT, NOT BY FILENAME.
An earlier version of this script compared filenames and passed for the wrong
reason: this project's optical training data was re-exported from a TFDS cache
and renumbered (eurosat_Highway_0001.png ...), so EuroSAT's own test-split
filenames matched nothing while the pixels were identical copies of training
images. Every test image here is MD5-hashed over its decoded RGB array and
rejected if that hash occurs anywhere in training or validation. The number of
rejections is reported and must be 0.

Held-out sources
----------------
  1. SEN12MS held-out scenes (SAR) -- Desert 11, Residential 25.
     Patches from Sentinel-1 scenes ROIs2017_winter_s1_55/61/69/102/115, none
     of which contributes a patch to the training split for its class, so the
     split is scene-disjoint and not merely file-disjoint. Labels are SEN12MS's
     own IGBP-simplified labels.

  2. RESISC45 held-out classes (optical) -- Forest, Industrial, River,
     Sea/Lake, 150 each. The project's optical training used EuroSAT for these
     four classes and RESISC45 only for Desert, so these RESISC45 classes were
     never touched.

     DOMAIN NOTE: RESISC45 is Google-Earth imagery at variable ground sample
     distance, 256x256 px. The model's optical training for these classes was
     Sentinel-2 at ~10 m/px, 64x64 px. These figures therefore measure
     generalisation ACROSS a sensor and scale change -- a harder test than
     same-domain held-out data, and not a like-for-like substitute.

  3. Highway -- NO held-out data exists. All 2500 EuroSAT Highway images were
     consumed by training and the RESISC45 mirror in use has no freeway class.
     Highway is absent from this report. There is no held-out Highway figure
     to quote.
"""
import collections, glob, hashlib, json, os, sys, tempfile, zipfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from src.preprocessing import preprocess          # noqa: E402
from src.config import CLASS_NAMES as CLASSES     # noqa: E402

MODEL = os.path.join(ROOT, "models", "sar_resnet50_dual.keras")
HELDOUT = os.environ.get(
    "HELDOUT_DIR",
    os.path.expanduser("~/Desktop/SAR Images/geotag folders/unseen_by_model"))
SAR_ROOT = os.environ.get("SAR_ROOT", os.path.expanduser("~/Desktop/SAR Images"))
REPORT = os.path.join(ROOT, "models", "evaluation_report_heldout.json")
FIG = os.path.join(ROOT, "models", "confusion_matrix_heldout.png")

_DROP = ("input_axes", "output_axes", "renorm", "renorm_clipping",
         "renorm_momentum", "quantization_config")


def pixel_hash(path):
    """MD5 over the decoded RGB array -- invariant to filename and to being
    re-encoded into a different container, which is what defeated the old check."""
    try:
        return hashlib.md5(np.asarray(Image.open(path).convert("RGB")).tobytes()).hexdigest()
    except Exception:
        return None


def training_hashes():
    paths = []
    for g in ("data/train_optical/*/*", "data/val_optical/*/*",
              "data/train/*/*", "data/val/*/*"):
        paths += glob.glob(os.path.join(ROOT, g))
    for cls in ("Desert", "Forest", "Highway", "Industrial",
                "Residential", "River", "Sea_Lake"):
        paths += [p for p in glob.glob(os.path.join(SAR_ROOT, cls, "**", "*"), recursive=True)
                  if os.path.isfile(p)]
    out = {}
    for p in paths:
        h = pixel_hash(p)
        if h:
            out.setdefault(h, p)
    return out


def load_model_compat(path):
    import keras
    try:
        return keras.models.load_model(path, compile=False)
    except Exception as exc:
        print(f"direct load failed ({type(exc).__name__}); applying config shim "
              f"for keras {keras.__version__}")

    def clean(o):
        if isinstance(o, dict):
            for k in _DROP:
                o.pop(k, None)
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(x) for x in o]
        return o

    tmp = os.path.join(tempfile.mkdtemp(prefix="heldout_"), "compat.keras")
    with zipfile.ZipFile(path) as zin:
        meta = json.loads(zin.read("metadata.json"))
        meta["keras_version"] = keras.__version__
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            z.writestr("metadata.json", json.dumps(meta))
            z.writestr("config.json", json.dumps(clean(json.loads(zin.read("config.json")))))
            z.writestr("model.weights.h5", zin.read("model.weights.h5"))
    model = keras.models.load_model(tmp, compile=False)
    try:
        os.remove(tmp)
        os.rmdir(os.path.dirname(tmp))
    except OSError:
        pass
    return model


def collect():
    items = []
    for f in sorted(glob.glob(os.path.join(HELDOUT, "*.jpg"))):
        cls = os.path.basename(f).split("__")[0].replace("Sea_Lake", "Sea/Lake")
        if cls in CLASSES:
            items.append((f, cls, "SEN12MS held-out scenes (SAR)"))
    for f in sorted(glob.glob(os.path.join(HELDOUT, "resisc45_heldout", "*", "*.jpg"))):
        cls = os.path.basename(os.path.dirname(f)).replace("Sea_Lake", "Sea/Lake")
        if cls in CLASSES:
            items.append((f, cls, "RESISC45 held-out classes (optical, cross-domain)"))
    return items


def main():
    items = collect()
    if not items:
        raise SystemExit(f"No held-out images under {HELDOUT}")

    print("hashing training set by pixel content ...")
    train = training_hashes()
    print(f"  distinct training pixel hashes: {len(train)}")

    kept, rejected = [], []
    for f, cls, src in items:
        (rejected if pixel_hash(f) in train else kept).append((f, cls, src))
    print(f"held-out candidates: {len(items)}")
    print(f"REJECTED as pixel-identical to a training image: {len(rejected)}  (must be 0)")
    for f, _, _ in rejected[:5]:
        print(f"    {os.path.basename(f)}  ==  {os.path.relpath(train[pixel_hash(f)], ROOT)}")
    if not kept:
        raise SystemExit("every candidate was already in training; nothing to evaluate")

    model = load_model_compat(MODEL)
    idx = {c: i for i, c in enumerate(CLASSES)}
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    per_source = collections.defaultdict(lambda: [0, 0])
    confs = []

    B = 32
    for s in range(0, len(kept), B):
        chunk = kept[s:s + B]
        x = np.concatenate([preprocess(f)[1] for f, _, _ in chunk], 0)
        for (f, true, src), p in zip(chunk, model.predict(x, verbose=0)):
            pred = CLASSES[int(np.argmax(p))]
            cm[idx[true], idx[pred]] += 1
            per_source[src][1] += 1
            if pred == true:
                per_source[src][0] += 1
                confs.append(float(np.max(p)))
        print(f"  {min(s + B, len(kept))}/{len(kept)}", end="\r")
    print()

    evaluated = [c for c in CLASSES if cm[idx[c]].sum() > 0]
    missing = [c for c in CLASSES if cm[idx[c]].sum() == 0]
    total = int(cm.sum())
    acc = float(np.trace(cm) / total)
    per_class, f1s = {}, []
    for c in evaluated:
        i = idx[c]
        tp = int(cm[i, i]); fp = int(cm[:, i].sum()) - tp; fn = int(cm[i, :].sum()) - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        f1s.append(f1)
        per_class[c] = {"support": int(cm[i].sum()), "precision": pr, "recall": rc, "f1": f1}

    report = {
        "what_this_measures": "Accuracy on imagery proven absent from training by pixel hash.",
        "disjointness_check": "MD5 over the decoded RGB array of every test image, compared "
                              "against every training and validation image. Filename "
                              "comparison is NOT used -- it gave a false pass previously.",
        "rejected_as_already_trained": len(rejected),
        "model": os.path.relpath(MODEL, ROOT),
        "n_images": total,
        "overall_accuracy": acc,
        "macro_f1_over_evaluated_classes": float(np.mean(f1s)),
        "classes_evaluated": evaluated,
        "classes_with_no_heldout_data": missing,
        "mean_confidence_when_correct": float(np.mean(confs)) if confs else None,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_axes": "rows = true class, columns = predicted class",
        "confusion_matrix_class_order": CLASSES,
        "per_source": {k: {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]}
                       for k, v in per_source.items()},
        "caveats": [
            "RESISC45 is Google-Earth imagery at variable GSD; the model's optical "
            "training for those classes was Sentinel-2 at ~10 m/px. Those figures "
            "measure cross-sensor generalisation, not same-domain held-out accuracy.",
            "Highway has NO held-out data: all 2500 EuroSAT Highway images were used in "
            "training and the RESISC45 mirror in use has no freeway class.",
            "Desert support is 11 images, so its per-class figures are indicative only.",
            "The model is scale-calibrated to roughly 640 m tiles. A crop covering a much "
            "larger area mixes land covers and the prediction reflects that mixture.",
        ],
    }
    json.dump(report, open(REPORT, "w"), indent=2)

    print(f"\nHELD-OUT EVALUATION  (n={total})")
    print(f"Overall accuracy: {acc * 100:.2f}%   "
          f"Macro-F1 over {len(evaluated)} evaluated classes: {np.mean(f1s) * 100:.2f}%\n")
    print(f"{'class':12s} {'n':>5} {'precision':>10} {'recall':>8} {'F1':>7}")
    for c in evaluated:
        d = per_class[c]
        print(f"{c:12s} {d['support']:5d} {d['precision']*100:9.1f}% "
              f"{d['recall']*100:7.1f}% {d['f1']*100:6.1f}%")
    if missing:
        print(f"\nno held-out data, not evaluated: {', '.join(missing)}")
    print()
    for k, v in report["per_source"].items():
        print(f"{k:50s} {v['correct']}/{v['n']} = {v['accuracy']*100:.2f}%")
    print(f"\nwrote {os.path.relpath(REPORT, ROOT)}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        keep = [idx[c] for c in evaluated]
        sub = cm[np.ix_(keep, keep)]
        norm = sub / np.maximum(sub.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(6.8, 6.0))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(evaluated)), evaluated, rotation=45, ha="right")
        ax.set_yticks(range(len(evaluated)), evaluated)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"Held-out, pixel-verified — {acc*100:.1f}%  (n={total})")
        for i in range(len(evaluated)):
            for j in range(len(evaluated)):
                if sub[i, j]:
                    ax.text(j, i, sub[i, j], ha="center", va="center", fontsize=9,
                            color="white" if norm[i, j] > .5 else "black")
        fig.tight_layout(); fig.savefig(FIG, dpi=160); plt.close(fig)
        print(f"wrote {os.path.relpath(FIG, ROOT)}")
    except Exception as exc:
        print(f"(figure skipped: {exc})")


if __name__ == "__main__":
    main()
