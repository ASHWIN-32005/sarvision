"""
diagnose_domain_shortcut.py
===========================
Explains WHY the dual-modality model scores poorly on held-out RESISC45
imagery, and records the explanation in models/evaluation_report_heldout.json
under "domain_shortcut_diagnosis".

Background
----------
The optical half of this model was trained on EuroSAT (Sentinel-2, 64x64 px,
~10 m/px) for six classes, and on RESISC45 (Google-Earth, 256x256 px, variable
GSD) for ONE class only: Desert. That is the only place the two source domains
differ by class.

Finding
-------
Shown held-out RESISC45 images of OTHER classes, the model answers "Desert" for
most of them. It has partly learned "this image looks like a RESISC45 tile"
rather than "this land cover is desert" -- a dataset shortcut, caused by Desert
being the only class sourced from that dataset.

Evidence collected here:
  A. prediction histogram per held-out RESISC45 class, at native resolution
  B. the same images downsampled to 64x64 first, which strips the Google-Earth
     sharpness and approximates Sentinel-2 detail, then re-scored

If accuracy rises sharply under B, the gap is substantially a sensor/resolution
artefact rather than a failure to recognise the land cover.

This is a limitation of the TRAINING DATA composition, not a bug in the model
code, and the honest fix is to source Desert from the same sensor as the other
classes (or to add non-Desert RESISC45 imagery) and retrain.
"""
import collections, glob, json, os, sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from src.preprocessing import to_model_input      # noqa: E402
from src.config import CLASS_NAMES as CLASSES     # noqa: E402
from evaluate_heldout import load_model_compat, HELDOUT, MODEL, REPORT  # noqa: E402


def score(model, files, prep):
    hist, correct = collections.Counter(), 0
    for s in range(0, len(files), 32):
        chunk = files[s:s + 32]
        x = np.concatenate([to_model_input(prep(Image.open(f).convert("RGB")))
                            for f, _ in chunk], 0)
        for (f, true), p in zip(chunk, model.predict(x, verbose=0)):
            pred = CLASSES[int(np.argmax(p))]
            hist[pred] += 1
            correct += (pred == true)
    return correct, dict(hist.most_common())


def main():
    root = os.path.join(HELDOUT, "resisc45_heldout")
    by_class = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(d):
            continue
        cls = os.path.basename(d).replace("Sea_Lake", "Sea/Lake")
        by_class[cls] = [(f, cls) for f in sorted(glob.glob(os.path.join(d, "*.jpg")))]
    if not by_class:
        raise SystemExit(f"no RESISC45 held-out images under {root}")

    model = load_model_compat(MODEL)
    native, downs = {}, {}
    tot_n = tot_a = tot_b = 0
    for cls, files in by_class.items():
        ca, ha = score(model, files, lambda im: im)
        cb, hb = score(model, files, lambda im: im.resize((64, 64), Image.BILINEAR))
        native[cls] = {"n": len(files), "correct": ca, "predicted_as": ha}
        downs[cls] = {"n": len(files), "correct": cb, "predicted_as": hb}
        tot_n += len(files); tot_a += ca; tot_b += cb
        print(f"{cls:12s} native {ca:3d}/{len(files)}   downsampled {cb:3d}/{len(files)}")
        print(f"             native predictions: {ha}")

    print(f"\nTOTAL   native {tot_a}/{tot_n} = {tot_a/tot_n*100:.1f}%"
          f"   downsampled-to-64px {tot_b}/{tot_n} = {tot_b/tot_n*100:.1f}%")

    diag = {
        "question": "Why does the model do badly on held-out RESISC45 imagery?",
        "answer": "Desert is the only class whose optical training data came from "
                  "RESISC45; the other six came from EuroSAT. The model has partly "
                  "learned the RESISC45 image style as evidence for Desert, so "
                  "held-out RESISC45 images of other classes are predicted Desert.",
        "native_resolution": native,
        "downsampled_to_64px": downs,
        "totals": {"n": tot_n,
                   "native_accuracy": tot_a / tot_n,
                   "downsampled_accuracy": tot_b / tot_n},
        "interpretation": "Downsampling removes the Google-Earth sharpness that marks an "
                          "image as RESISC45. The accuracy recovered by doing so is the "
                          "part of the gap caused by sensor/resolution rather than by "
                          "failure to recognise the land cover.",
        "implication_for_the_model": "Desert's reported accuracy elsewhere is inflated by "
                                     "this confound: the model can reach it partly by "
                                     "recognising the dataset, not the terrain.",
        "honest_fix": "Source Desert from the same sensor as the other optical classes "
                      "(or add non-Desert RESISC45 imagery to training) and retrain. "
                      "No code change addresses this; it is a data composition problem.",
    }
    report = json.load(open(REPORT)) if os.path.exists(REPORT) else {}
    report["domain_shortcut_diagnosis"] = diag
    json.dump(report, open(REPORT, "w"), indent=2)
    print(f"\nrecorded in {os.path.relpath(REPORT, ROOT)}")


if __name__ == "__main__":
    main()
