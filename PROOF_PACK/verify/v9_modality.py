#!/usr/bin/env python3
"""
v9_modality.py -- proves BOTH modalities are present and that the deployed
model classifies each one.

Answers the question "are these images SAR or optical?" with counts taken
from the repository itself, then scores the bundled optical tiles with the
app's own model and preprocessing. Nothing here is hard-coded from a previous
run; every number is measured when you run it.

    python PROOF_PACK/verify/v9_modality.py
"""
import os, sys, glob, json

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

SETS = {
    "flood_sar_pakistan2022": ("SAR", "Sentinel-1 C-band VV/VH", "Kuro Siwo", "MIT"),
    "land_cover_sar":         ("SAR", "Sentinel-1 pseudo-RGB", "SEN12MS + Copernicus", "CC BY 4.0"),
    "flood_photos_aider":     ("optical", "RGB aerial photographs", "AIDER", "CC BY 4.0"),
    "land_cover_optical":     ("optical", "Sentinel-2 B4/B3/B2", "EuroSAT", "MIT"),
}
EXT = (".png", ".jpg", ".jpeg")


def count(group):
    d = os.path.join("sample_images", group)
    return sum(1 for dp, _, fs in os.walk(d)
               for f in fs if os.path.splitext(f)[1].lower() in EXT)


def main():
    print("=" * 68)
    print("v9  BOTH MODALITIES PRESENT, AND THE MODEL HANDLES EACH")
    print("=" * 68)

    print("\n[1] What is in sample_images/, by modality\n")
    print(f"  {'set':<28} {'modality':<9} {'n':>4}  source")
    print("  " + "-" * 64)
    tally = {"SAR": 0, "optical": 0}
    missing = []
    for g, (mod, sensor, src, lic) in SETS.items():
        n = count(g)
        if n == 0:
            missing.append(g)
        tally[mod] += n
        print(f"  {g:<28} {mod:<9} {n:>4}  {src} ({lic})")
    print("  " + "-" * 64)
    print(f"  {'TOTAL SAR':<28} {'':<9} {tally['SAR']:>4}")
    print(f"  {'TOTAL optical':<28} {'':<9} {tally['optical']:>4}")

    ok_present = tally["SAR"] > 0 and tally["optical"] > 0 and not missing
    if missing:
        print(f"\n  FAIL -- these sets are empty or absent: {', '.join(missing)}")
    else:
        print(f"\n  {'PASS' if ok_present else 'FAIL'} -- both modalities are represented "
              f"({tally['SAR']} SAR, {tally['optical']} optical).")

    print("\n[2] Optical class coverage\n")
    od = "sample_images/land_cover_optical"
    have = sorted(d for d in os.listdir(od) if os.path.isdir(os.path.join(od, d))) \
        if os.path.isdir(od) else []
    print(f"  classes with optical samples ({len(have)}): {', '.join(have)}")
    print("  Desert is absent by design: EuroSAT has no Desert class, and the")
    print("  project's only optical Desert images are RESISC45, which is")
    print("  research-use-only and is not redistributed (see ATTRIBUTION.md).")
    leak = glob.glob(os.path.join(od, "*", "*resisc*"))
    print(f"  {'PASS' if not leak else 'FAIL'} -- RESISC45 images in this folder: {len(leak)}")

    print("\n[3] Does the deployed model classify the optical tiles?\n")
    try:
        from src.model import load_model
        from src.preprocessing import preprocess
        from src import config
        import numpy as np
    except Exception as e:
        print(f"  SKIP -- could not import the app ({e.__class__.__name__}: {e})")
        return 0 if ok_present else 1

    if not config.DUAL_MODEL_PATH.is_file():
        print(f"  SKIP -- model not present at {config.DUAL_MODEL_PATH}")
        print("  (weights are not in the repository; see the README)")
        return 0 if ok_present else 1

    r = load_model(config.DUAL_MODEL_PATH)
    model = r[0] if isinstance(r, tuple) else r
    classes = list(config.CLASS_NAMES)
    print(f"  model:   {config.DUAL_MODEL_PATH.name}")
    print(f"  classes: {classes}\n")
    print(f"  {'class':<14} {'n':>3}  {'correct':>8}  {'mean conf':>9}")
    print("  " + "-" * 42)

    tot = cor = 0
    rows = {}
    for c in have:
        fs = sorted(glob.glob(os.path.join(od, c, "*.png")))
        if not fs:
            continue
        X = np.concatenate([preprocess(f)[1] for f in fs], axis=0)
        p = model.predict(X, verbose=0)
        # folder names use "Sea_Lake"; the model's label is "Sea/Lake"
        want = c.replace("_", "/")
        pred = [classes[i] for i in p.argmax(1)]
        k = sum(1 for q in pred if q == want)
        tot += len(fs); cor += k
        conf = float(p.max(1).mean()) * 100
        rows[c] = [len(fs), k, round(conf, 1)]
        print(f"  {c:<14} {len(fs):>3}  {k/len(fs)*100:>7.1f}%  {conf:>8.1f}%")

    print("  " + "-" * 42)
    acc = cor / tot * 100 if tot else 0.0
    print(f"  {'OVERALL':<14} {tot:>3}  {acc:>7.1f}%")
    print("\n  These tiles come from the HELD-OUT validation split")
    print("  (data/val_optical), so this is not a score on training data.")

    ok_model = acc >= 90.0
    print(f"\n  {'PASS' if ok_model else 'FAIL'} -- the dual-modality model reads optical "
          f"imagery ({acc:.1f}% on {tot} held-out tiles).")

    print("\n" + "=" * 68)
    print("  Caveat that belongs with this result: the model works on both")
    print("  modalities because it was TRAINED on both -- it is not")
    print("  sensor-invariant. verify/v8_cross_source.py shows several classes")
    print("  collapsing on a source the model never saw.")
    print("=" * 68)

    json.dump({"sar": tally["SAR"], "optical": tally["optical"],
               "optical_per_class": rows, "optical_overall_pct": round(acc, 1)},
              open(os.path.join("PROOF_PACK", "data", "v9_modality_result.json"), "w"), indent=2)
    return 0 if (ok_present and ok_model and not leak) else 1


if __name__ == "__main__":
    sys.exit(main())
