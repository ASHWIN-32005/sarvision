"""
validate_flood_against_optical.py
=================================
Independent validation of the Flood Extent module's water segmentation,
against Sentinel-2 NDWI computed from a different sensor entirely.

WHY THIS AND NOT A FLOOD
------------------------
No labelled flood event is available locally, and none should be invented. What
CAN be validated with the data on hand is the component every flood figure rests
on: whether the low-backscatter segmentation actually finds water. Sentinel-2
gives an independent answer. NDWI = (Green - NIR) / (Green + NIR) is positive
over water because water absorbs NIR strongly and reflects green; it is a
standard optical water index and shares no physics with SAR backscatter.

So: segment water in the SAR image, segment water in the optical image, and
compare pixel by pixel. Agreement is evidence the SAR step is sound. It is NOT
evidence the module detects floods -- that still needs event imagery.

REFERENCE QUALITY -- WHY SCL AND NOT RAW NDWI
---------------------------------------------
A first pass used raw NDWI over the 2025-10-01 scene and scored badly. Looking
at the comparison figures showed why: that scene is 49.8% cloud, and NDWI was
flagging cloud shadow as water while missing the reservoir entirely. The
"ground truth" was the thing that was wrong.

This version uses the L2A Scene Classification Layer instead. SCL class 6 is
water, vetted by ESA's own processor, and classes 3/8/9/10 (cloud shadow,
cloud medium, cloud high, cirrus) mark pixels no optical reference can speak
for. Those are excluded from the comparison rather than counted as land.

TWO REFERENCE DATES, BOTH REPORTED
----------------------------------
  2025-10-01 -- 90 days before the SAR scene, but 49.8% cloud
  2025-03-15 -- 290 days before, and essentially cloud-free (0.0003%)

Neither is ideal: the near one is cloudy, the clean one is distant. Both are
run and both reported, because picking whichever scored better would be
choosing the answer.

Bengaluru tanks shrink markedly between the monsoon and the dry season, so a
part of any disagreement is real change on the ground. These figures are a
LOWER BOUND on agreement.

Outputs: metrics JSON + per-site comparison figures.
"""
import glob, json, os, sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from pyproj import CRS, Transformer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.expanduser("~/work"))

from src.disaster import (_backscatter_proxy, lee_filter, _water_threshold,   # noqa: E402
                          _mask_from_array, to_db)

DOWNLOADS = os.environ.get("DOWNLOADS", os.path.expanduser("~/Downloads"))
OUT = os.environ.get("FLOOD_VAL_OUT", os.path.join(ROOT, "models", "flood_validation"))
NDWI_THRESHOLD = 0.0
N, RES = 384, 10.0

SCL_WATER = 6
SCL_UNUSABLE = (0, 1, 3, 8, 9, 10)   # no-data, saturated, shadow, cloud x2, cirrus

SITES = {
    "hesaraghatta_lake": (13.14, 77.47),
    "tg_halli_reservoir": (12.95, 77.33),
    "manchanabele_reservoir": (12.78, 77.38),
    "bellandur_lake": (12.93, 77.67),
    "varthur_lake": (12.94, 77.75),
    "hebbal_lake": (13.05, 77.59),
    "byramangala_tank": (12.79, 77.45),
    "arkavathi_bend": (12.85, 77.30),
}


def load_s2(safe):
    mtd = glob.glob(f"{safe}/GRANULE/*/MTD_TL.xml")[0]
    root = ET.parse(mtd).getroot()
    geo = {}
    for g in root.iter():
        if g.tag.endswith("Geoposition") and g.get("resolution") == "10":
            geo = {c.tag: int(c.text) for c in g}
    epsg = [e.text for e in root.iter() if e.tag.endswith("HORIZONTAL_CS_CODE")][0]
    b03 = cv2.imread(glob.glob(f"{safe}/GRANULE/*/IMG_DATA/R10m/*B03_10m.jp2")[0],
                     cv2.IMREAD_UNCHANGED).astype(np.float32)
    b08 = cv2.imread(glob.glob(f"{safe}/GRANULE/*/IMG_DATA/R10m/*B08_10m.jp2")[0],
                     cv2.IMREAD_UNCHANGED).astype(np.float32)
    scl20 = cv2.imread(glob.glob(f"{safe}/GRANULE/*/IMG_DATA/R20m/*SCL_20m.jp2")[0],
                       cv2.IMREAD_UNCHANGED)
    scl = cv2.resize(scl20, (b03.shape[1], b03.shape[0]), interpolation=cv2.INTER_NEAREST)
    cloud = float(np.isin(scl, SCL_UNUSABLE).mean()) * 100
    return geo, epsg, b03, b08, scl, cloud


def figure(path, sar_rgb, ndwi, sar_mask, opt_mask):
    """SAR | optical NDWI | agreement map."""
    h, w = sar_mask.shape
    panel = np.zeros((h, w * 3 + 24, 3), np.uint8)
    panel[:, :w] = sar_rgb
    nd = np.clip((ndwi + 1) / 2 * 255, 0, 255).astype(np.uint8)
    panel[:, w + 12:w * 2 + 12] = np.dstack([nd] * 3)
    agree = np.zeros((h, w, 3), np.uint8)
    agree[np.logical_and(sar_mask, opt_mask)] = (70, 190, 110)     # both
    agree[np.logical_and(sar_mask, ~opt_mask)] = (235, 90, 80)     # SAR only
    agree[np.logical_and(~sar_mask, opt_mask)] = (80, 140, 240)    # optical only
    panel[:, w * 2 + 24:] = agree
    Image.fromarray(panel).save(path)


def run_one(scene, safe, label, outdir):
    os.makedirs(outdir, exist_ok=True)
    geo, epsg, b03, b08, scl, cloud = load_s2(safe)
    print(f"\n--- optical reference: {label}  ({os.path.basename(safe)[11:26]})  "
          f"unusable pixels {cloud:.1f}% ---")
    utm = CRS.from_user_input(epsg)
    fwd = Transformer.from_crs(CRS.from_epsg(4326), utm, always_xy=True)
    inv = Transformer.from_crs(utm, CRS.from_epsg(4326), always_xy=True)

    rows = []; TP = FP = FN = TN = 0
    for name, (la, lo) in SITES.items():
        x, y = fwd.transform(lo, la)
        x0, y0 = x - N / 2 * RES, y + N / 2 * RES
        col = int((x0 - geo["ULX"]) / 10); row = int((geo["ULY"] - y0) / 10)
        if col < 0 or row < 0 or col + N > b03.shape[1] or row + N > b03.shape[0]:
            print(f"  {name}: outside the optical tile"); continue
        if not scene.contains(la, lo, 500):
            print(f"  {name}: outside the SAR scene"); continue

        s = scl[row:row + N, col:col + N]
        valid = ~np.isin(s, SCL_UNUSABLE)
        if valid.mean() < 0.5:
            print(f"  {name:24s} skipped - only {valid.mean()*100:.0f}% of pixels usable")
            continue
        opt = (s == SCL_WATER) & valid

        g, n = b03[row:row + N, col:col + N], b08[row:row + N, col:col + N]
        ndwi = (g - n) / np.maximum(g + n, 1e-6)

        rgb, _ = scene.crop_utm(x0, y0, N, RES, inv)
        gray = lee_filter(_backscatter_proxy(Image.fromarray(rgb)))
        thr = _water_threshold(gray)
        sar = _mask_from_array(gray, thr) & valid

        tp = int((sar & opt).sum()); fp = int((sar & ~opt & valid).sum())
        fn = int((~sar & opt).sum()); tn = int((~sar & ~opt & valid).sum())
        TP += tp; FP += fp; FN += fn; TN += tn
        p_ = tp / (tp + fp) if tp + fp else 0.0
        r_ = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"site": name, "lat": la, "lon": lo,
                     "usable_pct": round(float(valid.mean()) * 100, 1),
                     "optical_water_pct": round(float(opt.mean()) * 100, 2),
                     "sar_water_pct": round(float(sar.mean()) * 100, 2),
                     "threshold_db": round(float(to_db(np.array([thr]))[0]), 2),
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": round(p_, 4), "recall": round(r_, 4),
                     "f1": round(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0, 4),
                     "iou": round(tp / (tp + fp + fn) if tp + fp + fn else 0.0, 4),
                     "pixel_accuracy": round((tp + tn) / max(tp + tn + fp + fn, 1), 4)})
        figure(os.path.join(outdir, f"{name}.png"), rgb, ndwi, sar, opt)
        print(f"  {name:24s} usable {rows[-1]['usable_pct']:5.1f}%  "
              f"optical {rows[-1]['optical_water_pct']:5.2f}%  SAR {rows[-1]['sar_water_pct']:5.2f}%  "
              f"P {p_:.3f} R {r_:.3f} IoU {rows[-1]['iou']:.3f}")

    P = TP / (TP + FP) if TP + FP else 0.0
    R = TP / (TP + FN) if TP + FN else 0.0
    pooled = {"sites": len(rows), "tp": TP, "fp": FP, "fn": FN, "tn": TN,
              "precision": round(P, 4), "recall": round(R, 4),
              "f1": round(2 * P * R / (P + R) if P + R else 0.0, 4),
              "iou": round(TP / (TP + FP + FN) if TP + FP + FN else 0.0, 4),
              "pixel_accuracy": round((TP + TN) / max(TP + TN + FP + FN, 1), 4)}
    if rows:
        print(f"  POOLED ({len(rows)} sites): P {P:.3f}  R {R:.3f}  F1 {pooled['f1']:.3f}  "
              f"IoU {pooled['iou']:.3f}  acc {pooled['pixel_accuracy']:.4f}")
    return {"optical_product": os.path.basename(safe), "label": label,
            "unusable_pixel_pct": round(cloud, 2), "pooled": pooled, "per_site": rows}


def main():
    from sarlib import S1Scene
    os.makedirs(OUT, exist_ok=True)
    s1 = sorted(glob.glob(f"{DOWNLOADS}/S1A_IW_GRDH_1SDV_20251230*.SAFE"))
    refs = [(sorted(glob.glob(f"{DOWNLOADS}/S2A_MSIL2A_20251001*T43PGQ*.SAFE")),
             "2025-10-01, 90 days before the SAR scene, cloudy"),
            (sorted(glob.glob(f"{DOWNLOADS}/S2A_MSIL2A_20250315*T43PGQ*.SAFE")),
             "2025-03-15, 290 days before the SAR scene, cloud-free")]
    if not s1 or not any(r[0] for r in refs):
        raise SystemExit("Need the Sentinel-1 2025-12-30 product and a Sentinel-2 T43PGQ product.")
    scene = S1Scene(s1[0])
    print(f"SAR: {os.path.basename(s1[0])[:46]}  track {scene.rel_orbit}")
    print("reference water = Sentinel-2 L2A SCL class 6; cloud/shadow pixels excluded")

    results = []
    for paths, label in refs:
        if not paths:
            print(f"  (missing: {label})"); continue
        tag = os.path.basename(paths[0])[11:19]
        results.append(run_one(scene, paths[0], label, os.path.join(OUT, tag)))

    json.dump({
        "what": "SAR low-backscatter water mask vs Sentinel-2 L2A scene-classification water.",
        "validates": "The water-segmentation step. NOT flood detection -- no labelled "
                     "flood event was available, and none was invented.",
        "sar_product": os.path.basename(s1[0]),
        "reference": "Sentinel-2 L2A SCL class 6 (water); classes 0,1,3,8,9,10 excluded "
                     "as unusable (no-data, saturated, cloud shadow, cloud, cirrus).",
        "why_not_ndwi": "A first pass used raw NDWI on the cloudy 2025-10-01 scene and "
                        "scored poorly; the figures showed NDWI was labelling cloud shadow "
                        "as water and missing a reservoir. The reference was at fault.",
        "caveat": "Both references predate the SAR acquisition by months, and Bengaluru "
                  "tanks shrink between monsoon and dry season, so some disagreement is "
                  "real change. These are a lower bound on agreement.",
        "runs": results,
    }, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    print(f"\nwrote {os.path.relpath(os.path.join(OUT, 'metrics.json'), ROOT)}")


if __name__ == "__main__":
    main()
