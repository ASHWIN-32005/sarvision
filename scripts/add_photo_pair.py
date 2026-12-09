#!/usr/bin/env python3
"""
add_photo_pair.py -- file a before/after FLOOD PHOTOGRAPH pair into
"SAR Images/Flood Extent" in the layout the app expects, and run the photo
flood segmenter on it so you can see what the app will show.

These are ordinary photographs, NOT satellite imagery. They are handled by
src/flood_photo.py (saturation-based segmentation of each photo on its own),
never by src/disaster.py (which thresholds radar backscatter and gives
nonsense on a camera image).

Usage
-----
    python scripts/add_photo_pair.py BEFORE.jpg AFTER.jpg [short-name]

Example
-------
    python scripts/add_photo_pair.py ~/Downloads/a.jpg ~/Downloads/b.jpg krishna_river

Creates:
    SAR Images/Flood Extent/pair_NN_<short-name>/
        NN__1_BEFORE.jpg
        NN__2_AFTER.jpg
        NN__3_DETECTED_BEFORE.png     segmenter output, water in red
        NN__3_DETECTED_AFTER.png
        NN__info.json                 measured water percentage per photo
"""
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FLOOD_DIR = os.environ.get(
    "FLOOD_EXTENT_DIR",
    os.path.expanduser("~/Desktop/SAR Images/Flood Extent"))


def next_index(base: str) -> int:
    n = 0
    if os.path.isdir(base):
        for d in os.listdir(base):
            m = re.match(r"pair_(\d+)", d)
            if m:
                n = max(n, int(m.group(1)))
    return n + 1


def main(before: str, after: str, short: str = "flood") -> int:
    from PIL import Image
    from src import flood_photo as fp

    for p in (before, after):
        if not os.path.isfile(p):
            print(f"error: no such file: {p}")
            return 2

    os.makedirs(FLOOD_DIR, exist_ok=True)
    i = next_index(FLOOD_DIR)
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", short).strip("_") or "flood"
    out = os.path.join(FLOOD_DIR, f"pair_{i:02d}_{safe}")
    os.makedirs(out, exist_ok=True)

    stats = {}
    for tag, src in (("1_BEFORE", before), ("2_AFTER", after)):
        ext = os.path.splitext(src)[1].lower() or ".jpg"
        dst = os.path.join(out, f"{i:02d}__{tag}{ext}")
        shutil.copy2(src, dst)
        img = Image.open(dst).convert("RGB")
        res = fp.segment(img)
        fp.annotate(img, res).save(
            os.path.join(out, f"{i:02d}__3_DETECTED_{tag.split('_')[1]}.png"))
        stats[tag.split("_")[1].lower()] = {
            "file": os.path.basename(dst),
            "water_percent_of_frame": res.water_fraction,
            "region_count": res.region_count,
            "source": os.path.abspath(src),
        }
        print(f"  {tag:9s} water {res.water_fraction}% of frame, "
              f"{res.region_count} region(s)")

    stats["_note"] = ("Percent of frame only. A photograph has no ground scale, "
                      "so hectares cannot be computed. Each photo is segmented "
                      "independently; the two are never differenced.")
    with open(os.path.join(out, f"{i:02d}__info.json"), "w") as fh:
        json.dump(stats, fh, indent=1)
    print(f"created {out}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    sys.exit(main(sys.argv[1], sys.argv[2],
                  sys.argv[3] if len(sys.argv) > 3 else "flood"))
