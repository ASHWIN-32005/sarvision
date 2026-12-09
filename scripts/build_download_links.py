#!/usr/bin/env python3
"""
build_download_links.py -- a per-image download table for SAMPLE_IMAGES.md.

Every image under sample_images/ gets a direct raw.githubusercontent link, so
anyone can download one and upload it to the app without cloning the repo.
Each row carries the source dataset and licence, so where an image came from
travels with the link.

    python scripts/build_download_links.py OWNER/REPO [BRANCH]
    python scripts/build_download_links.py ashwin/sarvision main
"""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(ROOT, "sample_images")
OUT = os.path.join(ROOT, "SAMPLE_IMAGES.md")

# folder prefix -> (what it is, source, licence)
GROUPS = {
    "flood_sar_pakistan2022": (
        "Sentinel-1 before/after pairs, 2022 Pakistan floods — same ground footprint",
        "SAR \u2014 Sentinel-1 C-band, VV/VH",
        "Kuro Siwo", "MIT",
        "Flood Extent panel, **Satellite (SAR)** mode. Upload the `__1_BEFORE` "
        "file as Before and the `__2_AFTER` file as After."),
    "flood_photos_aider": (
        "Real aerial photographs of real floods, and non-flood controls",
        "Optical \u2014 ordinary RGB photographs from aircraft/drone",
        "AIDER", "CC BY 4.0",
        "Flood Extent panel, **Photograph** mode. A single image in the After "
        "box is enough — Before is optional there."),
    "land_cover_sar": (
        "Land-cover tiles for the seven classes the model predicts — "
        "**SAR (radar)** imagery",
        "SAR \u2014 Sentinel-1 C-band, VV/VH, pseudo-RGB",
        "SEN12MS and ESA Copernicus Sentinel-1", "CC BY 4.0 / Copernicus open licence",
        "Classify & Explain panel. Upload one image to get a class, a "
        "confidence and a Grad-CAM overlay. These are what the dual-branch "
        "model's SAR branch was trained on."),
    "land_cover_optical": (
        "Land-cover tiles for six of the seven classes — "
        "**optical (visible-light)** imagery, so both modalities of this "
        "multi-source project are represented",
        "Optical \u2014 Sentinel-2 RGB bands (B4/B3/B2)",
        "EuroSAT", "MIT",
        "Classify & Explain panel, same as the SAR tiles. **No Desert folder:** "
        "EuroSAT has no Desert class, and the only optical Desert images in the "
        "project are RESISC45, which is research-use-only and is therefore not "
        "redistributed here."),
}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    slug = sys.argv[1].strip("/")
    branch = sys.argv[2] if len(sys.argv) > 2 else "main"
    base = f"https://raw.githubusercontent.com/{slug}/{branch}"

    L = ["# Sample images — direct download links\n",
         "Every image below is in this repository. Click a link to download it,",
         "then upload it to the app. No clone needed.\n",
         f"Links point at `{slug}` on branch `{branch}`.\n",
         "**Licences differ by set — see the heading of each section and",
         "`ATTRIBUTION.md`.** These are third-party datasets, not our images.\n"]

    total = 0
    for group in sorted(os.listdir(SAMPLES)):
        gdir = os.path.join(SAMPLES, group)
        if not os.path.isdir(gdir):
            continue
        what, modality, src, lic, how = GROUPS.get(
            group, (group, "see ATTRIBUTION.md", "see ATTRIBUTION.md",
                    "see ATTRIBUTION.md", ""))
        files = []
        for dp, _, fs in os.walk(gdir):
            for f in sorted(fs):
                if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg"):
                    files.append(os.path.relpath(os.path.join(dp, f), ROOT))
        if not files:
            continue
        total += len(files)
        L.append(f"\n## {group}  — {len(files)} images\n")
        L.append(f"{what}\n")
        L.append(f"**Modality:** {modality}\n")
        L.append(f"**Source:** {src}  **Licence:** {lic}\n")
        if how:
            L.append(f"**How to use:** {how}\n")
        L.append("| image | download |")
        L.append("|---|---|")
        for rel in files:
            url = f"{base}/{rel.replace(os.sep, '/')}"
            L.append(f"| `{os.path.basename(rel)}` | [download]({url}) |")

    L.append(f"\n---\n\n**{total} images linked.** Full provenance for every "
             f"image set, including ones not redistributed here, is in "
             f"`IMAGE_INDEX.md`.\n")
    open(OUT, "w").write("\n".join(L) + "\n")
    print(f"wrote SAMPLE_IMAGES.md — {total} images linked against {slug}@{branch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
