#!/usr/bin/env python3
"""
build_image_index.py -- inventory every image, with where it came from.

Transparency: for each image set, record the count, the originating dataset,
the licence, and the upstream URL. Filenames encode provenance in this project
(ROIs2017_* is SEN12MS, eurosat_* is EuroSAT, and so on), so the source is
derived from the file itself rather than asserted.

Writes IMAGE_INDEX.md next to the project.
"""
import csv, collections, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAR = os.environ.get("SAR_IMAGES", os.path.expanduser("~/Desktop/SAR Images"))
OUT = os.path.join(ROOT, "IMAGE_INDEX.md")

# filename prefix -> (dataset, licence, upstream url)
SOURCES = [
    (r"^ROIs\d+_", ("SEN12MS", "CC BY 4.0",
                    "https://mediatum.ub.tum.de/1474000")),
    (r"^eurosat_", ("EuroSAT", "MIT",
                    "https://github.com/phelber/EuroSAT")),
    (r"^resisc45_", ("NWPU-RESISC45", "research use only — check before redistributing",
                     "https://gcheng-nwpu.github.io/")),
    (r"^S1_real_", ("Sentinel-1 GRD (ESA Copernicus), processed here",
                    "Copernicus open licence",
                    "https://dataspace.copernicus.eu/")),
    (r"^pakistan2022_", ("Kuro Siwo (2022 Pakistan floods)", "MIT",
                         "https://github.com/Orion-AI-Lab/KuroSiwo")),
    (r"^flood_\d+", ("AIDER — flooded_areas", "CC BY 4.0",
                     "https://zenodo.org/records/3888300")),
    (r"^normal_\d+", ("AIDER — normal", "CC BY 4.0",
                      "https://zenodo.org/records/3888300")),
    (r"^NISAR_", ("NISAR sample products (NASA/ISRO)", "NASA open data",
                  "https://nisar.jpl.nasa.gov/")),
    # Crops this project cut from Copernicus scenes. The place name in the
    # filename is the scene location, so provenance stays readable.
    (r"^(river|industrial_grid|holdout_)", 
     ("derived in this project from Sentinel-1/2 scenes (ESA Copernicus)",
      "Copernicus open licence",
      "https://dataspace.copernicus.eu/")),
    (r"^[A-Za-z_]+__[a-z]+\d+_(SAR|OPT)",
     ("derived in this project — paired SAR/optical crops from Copernicus scenes",
      "Copernicus open licence",
      "https://dataspace.copernicus.eu/")),
]
UNKNOWN = ("not identified from the filename", "unknown — verify before publishing", "")


def classify(name):
    for pat, info in SOURCES:
        if re.match(pat, name):
            return info
    return UNKNOWN


def walk(base):
    out = collections.defaultdict(lambda: collections.Counter())
    for dirpath, _, files in os.walk(base):
        imgs = [f for f in files
                if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")]
        if not imgs:
            continue
        rel = os.path.relpath(dirpath, base)
        for f in imgs:
            out[rel][classify(f)] += 1
    return out


def main():
    if not os.path.isdir(SAR):
        print(f"not found: {SAR}  (set SAR_IMAGES)")
        return 2
    tree = walk(SAR)

    L = ["# Image index — what each set is and where it came from\n",
         "Every image set used by this project, with its originating dataset, ",
         "licence and upstream link. Sources are derived from the filenames, ",
         "which encode provenance in this project.\n",
         "**Before redistributing any of these, check the licence column.** ",
         "Some source datasets permit research use but not republication.\n"]

    grand = collections.Counter()
    for folder in sorted(tree):
        total = sum(tree[folder].values())
        L.append(f"\n## `{folder}`  — {total} images\n")
        L.append("| source dataset | images | licence | upstream |")
        L.append("|---|---:|---|---|")
        for (ds, lic, url), n in sorted(tree[folder].items(), key=lambda kv: -kv[1]):
            link = f"[link]({url})" if url else "—"
            L.append(f"| {ds} | {n} | {lic} | {link} |")
            grand[(ds, lic, url)] += n

    L.append("\n## Totals across every folder\n")
    L.append("| source dataset | images | licence | upstream |")
    L.append("|---|---:|---|---|")
    for (ds, lic, url), n in sorted(grand.items(), key=lambda kv: -kv[1]):
        link = f"[link]({url})" if url else "—"
        L.append(f"| **{ds}** | **{n}** | {lic} | {link} |")
    L.append(f"\n**{sum(grand.values())} images in total.**\n")

    open(OUT, "w").write("\n".join(L) + "\n")
    print(f"wrote {os.path.relpath(OUT, ROOT)}")
    for (ds, lic, url), n in sorted(grand.items(), key=lambda kv: -kv[1]):
        print(f"  {n:6d}  {ds}  [{lic}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
