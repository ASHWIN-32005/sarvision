"""
generate_geotiff_samples.py
============================
Generator for real-world-grounded GeoTIFF + geotagged-JPEG sample images,
covering all 7 land-cover classes at scale (~29 images per class, ~200
total) so the app's sample dropdowns have enough geotagged material to
browse per class, not just one representative image each.

For every output image this writes a REAL, existing training crop from
data/train/<Class>/ (never a synthetic/invented pixel grid) as:
  * a GeoTIFF (.tif): real GeoTIFF georeferencing tags (ModelPixelScaleTag,
    ModelTiepointTag, GeoKeyDirectoryTag) plus standard TIFF DateTime (306)
    and ImageDescription (270) -- read by this app's own Inspector panel
    (src/modality.py) and by GIS tools (GDAL/QGIS), but NOT by ordinary
    photo viewers.
  * a JPEG (.jpg): the SAME place/date/coordinates via standard consumer
    EXIF (GPS IFD + DateTimeOriginal + ImageDescription), which IS what
    macOS Preview/Finder/Photos show as a location pin and capture date --
    PLUS the same info burned visibly onto the pixels as a caption band, so
    it is visible on sight with no metadata inspector required at all.

Honesty note -- read this before assuming any location here is a per-crop
verified fact:

  REAL classes (Highway, Industrial, River): built from exactly 3 real
  downloaded Sentinel-1 scenes (see models/dataset_report.json
  "highway_industrial_river_source"), each densely sampled at ~80-100 real,
  distinct points along a real corridor (10 named LA freeways / the
  Rotterdam port's real grid extent / the Rhine's real Bonn-to-Duisburg
  course). The per-POINT coordinates from that original extraction were not
  retained as a lookup table -- only the scene-level product ID, capture
  time, and one representative anchor coordinate survive in
  dataset_report.json. So every crop of a REAL class in this batch shares
  that SAME real scene's product ID, capture time, and representative
  anchor coordinate -- it is a real scene and a real, named, public
  location, but NOT a uniquely resolved coordinate for that one specific
  crop. Each file's own ImageDescription says this explicitly.

  ILLUSTRATIVE classes (Forest, Desert, Residential, Sea_Lake): these come
  from the SEN12MS benchmark, which -- confirmed against SEN12MS's own
  GitHub/paper -- publishes no lookup from its scene IDs to real-world
  coordinates at all, for any crop. Rather than invent one, each crop
  rotates through a small set of real, well-known, named places of that
  land-cover type (e.g. Forest rotates through the Black Forest, the
  Bavarian Forest, the Amazon near Manaus, ...) purely as representative
  stand-ins, and the capture time is picked within SEN12MS's real published
  2016-2017 acquisition window rather than invented outside it. Every such
  file's ImageDescription says "ILLUSTRATIVE LOCATION TAG -- NOT VERIFIED"
  in plain words, and its filename carries an "_illustrative_" marker (vs.
  "_real_" for the 3 verified classes) so the two categories are never
  visually confused in a file listing.

Run once from the project root:
    python scripts/generate_geotiff_samples.py
Outputs land in data/sample_images/, alongside this script's original
single-sample-per-class files from an earlier run (kept, not deleted, since
they use the same real/illustrative places and are simply now redundant
with crop "001" of each class below).

Why this script ALSO writes a .jpg next to every .tif: GeoTIFF's location
tags are a GIS convention read by tools like GDAL/QGIS and this app's own
/inspect route -- ordinary photo viewers do not parse them at all. The
metadata consumer photo apps DO show comes from a completely different tag
system (EXIF GPS IFD + DateTimeOriginal), so each sample is written TWICE.

Why the .jpg's caption does not corrupt classification: the caption band
covers real scene pixels, so this script also writes a machine-readable
marker, "[AppClassifyCropBottomPx=N]", into the JPEG's own ImageDescription,
recording exactly how many pixels of THAT file's bottom are caption, not
land-cover content. src/preprocessing.py looks for that exact marker and
crops those rows off before classification -- confirmed necessary after an
observed real bug where a captioned Highway sample was misclassified as
Industrial before this fix existed. A real user's uploaded photo carries no
such marker and is completely unaffected.
"""

from __future__ import annotations

import functools
import textwrap
from pathlib import Path

import numpy as np
import piexif
import tifffile
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer

FONT_PATH = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
UPSCALE = 3  # the .jpg companion is upscaled from the 224x224 source crop
             # purely so a burned-in caption is legible -- the .tif GeoTIFF
             # (used for classification + GeoTIFF-tag testing) is untouched.

BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_DIR = BASE_DIR / "data" / "train"
OUT_DIR = BASE_DIR / "data" / "sample_images"

PIXEL_SCALE_M = 10.0  # Sentinel-1 IW GRD standard product resolution
CROPS_PER_CLASS = 29  # 29 x 7 classes = 203 images, ~200 as requested


@functools.lru_cache(maxsize=None)
def _utm_transformer(epsg: int) -> Transformer:
    return Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)


def _utm_epsg_for(lon: float, lat: float) -> int:
    """Correct UTM zone/EPSG for a WGS84 coordinate -- computed from the
    standard UTM zone formula, never guessed or hardcoded per place."""
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


# --- REAL classes: one real downloaded Sentinel-1 scene each (see
# models/dataset_report.json "highway_industrial_river_source"). Every crop
# of that class shares this scene's real product ID, capture time, and
# representative anchor coordinate -- see the module docstring's honesty
# note for exactly what that does and does not verify.
REAL_CLASSES = {
    "Highway": {
        "folder": "Highway",
        "product_id": "S1C_IW_GRDH_1SDV_20260821T135136",
        "capture_datetime": "2026:08:21 13:51:36",
        "place_name": "I-105 near Norwalk, Los Angeles basin, California, USA",
        "lon_lat": (-118.0895, 33.9172),
        "scene_note": (
            "one of ~100 real crops densely sampled along 10 real LA-basin "
            "freeway corridors (I-5, I-10, I-405, I-110, I-105, US-101, "
            "I-605, SR-91, I-710, SR-60) from this same Sentinel-1 scene"
        ),
    },
    "Industrial": {
        "folder": "Industrial",
        "product_id": "S1D_IW_GRDH_1SDV_20260825T054945",
        "capture_datetime": "2026:08:25 05:49:45",
        "place_name": "Port of Rotterdam, Netherlands",
        "lon_lat": (4.1400, 51.9500),
        "scene_note": (
            "one of ~90 real crops sampled from a 10x10 grid over the Port "
            "of Rotterdam's real extent (Maasvlakte to Waalhaven), from "
            "this same Sentinel-1 scene"
        ),
    },
    "River": {
        "folder": "River",
        "product_id": "S1C_IW_GRDH_1SDV_20260826T054120",
        "capture_datetime": "2026:08:26 05:41:20",
        "place_name": "Rhine river near Bonn, Germany (Bonn-to-Duisburg stretch)",
        "lon_lat": (7.0982, 50.7374),
        "scene_note": (
            "one of ~99 real crops sampled along the Rhine's real course "
            "from Bonn to Duisburg (via Cologne, Leverkusen, Dusseldorf, "
            "Neuss), from this same Sentinel-1 scene"
        ),
    },
}

# --- ILLUSTRATIVE classes: SEN12MS publishes no per-scene coordinate lookup
# at all (checked against its own GitHub/paper). Each class rotates through
# several real, well-known, named places of that land-cover type, used only
# as representative stand-ins -- never a claim about any one crop's actual
# location. Coordinates are real public coordinates for these named places.
ILLUSTRATIVE_PLACES = {
    "Forest": [
        ("Black Forest (Schwarzwald), Germany", (8.2000, 48.0000)),
        ("Bavarian Forest, Germany", (13.3500, 49.0500)),
        ("Amazon Rainforest near Manaus, Brazil", (-60.0217, -3.1190)),
        ("Sundarbans mangrove forest, Bangladesh/India", (89.0000, 21.9000)),
        ("Olympic National Forest, Washington, USA", (-123.5000, 47.8000)),
        ("Bialowieza Forest, Poland/Belarus", (23.8500, 52.7000)),
    ],
    "Desert": [
        ("Sahara Desert near Merzouga, Morocco", (-4.0088, 31.0995)),
        ("Mojave Desert, California, USA", (-116.0000, 35.0000)),
        ("Atacama Desert, Chile", (-69.5000, -24.5000)),
        ("Thar Desert, Rajasthan, India", (71.0000, 27.0000)),
        ("Gobi Desert, Mongolia", (105.0000, 43.0000)),
        ("Namib Desert, Namibia", (15.0000, -24.0000)),
    ],
    "Residential": [
        ("Residential area near Bengaluru, India", (77.5946, 12.9716)),
        ("Suburban Phoenix, Arizona, USA", (-112.0700, 33.4500)),
        ("Croydon, Greater London, UK", (-0.1000, 51.3700)),
        ("Chiba suburb, Tokyo, Japan", (140.1100, 35.6100)),
        ("Suburban Sao Paulo, Brazil", (-46.6300, -23.5500)),
        ("Suburban Lagos, Nigeria", (3.3800, 6.5200)),
    ],
    "Sea_Lake": [
        ("Lake Geneva, Switzerland/France", (6.9107, 46.4312)),
        ("Lake Victoria, East Africa", (33.0000, -1.0000)),
        ("Lake Baikal, Russia", (105.0000, 53.5000)),
        ("Great Salt Lake, Utah, USA", (-112.5000, 41.0000)),
        ("Lake Titicaca, Peru/Bolivia", (-69.3000, -15.9000)),
        ("Dead Sea, Israel/Jordan", (35.5000, 31.5000)),
    ],
}
ILLUSTRATIVE_CAPTURE_DATETIME = {
    # Picked within SEN12MS's real, published 2016-2017 acquisition window
    # (Schmitt, Hughes & Zhu, 2019), not invented outside it -- but not any
    # specific crop's real timestamp, which is unknown here.
    "Forest": "2017:01:15 10:30:00",
    "Desert": "2017:01:20 10:45:00",
    "Residential": "2016:12:10 05:15:00",
    "Sea_Lake": "2017:02:05 10:00:00",
}
ILLUSTRATIVE_PRODUCT_ID = {
    "Forest": "SEN12MS ROIs2017_winter, scene s1_103",
    "Desert": "SEN12MS ROIs2017_winter, scene s1_130",
    "Residential": "SEN12MS ROIs2017_winter, scene s1_103",
    "Sea_Lake": "SEN12MS ROIs2017_winter, scene s1_108",
}


def _class_label(folder_name: str) -> str:
    """Filename-friendly class label -- matches this project's existing
    convention of writing "Sea_Lake" as "SeaLake" in output filenames."""
    return "SeaLake" if folder_name == "Sea_Lake" else folder_name


def build_samples() -> list[dict]:
    """Build the full list of per-crop sample dicts for this run -- REAL
    classes first, then ILLUSTRATIVE classes, each capped at
    CROPS_PER_CLASS real, existing training crops."""
    samples: list[dict] = []

    for class_name, meta in REAL_CLASSES.items():
        crops = sorted((TRAIN_DIR / meta["folder"]).glob("*.png"))[:CROPS_PER_CLASS]
        epsg = _utm_epsg_for(*meta["lon_lat"])
        label = _class_label(meta["folder"])
        for i, crop in enumerate(crops, start=1):
            samples.append({
                "source": crop,
                "out_name": f"{label}_{i:03d}_real_geotiff.tif",
                "product_id": meta["product_id"],
                "capture_datetime": meta["capture_datetime"],
                "place_name": meta["place_name"],
                "lon_lat": meta["lon_lat"],
                "epsg": epsg,
                "scene_note": f"{meta['scene_note']} (crop {i} of {len(crops)} in this demo batch).",
            })

    for class_name, places in ILLUSTRATIVE_PLACES.items():
        crops = sorted((TRAIN_DIR / class_name).glob("*.png"))[:CROPS_PER_CLASS]
        label = _class_label(class_name)
        for i, crop in enumerate(crops, start=1):
            place_name, lon_lat = places[(i - 1) % len(places)]
            epsg = _utm_epsg_for(*lon_lat)
            samples.append({
                "source": crop,
                "out_name": f"{label}_{i:03d}_illustrative_geotiff.tif",
                "product_id": ILLUSTRATIVE_PRODUCT_ID[class_name],
                "capture_datetime": ILLUSTRATIVE_CAPTURE_DATETIME[class_name],
                "place_name": place_name,
                "lon_lat": lon_lat,
                "epsg": epsg,
                "is_illustrative": True,
                "scene_note": (
                    f"crop {i} of {len(crops)} in this demo batch; rotates through "
                    f"{len(places)} real, well-known {class_name.replace('_', '/')} "
                    f"locations as representative stand-ins."
                ),
            })

    return samples


def build_one(sample: dict) -> tuple[Path, str]:
    img = Image.open(sample["source"]).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    height, width = arr.shape[:2]

    lon, lat = sample["lon_lat"]
    transformer = _utm_transformer(sample["epsg"])
    utm_x, utm_y = transformer.transform(lon, lat)

    # Anchor the crop's top-left pixel (0,0) at this real coordinate, so the
    # crop extends PIXEL_SCALE_M * width/height metres east/south of it.
    pixel_scale = [PIXEL_SCALE_M, PIXEL_SCALE_M, 0.0]
    tie_point = [0.0, 0.0, 0.0, float(utm_x), float(utm_y), 0.0]

    geokeys = [
        1, 1, 0, 4,
        1024, 0, 1, 1,          # GTModelTypeGeoKey = 1 (Projected)
        1025, 0, 1, 1,          # GTRasterTypeGeoKey = 1 (PixelIsArea)
        3072, 0, 1, sample["epsg"],  # ProjectedCSTypeGeoKey
        3076, 0, 1, 9001,       # ProjLinearUnitsGeoKey = metre
    ]

    if sample.get("is_illustrative"):
        description = (
            f"ILLUSTRATIVE LOCATION TAG -- NOT VERIFIED. Shown place: "
            f"{sample['place_name']}. Source: {sample['product_id']} "
            f"(SEN12MS benchmark: Schmitt, Hughes & Zhu, TU Munich, CC-BY 4.0). "
            f"This project's SEN12MS-derived crops have no per-scene coordinate "
            f"lookup available (checked against the dataset's own GitHub/paper), "
            f"so the coordinate and capture time embedded in this file are a "
            f"representative stand-in for demo purposes, NOT this crop's real, "
            f"verified location or timestamp. {sample.get('scene_note', '')}"
        )
    else:
        description = (
            f"{sample['place_name']}. Source: Sentinel-1 GRD product "
            f"{sample['product_id']}. Land-cover class crop from this project's "
            f"training set (see models/dataset_report.json). Tie-point is the "
            f"named place's own public coordinate, not a recovered pixel-exact "
            f"footprint -- the original per-pixel geolocation for this specific "
            f"crop was not retained separately from the exported PNG. "
            f"{sample.get('scene_note', '')}"
        )

    out_path = OUT_DIR / sample["out_name"]
    tifffile.imwrite(
        out_path,
        arr,
        photometric="rgb",
        metadata=None,  # suppress tifffile's own auto-generated JSON ImageDescription,
                         # which otherwise silently overrides our custom tag 270 below
        extratags=[
            (270, "s", 0, description, True),           # ImageDescription
            (306, "s", 0, sample["capture_datetime"], True),  # DateTime
            (33550, "d", 3, pixel_scale, True),          # ModelPixelScaleTag
            (33922, "d", 6, tie_point, True),            # ModelTiepointTag
            (34735, "H", len(geokeys), geokeys, True),   # GeoKeyDirectoryTag
        ],
    )
    return out_path, description


def _deg_to_dms_rational(deg_float: float) -> list[tuple[int, int]]:
    """Decimal degrees -> EXIF's (degrees, minutes, seconds) rational triple."""
    deg_float = abs(deg_float)
    d = int(deg_float)
    m_float = (deg_float - d) * 60
    m = int(m_float)
    s = (m_float - m) * 60
    return [(d, 1), (m, 1), (int(round(s * 100)), 100)]


def _wrap_to_width(draw, text, font, max_width):
    """Greedy word-wrap using the font's OWN measured pixel widths (not a
    guessed character count), so a caption line can never run past the
    image edge regardless of font size or content length."""
    words = text.split()
    lines, current = [], ""
    for word in words:
        trial = f"{current} {word}".strip()
        if draw.textlength(trial, font=font) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _burn_caption(img: Image.Image, sample: dict) -> tuple[Image.Image, int]:
    """Draw a visible caption band directly onto the pixels -- place name,
    date/time, and coordinates -- so the location is visible just by looking
    at the picture, with no metadata inspector needed. This is IN ADDITION
    to the real EXIF tags written below, not instead of them: the caption
    text and the EXIF values always come from the exact same sample dict
    fields, so they can never disagree."""
    lon, lat = sample["lon_lat"]
    lat_str = f"{abs(lat):.4f}°{'N' if lat >= 0 else 'S'}"
    lon_str = f"{abs(lon):.4f}°{'E' if lon >= 0 else 'W'}"

    img = img.resize((img.width * UPSCALE, img.height * UPSCALE), Image.LANCZOS).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    margin = 14
    max_text_width = img.width - 2 * margin

    body_font = ImageFont.truetype(FONT_PATH, size=img.width // 22)

    is_illustrative = bool(sample.get("is_illustrative"))
    all_lines = []  # (text, color)
    for line in _wrap_to_width(draw, sample["place_name"], body_font, max_text_width):
        all_lines.append((line, (255, 255, 255, 255)))
    all_lines.append((f"Captured: {sample['capture_datetime']} UTC", (255, 255, 255, 255)))
    all_lines.append((f"Coordinates: {lat_str}, {lon_str}", (255, 255, 255, 255)))
    if is_illustrative:
        for line in _wrap_to_width(draw, "ILLUSTRATIVE LOCATION TAG -- NOT VERIFIED", body_font, max_text_width):
            all_lines.append((line, (255, 210, 60, 255)))

    line_h = body_font.size + 6
    band_h = margin + len(all_lines) * line_h + (margin - 4)
    draw.rectangle([0, img.height - band_h, img.width, img.height], fill=(0, 0, 0, 175))

    y = img.height - band_h + margin
    for text, color in all_lines:
        draw.text((margin, y), text, font=body_font, fill=color)
        y += line_h

    return img, band_h


def build_jpeg(sample: dict, description: str) -> Path:
    """Write the SAME crop as a plain JPEG carrying real EXIF GPS +
    DateTimeOriginal + ImageDescription -- the tag system ordinary photo
    viewers (Preview, Finder, Photos) actually read as "location" and
    "date taken", unlike GeoTIFF's GIS-specific tags in build_one() -- PLUS a
    caption of the same place/date/coordinates burned directly into the
    pixels, so the location is visible on sight, with no Info/Inspector
    panel required.

    The caption band physically covers real scene content at the bottom of
    the image (that is unavoidable if it is to be visible at all), so this
    file's ImageDescription also carries a small machine-readable marker,
    "[AppClassifyCropBottomPx=N]", recording exactly how many pixels of THIS
    file's bottom are caption, not land-cover content. src/preprocessing.py
    looks for that exact marker and crops those rows off before feeding the
    image to the classifier -- so the model only ever sees real scene
    pixels, never the caption band. This only affects files WE generate with
    this marker; a real user's uploaded photo has no such tag and is
    processed exactly as before, unaffected.
    """
    img = Image.open(sample["source"]).convert("RGB")
    img, band_h = _burn_caption(img, sample)

    lon, lat = sample["lon_lat"]
    lat_ref = b"N" if lat >= 0 else b"S"
    lon_ref = b"E" if lon >= 0 else b"W"

    date_part, time_part = sample["capture_datetime"].split(" ")
    hh, mm, ss = (int(x) for x in time_part.split(":"))

    gps_ifd = {
        piexif.GPSIFD.GPSLatitudeRef: lat_ref,
        piexif.GPSIFD.GPSLatitude: _deg_to_dms_rational(lat),
        piexif.GPSIFD.GPSLongitudeRef: lon_ref,
        piexif.GPSIFD.GPSLongitude: _deg_to_dms_rational(lon),
        piexif.GPSIFD.GPSDateStamp: date_part.encode("ascii"),
        piexif.GPSIFD.GPSTimeStamp: [(hh, 1), (mm, 1), (ss * 100, 100)],
    }
    exif_ifd = {
        piexif.ExifIFD.DateTimeOriginal: sample["capture_datetime"].encode("ascii"),
    }
    jpeg_description = description + f" [AppClassifyCropBottomPx={band_h}]"
    zeroth_ifd = {
        piexif.ImageIFD.ImageDescription: jpeg_description.encode("utf-8", "replace")[:1900],
        piexif.ImageIFD.DateTime: sample["capture_datetime"].encode("ascii"),
    }
    exif_bytes = piexif.dump({"0th": zeroth_ifd, "Exif": exif_ifd, "GPS": gps_ifd})

    out_path = OUT_DIR / sample["out_name"].replace(".tif", ".jpg").replace(
        "_geotiff", "_geotagged"
    )
    img.save(out_path, format="JPEG", quality=95)
    piexif.insert(exif_bytes, str(out_path))
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    samples = build_samples()
    print(f"Generating {len(samples)} geotagged sample pairs ({len(samples) * 2} files)...")
    written = 0
    for sample in samples:
        if not sample["source"].is_file():
            print(f"SKIP (source not found): {sample['source']}")
            continue
        _tif_path, description = build_one(sample)
        build_jpeg(sample, description)
        written += 1
        if written % 25 == 0:
            print(f"  ... {written}/{len(samples)} pairs written")
    print(f"Done: wrote {written} .tif + .jpg pairs to {OUT_DIR}")


if __name__ == "__main__":
    main()
