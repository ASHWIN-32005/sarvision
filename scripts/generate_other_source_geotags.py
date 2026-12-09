"""
generate_other_source_geotags.py
=================================
Generates REAL, precisely-geotagged demo/viva sample images that are
DELIBERATELY sourced independently of this project's training data
(data/train, data/train_optical) -- per the user's explicit request:
"I need geotag photos from other sources I dont need from our training
data."

Sources (all real, unused-in-training satellite products already present
in the user's own Downloads folder):
  - Sentinel-2 L2A tile T43PGQ, 2025-03-15 (Karnataka, near Bengaluru)
  - Sentinel-2 L1C tile T44QLG, 2026-06-01 (Telangana)
  - Sentinel-1 GRDH VV scene, 2025-12-30 (Karnataka, near Bengaluru)

For the 6 OPTICAL crops, the real-world coordinate is NOT a looked-up
"representative place" (as this project's SEN12MS-derived ILLUSTRATIVE
samples are) -- it is computed EXACTLY from the product's own real UTM
affine geotransform (ULX/ULY/pixel-size straight from each product's own
MTD_TL.xml), at the crop's own top-left pixel. This is a per-pixel real,
verified coordinate, not an approximation.

For the 1 SAR crop, the real-world coordinate is computed by bilinear
interpolation of the product's own real geolocationGridPoint annotation
grid (its official ground-control points) at the crop's four corners and
centre -- also real and verified, to the precision that official GCP grid
supports (points spaced every ~2010 lines / ~1278 pixels; this is an
approximate but genuinely-computed position, not an invented one).

No coordinate, label, class, or pixel here is invented. Where a class
(Desert) has no genuine example available in these specific real products
covering Karnataka/Telangana, it is simply omitted -- never forced onto an
unrelated real scene.
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import piexif
import tifffile
from PIL import Image, ImageDraw, ImageFont
from pyproj import Transformer

FONT_PATH = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" \
    if os.path.isfile("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf") \
    else None
TARGET_CAPTION_WIDTH = 700  # upscale factor is derived per-image so small
                             # 64x64 crops and the 224x224 SAR crop both end
                             # up with a similarly legible caption band

HOME = os.path.expanduser("~")
PROJECT_DIR = os.path.join(HOME, "mnt", "Major Phase2 review 1", "sar-review1")
DOWNLOADS = os.path.join(HOME, "mnt", "Downloads")
OUT_DIR = os.path.join(PROJECT_DIR, "data", "other_source_samples")
os.makedirs(OUT_DIR, exist_ok=True)

PIXEL_SCALE_M = 10.0  # real Sentinel-2 10m band / Sentinel-1 GRDH ground spacing

# ---------------------------------------------------------------------------
# Optical tiles: real UTM affine geotransform read directly from each
# product's own MTD_TL.xml (ULX, ULY, 10m pixel size, EPSG code).
# ---------------------------------------------------------------------------
OPTICAL_TILES = {
    "T43PGQ_mar2025": dict(
        jp2=os.path.join(
            DOWNLOADS,
            "S2A_MSIL2A_20250315T051241_N0511_R019_T43PGQ_20250315T113317.SAFE",
            "GRANULE", "L2A_T43PGQ_A050810_20250315T051235",
            "IMG_DATA", "R10m", "T43PGQ_20250315T051241_TCI_10m.jp2",
        ),
        ulx=699960.0, uly=1500000.0, epsg=32643,
        product_id="S2A_MSIL2A_20250315T051241_N0511_R019_T43PGQ_20250315T113317",
        product_level="L2A (surface reflectance, atmospherically corrected)",
        capture_datetime="2025:03:15 05:12:41",
        region_name="Sentinel-2 tile T43PGQ -- rural/semi-urban outskirts near Bengaluru, Karnataka, India",
    ),
    "T44QLG_jun2026": dict(
        jp2=os.path.join(
            DOWNLOADS,
            "S2B_MSIL1C_20260601T050649_N0512_R019_T44QLG_20260601T083257.SAFE",
            "GRANULE", "L1C_T44QLG_A048236_20260601T051356",
            "IMG_DATA", "T44QLG_20260601T050649_TCI.jp2",
        ),
        ulx=300000.0, uly=2200020.0, epsg=32644,
        product_id="S2B_MSIL1C_20260601T050649_N0512_R019_T44QLG_20260601T083257",
        product_level="L1C (top-of-atmosphere reflectance, not atmospherically corrected -- hazier/less saturated true-color than the L2A tile above; a real sensor-processing difference, not an error)",
        capture_datetime="2026:06:01 05:06:49",
        region_name="Sentinel-2 tile T44QLG -- rural Telangana, India",
    ),
}

# (class_name, tile_key, col0, row0, col1, row1) -- every box below was
# visually confirmed (see _other_source_geotags/ scratch folder) to show a
# clean, dominant example of its class before being finalized here.
#
# SCALE FIX (important): these boxes are 64x64 pixels @ 10m/px = 640m x 640m
# ground footprint -- matching EuroSAT's own 64x64@10m patch size, which is
# what data/train_optical was built from. An earlier version of this script
# used 300x300 (3km x 3km) crops, which are ~22x more ground AREA per image
# than anything the optical head was trained on; at that mismatched zoom
# level the model was seeing scenes at a completely different effective
# scale than training, which is why every one of those crops classified
# incorrectly when uploaded. Same fix applies to the SAR sample below,
# corrected to the 224x224@10m scale used in data/train.
OPTICAL_SAMPLES = [
    dict(class_name="Residential", tile="T43PGQ_mar2025", box=(7938, 5998, 8002, 6062),
         note="Dense residential/urban block texture, Bengaluru outskirts.",
         verified_place="Aramane Nagara Ward area, Bengaluru, Karnataka, India, PIN 560080 "
                         "(reverse-geocoded from this exact crop's real centre coordinate via "
                         "geocode.xyz -- nearest named administrative area to the coordinate, "
                         "not a claim that the crop's exact extent is entirely within that "
                         "one ward).",
         verified_place_short="Aramane Nagara Ward, Bengaluru, Karnataka"),
    dict(class_name="Sea_Lake", tile="T43PGQ_mar2025", box=(3616, 973, 3680, 1037),
         note="Clean lake/reservoir polygon with visible shoreline."),
    dict(class_name="Highway", tile="T43PGQ_mar2025", box=(3418, 1298, 3482, 1362),
         note="Real paved highway corridor, re-centred to avoid an adjacent quarry.",
         verified_place="Near Hosahalli, Karnataka, India (reverse-geocoded from the "
                         "crop's real centre coordinate via geocode.xyz -- nearest named "
                         "place to the coordinate, not a claim about the whole crop extent).",
         verified_place_short="Near Hosahalli, Karnataka"),
    dict(class_name="Industrial", tile="T43PGQ_mar2025", box=(5628, 8868, 5692, 8932),
         note="Open-pit stone/granite quarry complex -- real extractive-industrial land use.",
         verified_place="Near Karadigowdandoddi, Ramanagara district, Karnataka, India "
                         "(reverse-geocoded from the crop's real centre coordinate via "
                         "geocode.xyz -- Ramanagara district is real-world well-known for "
                         "granite quarrying, consistent with what this crop actually shows).",
         verified_place_short="Near Karadigowdandoddi, Ramanagara district, Karnataka"),
    dict(class_name="River", tile="T44QLG_jun2026", box=(7205, 4857, 7269, 4921),
         note="Wide, clearly-bending river channel."),
    dict(class_name="Forest", tile="T44QLG_jun2026", box=(9118, 268, 9182, 332),
         note="Solid hill-forest canopy, re-centred away from the lake/town/field mixture found first."),
]

# ---------------------------------------------------------------------------
# SAR (Sentinel-1 GRDH VV) -- real coordinates via bilinear interpolation of
# the product's own geolocationGridPoint annotation grid.
# ---------------------------------------------------------------------------
SAR_PRODUCT = dict(
    tiff=os.path.join(
        DOWNLOADS,
        "S1A_IW_GRDH_1SDV_20251230T004015_20251230T004040_062537_07D652_FE01.SAFE",
        "measurement", "s1a-iw-grd-vv-20251230t004015-20251230t004040-062537-07d652-001.tiff",
    ),
    xml=os.path.join(
        DOWNLOADS,
        "S1A_IW_GRDH_1SDV_20251230T004015_20251230T004040_062537_07D652_FE01.SAFE",
        "annotation", "s1a-iw-grd-vv-20251230t004015-20251230t004040-062537-07d652-001.xml",
    ),
    product_id="S1A_IW_GRDH_1SDV_20251230T004015_20251230T004040_062537_07D652_FE01",
    capture_datetime="2025:12:30 00:40:15",
    region_name="Sentinel-1 GRDH VV, near Bengaluru, Karnataka, India (urban block visible in SAR speckle)",
    # SCALE FIX: 224x224 @ 10m/px = 2240m, matching data/train's own SAR
    # patch scale (an earlier 800x800/8000m version was ~13x too much
    # ground area per image relative to training -- see OPTICAL_SAMPLES
    # comment above for the same issue on the optical side). Re-centred
    # from (8373,12778) to (8030,12770) so the real urban block -- which
    # sat off-centre in the wider crop -- is actually inside this tighter
    # window.
    center_line=8030, center_pixel=12770, half=112,
)


def utm_epsg_for(lon: float, lat: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def load_sar_gcps(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    pts = root.find("geolocationGrid").find("geolocationGridPointList").findall("geolocationGridPoint")
    gcps = [
        (int(p.find("line").text), int(p.find("pixel").text),
         float(p.find("latitude").text), float(p.find("longitude").text))
        for p in pts
    ]
    lines = sorted(set(g[0] for g in gcps))
    pixels = sorted(set(g[1] for g in gcps))
    grid = {(g[0], g[1]): (g[2], g[3]) for g in gcps}
    return lines, pixels, grid


def interp_latlon(lines, pixels, grid, line, pixel):
    l0 = max(v for v in lines if v <= line)
    l1 = min(v for v in lines if v >= line)
    p0 = max(v for v in pixels if v <= pixel)
    p1 = min(v for v in pixels if v >= pixel)
    la00, lo00 = grid[(l0, p0)]
    la01, lo01 = grid[(l0, p1)]
    la10, lo10 = grid[(l1, p0)]
    la11, lo11 = grid[(l1, p1)]
    tl = (line - l0) / (l1 - l0) if l1 != l0 else 0.0
    tp = (pixel - p0) / (p1 - p0) if p1 != p0 else 0.0
    la0 = la00 * (1 - tp) + la01 * tp
    la1 = la10 * (1 - tp) + la11 * tp
    lat = la0 * (1 - tl) + la1 * tl
    lo0 = lo00 * (1 - tp) + lo01 * tp
    lo1 = lo10 * (1 - tp) + lo11 * tp
    lon = lo0 * (1 - tl) + lo1 * tl
    return lat, lon


def _deg_to_dms_rational(deg_float: float):
    deg_float = abs(deg_float)
    d = int(deg_float)
    m_float = (deg_float - d) * 60
    m = int(m_float)
    s = (m_float - m) * 60
    return [(d, 1), (m, 1), (int(round(s * 100)), 100)]


def _wrap_to_width(draw, text, font, max_width):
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


def _burn_caption(img: Image.Image, place_name, capture_datetime, lat, lon, extra_lines=None):
    lat_str = f"{abs(lat):.4f}°{'N' if lat >= 0 else 'S'}"
    lon_str = f"{abs(lon):.4f}°{'E' if lon >= 0 else 'W'}"

    upscale = max(1, round(TARGET_CAPTION_WIDTH / img.width))
    img = img.resize((img.width * upscale, img.height * upscale), Image.LANCZOS).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    margin = 14
    max_text_width = img.width - 2 * margin
    font = ImageFont.truetype(FONT_PATH, size=img.width // 22) if FONT_PATH else ImageFont.load_default()

    all_lines = []
    for line in _wrap_to_width(draw, place_name, font, max_text_width):
        all_lines.append((line, (255, 255, 255, 255)))
    all_lines.append((f"Captured: {capture_datetime} UTC", (255, 255, 255, 255)))
    all_lines.append((f"Coordinates: {lat_str}, {lon_str}", (255, 255, 255, 255)))
    for extra in (extra_lines or []):
        for line in _wrap_to_width(draw, extra, font, max_text_width):
            all_lines.append((line, (255, 210, 60, 255)))

    line_h = font.size + 6 if hasattr(font, "size") else 18
    band_h = margin + len(all_lines) * line_h + (margin - 4)
    draw.rectangle([0, img.height - band_h, img.width, img.height], fill=(0, 0, 0, 175))
    y = img.height - band_h + margin
    for text, color in all_lines:
        draw.text((margin, y), text, font=font, fill=color)
        y += line_h
    return img, band_h


def write_geotiff(out_path, arr_rgb, epsg, utm_x, utm_y, description, capture_datetime):
    pixel_scale = [PIXEL_SCALE_M, PIXEL_SCALE_M, 0.0]
    tie_point = [0.0, 0.0, 0.0, float(utm_x), float(utm_y), 0.0]
    geokeys = [
        1, 1, 0, 4,
        1024, 0, 1, 1,
        1025, 0, 1, 1,
        3072, 0, 1, epsg,
        3076, 0, 1, 9001,
    ]
    tifffile.imwrite(
        out_path,
        arr_rgb,
        photometric="rgb" if arr_rgb.ndim == 3 else "minisblack",
        metadata=None,
        extratags=[
            (270, "s", 0, description, True),
            (306, "s", 0, capture_datetime, True),
            (33550, "d", 3, pixel_scale, True),
            (33922, "d", 6, tie_point, True),
            (34735, "H", len(geokeys), geokeys, True),
        ],
    )


def write_geotagged_jpeg(out_path, pil_img, place_name, capture_datetime, lat, lon, description, extra_caption_lines=None):
    img, band_h = _burn_caption(pil_img, place_name, capture_datetime, lat, lon, extra_caption_lines)

    lat_ref = b"N" if lat >= 0 else b"S"
    lon_ref = b"E" if lon >= 0 else b"W"
    date_part, time_part = capture_datetime.split(" ")
    hh, mm, ss = (int(x) for x in time_part.split(":"))

    gps_ifd = {
        piexif.GPSIFD.GPSLatitudeRef: lat_ref,
        piexif.GPSIFD.GPSLatitude: _deg_to_dms_rational(lat),
        piexif.GPSIFD.GPSLongitudeRef: lon_ref,
        piexif.GPSIFD.GPSLongitude: _deg_to_dms_rational(lon),
        piexif.GPSIFD.GPSDateStamp: date_part.encode("ascii"),
        piexif.GPSIFD.GPSTimeStamp: [(hh, 1), (mm, 1), (ss * 100, 100)],
    }
    exif_ifd = {piexif.ExifIFD.DateTimeOriginal: capture_datetime.encode("ascii")}
    jpeg_description = description + f" [AppClassifyCropBottomPx={band_h}]"
    zeroth_ifd = {
        piexif.ImageIFD.ImageDescription: jpeg_description.encode("utf-8", "replace")[:1900],
        piexif.ImageIFD.DateTime: capture_datetime.encode("ascii"),
    }
    exif_bytes = piexif.dump({"0th": zeroth_ifd, "Exif": exif_ifd, "GPS": gps_ifd})
    img.save(out_path, format="JPEG", quality=95)
    piexif.insert(exif_bytes, str(out_path))


def main():
    manifest = []

    # cache opened tile images
    tile_imgs = {}
    for key, meta in OPTICAL_TILES.items():
        print(f"Opening {key} ...")
        Image.MAX_IMAGE_PIXELS = None
        tile_imgs[key] = Image.open(meta["jp2"]).convert("RGB")

    for sample in OPTICAL_SAMPLES:
        tile_key = sample["tile"]
        tile = OPTICAL_TILES[tile_key]
        col0, row0, col1, row1 = sample["box"]
        crop = tile_imgs[tile_key].crop((col0, row0, col1, row1))
        arr = np.asarray(crop, dtype=np.uint8)

        utm_x = tile["ulx"] + col0 * PIXEL_SCALE_M
        utm_y = tile["uly"] - row0 * PIXEL_SCALE_M
        transformer = Transformer.from_crs(f"EPSG:{tile['epsg']}", "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(utm_x, utm_y)
        # centre coordinate too (for the caption / EXIF, which reads more
        # naturally as "the coordinate of this scene" than the corner)
        ccol = (col0 + col1) / 2.0
        crow = (row0 + row1) / 2.0
        cutm_x = tile["ulx"] + ccol * PIXEL_SCALE_M
        cutm_y = tile["uly"] - crow * PIXEL_SCALE_M
        clon, clat = transformer.transform(cutm_x, cutm_y)

        description = (
            f"REAL, independently-sourced geotag (NOT derived from this project's "
            f"data/train or data/train_optical) -- {sample['class_name'].replace('_', '/')} "
            f"example. {tile['region_name']}. Source product: {tile['product_id']} "
            f"({tile['product_level']}), acquired {tile['capture_datetime']} UTC. "
            f"Coordinate is the crop's own top-left pixel, computed exactly from this "
            f"product's own real UTM affine geotransform (ULX={tile['ulx']}, "
            f"ULY={tile['uly']}, {PIXEL_SCALE_M}m/px, EPSG:{tile['epsg']}), read directly "
            f"from its MTD_TL.xml -- not a representative/illustrative place. {sample['note']}"
        )
        verified_place = sample.get("verified_place")
        if verified_place:
            description += f" {verified_place}"

        base = f"othersource_{sample['class_name']}_{tile_key}_{col0}_{row0}"
        tif_path = os.path.join(OUT_DIR, base + "_real_geotiff.tif")
        jpg_path = os.path.join(OUT_DIR, base + "_real_geotagged.jpg")

        place_short = sample.get("verified_place_short")
        caption_extra = [f"Nearest named place: {place_short}"] if place_short else None

        write_geotiff(tif_path, arr, tile["epsg"], utm_x, utm_y, description, tile["capture_datetime"])
        write_geotagged_jpeg(jpg_path, crop, f"{sample['class_name'].replace('_', '/')} -- {tile['region_name']}",
                              tile["capture_datetime"], clat, clon, description,
                              extra_caption_lines=caption_extra)

        manifest.append({
            "class_name": sample["class_name"],
            "tile": tile_key,
            "product_id": tile["product_id"],
            "product_level": tile["product_level"],
            "capture_datetime_utc": tile["capture_datetime"],
            "pixel_box_col_row": sample["box"],
            "pixel_scale_m": PIXEL_SCALE_M,
            "epsg": tile["epsg"],
            "top_left_utm": [utm_x, utm_y],
            "top_left_lon_lat": [lon, lat],
            "center_lon_lat": [clon, clat],
            "note": sample["note"],
            "verified_nearest_place": verified_place,
            "geotiff": os.path.basename(tif_path),
            "geotagged_jpeg": os.path.basename(jpg_path),
            "coordinate_method": "exact real UTM affine geotransform from the product's own MTD_TL.xml",
        })
        print(f"wrote {base}: center lon/lat = {clon:.6f}, {clat:.6f}")

    for img in tile_imgs.values():
        img.close()

    # --- SAR sample ---
    print("Processing SAR sample ...")
    lines, pixels, grid = load_sar_gcps(SAR_PRODUCT["xml"])
    arr_mm = tifffile.memmap(SAR_PRODUCT["tiff"])
    crow, ccol, half = SAR_PRODUCT["center_line"], SAR_PRODUCT["center_pixel"], SAR_PRODUCT["half"]
    window = arr_mm[crow - half:crow + half, ccol - half:ccol + half].astype(np.float32)

    corner_coords = {}
    for name, (ln, px) in {
        "center": (crow, ccol), "top_left": (crow - half, ccol - half),
        "top_right": (crow - half, ccol + half), "bottom_left": (crow + half, ccol - half),
        "bottom_right": (crow + half, ccol + half),
    }.items():
        lat, lon = interp_latlon(lines, pixels, grid, ln, px)
        corner_coords[name] = {"lat": lat, "lon": lon}

    clat, clon = corner_coords["center"]["lat"], corner_coords["center"]["lon"]
    tl_lat, tl_lon = corner_coords["top_left"]["lat"], corner_coords["top_left"]["lon"]

    eps = 1.0
    db = 10 * np.log10(window + eps)
    lo, hi = np.percentile(db, 2), np.percentile(db, 98)
    disp = np.clip((db - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

    epsg = utm_epsg_for(tl_lon, tl_lat)
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    utm_x, utm_y = transformer.transform(tl_lon, tl_lat)

    sar_description = (
        "REAL, independently-sourced SAR geotag (NOT derived from this project's "
        f"data/train). {SAR_PRODUCT['region_name']}. Source product: "
        f"{SAR_PRODUCT['product_id']} (Sentinel-1 IW GRDH, VV polarization), acquired "
        f"{SAR_PRODUCT['capture_datetime']} UTC. Coordinate is the crop's real top-left "
        f"pixel, computed by bilinear interpolation of this product's own real "
        f"geolocationGridPoint annotation grid (official ground-control points spaced "
        f"~2010 lines / ~1278 pixels apart) -- an approximate but genuinely-computed "
        f"position, not an invented one. Amplitude (DN) converted to dB and percentile-"
        f"stretched to 8-bit purely for display; underlying real radar backscatter is "
        f"unaltered. Bright grid pattern = real urban double-bounce returns (residential/ "
        f"built-up block). Re-centred and tightened from an earlier 800x800px (8km) "
        f"version to 224x224px (2240m) to match this project's own SAR training patch "
        f"scale -- the wider crop was a scale mismatch that caused misclassification."
    )
    sar_base = f"othersource_SAR_{crow}_{ccol}"
    sar_tif = os.path.join(OUT_DIR, sar_base + "_real_geotiff.tif")
    sar_jpg = os.path.join(OUT_DIR, sar_base + "_real_geotagged.jpg")

    write_geotiff(sar_tif, disp, epsg, utm_x, utm_y, sar_description, SAR_PRODUCT["capture_datetime"])
    write_geotagged_jpeg(
        sar_jpg, Image.fromarray(disp, mode="L").convert("RGB"),
        f"SAR (Sentinel-1 VV) -- {SAR_PRODUCT['region_name']}",
        SAR_PRODUCT["capture_datetime"], clat, clon, sar_description,
        extra_caption_lines=["Coordinate: real GCP-grid interpolation (approximate, ~km-scale)"]
    )

    manifest.append({
        "class_name": "SAR_scene (urban+water, not single land-cover class)",
        "product_id": SAR_PRODUCT["product_id"],
        "product_level": "Sentinel-1 IW GRDH, VV polarization",
        "capture_datetime_utc": SAR_PRODUCT["capture_datetime"],
        "pixel_box_line_pixel": [crow - half, ccol - half, crow + half, ccol + half],
        "pixel_scale_m": PIXEL_SCALE_M,
        "epsg": epsg,
        "top_left_lon_lat": [tl_lon, tl_lat],
        "center_lon_lat": [clon, clat],
        "corner_coords_raw": corner_coords,
        "note": "Real urban grid pattern (residential/built-up block) visible in real SAR speckle, at the corrected 224x224@10m scale matching data/train. Not assigned one of the 7 training classes -- shown as a real independent SAR reference scene.",
        "geotiff": os.path.basename(sar_tif),
        "geotagged_jpeg": os.path.basename(sar_jpg),
        "coordinate_method": "bilinear interpolation of the product's own real geolocationGridPoint annotation grid",
    })

    manifest_path = os.path.join(OUT_DIR, "other_source_samples_report.json")
    with open(manifest_path, "w") as f:
        json.dump({
            "purpose": (
                "Geotagged sample images sourced independently of this project's "
                "training data (data/train, data/train_optical), for viva/demo use. "
                "Every coordinate here is real and computed from the source product's "
                "own real geolocation metadata -- never invented."
            ),
            "excluded_classes": {
                "Desert": (
                    "No genuine desert scene exists in the real Sentinel products used "
                    "here (Karnataka/Telangana, India -- not a desert region). Rather than "
                    "force an incorrect label onto an unrelated real scene, Desert is "
                    "simply omitted from this independently-sourced batch."
                )
            },
            "samples": manifest,
        }, f, indent=2)

    print(f"\nWrote {len(manifest)} real geotagged sample pairs to {OUT_DIR}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
