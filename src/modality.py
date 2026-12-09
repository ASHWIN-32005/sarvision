"""
modality.py
===========
Modality Detection Across Sensor Types + GeoTIFF Support
(paper's Future Work items 2 and 3 -- implemented together, since detecting a
GeoTIFF payload and reading its georeferencing metadata are the same code
path: both start from the file's own TIFF tags).

What is actually implemented, and why:

1. FORMAT detection (deterministic, always correct): is the uploaded file a
   GeoTIFF (a TIFF carrying embedded georeferencing tags -- CRS, bounding
   box, resolution) versus a plain raster (PNG/JPEG/non-georeferenced TIFF)?
   Answered directly from the file's own tags via `tifffile`, never guessed.
   This is a complete, working implementation of "GeoTIFF Support."

2. Automatic SAR-vs-optical MODALITY classification is intentionally NOT
   claimed here. An earlier version of this module tried a lightweight
   pixel-statistics heuristic (inter-channel correlation + HSV saturation),
   on the assumption that this project's SAR renders are grayscale-replicated
   across channels. Testing it against the project's OWN real training crops
   (data/train/*) disproved that assumption: these are false-color VV/VH/
   ratio composites (see models/dataset_report.json), so they carry real
   per-channel color variation and land in the same statistic range a true
   optical photo would. A threshold on those two signals could not reliably
   tell them apart, so shipping it as a "modality classifier" would have been
   misleading -- exactly the kind of unvalidated claim this project avoids
   elsewhere (see model.py's explicit untrained-model fallback and warning).

   The paper's own Future Work text is explicit about what a real version of
   this needs: "a labeled set of sample images across modalities and a much
   smaller classification head." That labeled multi-modality dataset does
   not exist in this project (it is SAR-only by design), so a genuinely
   trained modality classifier is not implemented here, honestly, rather
   than faked. What IS provided instead: real, transparent per-image pixel
   statistics (channel correlation, mean saturation) surfaced to the user as
   informational context -- not a pass/fail verdict -- so a future labeled
   dataset + small classifier head could be dropped in on top of this same
   `compute_image_signals()` function without changing the rest of the
   pipeline.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image

try:
    import tifffile
    _HAS_TIFFFILE = True
except ImportError:  # pragma: no cover - tifffile is in requirements.txt
    _HAS_TIFFFILE = False


SourceType = Union[str, bytes, bytearray, Path]


@dataclass
class GeoTIFFMetadata:
    is_geotiff: bool
    width: Optional[int] = None
    height: Optional[int] = None
    band_count: Optional[int] = None
    dtype: Optional[str] = None
    crs: Optional[str] = None                    # e.g. "EPSG:32633", if present
    pixel_scale: Optional[tuple] = None           # (x_scale, y_scale, z_scale) in CRS units
    tie_point: Optional[tuple] = None             # (i, j, k, X, Y, Z) ModelTiepoint
    bounding_box: Optional[tuple] = None          # (min_x, min_y, max_x, max_y), derived
    capture_datetime: Optional[str] = None        # standard TIFF tag 306 (DateTime), if present
    place_description: Optional[str] = None       # standard TIFF tag 270 (ImageDescription), if present
    raw_geo_keys: dict = field(default_factory=dict)
    note: str = ""


@dataclass
class ImageSignals:
    """Real, computed pixel statistics -- informational only. NOT a
    classification. See module docstring for why no SAR/optical verdict is
    derived from these."""
    mean_saturation: float          # 0-1, HSV saturation averaged over the image
    channel_correlation: float      # -1..1, mean pairwise correlation between R/G/B channels
    note: str = (
        "Informational only -- not a validated SAR-vs-optical classifier. "
        "See src/modality.py for why."
    )


@dataclass
class ExifLocationMetadata:
    """Standard consumer-photo EXIF GPS/date/description -- a DIFFERENT tag
    system from GeoTIFF's GIS-specific tags above. This is what a phone
    camera writes, and what Preview/Finder/Photos actually read as a
    location pin and capture date; GeoTIFF's ModelPixelScaleTag/
    ModelTiepointTag/GeoKeyDirectoryTag are invisible to those apps."""
    has_gps: bool
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    capture_datetime: Optional[str] = None    # EXIF DateTimeOriginal, falls back to DateTime
    place_description: Optional[str] = None   # EXIF ImageDescription
    note: str = ""


@dataclass
class InspectionResult:
    filename: str
    detected_format: str            # "GeoTIFF" | "TIFF (no georeferencing)" | "PNG/JPEG/other raster"
    geotiff: GeoTIFFMetadata
    exif: ExifLocationMetadata
    signals: ImageSignals
    routing_recommendation: str


def _looks_like_tiff(source: SourceType) -> bool:
    """Cheap magic-byte check so we never hand non-TIFF bytes to tifffile."""
    try:
        if isinstance(source, (bytes, bytearray)):
            header = bytes(source[:4])
        else:
            with open(source, "rb") as f:
                header = f.read(4)
    except OSError:
        return False
    return header in (b"II*\x00", b"MM\x00*")  # little/big-endian TIFF magic


def read_geotiff_metadata(source: SourceType) -> GeoTIFFMetadata:
    """Inspect a TIFF's own tags for real embedded georeferencing metadata.

    Returns is_geotiff=False (not an error) for a plain, non-georeferenced
    TIFF or a non-TIFF file -- this function never fabricates coordinates; a
    field is populated only when the file itself carries that tag.
    """
    if not _looks_like_tiff(source):
        return GeoTIFFMetadata(is_geotiff=False, note="Not a TIFF-family file.")

    if not _HAS_TIFFFILE:
        return GeoTIFFMetadata(is_geotiff=False, note="tifffile is not installed; cannot inspect TIFF tags.")

    buf = io.BytesIO(bytes(source)) if isinstance(source, (bytes, bytearray)) else source

    try:
        with tifffile.TiffFile(buf) as tif:
            page = tif.pages[0]
            width, height = page.imagewidth, page.imagelength
            band_count = page.samplesperpixel
            dtype = str(page.dtype)

            tags = page.tags
            pixel_scale = None
            tie_point = None
            crs = None
            raw_geo_keys: dict = {}

            # Standard TIFF tags -- NOT GeoTIFF-specific, so these are read
            # regardless of whether the file turns out to carry georeferencing
            # tags at all. tag 306 = DateTime ("YYYY:MM:DD HH:MM:SS"),
            # tag 270 = ImageDescription (free-text, often a place name/note).
            capture_datetime = str(tags["DateTime"].value) if "DateTime" in tags else None
            place_description = str(tags["ImageDescription"].value) if "ImageDescription" in tags else None

            if "ModelPixelScaleTag" in tags:
                pixel_scale = tuple(float(v) for v in tags["ModelPixelScaleTag"].value)
            if "ModelTiepointTag" in tags:
                tie_point = tuple(float(v) for v in tags["ModelTiepointTag"].value)
            if "GeoKeyDirectoryTag" in tags:
                geo_keys_raw = tags["GeoKeyDirectoryTag"].value
                raw_geo_keys["key_count"] = (len(geo_keys_raw) // 4 - 1) if geo_keys_raw else 0
            if "GeoASCIIParamsTag" in tags:
                raw_geo_keys["ascii_params"] = str(tags["GeoASCIIParamsTag"].value)

            # Best-effort CRS extraction via tifffile's own GeoTIFF parser when
            # available, rather than hand-decoding the raw GeoKeyDirectory.
            geotiff_md = getattr(tif, "geotiff_metadata", None)
            if geotiff_md:
                for key in ("ProjectedCSTypeGeoKey", "GeographicTypeGeoKey"):
                    if key in geotiff_md and geotiff_md[key]:
                        crs = f"EPSG:{geotiff_md[key]}"
                        break

            is_geo = bool(pixel_scale or tie_point or raw_geo_keys or crs)

            bounding_box = None
            if pixel_scale and tie_point and width and height:
                # ModelTiepoint = (i, j, k, X, Y, Z): raster pixel (i,j) maps to CRS (X,Y).
                i, j, _k, x, y, _z = tie_point
                sx, sy, _sz = pixel_scale
                min_x = x - i * sx
                max_y = y + j * sy
                max_x = min_x + width * sx
                min_y = max_y - height * sy
                bounding_box = (round(min_x, 6), round(min_y, 6), round(max_x, 6), round(max_y, 6))

            note = ("Real georeferencing tags found in the file." if is_geo else
                    "Valid TIFF, but no georeferencing tags present (plain raster TIFF).")

            return GeoTIFFMetadata(
                is_geotiff=is_geo,
                width=width, height=height, band_count=band_count, dtype=dtype,
                crs=crs, pixel_scale=pixel_scale, tie_point=tie_point,
                bounding_box=bounding_box, capture_datetime=capture_datetime,
                place_description=place_description, raw_geo_keys=raw_geo_keys, note=note,
            )
    except Exception as exc:  # noqa: BLE001 - never crash the inspector on a malformed file
        return GeoTIFFMetadata(is_geotiff=False, note=f"Could not parse TIFF tags: {exc}")


def compute_image_signals(img: Image.Image) -> ImageSignals:
    """Real, computed pixel statistics for the uploaded image -- exposed as
    context for the user, NOT as a SAR-vs-optical classification. See the
    module docstring for why no verdict is derived from these two numbers.
    """
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32) / 255.0  # (H, W, 3)

    r, g, b = arr[..., 0].ravel(), arr[..., 1].ravel(), arr[..., 2].ravel()
    corrs = []
    for a, c in ((r, g), (r, b), (g, b)):
        if np.std(a) < 1e-6 and np.std(c) < 1e-6:
            corrs.append(1.0)  # both flat channels -> treat as perfectly correlated (grayscale)
        elif np.std(a) < 1e-6 or np.std(c) < 1e-6:
            corrs.append(0.0)
        else:
            corrs.append(float(np.corrcoef(a, c)[0, 1]))
    channel_correlation = float(np.clip(np.mean(corrs), -1.0, 1.0))

    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
    mean_saturation = float(hsv[..., 1].mean())

    return ImageSignals(
        mean_saturation=round(mean_saturation, 4),
        channel_correlation=round(channel_correlation, 4),
    )


def _exif_dms_to_deg(dms, ref) -> Optional[float]:
    """Convert an EXIF GPS (degrees, minutes, seconds) rational triple plus
    its N/S or E/W reference into a signed decimal degree."""
    try:
        d, m, s = float(dms[0]), float(dms[1]), float(dms[2])
    except (TypeError, ValueError, IndexError):
        return None
    val = d + m / 60.0 + s / 3600.0
    if ref in ("S", "W", b"S", b"W"):
        val = -val
    return val


def read_exif_location(source: SourceType) -> ExifLocationMetadata:
    """Read standard consumer-photo EXIF tags -- a DIFFERENT tag system from
    GeoTIFF's GIS tags handled in read_geotiff_metadata() above. This is what
    a phone camera writes on capture, and what Preview/Finder/Photos read as
    a location pin and capture date:
      - GPS IFD (pointed to by 0th-IFD tag 0x8825): GPSLatitude/GPSLatitudeRef
        (tags 2/1), GPSLongitude/GPSLongitudeRef (tags 4/3).
      - Exif sub-IFD (pointed to by 0th-IFD tag 0x8769): DateTimeOriginal
        (tag 0x9003), preferred capture timestamp.
      - 0th IFD directly: ImageDescription (0x010E), DateTime (0x0132) as a
        fallback timestamp if DateTimeOriginal is absent.

    Returns has_gps=False (not an error) whenever the file carries no EXIF
    GPS data -- this function never fabricates a location.
    """
    try:
        if isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(bytes(source)))
        else:
            img = Image.open(source)
    except Exception as exc:  # noqa: BLE001 - never crash the inspector on a malformed file
        return ExifLocationMetadata(has_gps=False, note=f"Could not open image: {exc}")

    try:
        exif = img.getexif()
    except Exception as exc:  # noqa: BLE001
        return ExifLocationMetadata(has_gps=False, note=f"Could not read EXIF data: {exc}")

    if not exif:
        return ExifLocationMetadata(has_gps=False, note="No EXIF data present in this file.")

    place_description = exif.get(0x010E)   # ImageDescription
    zeroth_datetime = exif.get(0x0132)     # DateTime

    capture_datetime = None
    try:
        exif_ifd = exif.get_ifd(0x8769)     # Exif sub-IFD
        if exif_ifd:
            capture_datetime = exif_ifd.get(0x9003)  # DateTimeOriginal
    except Exception:  # noqa: BLE001
        pass
    if not capture_datetime:
        capture_datetime = zeroth_datetime

    latitude = longitude = None
    has_gps = False
    try:
        gps_ifd = exif.get_ifd(0x8825)      # GPS sub-IFD
    except Exception:  # noqa: BLE001
        gps_ifd = None

    if gps_ifd:
        lat_dms, lat_ref = gps_ifd.get(2), gps_ifd.get(1)
        lon_dms, lon_ref = gps_ifd.get(4), gps_ifd.get(3)
        if lat_dms and lon_dms and lat_ref and lon_ref:
            latitude = _exif_dms_to_deg(lat_dms, lat_ref)
            longitude = _exif_dms_to_deg(lon_dms, lon_ref)
            has_gps = latitude is not None and longitude is not None

    if isinstance(place_description, bytes):
        place_description = place_description.decode("utf-8", "replace")
    if isinstance(capture_datetime, bytes):
        capture_datetime = capture_datetime.decode("ascii", "replace")

    note = (
        "Real GPS coordinates found in this file's EXIF data (standard consumer-photo "
        "location tag -- what Preview/Finder/Photos display)." if has_gps else
        "No EXIF GPS tags present in this file."
    )

    return ExifLocationMetadata(
        has_gps=has_gps,
        latitude=round(latitude, 6) if latitude is not None else None,
        longitude=round(longitude, 6) if longitude is not None else None,
        capture_datetime=str(capture_datetime) if capture_datetime else None,
        place_description=str(place_description) if place_description else None,
        note=note,
    )


def inspect(source: SourceType, filename: str = "") -> InspectionResult:
    """Full inspection pipeline used by the /inspect route: real, deterministic
    format detection + GeoTIFF metadata (if any), plus informational pixel
    signals. Routing is decided ONLY from the deterministic format check --
    never from the unvalidated pixel signals (see module docstring)."""
    geo = read_geotiff_metadata(source)
    exif_location = read_exif_location(source)

    if isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(bytes(source))).convert("RGB")
    else:
        img = Image.open(source).convert("RGB")

    signals = compute_image_signals(img)

    if geo.is_geotiff:
        detected_format = "GeoTIFF"
        routing = (
            "GeoTIFF detected with real embedded georeferencing metadata (see below). "
            "The pixel data will still be classified normally; the metadata is surfaced "
            "for georeferenced/map-based use, not used to change the prediction."
        )
    elif _looks_like_tiff(source):
        detected_format = "TIFF (no georeferencing)"
        routing = "Plain TIFF, no georeferencing tags found -- proceeding as a standard raster image."
    else:
        detected_format = "PNG/JPEG/other raster"
        routing = "Standard raster image -- proceeding to classification normally."

    return InspectionResult(
        filename=filename,
        detected_format=detected_format,
        geotiff=geo,
        exif=exif_location,
        signals=signals,
        routing_recommendation=routing,
    )
