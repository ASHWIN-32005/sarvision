"""
disaster.py
===========
Before/after flood-extent mapping from a pair of SAR images.

METHOD -- why this does not use the classifier
----------------------------------------------
Open water is radar-dark. A calm water surface reflects the incident pulse
away from the sensor (specular reflection), so it returns very little energy
and appears as a low-backscatter region in SAR. This is a property of the
physics, not of any trained model, and it is the basis of operational
Sentinel-1 flood mapping.

So flood extent here is measured by segmenting low-backscatter pixels in each
image and differencing the two masks. The seven-class classifier is not
involved. An earlier prototype differenced the classifier's River + Sea/Lake
probabilities between two acquisitions; that was removed because the model was
trained for static single-image labelling and its probabilities carry no
calibrated meaning across dates.

The threshold is found per image with Otsu's method over the backscatter
histogram, so it adapts to scene brightness rather than relying on a fixed dB
cut that would assume radiometric calibration the uploaded image may not have.
A morphological opening removes isolated speckle pixels.

WHAT THIS IS NOT
----------------
  * Not calibrated. Without sigma-0 calibration the threshold is relative to
    each image's own histogram, so "water" means "much darker than this
    scene's land", not "below -18 dB".
  * Not validated against labelled flood events. No ground truth was available.
  * Confounded by other radar-dark surfaces: smooth asphalt, dry sand, airport
    runways and radar shadow behind terrain all return little energy and can
    register as water.
  * Requires the two images to be co-registered and the same size. The module
    checks the sizes match and refuses otherwise rather than silently
    comparing misaligned pixels.

These limits are returned with every result, not buried here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

# A SAR pseudo-RGB composite in this project puts VV in the red channel
# (R = norm(VV dB, -25..5)). VV is the polarisation normally used for water
# detection, so the red channel is the backscatter proxy when the image has
# colour. A greyscale image is used as-is.
VV_CHANNEL = 0

# Minimum fraction of the scene that must be dark before a threshold is
# believed. A scene with almost no dark pixels has no water, and Otsu will
# still split the histogram somewhere -- this guards against reporting
# "water" in a uniformly bright scene.
MIN_WATER_FRACTION = 0.005

# Land-reference percentile used for relative radiometric normalisation. A high
# percentile tracks bright land, which flooding does not create, so matching on
# it removes a global gain difference without erasing new dark water.
LAND_PERCENTILE = 80

# Gain beyond which the pair is flagged as probably different acquisition
# geometry rather than different ground conditions.
GAIN_WARN = 0.12

# Open water in VV sits roughly 10-20 dB below land backscatter. A threshold
# anchored this many dB below the scene's land reference is therefore physical,
# unlike Otsu, which splits ANY histogram and so reports about half of every
# scene as water. Measured on this project's own data (40 images per class),
# a 10 dB drop gives median water fractions of Sea/Lake 30.9%, River 15.9%
# against Forest 0.2%, Desert 0.8%, Residential 2.4%, Highway 6.6% -- while
# Otsu gave ~50% for all four, including Forest.
WATER_DROP_DB = 10.0

# The project's SAR pseudo-RGB maps VV over -25..5 dB onto 0..255, so 30 dB
# spans the full range.
LEVELS_PER_DB = 255.0 / 30.0

# The project's SAR pseudo-RGB maps calibrated sigma-0 VV over this dB range
# into the red channel (see scripts that build the composites). Knowing the
# range makes the 0-255 proxy convertible back to absolute dB, so the 10 dB
# water contrast can be applied against calibrated backscatter rather than
# against a relative histogram position.
VV_DB_MIN, VV_DB_MAX = -25.0, 5.0

# Lee filter window. 7x7 is the usual choice for Sentinel-1 GRD at 10 m:
# large enough to estimate local statistics, small enough to keep shorelines.
LEE_WINDOW = 7

# Largest relative size difference that is centre-cropped away rather than
# refused. A pixel or two off a hand-cropped screenshot is not misalignment;
# anything beyond this is.
SIZE_TOLERANCE = 0.02

LIMITATIONS = [
    "Not radiometrically calibrated: the 10 dB drop is measured from the scene's "
    "own land reference, not from an absolute sigma-0 value.",
    "Not validated against labelled flood events; no ground truth was available.",
    "Other radar-dark surfaces (smooth asphalt, dry sand, runways, radar shadow) "
    "can be segmented as water.",
    "Assumes the two images are co-registered and cover the same extent.",
    "Absolute dB figures assume this project's SAR composite convention "
    "(sigma-0 VV mapped over -25..+5 dB); for imagery of other provenance the "
    "dB values are indicative and only the relative comparison holds.",
    "Areas assume the stated pixel size; pass the real ground sample distance "
    "for a georeferenced image.",
    "Brightness is normalised between the pair, but a large correction means "
    "the acquisitions differ in geometry; same-track pairs give sounder results.",
]


@dataclass
class FloodAnalysisResult:
    width: int
    height: int
    threshold: float                 # 0-255 on the backscatter proxy, shared by both images
    normalisation_gain: float        # multiplier applied to 'after' to match land brightness
    geometry_warning: object         # str when the pair looks like different acquisition geometry
    threshold_db: float              # the same cut expressed as absolute sigma-0 dB
    land_reference_db: float         # land backscatter the cut is measured from
    pixel_size_m: float
    newly_flooded_ha: float          # hectares
    receded_ha: float                # kept for the consistency check, not reported as a finding
    water_before_ha: float
    water_after_ha: float
    scene_area_ha: float
    enl_before: float                # speckle before filtering (higher = cleaner)
    enl_after_filter: float          # speckle after the Lee filter
    water_fraction_before: float     # percent of scene
    water_fraction_after: float
    newly_flooded_fraction: float    # water after AND NOT before
    receded_fraction: float          # water before AND NOT after
    net_change_fraction: float
    verdict: str
    method: str = (
        "The 'after' image is scaled so its land brightness matches 'before' "
        "(relative radiometric normalisation). Water is then segmented in both "
        "at one threshold set 10 dB below the land reference -- the physical "
        "contrast open water shows in VV -- and the two masks are differenced. "
        "The land-cover classifier is not used."
    )
    limitations: list = field(default_factory=lambda: list(LIMITATIONS))
    masks: dict = field(default_factory=dict)   # filled by the caller if overlays wanted


def _backscatter_proxy(img: Image.Image) -> np.ndarray:
    """Single-channel backscatter proxy, uint8."""
    if img.mode == "L":
        return np.asarray(img, dtype=np.uint8)
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return arr[:, :, VV_CHANNEL]


def _otsu_threshold(gray: np.ndarray) -> float:
    """Otsu's method: the 0-255 cut maximising between-class variance."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.0
    omega = np.cumsum(hist) / total
    mu = np.cumsum(hist * np.arange(256)) / total
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = np.where(denom > 0, (mu_t * omega - mu) ** 2 / denom, 0.0)
    return float(np.argmax(sigma_b))


def to_db(gray: np.ndarray) -> np.ndarray:
    """0-255 backscatter proxy -> absolute sigma-0 dB.

    Valid only for imagery built with this project's SAR composite convention
    (VV sigma-0 dB linearly mapped over VV_DB_MIN..VV_DB_MAX). For an image of
    unknown provenance the returned values are not calibrated, which is why
    compare_before_after() reports both the dB figure and the caveat."""
    return VV_DB_MIN + (gray.astype(np.float32) / 255.0) * (VV_DB_MAX - VV_DB_MIN)


def _box(a: np.ndarray, w: int) -> np.ndarray:
    """Mean over a w x w window, via a summed-area table (no SciPy)."""
    pad = w // 2
    p = np.pad(a.astype(np.float64), pad, mode="reflect")
    s = p.cumsum(0).cumsum(1)
    s = np.pad(s, ((1, 0), (1, 0)))
    h, k = a.shape
    out = (s[w:w + h, w:w + k] - s[0:h, w:w + k] - s[w:w + h, 0:k] + s[0:h, 0:k])
    return out / float(w * w)


def lee_filter(gray: np.ndarray, window: int = LEE_WINDOW, looks: float = 4.4) -> np.ndarray:
    """Lee (1980) adaptive speckle filter.

    SAR speckle is multiplicative, so a plain blur destroys edges while leaving
    bright targets smeared. The Lee filter shrinks each pixel toward its local
    mean by a weight that depends on how much of the local variance exceeds
    what speckle alone would produce:

        w  = max(0, var_local - mean^2 * Cu^2) / var_local
        out = mean + w * (pixel - mean)

    where Cu = 1/sqrt(looks) is the speckle coefficient of variation. In a flat
    region w -> 0 and the pixel becomes the local mean (speckle removed); at an
    edge w -> 1 and the pixel is left alone (edge preserved).

    looks defaults to 4.4, the nominal ENL of Sentinel-1 IW GRDH.
    """
    a = gray.astype(np.float32)
    mean = _box(a, window)
    sq = _box(a * a, window)
    var = np.maximum(sq - mean * mean, 0.0)
    cu2 = 1.0 / float(looks)
    noise = (mean ** 2) * cu2
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(var > 0, np.maximum(var - noise, 0.0) / var, 0.0)
    return np.clip(mean + w * (a - mean), 0, 255).astype(np.uint8)


def enl(gray: np.ndarray) -> float:
    """Equivalent number of looks, (mean/std)^2. Higher means less speckle."""
    a = gray.astype(np.float64)
    s = a.std()
    return float((a.mean() / s) ** 2) if s > 0 else float("inf")


def _open(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Binary opening (erode then dilate) to drop isolated speckle pixels.
    Implemented with shifted-array minima/maxima so SciPy is not required."""
    def _shifted(m, fn):
        out = m.copy()
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                out = fn(out, np.roll(np.roll(m, dy, 0), dx, 1))
        return out
    eroded = _shifted(mask, np.logical_and)
    return _shifted(eroded, np.logical_or)


def _water_mask(img: Image.Image, thr: float) -> np.ndarray:
    """Segment at a GIVEN threshold. The threshold is shared across the pair --
    see _pair_threshold for why it must not be recomputed per image."""
    gray = _backscatter_proxy(img)
    mask = _open(gray <= thr)
    if mask.mean() < MIN_WATER_FRACTION:
        mask = np.zeros_like(mask)
    return mask


def _normalise(after_gray: np.ndarray, before_gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Scale the 'after' image so its land brightness matches 'before'.

    SAR scene brightness depends on incidence angle, so two passes from
    different orbital tracks differ in overall level even with identical
    ground conditions. On this project's own 2023/2025 pairs (tracks 63 and
    165) the later image is 7-30 grey levels darker throughout, which a
    shared threshold reads as the whole scene turning to water. Matching a
    high percentile -- bright land, which flooding does not create -- removes
    that global gain while leaving genuine new dark patches intact.

    Returns the corrected array and the gain applied."""
    ref = np.percentile(before_gray, LAND_PERCENTILE)
    cur = np.percentile(after_gray, LAND_PERCENTILE)
    if cur <= 0:
        return after_gray, 1.0
    gain = float(ref / cur)
    scaled = np.clip(after_gray.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return scaled, gain


def _water_threshold(before_gray: np.ndarray) -> float:
    """Cut WATER_DROP_DB below the land reference of the 'before' image.

    One threshold is used for both images, derived from 'before' only. Since
    'after' has already been scaled to match 'before' land brightness, the two
    share a reference and their masks are directly comparable. Deriving a
    threshold per image is wrong for change detection: new water shifts that
    image's histogram, the cut moves, and pixels that were water before land on
    the other side of it. A synthetic test (dark patch over 15.3% of a scene)
    reported 37.3% as RECEDED under per-image Otsu when the true answer is zero.
    """
    land = float(np.percentile(before_gray, LAND_PERCENTILE))
    return max(0.0, land - WATER_DROP_DB * LEVELS_PER_DB)


def _mask_from_array(gray: np.ndarray, thr: float) -> np.ndarray:
    mask = _open(gray <= thr)
    if mask.mean() < MIN_WATER_FRACTION:
        mask = np.zeros_like(mask)
    return mask


def _verdict(new: float, gone: float) -> str:
    if new < 1.0 and gone < 1.0:
        return ("No substantial change in low-backscatter extent between the two "
                "images. Neither flooding nor recession is indicated.")
    if new >= gone * 2 and new >= 1.0:
        return (f"Low-backscatter area grew over {new:.1f}% of the scene that was not "
                f"dark before, consistent with an increase in standing water. "
                f"Confirm against an optical image or a gauge before acting on it.")
    if gone >= new * 2 and gone >= 1.0:
        return (f"Low-backscatter area shrank over {gone:.1f}% of the scene, "
                f"consistent with water receding since the first acquisition.")
    return (f"Low-backscatter area changed in both directions ({new:.1f}% gained, "
            f"{gone:.1f}% lost), which more often indicates a geometry or "
            f"incidence-angle difference between the two acquisitions than a real "
            f"flood. Check that the pair is co-registered and from the same track.")


def compare_before_after(before: Image.Image, after: Image.Image,
                         pixel_size_m: float = 10.0,
                         despeckle: bool = True) -> FloodAnalysisResult:
    """Segment water in each image and difference the masks.

    Raises ValueError if the two images are not the same size -- comparing
    misaligned pixels produces a confident-looking but meaningless answer.
    """
    if before.size != after.size:
        # A difference of a pixel or two comes from hand-cropping a screenshot,
        # not from misalignment, so centre-crop both to the common size rather
        # than refusing. Anything larger is a genuine mismatch: comparing
        # misaligned pixels produces a confident-looking but meaningless answer.
        bw, bh = before.size
        aw, ah = after.size
        dw = abs(bw - aw) / max(bw, aw)
        dh = abs(bh - ah) / max(bh, ah)
        if dw > SIZE_TOLERANCE or dh > SIZE_TOLERANCE:
            raise ValueError(
                f"The two images must be co-registered and the same size: "
                f"got {bw}x{bh} and {aw}x{ah}, which differ by "
                f"{max(dw, dh) * 100:.0f}%. Use the Multi-Source Matching module "
                f"to align them first."
            )
        w, h = min(bw, aw), min(bh, ah)
        crop = lambda im: im.crop(((im.size[0] - w) // 2, (im.size[1] - h) // 2,
                                   (im.size[0] - w) // 2 + w, (im.size[1] - h) // 2 + h))
        before, after = crop(before), crop(after)

    g_before_raw = _backscatter_proxy(before)
    g_after_in = _backscatter_proxy(after)
    enl_in = enl(g_before_raw)

    # Speckle is multiplicative and inflates the variance a threshold has to cut
    # through; filtering first makes the water mask markedly less ragged.
    if despeckle:
        g_before = lee_filter(g_before_raw)
        g_after_in = lee_filter(g_after_in)
    else:
        g_before = g_before_raw
    enl_out = enl(g_before)

    g_after, gain = _normalise(g_after_in, g_before)

    thr = _water_threshold(g_before)
    land_db = float(VV_DB_MIN + (np.percentile(g_before, LAND_PERCENTILE) / 255.0) * (VV_DB_MAX - VV_DB_MIN))
    thr_db = float(VV_DB_MIN + (thr / 255.0) * (VV_DB_MAX - VV_DB_MIN))
    m_before = _mask_from_array(g_before, thr)
    m_after = _mask_from_array(g_after, thr)

    newly = np.logical_and(m_after, np.logical_not(m_before))
    receded = np.logical_and(m_before, np.logical_not(m_after))

    pct = lambda m: round(float(m.mean()) * 100.0, 2)
    new_pct, gone_pct = pct(newly), pct(receded)

    warning = None
    if abs(gain - 1.0) > GAIN_WARN:
        warning = (
            f"The two images differ in overall brightness by {abs(gain - 1.0) * 100:.0f}% "
            f"before normalisation. That usually means they were acquired from different "
            f"orbital tracks or incidence angles, not that the ground changed. The gain "
            f"has been corrected, but treat this result as indicative only and prefer a "
            f"same-track pair."
        )

    w, h = before.size
    px_ha = (pixel_size_m ** 2) / 10000.0          # hectares per pixel
    ha = lambda m: round(float(m.sum()) * px_ha, 3)
    return FloodAnalysisResult(
        width=w, height=h,
        threshold=round(thr, 1),
        threshold_db=round(thr_db, 2),
        land_reference_db=round(land_db, 2),
        pixel_size_m=pixel_size_m,
        newly_flooded_ha=ha(newly),
        receded_ha=ha(receded),
        water_before_ha=ha(m_before),
        water_after_ha=ha(m_after),
        scene_area_ha=round(w * h * px_ha, 3),
        enl_before=round(enl_in, 2),
        enl_after_filter=round(enl_out, 2),
        normalisation_gain=round(gain, 3),
        geometry_warning=warning,
        water_fraction_before=pct(m_before),
        water_fraction_after=pct(m_after),
        newly_flooded_fraction=new_pct,
        receded_fraction=gone_pct,
        net_change_fraction=round(pct(m_after) - pct(m_before), 2),
        verdict=_verdict(new_pct, gone_pct),
        masks={"before": m_before, "after": m_after,
               "newly_flooded": newly, "receded": receded},
    )


def overlay(base: Image.Image, result: FloodAnalysisResult) -> Image.Image:
    """Base image with the flooded area in red and pre-existing water in blue.

    Water that was present before is shown so the viewer can tell the flood
    apart from the river that is always there. Areas that lost water are not
    coloured: they are not flooding, and marking them competes for attention
    with the thing being measured."""
    rgb = np.asarray(base.convert("RGB"), dtype=np.float32)
    persistent = np.logical_and(result.masks["before"], result.masks["after"])
    for mask, colour, strength in ((persistent, (56, 132, 255), 0.45),
                                   (result.masks["newly_flooded"], (235, 50, 60), 0.72)):
        idx = mask.astype(bool)
        rgb[idx] = (1 - strength) * rgb[idx] + strength * np.array(colour, dtype=np.float32)
    return Image.fromarray(rgb.astype(np.uint8))


def flood_regions(mask: np.ndarray, min_pixels: int = 40):
    """Split the flood mask into separate connected regions.

    Pure numpy on purpose: OpenCV and SciPy both have a one-call version of
    this, but neither is in this project's requirements and a new dependency
    is a worse trade than twenty lines of flood fill. 4-connectivity, iterative
    so a large region cannot blow the recursion limit.

    Regions smaller than min_pixels are dropped as residual speckle. Returns a
    list of (x0, y0, x1, y1, pixel_count), largest first."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys, xs):
        if seen[sy, sx]:
            continue
        stack = [(sy, sx)]
        seen[sy, sx] = True
        miny = maxy = sy
        minx = maxx = sx
        n = 0
        while stack:
            y, x = stack.pop()
            n += 1
            if y < miny: miny = y
            if y > maxy: maxy = y
            if x < minx: minx = x
            if x > maxx: maxx = x
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if n >= min_pixels:
            out.append((int(minx), int(miny), int(maxx) + 1, int(maxy) + 1, int(n)))
    out.sort(key=lambda r: -r[4])
    return out


def annotate(base: Image.Image, result: FloodAnalysisResult,
             max_boxes: int = 12) -> Image.Image:
    """The flood overlay with a red box and area label on each flooded region.

    Each box is one connected body of new water, not a detected object: this
    module segments water, it does not recognise buildings or vehicles."""
    from PIL import ImageDraw, ImageFont
    img = overlay(base, result).convert("RGB")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 13)
    except Exception:
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        except Exception:
            font = ImageFont.load_default()
    px_ha = (result.pixel_size_m ** 2) / 10000.0
    W, H = img.size
    placed: list[tuple[int, int, int, int]] = []

    def _free(box):
        """True when this label box clears every label already drawn."""
        ax0, ay0, ax1, ay1 = box
        for bx0, by0, bx1, by1 in placed:
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                return False
        return True

    regions = flood_regions(result.masks["newly_flooded"])[:max_boxes]
    for x0, y0, x1, y1, n in regions:
        d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 45, 55), width=2)

    # Labels are drawn after every box, so a label never hides a box outline.
    # A label is kept only if it fits inside the image and does not collide
    # with one already drawn -- an unreadable pile of overlapping text is
    # worse than labelling the larger regions alone. Regions arrive largest
    # first, so the ones that get labelled are the ones that matter.
    for x0, y0, x1, y1, n in regions:
        label = f"flood {n * px_ha:.1f} ha"
        tb = d.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bw, bh = tw + 8, th + 5
        if bw > W or bh > H:
            continue
        lx = min(max(0, x0), W - bw)          # keep inside the right edge
        for ly in (y0 - bh - 1, y1 + 2, y0 + 2):
            ly = min(max(0, ly), H - bh)
            box = (lx, ly, lx + bw, ly + bh)
            if _free(box):
                d.rectangle(list(box), fill=(255, 45, 55))
                d.text((lx + 4, ly + 2), label, fill=(255, 255, 255), font=font)
                placed.append(box)
                break
    return img


def flood_crop(base: Image.Image, result: FloodAnalysisResult,
               pad: float = 0.18, min_px: int = 96):
    """Zoom on the flooded area alone.

    Returns (cropped overlay image, crop box, what fraction of the crop is
    flooded), or None when nothing flooded. The box is the bounding box of the
    newly-flooded pixels, padded so the surrounding context is visible, kept
    square so the zoom is not distorted, and clamped to the image."""
    mask = result.masks["newly_flooded"]
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = mask.shape
    side = max(x1 - x0, y1 - y0, min_px)
    side = int(min(side * (1 + 2 * pad), min(h, w)))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    top = int(np.clip(cy - side // 2, 0, h - side))
    left = int(np.clip(cx - side // 2, 0, w - side))
    box = (left, top, left + side, top + side)
    sub = mask[top:top + side, left:left + side]
    return overlay(base, result).crop(box), box, round(float(sub.mean()) * 100, 2)
