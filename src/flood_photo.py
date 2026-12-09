"""
flood_photo.py -- flood segmentation for ordinary colour PHOTOGRAPHS.

WHY THIS EXISTS SEPARATELY FROM disaster.py
-------------------------------------------
disaster.py segments water in SAR by thresholding LOW BACKSCATTER: radar-dark
means water. That rule is wrong for a camera. In a daylight photograph muddy
floodwater is BRIGHT brown and vegetation is DARK, so the radar rule finds
exactly the wrong pixels -- measured on a real flood photo it labelled the
trees as water, called a caption box a 4.4 ha flood, and missed the river.

Ground photographs also cannot be differenced pixel-by-pixel: a before and an
after shot are taken from slightly different positions and zoom levels, so no
pixel corresponds to the same ground point. This module therefore segments
each photo INDEPENDENTLY and never subtracts one from the other.

WHAT IT USES INSTEAD
--------------------
The primary signal is COLOUR SATURATION, chosen after measuring real regions
in a real flood photograph:

    vegetation      saturation 0.71
    dry sandbank    saturation 0.48
    clear river     saturation 0.19
    muddy flood     saturation 0.14

Water is washed out whatever its colour -- muddy brown and clear grey both sit
far below foliage and bare sand. One cut on saturation therefore rejects BOTH
vegetation and dry ground, which a vegetation index alone does not.

Texture was tried first and REJECTED as the primary signal: on the same photo
the flowing river measured rougher (local std 0.073) than the dry sandbank it
had to be told apart from (0.056), because moving water ripples. It is kept
only as a weak secondary test.

  1. SATURATION. Low over water, high over foliage and bare ground.
  2. TEXTURE. A weak smoothness check, to drop small busy regions.
  3. SKY. Bright, smooth and near the top of the frame, so it passes both
     tests; it is removed explicitly rather than counted as flood.

HONEST LIMITS -- READ BEFORE QUOTING ANY NUMBER
-----------------------------------------------
* This is a classical segmenter, NOT a trained model. It has no learned notion
  of "flood"; it finds large smooth non-vegetated regions.
* It cannot tell floodwater from a river that is always there, from a lake, or
  from wet sand, in a single photo. Calling the result "flood" relies on the
  photograph being of a flood.
* Anything washed-out and smooth can be segmented as water: wet road, fresh
  concrete, haze, a pale wall. Saturation handles dry sand and vegetation, but
  it is not a flood detector.
* Measured on the one real before/after pair available: the flooded photo
  segments well; the dry photo's sandbank is correctly rejected. Two
  photographs is not a validation set, and no accuracy figure should be
  quoted from it.
* URBAN STREET SCENES FAIL. Dry asphalt is grey and desaturated, exactly like
  water on this test, so the road is segmented as flood. Measured on a paired
  street scene: 27.2% "water" on the dry photo against 26.0% on the flooded
  one -- the two are indistinguishable. Use this on natural scenes (rivers,
  fields, vegetated banks); do NOT use it on roads and car parks.
* BARE WARM GROUND costs accuracy. The muddy-water branch also accepts dry
  sand: on the one ground-level pair, the dry photo rose from 12.1% to 24.9%
  when that branch was added. It was kept because across 120 real aerial
  photographs the same change raised F1 from 0.72 to 0.84, but the two pull
  in opposite directions and that is a real trade, not a free win.

MEASURED ON 120 REAL PHOTOGRAPHS (60 flooded, 60 not, AIDER dataset)
--------------------------------------------------------------------
    segmented water, flooded photos      mean 52.8%
    segmented water, non-flooded photos  mean 30.5%
    best flood/no-flood decision         precision 0.81, recall 0.87,
                                         F1 0.84 at a 40% threshold

That is a decision about the whole photo, not pixel accuracy: no pixel masks
exist for these images, so how closely the segmented region matches the actual
water is NOT measured and must not be claimed.
* The area is in PIXELS and percent of frame only. A photograph has no scale
  and no ground projection, so hectares cannot be computed and are not
  reported. Anyone quoting an area in m^2 from a photo is wrong.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

MIN_REGION_FRACTION = 0.01     # a region under 1% of frame is noise, not flood
DARK_FLOOR          = 0.15     # below this is shadow, not water
BRIGHT_CEILING      = 0.90     # above this is a caption box or blown-out sky
SKY_TOP_FRACTION    = 0.45     # sky is only looked for in the top of the frame
TEXTURE_WINDOW      = 5


@dataclass
class PhotoFloodResult:
    width: int
    height: int
    water_fraction: float          # percent of the frame
    water_pixels: int
    region_count: int
    regions: list = field(default_factory=list)   # (x0,y0,x1,y1,pixels)
    texture_cut: float = 0.0
    saturation_cut: float = 0.0
    mask: Optional[np.ndarray] = None
    notes: list = field(default_factory=list)


def _box_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Mean over a (2w+1) square, via a summed-area table."""
    p = np.pad(x, w, mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)))
    k = 2 * w + 1
    s = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    return s / (k * k)


def _otsu(v: np.ndarray, bins: int = 128):
    """Otsu cut on a 1-D sample. Returns the threshold value."""
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    hist, edges = np.histogram(v, bins=bins)
    hist = hist.astype(np.float64)
    tot = hist.sum()
    if tot == 0:
        return float(np.median(v))
    p = hist / tot
    centres = (edges[:-1] + edges[1:]) / 2.0
    w0 = np.cumsum(p)
    w1 = 1.0 - w0
    m0 = np.cumsum(p * centres) / np.maximum(w0, 1e-12)
    mT = (p * centres).sum()
    m1 = (mT - np.cumsum(p * centres)) / np.maximum(w1, 1e-12)
    between = w0 * w1 * (m0 - m1) ** 2
    return float(centres[int(np.nanargmax(between))])


def _components(mask: np.ndarray, min_pixels: int):
    """4-connected components by iterative flood fill, largest first."""
    h, w = mask.shape
    seen = np.zeros_like(mask, bool)
    out = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys, xs):
        if seen[sy, sx]:
            continue
        stack = [(sy, sx)]
        seen[sy, sx] = True
        pix = []
        while stack:
            y, x = stack.pop()
            pix.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(pix) >= min_pixels:
            a = np.array(pix)
            out.append((int(a[:, 1].min()), int(a[:, 0].min()),
                        int(a[:, 1].max()) + 1, int(a[:, 0].max()) + 1, len(pix), a))
    out.sort(key=lambda r: -r[4])
    return out


def segment(image: Image.Image, max_side: int = 640) -> PhotoFloodResult:
    """Segment probable water in a photograph. See module docstring for limits."""
    img = image.convert("RGB")
    W0, H0 = img.size
    scale = min(1.0, max_side / max(W0, H0))
    if scale < 1.0:
        img = img.resize((max(1, int(W0 * scale)), max(1, int(H0 * scale))))
    a = np.asarray(img, np.float64) / 255.0
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    gray = 0.299 * R + 0.587 * G + 0.114 * B
    h, w = gray.shape
    notes = []

    m = _box_mean(gray, TEXTURE_WINDOW)
    texture = np.sqrt(np.maximum(_box_mean(gray * gray, TEXTURE_WINDOW) - m * m, 0.0))

    mx = a.max(2); mn = a.min(2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    sat = _box_mean(sat, 3)          # smooth so single bright pixels do not cut holes

    # One cut on saturation separates water from BOTH foliage and bare ground.
    # Otsu picks it from the image, but it is clamped: on a photo that is
    # almost entirely water Otsu would split the water itself.
    sat_cut = float(np.clip(_otsu(sat.ravel()), 0.18, 0.40))
    low_sat = sat <= sat_cut

    # Texture is only a weak backstop here -- see the module docstring for why
    # it cannot be the primary test. The cut is deliberately loose.
    tex_cut = float(np.percentile(texture[low_sat], 90)) if low_sat.any() \
        else float(np.percentile(texture, 90))

    # Two things are washed-out but are not water: near-white graphics (caption
    # boxes, blown-out sky) and deep shadow. Measured on the test photos, water
    # sits around luminance 0.60-0.66, foliage 0.21, captions above 0.9 and
    # shadow below 0.12 -- so a brightness band removes both without touching
    # the water.
    in_band = (gray > DARK_FLOOR) & (gray < BRIGHT_CEILING)

    # Low saturation alone misses strongly coloured muddy floodwater: measured
    # on a real aerial flood photo, the orange-brown water failed the
    # saturation test and only 5.6% of an almost entirely flooded frame was
    # segmented. Turbid water is warm (R > G > B) and smooth, and unlike bare
    # soil it is flat, so a second branch catches it: warm, smooth, and not
    # vegetated.
    warm = (R > G) & (G >= B) & ((R - B) > 0.06)
    very_smooth = texture <= np.percentile(texture, 55)
    exg = 2 * G - R - B
    non_veg = exg <= _otsu(exg.ravel())
    muddy = warm & very_smooth & non_veg

    water = (low_sat | muddy) & in_band & (texture <= tex_cut)

    # Sky: bright and smooth, in the top of the frame. Removed explicitly.
    rows = np.arange(h)[:, None] * np.ones((1, w))
    # Sky is in the top of the frame, smooth, and brighter than the scene
    # median. The old test required the top 15% of brightness, which a sunset
    # sky fails -- measured: 27% of a dry sunset photo was segmented as water.
    sky = (water & (rows < h * SKY_TOP_FRACTION)
           & (gray > np.median(gray))
           & (texture <= np.percentile(texture, 40)))
    if sky.sum() > 0.005 * water.size:
        water = water & ~sky
        notes.append(f"Removed {100.0*sky.mean():.1f}% of the frame as sky.")

    regions = _components(water, int(MIN_REGION_FRACTION * water.size))
    kept = np.zeros_like(water)
    for x0, y0, x1, y1, n, pix in regions:
        kept[pix[:, 0], pix[:, 1]] = True
    dropped = water.sum() - kept.sum()
    if dropped > 0:
        notes.append(f"Dropped {dropped} scattered pixels in regions under "
                     f"{MIN_REGION_FRACTION:.0%} of the frame.")
    water = kept

    if scale < 1.0:
        water = np.asarray(Image.fromarray((water * 255).astype(np.uint8))
                           .resize((W0, H0), Image.NEAREST)) > 127
        regions = _components(water, int(MIN_REGION_FRACTION * water.size))

    notes.append("Area is in pixels and percent of frame. A photograph has no "
                 "ground scale, so hectares are not computed.")
    return PhotoFloodResult(
        width=W0, height=H0,
        water_fraction=round(float(water.mean()) * 100.0, 2),
        water_pixels=int(water.sum()),
        region_count=len(regions),
        regions=[(x0, y0, x1, y1, n) for x0, y0, x1, y1, n, _ in regions],
        texture_cut=round(float(tex_cut), 5),
        saturation_cut=round(float(sat_cut), 5),
        mask=water, notes=notes)


def overlay(image: Image.Image, result: PhotoFloodResult,
            strength: float = 0.55) -> Image.Image:
    """The photo with segmented water tinted red."""
    base = np.asarray(image.convert("RGB"), np.float64)
    m = result.mask
    if m is None:
        return image.convert("RGB")
    tint = np.array([235.0, 45.0, 55.0])
    base[m] = base[m] * (1 - strength) + tint * strength
    return Image.fromarray(base.astype(np.uint8))


def annotate(image: Image.Image, result: PhotoFloodResult,
             max_boxes: int = 6) -> Image.Image:
    """Overlay plus a labelled box on each segmented region."""
    from PIL import ImageDraw, ImageFont
    img = overlay(image, result)
    d = ImageDraw.Draw(img)
    size = max(13, img.size[0] // 45)
    font = None
    for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(path, size); break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    total = float(result.width * result.height)
    for x0, y0, x1, y1, n in result.regions[:max_boxes]:
        d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(255, 45, 55), width=3)
        label = f"water {100.0 * n / total:.1f}% of frame"
        tb = d.textbbox((0, 0), label, font=font)
        bw, bh = tb[2] - tb[0] + 10, tb[3] - tb[1] + 7
        lx = min(max(0, x0), img.size[0] - bw)
        ly = y0 - bh - 1 if y0 - bh - 1 >= 0 else min(y1 + 2, img.size[1] - bh)
        d.rectangle([lx, ly, lx + bw, ly + bh], fill=(255, 45, 55))
        d.text((lx + 5, ly + 3), label, fill=(255, 255, 255), font=font)
    return img
