"""
preprocessing.py
=================
Image loading and preprocessing for the ResNet50 SAR classifier.

Pipeline for every input image:
    1. Load (from a file path, bytes, or PIL.Image).
    2. Auto-rotate per any embedded EXIF orientation tag. SAR product crops
       never carry this tag, but real-world photos from phone cameras
       (e.g. a selfie uploaded to test the classifier on a non-SAR image)
       often do -- without this step such an image would silently get
       classified sideways or upside-down.
    3. Convert to RGB (SAR products are often single/grayscale-channel; ResNet50
       expects 3 channels, so grayscale is replicated across channels).
    4. Resize to 224x224.
    5. Apply keras.applications.resnet50.preprocess_input.
    6. Expand to a batch tensor of shape (1, 224, 224, 3).

Note: this pipeline will classify ANY image it is given -- a satellite SAR
crop, an optical photo, or a phone selfie taken in a desert or forest -- into
one of the 7 trained land-cover classes. There is no format gate here (see
src/modality.py for the separate, non-blocking Inspector panel). That is
intentional: the model was only trained on SAR imagery, so a confident
result on a non-SAR photo is coincidental agreement in visual texture/color,
not evidence the model "understands" photos -- but it will always return
*some* class and confidence rather than erroring out.

Caption-band crop marker: this project's own demo sample generator
(scripts/generate_geotiff_samples.py) burns a visible location/date caption
onto its "_geotagged.jpg" files so the tag is visible without opening a
metadata inspector. That caption physically covers real scene pixels at the
bottom of the image, and feeding it to the classifier as-is measurably
distorts the result (a real, observed case: a Highway sample classified as
Industrial once its bottom quarter was covered by an opaque caption bar).
Rather than have every consumer of this module special-case that one script,
the generator writes a small machine-readable marker into the file's own
ImageDescription EXIF tag -- "[AppClassifyCropBottomPx=N]" -- recording
exactly how many pixels of ITS OWN bottom are caption, not land-cover
content. load_image() below looks for that exact marker and crops those rows
off before anything else happens. This is opt-in per file: a real user's
uploaded photo (a phone selfie, any real SAR/optical image) carries no such
tag and is loaded exactly as before, byte for byte unaffected.
"""

from __future__ import annotations

import io
import re
from typing import Union

import numpy as np
from PIL import Image, ImageOps
from tensorflow.keras.applications.resnet50 import preprocess_input

from . import config


ImageInput = Union[str, bytes, "Image.Image"]

_CROP_MARKER_RE = re.compile(r"\[AppClassifyCropBottomPx=(\d+)\]")


def _strip_caption_band(img: Image.Image) -> Image.Image:
    """Crop off a bottom caption band, but ONLY if this exact file opted in
    via the "[AppClassifyCropBottomPx=N]" marker in its own ImageDescription
    EXIF tag (see module docstring). Any image without that marker -- which
    is every real-world upload -- passes through completely unchanged."""
    try:
        exif = img.getexif()
        description = exif.get(0x010E) if exif else None
    except Exception:  # noqa: BLE001 - never let a malformed EXIF block classification
        description = None

    if isinstance(description, bytes):
        description = description.decode("utf-8", "replace")
    if not description:
        return img

    match = _CROP_MARKER_RE.search(description)
    if not match:
        return img

    crop_px = int(match.group(1))
    if 0 < crop_px < img.height:
        img = img.crop((0, 0, img.width, img.height - crop_px))
    return img


def load_image(source: ImageInput) -> Image.Image:
    """Load an image from a file path, raw bytes, or an existing PIL Image."""
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)

    img = ImageOps.exif_transpose(img)  # no-op if there is no EXIF orientation tag
    img = _strip_caption_band(img)      # no-op unless our own crop marker is present
    return img.convert("RGB")


def resize_image(img: Image.Image, size: tuple[int, int] = config.IMAGE_SIZE) -> Image.Image:
    """Resize to the model's expected spatial dimensions (224 x 224)."""
    return img.resize(size, Image.BILINEAR)


def to_model_input(img: Image.Image) -> np.ndarray:
    """Convert a PIL image into a ResNet50-ready batch tensor.

    Returns
    -------
    np.ndarray of shape (1, 224, 224, 3), dtype float32, already run through
    keras.applications.resnet50.preprocess_input (caffe-style BGR + mean
    subtraction).
    """
    resized = resize_image(img)
    arr = np.asarray(resized, dtype=np.float32)          # (224, 224, 3), RGB, 0-255
    arr = np.expand_dims(arr, axis=0)                     # (1, 224, 224, 3)
    arr = preprocess_input(arr)                            # ResNet50-specific preprocessing
    return arr


def preprocess(source: ImageInput) -> tuple[Image.Image, np.ndarray]:
    """Full preprocessing pipeline.

    Returns
    -------
    (display_image, model_tensor)
        display_image : the resized RGB PIL.Image (224x224), useful for showing
                         the "original" alongside Grad-CAM overlays at matching
                         resolution.
        model_tensor   : np.ndarray (1, 224, 224, 3) ready to feed the model.
    """
    raw = load_image(source)
    resized = resize_image(raw)
    tensor = to_model_input(raw)
    return resized, tensor
