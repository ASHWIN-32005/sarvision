"""
make_sample_images.py
======================
Generates a handful of small SYNTHETIC placeholder images (one per trained
class) into data/sample_images/, purely so the Streamlit app has something to
demo before a real SAR dataset is supplied. These are procedurally generated
noise/gradient patterns — NOT real SAR imagery, and NOT used for training.

Run:
    python scripts/make_sample_images.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

rng = np.random.default_rng(42)

# Rough visual "flavor" per class using base tone + texture, just so the
# placeholders look distinguishable in a demo (not radiometrically meaningful).
BASE_TONE = {
    "Forest": (40, 70, 40),
    "Desert": (190, 160, 100),
    "Highway": (90, 90, 95),
    "Residential": (150, 130, 110),
    "River": (50, 90, 140),
    "Sea/Lake": (30, 80, 120),
    "Industrial": (110, 110, 90),
}


def make_texture(base: tuple[int, int, int], size=(224, 224)) -> Image.Image:
    noise = rng.normal(loc=0, scale=22, size=(size[1], size[0], 3))
    arr = np.array(base, dtype=np.float32).reshape(1, 1, 3) + noise
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    return img


def main():
    out_dir = config.SAMPLE_IMAGES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    for cls in config.CLASS_NAMES:
        base = BASE_TONE[cls]
        img = make_texture(base)
        draw = ImageDraw.Draw(img)
        label = f"placeholder: {cls}"
        draw.rectangle([0, 0, 224, 18], fill=(0, 0, 0))
        draw.text((4, 4), label, fill=(255, 255, 255))

        filename = cls.replace("/", "_") + "_placeholder.png"
        img.save(out_dir / filename)
        print(f"Wrote {out_dir / filename}")


if __name__ == "__main__":
    main()
