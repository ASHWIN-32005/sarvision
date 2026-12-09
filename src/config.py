"""
config.py
=========
Central configuration for the SAR Land-Cover Classification & Chatbot prototype.

Responsibilities:
    * Load environment variables (GROQ_API_KEY) securely from a local .env file.
    * Define the fixed 7-class label set (order MUST match the model's output layer).
    * Define class -> highlight color mapping used by Grad-CAM overlays.
    * Define shared paths / constants used across the project.

No secret values are hard-coded here. GROQ_API_KEY is read from the process
environment (populated from a local .env file via python-dotenv). Nothing in
this file, the UI, logs, or error messages should ever print the raw key.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SAMPLE_IMAGES_DIR = DATA_DIR / "sample_images"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

# Real optical (non-SAR) training/validation data -- see
# models/optical_dataset_report.json for exactly where each class's images
# came from. Populated by scripts/download_dataset_optical.py (6 classes,
# EuroSAT) and scripts/fetch_desert_optical_resisc45.py (Desert, RESISC45).
TRAIN_OPTICAL_DIR = DATA_DIR / "train_optical"
VAL_OPTICAL_DIR = DATA_DIR / "val_optical"

MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Default location the app looks for a fine-tuned model. If it does not exist,
# the app falls back to an ImageNet-pretrained backbone with a freshly
# initialized (untrained) classification head, and clearly warns the user
# that predictions are not yet meaningful until train.py has been run on a
# real SAR dataset.
DEFAULT_MODEL_PATH = MODELS_DIR / "sar_resnet50.keras"

# Produced by train_dual_modality.py: the SAME architecture, fine-tuned on
# BOTH real SAR crops (data/train, data/val) and real optical images
# (data/train_optical, data/val_optical) together, so one model handles
# both modalities instead of only ever having seen SAR. app.py prefers this
# model over DEFAULT_MODEL_PATH when it exists; if it doesn't exist yet,
# nothing about the existing SAR-only behavior changes.
# Prefer the model retrained on the pixel-verified clean splits (see
# scripts/retrain_clean.py and models/evaluation_report_dual_clean.json).
# Falls back to the pre-September model if the clean one is absent.
_CLEAN_DUAL_PATH = MODELS_DIR / "sar_resnet50_dual_clean.keras"
_LEGACY_DUAL_PATH = MODELS_DIR / "sar_resnet50_dual.keras"
DUAL_MODEL_PATH = _CLEAN_DUAL_PATH if _CLEAN_DUAL_PATH.is_file() else _LEGACY_DUAL_PATH

# ---------------------------------------------------------------------------
# Environment variables (.env)
# ---------------------------------------------------------------------------
# Loads variables from a .env file in the project root, if present. This never
# overwrites variables already set in the real process environment (e.g. by
# the OS, a container, or CI secrets manager), so real deployments can simply
# set GROQ_API_KEY as a normal environment variable and skip .env entirely.
load_dotenv(BASE_DIR / ".env", override=False)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()

# Model used for the Groq chat completion. Overridable via env var so the
# supported model can be updated without touching source code.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()


def has_valid_groq_key() -> bool:
    """Cheap sanity check — does NOT call the network.

    A real validity check happens on first API call; this just filters out
    the empty / placeholder cases so the UI can fail gracefully and early.
    """
    if not GROQ_API_KEY:
        return False
    placeholder_markers = ("PROVIDED_SEPARATELY", "your_key_here", "changeme", "xxx")
    return not any(marker.lower() in GROQ_API_KEY.lower() for marker in placeholder_markers)


# ---------------------------------------------------------------------------
# Class labels (order matches the model's softmax output index)
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "Forest",
    "Desert",
    "Highway",
    "Residential",
    "River",
    "Sea/Lake",
    "Industrial",
]

NUM_CLASSES = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# Class-specific Grad-CAM highlight colors (RGB, 0-255)
# ---------------------------------------------------------------------------
CLASS_COLORS = {
    "Forest": (34, 139, 34),        # Green
    "River": (30, 60, 220),         # Blue
    "Highway": (220, 30, 30),       # Red
    "Desert": (255, 140, 0),        # Orange
    "Residential": (255, 140, 0),   # Orange
    "Industrial": (240, 220, 20),   # Yellow
    "Sea/Lake": (0, 200, 220),      # Cyan
}

# ---------------------------------------------------------------------------
# Model / preprocessing constants
# ---------------------------------------------------------------------------
IMAGE_SIZE = (224, 224)          # (height, width) expected by ResNet50
INPUT_SHAPE = (224, 224, 3)
GRADCAM_LAYER_NAME = "conv5_block3_out"   # final ResNet50 conv block
