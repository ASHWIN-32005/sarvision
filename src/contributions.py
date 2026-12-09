"""
contributions.py
=================
Community-Driven Dataset Expansion (paper's Future Work item D).

Lets a user submit their own labeled SAR image to grow the training pool
over time. Per the paper's exact spec: each submission is run back through
the trained classifier first, and only samples where the model's own
confidence in the SUBMITTED label (not necessarily the model's top-1 guess)
is 50% or higher are accepted automatically; anything below that threshold
is queued for manual review instead of being silently discarded or forced
in. The confidence check is a starting filter, not a correctness guarantee
-- exactly as the paper frames it.

Storage layout (kept separate from the curated data/train, data/val used to
train the shipped model, so a contribution can never silently corrupt the
existing dataset):

    models/contributions/
        accepted/<ClassName>/<uuid>.png        # confidence >= 50% in the claimed label
        pending_review/<ClassName>/<uuid>.png   # confidence < 50%, needs a human to check
        manifest.jsonl                          # one JSON line per submission (audit trail)

Folding "accepted/" into data/train/ for an actual retrain is a deliberate
manual step (train.py already exists for that) -- this module only screens
and stores; it never retrains anything on its own.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image

from . import config
from .model import PredictionResult

ACCEPT_THRESHOLD = 50.0  # percent, per the paper's exact spec ("50% or higher")

CONTRIBUTIONS_DIR = config.MODELS_DIR / "contributions"
ACCEPTED_DIR = CONTRIBUTIONS_DIR / "accepted"
PENDING_DIR = CONTRIBUTIONS_DIR / "pending_review"
MANIFEST_PATH = CONTRIBUTIONS_DIR / "manifest.jsonl"


@dataclass
class ContributionResult:
    contribution_id: str
    claimed_label: str
    predicted_label: str
    confidence_in_claimed_label: float   # 0-100, probabilities[claimed_label]
    top1_confidence: float               # 0-100, the model's own top prediction confidence
    decision: str                        # "auto_accepted" | "needs_review" | "rejected"
    reason: str
    stored_path: Optional[str]
    is_trained: bool
    source: str = "manual_contribution"  # "manual_contribution" | "auto_classify" -- see submit()


def _ensure_dirs() -> None:
    ACCEPTED_DIR.mkdir(parents=True, exist_ok=True)
    PENDING_DIR.mkdir(parents=True, exist_ok=True)


def decide(claimed_label: str, prediction: PredictionResult) -> tuple[str, str]:
    """Pure decision logic (no file I/O), so it can be unit-tested without a
    real model or disk access. Returns (decision, reason).
    """
    if claimed_label not in config.CLASS_NAMES:
        return "rejected", f"'{claimed_label}' is not one of the 7 trained classes."

    if not prediction.is_model_trained:
        return (
            "needs_review",
            "The currently loaded model is untrained (ImageNet backbone only), so its "
            "confidence numbers are not meaningful -- every submission is queued for "
            "manual review until a fine-tuned model is loaded.",
        )

    confidence_in_claimed = prediction.probabilities.get(claimed_label, 0.0)
    if confidence_in_claimed >= ACCEPT_THRESHOLD:
        return (
            "auto_accepted",
            f"Model confidence in the submitted label '{claimed_label}' is "
            f"{confidence_in_claimed:.2f}% (>= {ACCEPT_THRESHOLD:.0f}% threshold).",
        )
    return (
        "needs_review",
        f"Model confidence in the submitted label '{claimed_label}' is only "
        f"{confidence_in_claimed:.2f}% (< {ACCEPT_THRESHOLD:.0f}% threshold) -- "
        f"queued for manual review rather than accepted automatically.",
    )


def submit(
    image: Image.Image,
    claimed_label: str,
    prediction: PredictionResult,
    source: str = "manual_contribution",
) -> ContributionResult:
    """Screen and (if not rejected) store one image into the contribution pool.

    `prediction` must come from running the SAME image through model.predict()
    -- this function does not re-run the model itself, so it stays free of a
    TensorFlow dependency and is easy to unit-test with a stubbed prediction.

    `source` records WHERE the (claimed_label, image) pair actually came from,
    for an honest audit trail:
      * "manual_contribution" -- a user explicitly chose this label on the
        Community Dataset Contribution panel, asserting it as ground truth.
      * "auto_classify" -- harvested automatically from a plain classify()
        call, using the model's OWN top prediction as the "claimed" label.
        This is a self-label, not an independent human assertion -- treat
        pool entries from this source as weaker provenance than manual ones
        when reviewing or eventually retraining on the pool.
    """
    decision, reason = decide(claimed_label, prediction)

    confidence_in_claimed = prediction.probabilities.get(claimed_label, 0.0)
    contribution_id = str(uuid.uuid4())
    stored_path: Optional[str] = None

    if decision != "rejected":
        _ensure_dirs()
        target_dir = (ACCEPTED_DIR if decision == "auto_accepted" else PENDING_DIR) / claimed_label
        target_dir.mkdir(parents=True, exist_ok=True)
        stored_path = str(target_dir / f"{contribution_id}.png")
        image.convert("RGB").save(stored_path, format="PNG")

        MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MANIFEST_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "contribution_id": contribution_id,
                "timestamp": time.time(),
                "claimed_label": claimed_label,
                "predicted_label": prediction.predicted_class,
                "confidence_in_claimed_label": round(confidence_in_claimed, 2),
                "top1_confidence": round(prediction.confidence, 2),
                "decision": decision,
                "reason": reason,
                "stored_path": stored_path,
                "is_model_trained": prediction.is_model_trained,
                "source": source,
            }) + "\n")

    return ContributionResult(
        contribution_id=contribution_id,
        claimed_label=claimed_label,
        predicted_label=prediction.predicted_class,
        confidence_in_claimed_label=round(confidence_in_claimed, 2),
        top1_confidence=round(prediction.confidence, 2),
        decision=decision,
        reason=reason,
        stored_path=stored_path,
        is_trained=prediction.is_model_trained,
        source=source,
    )


def pool_stats() -> dict:
    """Count accepted/pending contributions per class -- lets the UI show the
    pool 'growing over time' rather than being a write-only black hole."""
    stats: dict = {"accepted": {}, "pending_review": {}}
    for bucket_name, bucket_dir in (("accepted", ACCEPTED_DIR), ("pending_review", PENDING_DIR)):
        if not bucket_dir.is_dir():
            continue
        for class_dir in sorted(bucket_dir.iterdir()):
            if class_dir.is_dir():
                stats[bucket_name][class_dir.name] = sum(1 for _ in class_dir.glob("*.png"))
    return stats
