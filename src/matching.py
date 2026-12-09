"""
matching.py
===========
Multi-Source Satellite Image Matching (paper's Future Work item — implemented).

Compares two SAR images using deep feature embeddings extracted from the SAME
trained ResNet50 backbone used for land-cover classification (module 1),
rather than raw pixel comparison. This lets two crops be compared even when
they are not pixel-aligned (different sensor pass, different crop, different
acquisition date) — the point of "multi-source" matching described in the
paper's Future Work section, as a learned-feature successor to classic
hand-crafted keypoint matching (Lowe, 2004).

Pipeline:
    Image A -> preprocess -> ResNet50 backbone -> GlobalAveragePooling (2048-d embedding)
    Image B -> preprocess -> ResNet50 backbone -> GlobalAveragePooling (2048-d embedding)
    similarity = cosine_similarity(embedding_A, embedding_B)   in [-1, 1]

The classification head (Dense-256 -> Dropout -> Dense-7) is NOT used here —
only the convolutional backbone's pooled feature output (the "gap" layer),
which is the standard deep-feature-embedding approach to image similarity.

This module does not retrain or reload the model — it reuses the SAME
in-memory keras.Model instance already loaded by model.load_model(), so the
embedding always reflects the currently loaded (fine-tuned, if available)
backbone weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import tensorflow as tf

from . import config
from .model import PredictionResult


@dataclass
class MatchResult:
    similarity: float               # cosine similarity, -1..1
    similarity_percent: float       # (similarity + 1) / 2 * 100, 0..100 — easier to read
    verdict: str                    # short human-readable interpretation
    class_a: str
    class_b: str
    confidence_a: float
    confidence_b: float
    same_predicted_class: bool
    embedding_dim: int


# Cache one embedding sub-model per underlying classifier id (mirrors the
# pattern gradcam.py uses for its grad-model) so the graph is not rebuilt on
# every request.
_EMBED_MODEL_CACHE: dict[int, tf.keras.Model] = {}


def _find_gap_layer(model: tf.keras.Model):
    """Locate the GlobalAveragePooling2D layer ('gap') added directly on top
    of the ResNet50 backbone in model.build_model(). Falls back to searching
    by type if the name ever changes."""
    try:
        return model.get_layer("gap")
    except ValueError:
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
                return layer
        raise ValueError(
            "Could not locate a GlobalAveragePooling2D layer to use as the "
            "embedding output. Expected a layer named 'gap' as built by "
            "model.build_model()."
        )


def _get_embedding_model(model: tf.keras.Model) -> tf.keras.Model:
    """Return a model: classifier input -> pooled 2048-d backbone feature
    (the layer immediately before the classification head), cached per model
    instance."""
    key = id(model)
    if key not in _EMBED_MODEL_CACHE:
        gap_layer = _find_gap_layer(model)
        _EMBED_MODEL_CACHE[key] = tf.keras.Model(
            inputs=model.input,
            outputs=gap_layer.output,
            name="sar_resnet50_embedding",
        )
    return _EMBED_MODEL_CACHE[key]


def extract_embedding(model: tf.keras.Model, tensor: np.ndarray) -> np.ndarray:
    """Run one preprocessed (1, 224, 224, 3) tensor through the shared
    ResNet50 backbone and return its pooled 2048-d feature embedding."""
    embed_model = _get_embedding_model(model)
    embedding = embed_model.predict(tensor, verbose=0)[0]  # (2048,)
    return np.asarray(embedding, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def _verdict_for(similarity: float, same_class: bool) -> str:
    """Plain-language interpretation. Thresholds are heuristic — deep-feature
    cosine similarity from an ImageNet-initialized/fine-tuned ResNet50 tends
    to sit well above 0 even for loosely related images, so the useful signal
    is RELATIVE similarity, not a calibrated physical-distance metric. That
    limitation is surfaced honestly rather than implying false precision.
    """
    if similarity >= 0.90:
        band = "Very high feature similarity — likely the same or a closely related source/scene."
    elif similarity >= 0.75:
        band = "High feature similarity — plausibly related sources (same land-cover type or nearby capture)."
    elif similarity >= 0.55:
        band = "Moderate feature similarity — some shared visual structure, but likely different sources."
    else:
        band = "Low feature similarity — likely unrelated sources."

    if same_class:
        return f"{band} Both images were also classified as the same land-cover class."
    return f"{band} The two images were classified as different land-cover classes."


def match(
    model: tf.keras.Model,
    tensor_a: np.ndarray,
    tensor_b: np.ndarray,
    prediction_a: Optional[PredictionResult] = None,
    prediction_b: Optional[PredictionResult] = None,
) -> MatchResult:
    """Full multi-source matching pipeline for two already-preprocessed
    tensors. `prediction_a`/`prediction_b` are optional PredictionResult
    objects (from model.predict) reused for extra context in the verdict —
    passing them avoids re-deriving the class label with a second pass.
    """
    emb_a = extract_embedding(model, tensor_a)
    emb_b = extract_embedding(model, tensor_b)
    similarity = cosine_similarity(emb_a, emb_b)
    similarity_percent = (similarity + 1.0) / 2.0 * 100.0

    class_a = prediction_a.predicted_class if prediction_a else ""
    class_b = prediction_b.predicted_class if prediction_b else ""
    same_class = bool(class_a) and (class_a == class_b)

    verdict = _verdict_for(similarity, same_class)

    return MatchResult(
        similarity=round(similarity, 4),
        similarity_percent=round(similarity_percent, 2),
        verdict=verdict,
        class_a=class_a,
        class_b=class_b,
        confidence_a=round(prediction_a.confidence, 2) if prediction_a else 0.0,
        confidence_b=round(prediction_b.confidence, 2) if prediction_b else 0.0,
        same_predicted_class=same_class,
        embedding_dim=int(emb_a.shape[0]),
    )
