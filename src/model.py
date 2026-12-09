"""
model.py
========
ResNet50 transfer-learning model for 7-class SAR land-cover classification.

Architecture:
    ImageNet-pretrained ResNet50 (no top) -> GlobalAveragePooling2D
        -> Dense(256, relu, L2=1e-4) -> Dropout(0.4) -> Dense(7, softmax)

Responsibilities kept here:
    * build_model()      - construct the architecture described above.
    * load_model()        - load fine-tuned weights if available, otherwise
                             fall back to the untrained (but ImageNet-backboned)
                             architecture and flag it as such.
    * predict()            - run inference and return class, confidence and the
                             full probability distribution.
    * unfreeze_for_finetune() - used by train.py for stage-2 fine-tuning.

This module does NOT do image preprocessing (see preprocessing.py) or
explainability (see gradcam.py) — kept separate per the project's modular
structure requirement.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from tensorflow.keras.applications import ResNet50

from . import config

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Structured result of a single ResNet50 forward pass."""

    predicted_class: str
    confidence: float                       # 0-100, confidence of predicted_class
    probabilities: dict[str, float]         # class_name -> 0-100 for all 7 classes
    raw_probabilities: np.ndarray           # (7,) float32, sums to 1.0
    is_model_trained: bool                  # False if using the untrained fallback head


def build_model(
    input_shape: tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = config.NUM_CLASSES,
    freeze_backbone: bool = True,
) -> keras.Model:

    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=input_shape,
    )
    base_model.trainable = not freeze_backbone

    inputs = keras.Input(shape=input_shape, name="sar_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(
        256,
        activation="relu",
        name="fc_256",
        kernel_regularizer=regularizers.l2(1e-4),
    )(x)
    x = layers.Dropout(0.4, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="land_cover_predictions")(x)

    model = keras.Model(inputs, outputs, name="sar_resnet50_classifier")
    return model


def unfreeze_for_finetune(model: keras.Model, num_layers_from_end: int = 100) -> keras.Model:

    base_model = model.get_layer("resnet50") if _has_layer(model, "resnet50") else None
    if base_model is None:
        # Backbone may be nested under a different auto-generated name; search.
        for layer in model.layers:
            if isinstance(layer, keras.Model) and "resnet50" in layer.name:
                base_model = layer
                break
    if base_model is None:
        logger.warning("Could not locate ResNet50 backbone sub-model for fine-tuning.")
        return model

    base_model.trainable = True
    for layer in base_model.layers[:-num_layers_from_end]:
        layer.trainable = False
    n_trainable = sum(1 for l in base_model.layers if l.trainable)
    logger.info(
        "Unfroze last %d of %d backbone layers (%d trainable layers total).",
        num_layers_from_end, len(base_model.layers), n_trainable,
    )
    return model


def _has_layer(model: keras.Model, name: str) -> bool:
    try:
        model.get_layer(name)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Version-tolerant loading
# ---------------------------------------------------------------------------
# A .keras archive records the Keras version that wrote it. Loading it under an
# OLDER Keras fails, because newer versions serialise config keys the older
# deserialiser rejects (e.g. "input_axes" on initialisers). The weights
# themselves are unaffected, so stripping those keys from config.json and
# re-reading is lossless. This matters in practice: the model is trained on one
# machine and demonstrated on another.
_COMPAT_DROP = ("input_axes", "output_axes", "renorm", "renorm_clipping",
                "renorm_momentum", "quantization_config")


def _load_keras_compat(model_path: str) -> keras.Model:
    """keras.models.load_model, with a fallback for cross-version archives."""
    try:
        return keras.models.load_model(model_path)
    except Exception as exc:  # noqa: BLE001 - any deserialisation failure
        logger.warning(
            "Direct load of %s failed under keras %s (%s); retrying with the "
            "config-compatibility shim.",
            model_path, keras.__version__, type(exc).__name__,
        )

    import json as _json, os as _os, tempfile as _tempfile, zipfile as _zipfile

    def _clean(o):
        if isinstance(o, dict):
            for k in _COMPAT_DROP:
                o.pop(k, None)
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(x) for x in o]
        return o

    tmp_dir = _tempfile.mkdtemp(prefix="sarvision_compat_")
    tmp = _os.path.join(tmp_dir, "compat.keras")
    with _zipfile.ZipFile(model_path) as zin:
        meta = _json.loads(zin.read("metadata.json"))
        meta["keras_version"] = keras.__version__
        with _zipfile.ZipFile(tmp, "w", _zipfile.ZIP_STORED) as z:
            z.writestr("metadata.json", _json.dumps(meta))
            z.writestr("config.json",
                       _json.dumps(_clean(_json.loads(zin.read("config.json")))))
            z.writestr("model.weights.h5", zin.read("model.weights.h5"))
    model = keras.models.load_model(tmp, compile=False)
    try:
        _os.remove(tmp)
        _os.rmdir(tmp_dir)
    except OSError:
        pass
    return model


_MODEL_CACHE: Optional[keras.Model] = None
_MODEL_IS_TRAINED: bool = False


def load_model(model_path=config.DEFAULT_MODEL_PATH, force_reload: bool = False) -> tuple[keras.Model, bool]:
    """Load the fine-tuned model if present on disk; otherwise build a fresh
    (untrained head) architecture so the rest of the pipeline is still fully
    exercisable end-to-end.

    Returns
    -------
    (model, is_trained)
    """
    global _MODEL_CACHE, _MODEL_IS_TRAINED

    if _MODEL_CACHE is not None and not force_reload:
        return _MODEL_CACHE, _MODEL_IS_TRAINED

    model_path = str(model_path)
    if tf.io.gfile.exists(model_path):
        logger.info("Loading fine-tuned model from %s", model_path)
        model = _load_keras_compat(model_path)
        is_trained = True
    else:
        logger.warning(
            "No fine-tuned model found at %s. Falling back to an ImageNet-"
            "backboned ResNet50 with an UNTRAINED 7-class head. Run train.py "
            "on a real SAR dataset before relying on predictions.",
            model_path,
        )
        model = build_model()
        is_trained = False

    _MODEL_CACHE = model
    _MODEL_IS_TRAINED = is_trained
    return model, is_trained


def predict(model: keras.Model, tensor: np.ndarray, is_trained: bool) -> PredictionResult:
    """Run a forward pass and package the result.

    Parameters
    ----------
    tensor : np.ndarray of shape (1, 224, 224, 3), already preprocessed.
    """
    raw_probs = model.predict(tensor, verbose=0)[0]  # (7,)
    raw_probs = np.asarray(raw_probs, dtype=np.float32)

    top_idx = int(np.argmax(raw_probs))
    predicted_class = config.CLASS_NAMES[top_idx]
    confidence = float(raw_probs[top_idx]) * 100.0

    probabilities = {
        cls: float(p) * 100.0 for cls, p in zip(config.CLASS_NAMES, raw_probs)
    }

    return PredictionResult(
        predicted_class=predicted_class,
        confidence=confidence,
        probabilities=probabilities,
        raw_probabilities=raw_probs,
        is_model_trained=is_trained,
    )
