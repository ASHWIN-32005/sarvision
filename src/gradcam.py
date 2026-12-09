"""
gradcam.py
==========
Grad-CAM explainability for the SAR ResNet50 classifier.

Implements Grad-CAM (Selvaraju et al., 2017) with `tf.GradientTape`, targeting
the final ResNet50 convolutional block output layer: `conv5_block3_out`.

Produces, from the model's own activations (nothing hand-drawn):
    1. The original (resized) image.
    2. The raw Grad-CAM heatmap.
    3. A class-specific colored highlighted-region overlay.

The ResNet50 backbone is stored as a nested sub-model inside the classifier
(see model.build_model). To read its internal activation with GradientTape we
build a small "grad model" that maps the classifier's input to
(backbone_conv_output, final_predictions) using the *same* input pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tensorflow as tf
from PIL import Image

from . import config


@dataclass
class GradCAMResult:
    heatmap: np.ndarray          # (224, 224) float32, 0-1, raw Grad-CAM activation
    overlay_image: Image.Image   # heatmap alpha-blended over the original (jet-ish)
    highlighted_region: Image.Image  # class-colored highlight over the original
    target_layer: str
    class_index: int
    class_name: str


def _find_backbone(model: tf.keras.Model) -> tf.keras.Model:
    """Locate the nested ResNet50 backbone sub-model (named 'resnet50' by
    keras.applications.ResNet50, or containing 'resnet50' in its name)."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "resnet50" in layer.name.lower():
            return layer
    raise ValueError("Could not locate a nested ResNet50 backbone in the given model.")


def _build_grad_model(model: tf.keras.Model, layer_name: str = config.GRADCAM_LAYER_NAME):
    """Build a model: input -> (target_conv_layer_output, model_predictions).

    Handles the case where `layer_name` lives inside a nested backbone
    sub-model (as produced by model.build_model), by re-wiring a functional
    model that exposes the intermediate activation as an extra output.
    """
    backbone = _find_backbone(model)

    try:
        target_layer = backbone.get_layer(layer_name)
    except ValueError as exc:
        raise ValueError(
            f"Layer '{layer_name}' not found in ResNet50 backbone. "
            f"Available conv5 layers: "
            f"{[l.name for l in backbone.layers if 'conv5' in l.name]}"
        ) from exc

    # A functional sub-model that shares weights with `backbone` and exposes
    # the target layer's activation as an output.
    backbone_with_activation = tf.keras.Model(
        inputs=backbone.input,
        outputs=[target_layer.output, backbone.output],
        name="resnet50_with_activation",
    )

    # Re-run the rest of the classifier's head on top of the backbone output,
    # reusing the SAME layer objects (weights shared, nothing re-initialized).
    model_input = model.input
    conv_activation, backbone_output = backbone_with_activation(model_input)

    x = backbone_output
    for layer in model.layers:
        # Skip the Input layer and the backbone sub-model itself; replay every
        # layer that sits after the backbone in the original functional graph.
        if layer is backbone or isinstance(layer, tf.keras.layers.InputLayer):
            continue
        x = layer(x)

    grad_model = tf.keras.Model(inputs=model_input, outputs=[conv_activation, x])
    return grad_model


# Cache grad-models per underlying keras.Model id to avoid rebuilding the
# graph on every single request (rebuilding is the expensive part).
_GRAD_MODEL_CACHE: dict[int, tf.keras.Model] = {}


def _get_grad_model(model: tf.keras.Model) -> tf.keras.Model:
    key = id(model)
    if key not in _GRAD_MODEL_CACHE:
        _GRAD_MODEL_CACHE[key] = _build_grad_model(model)
    return _GRAD_MODEL_CACHE[key]


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    tensor: np.ndarray,
    class_index: int,
) -> np.ndarray:
    """Core Grad-CAM computation using tf.GradientTape.

    Returns a (H, W) float32 heatmap normalized to [0, 1], upsampled to the
    original 224x224 input resolution.
    """
    grad_model = _get_grad_model(model)

    tensor_tf = tf.convert_to_tensor(tensor, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(tensor_tf, training=False)
        class_score = predictions[:, class_index]

    grads = tape.gradient(class_score, conv_output)  # (1, h, w, channels)
    if grads is None:
        raise RuntimeError(
            "Gradient computation returned None — the target layer may not be "
            "connected to the output in the computation graph."
        )

    # Global-average-pool the gradients over the spatial dims -> per-channel weight.
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (channels,)

    conv_output = conv_output[0]  # (h, w, channels)
    heatmap = tf.reduce_sum(conv_output * pooled_grads, axis=-1)  # (h, w)

    heatmap = tf.maximum(heatmap, 0)  # ReLU
    max_val = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_val + 1e-8)
    heatmap = heatmap.numpy()

    # Upsample to the input resolution (224x224) for overlaying.
    heatmap_img = Image.fromarray(np.uint8(heatmap * 255)).resize(
        config.IMAGE_SIZE, Image.BILINEAR
    )
    heatmap_resized = np.asarray(heatmap_img, dtype=np.float32) / 255.0
    return heatmap_resized


def _jet_colorize(heatmap: np.ndarray) -> np.ndarray:
    """Simple matplotlib-free 'jet-like' colormap: blue (low) -> red (high)."""
    h = np.clip(heatmap, 0, 1)
    r = np.clip(1.5 - np.abs(4 * h - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * h - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * h - 1), 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def make_heatmap_overlay(original: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a jet-colorized heatmap over the original image."""
    original_arr = np.asarray(original.convert("RGB").resize(config.IMAGE_SIZE), dtype=np.float32)
    heatmap_rgb = _jet_colorize(heatmap).astype(np.float32)
    blended = original_arr * (1 - alpha) + heatmap_rgb * alpha
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def make_class_highlighted_region(
    original: Image.Image,
    heatmap: np.ndarray,
    class_name: str,
    threshold: float = 0.5,
    alpha: float = 0.55,
) -> Image.Image:
    """Highlight the Grad-CAM-activated region using the class-specific color.

    Only pixels whose (normalized) heatmap activation exceeds `threshold` are
    tinted — this keeps the highlight tied to the model's own activation
    region rather than tinting the whole image uniformly.
    """
    color = config.CLASS_COLORS.get(class_name, (255, 255, 255))
    original_arr = np.asarray(original.convert("RGB").resize(config.IMAGE_SIZE), dtype=np.float32)

    mask = (heatmap >= threshold).astype(np.float32)  # (224, 224)
    # Soften the mask edges using the heatmap intensity itself, scaled by alpha.
    strength = (mask * heatmap * alpha)[..., None]  # (224, 224, 1)

    color_arr = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    highlighted = original_arr * (1 - strength) + color_arr * strength
    highlighted = np.clip(highlighted, 0, 255).astype(np.uint8)
    return Image.fromarray(highlighted)


def generate_gradcam(
    model: tf.keras.Model,
    original: Image.Image,
    tensor: np.ndarray,
    class_index: int,
    class_name: str,
) -> GradCAMResult:
    """Full Grad-CAM pipeline: heatmap -> overlay -> class-colored highlight."""
    heatmap = compute_gradcam_heatmap(model, tensor, class_index)
    overlay = make_heatmap_overlay(original, heatmap)
    highlighted = make_class_highlighted_region(original, heatmap, class_name)

    return GradCAMResult(
        heatmap=heatmap,
        overlay_image=overlay,
        highlighted_region=highlighted,
        target_layer=config.GRADCAM_LAYER_NAME,
        class_index=class_index,
        class_name=class_name,
    )


def describe_activation_region(heatmap: np.ndarray, threshold: float = 0.5) -> dict:
    """Summarize WHERE the Grad-CAM activation is concentrated, in plain,
    structured terms — used as grounding context for the Groq chatbot so it
    can answer "which region influenced the prediction" without inventing
    coordinates.
    """
    mask = heatmap >= threshold
    coverage_pct = float(mask.mean()) * 100.0

    if not mask.any():
        return {
            "activation_coverage_percent": 0.0,
            "primary_location": "diffuse / low-confidence activation",
        }

    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean() / heatmap.shape[0], xs.mean() / heatmap.shape[1]

    vertical = "top" if cy < 0.33 else ("bottom" if cy > 0.66 else "middle")
    horizontal = "left" if cx < 0.33 else ("right" if cx > 0.66 else "center")

    if vertical == "middle" and horizontal == "center":
        location = "center of the image"
    else:
        location = f"{vertical}-{horizontal} region of the image"

    return {
        "activation_coverage_percent": round(coverage_pct, 1),
        "primary_location": location,
    }
