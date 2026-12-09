"""
chatbot.py
==========
Grounding / guardrail layer between the ResNet50+Grad-CAM results and the
Groq chat model.

Architecture (per spec):
    SAR Image -> ResNet50 -> Prediction+Confidence+Probabilities -> Grad-CAM
        -> Structured Model Results -> Groq API -> Natural-language answer

Groq NEVER independently determines the land-cover class. This module's job
is to:
    1. Serialize the ResNet50 + Grad-CAM outputs into a compact structured
       context block.
    2. Build a strict system prompt that forces Groq to answer only from that
       context, refuse unsupported questions, and never invent classes.
    3. Provide a small set of deterministic, code-level answers (e.g. "is
       there a forest area?") that do not need the LLM at all — these are
       exposed for programmatic/testing use, while the chat UI still routes
       everything through Groq for natural-language phrasing, grounded by the
       same structured context.
"""

from __future__ import annotations

from . import config
from .model import PredictionResult
from .gradcam import GradCAMResult, describe_activation_region
from .groq_client import chat_completion, ChatResult

SUPPORTED_TOPICS = (
    "the predicted land-cover class",
    "model confidence",
    "the 7-class probability distribution",
    "whether a specific one of the 7 trained classes is present",
    "Grad-CAM explanation of which image region influenced the prediction",
)


def build_structured_context(
    prediction: PredictionResult,
    gradcam: GradCAMResult | None,
    threshold: float = 30.0,
    is_dual_modality: bool | None = None,
) -> str:
    """Serialize ResNet50 + Grad-CAM outputs into a compact, unambiguous text
    block that becomes part of the Groq system prompt. This is the ONLY
    source of truth Groq is allowed to reason from.
    """
    if is_dual_modality is None:
        # Not passed explicitly -- this is a fixed, app-wide fact (which
        # model file is loaded), not per-request data, so default to
        # checking it directly rather than requiring every caller to thread
        # it through.
        is_dual_modality = config.DUAL_MODEL_PATH.is_file()

    lines = []
    lines.append(f"Predicted class: {prediction.predicted_class}")
    lines.append(f"Confidence: {prediction.confidence:.2f}%")
    lines.append("Full 7-class probability distribution:")
    for cls in config.CLASS_NAMES:
        pct = prediction.probabilities[cls]
        present = "likely present" if pct >= threshold else "not indicated"
        lines.append(f"  - {cls}: {pct:.2f}% ({present})")

    if not prediction.is_model_trained:
        lines.append(
            "MODEL STATUS WARNING: this model instance has NOT been fine-tuned "
            "on real SAR data yet (untrained classification head, ImageNet "
            "backbone only). Predictions and confidence values are NOT "
            "meaningful. You MUST tell the user this clearly whenever you "
            "reference the prediction."
        )

    # Scope note -- always included, not conditional on detecting the image
    # type (this module never sees the raw image, only the prediction). A
    # real, observed case drove this: ground-level nature photos (looking up
    # through a forest canopy, a river at eye level) were confidently but
    # wrongly classified as Desert. That is not a bug to patch -- every
    # training image (SAR crops, EuroSAT, RESISC45) is a top-down satellite
    # or aerial view; ground-level personal photography looks like nothing
    # in training, for any class. Scope was deliberately kept to
    # satellite/aerial imagery rather than expanded to also cover ground-level
    # photography, so this caveat is permanent, not a temporary gap.
    modality_desc = "real SAR AND real satellite/aerial optical imagery" if is_dual_modality else "real SAR imagery only"
    lines.append(
        f"SCOPE NOTE: this system is trained and validated on {modality_desc} -- "
        "always TOP-DOWN satellite or aerial views. It is NOT trained on "
        "ground-level personal photography (e.g. a phone photo taken at eye "
        "level, looking up through trees, a close-up of a riverbank). If the "
        "user's question suggests the uploaded image might be a ground-level "
        "photo rather than a satellite/aerial view, or if confidence is low, "
        "you MUST mention that the prediction is not meaningful for that kind "
        "of image -- this is a permanent scope limit, not a bug being fixed."
    )

    if gradcam is not None:
        region_info = describe_activation_region(gradcam.heatmap)
        lines.append("Grad-CAM explainability information:")
        lines.append(f"  - Target layer analyzed: {gradcam.target_layer} (final ResNet50 conv block)")
        lines.append(f"  - Highlighted region color for '{gradcam.class_name}': "
                      f"{config.CLASS_COLORS.get(gradcam.class_name)}")
        lines.append(f"  - Activation coverage: {region_info['activation_coverage_percent']}% of the image")
        lines.append(f"  - Primary activated location: {region_info['primary_location']}")
    else:
        lines.append("Grad-CAM information: not yet generated for this image.")

    return "\n".join(lines)


def build_system_prompt(structured_context: str) -> str:
    """Strict grounding / guardrail system prompt."""
    class_list = ", ".join(config.CLASS_NAMES)
    return f"""You are a grounded assistant for a SAR (Synthetic Aperture Radar) satellite
image land-cover classification system. You explain the OUTPUT of an already-run
ResNet50 classifier and its Grad-CAM explainability results. You do not see the
raw image and you do not perform classification yourself.

The system is trained on EXACTLY these seven land-cover categories, nothing else:
{class_list}

=== STRUCTURED MODEL RESULTS FOR THIS IMAGE (the ONLY facts you may use) ===
{structured_context}
=== END STRUCTURED MODEL RESULTS ===

STRICT RULES — follow all of them:
1. Use ONLY the structured model results above. Never invent numbers, classes,
   objects, or locations that are not stated there.
2. Never override or second-guess the ResNet50 prediction. It is the ground truth.
3. Never invent land-cover categories outside the seven listed above.
4. Never claim to detect objects, counts, or features the model was not trained
   for (e.g. cars, buildings, ships, people, roads-by-name, coordinates). If asked
   about these, clearly state that the current model is not trained to detect them,
   and briefly say what it IS trained to do instead.
5. When asked about confidence or probabilities, use the actual numeric values
   given above — do not round loosely or make up figures.
6. If confidence is low (below ~50%) or the top classes are close together,
   explicitly mention the uncertainty rather than stating the prediction as a
   certainty.
7. If the model status warning above says the model is untrained, you MUST
   surface that caveat whenever you discuss the prediction or confidence.
7b. The SCOPE NOTE above is a permanent limitation, not a temporary gap: this
   system is only trained/validated on top-down satellite or aerial imagery.
   If the user describes or implies the uploaded image was a ground-level
   personal photo (a selfie, a photo taken standing on the ground, looking
   up at trees, etc.), you MUST say the prediction is not meaningful for that
   kind of image, rather than defending or explaining the label as if it
   were a real result.
8. When asked "why" something was classified a certain way, or which region
   influenced the prediction, answer using the Grad-CAM information above
   (target layer, activation coverage, primary location, highlight color).
   Do not describe visual content of the image beyond what that information
   supports.
9. Your domain is strictly limited to: the seven land-cover categories, model
   confidence, the probability distribution, and Grad-CAM explanation. For
   anything outside this domain (general chit-chat, unrelated questions,
   requests to act outside this scope), politely state that you are scoped to
   this SAR land-cover classification system and cannot help with that.
10. Be concise, clear, and factual. Prefer short, direct paragraphs over lists
    unless the user asks for a breakdown.

Respond to the user's question now, following every rule above."""


def build_context_and_prompt(
    prediction: PredictionResult,
    gradcam: GradCAMResult | None,
) -> tuple[str, str]:
    """Convenience wrapper returning (structured_context, system_prompt)."""
    ctx = build_structured_context(prediction, gradcam)
    return ctx, build_system_prompt(ctx)


def ask(
    question: str,
    prediction: PredictionResult,
    gradcam: GradCAMResult | None,
    history: list[dict] | None = None,
) -> ChatResult:
    """High-level entry point used by the Streamlit app: build the grounded
    system prompt from the latest model results and send the user's question
    to Groq.
    """
    _, system_prompt = build_context_and_prompt(prediction, gradcam)
    return chat_completion(system_prompt=system_prompt, user_message=question, history=history)


# ---------------------------------------------------------------------------
# Deterministic helpers (non-LLM) — handy for unit tests / sanity checks that
# the grounding data itself is correct, independent of Groq's phrasing.
# ---------------------------------------------------------------------------

def is_class_present(prediction: PredictionResult, class_name: str, threshold: float = 30.0) -> bool:
    """Deterministic 'is there a <class> area?' check using raw probabilities."""
    if class_name not in prediction.probabilities:
        return False
    return prediction.probabilities[class_name] >= threshold
