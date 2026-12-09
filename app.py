"""
app.py
======
Flask web application — Review-1 prototype for
"Deep Learning Based Multi Source Satellite Image Matching" (Module 1 + 2),
now extended with Module 3: multi-source image matching (Future Work item).

Full workflow implemented here:
    SAR Image -> Preprocessing -> ResNet50 Classification -> Predicted Class
        -> Confidence + 7-Class Probabilities -> Grad-CAM -> Highlighted Region
        -> User Question -> Grounded ResNet50 Results -> Groq API
        -> Grounded Chatbot Answer

    Image A + Image B -> Preprocessing -> shared ResNet50 backbone
        -> deep feature embeddings -> cosine similarity -> match verdict

Run with:
    python app.py
Then open http://127.0.0.1:5000 in a browser.
"""

from __future__ import annotations

import os
import base64
import io
import logging
import uuid

from flask import Flask, jsonify, render_template, request, send_file
from PIL import Image

from src import config, preprocessing, chatbot
from src.model import load_model, predict, PredictionResult
from src.gradcam import generate_gradcam, GradCAMResult
from src.matching import match, MatchResult
from src.modality import inspect as inspect_image, InspectionResult
from src.disaster import (compare_before_after as flood_compare, overlay as flood_overlay,
                          flood_crop, annotate as flood_annotate, flood_regions)
from src.contributions import (
    submit as submit_contribution,
    pool_stats,
    ContributionResult,
    ACCEPTED_DIR,
    PENDING_DIR,
)
# src.disaster implements before/after flood-extent mapping by segmenting
# low-backscatter (water) pixels in each image and differencing the masks.
# It does NOT use the land-cover classifier -- see that module's docstring.

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Model — loaded once at process start.
#
# Three-tier fallback, checked in order: a dual-modality model (trained on
# BOTH real SAR and real optical images by train_dual_modality.py) takes
# priority if present; otherwise the original SAR-only fine-tuned model;
# otherwise the untrained ImageNet-backboned fallback (existing behavior,
# unchanged). Nothing here changes for anyone who hasn't run
# train_dual_modality.py yet -- DUAL_MODEL_PATH simply won't exist, and the
# app behaves exactly as before.
# ---------------------------------------------------------------------------
_IS_DUAL_MODALITY = config.DUAL_MODEL_PATH.is_file()
_MODEL_PATH_USED = config.DUAL_MODEL_PATH if _IS_DUAL_MODALITY else config.DEFAULT_MODEL_PATH
_MODEL, _IS_TRAINED = load_model(_MODEL_PATH_USED)
if _IS_DUAL_MODALITY:
    logger.info("Loaded dual-modality model (trained on SAR + optical) from %s", _MODEL_PATH_USED)

# ---------------------------------------------------------------------------
# In-memory per-session store. This is a small local demo app (single
# developer/reviewer running it on one machine), so a process-local dict
# keyed by a random session id is sufficient — no external session store is
# required. Each entry holds the last classification + Grad-CAM result and
# chat history so /chat can stay grounded across turns.
# ---------------------------------------------------------------------------
_SESSIONS: dict[str, dict] = {}


def _image_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.route("/")
def index():
    sample_files = sorted(
        p.name
        for pattern in ("*.png", "*.tif", "*.tiff", "*.jpg", "*.jpeg")
        for p in config.SAMPLE_IMAGES_DIR.glob(pattern)
    )
    return render_template(
        "index.html",
        class_names=config.CLASS_NAMES,
        class_colors={c: "#%02x%02x%02x" % v for c, v in config.CLASS_COLORS.items()},
        sample_files=sample_files,
        is_trained=_IS_TRAINED,
        is_dual_modality=_IS_DUAL_MODALITY,
        groq_ok=config.has_valid_groq_key(),
    )


@app.route("/sample_image/<path:filename>")
def sample_image(filename):
    """Serve a placeholder sample image for the <img> preview / picker."""
    from flask import send_from_directory

    return send_from_directory(config.SAMPLE_IMAGES_DIR, filename)


@app.route("/classify", methods=["POST"])
def classify():
    """Run the full pipeline: preprocess -> ResNet50 -> Grad-CAM.

    Accepts either a multipart file upload (field "image") or a JSON body
    {"sample": "<filename in data/sample_images>"}.
    """
    try:
        is_real_upload = "image" in request.files and request.files["image"].filename
        if is_real_upload:
            file_bytes = request.files["image"].read()
            source = file_bytes
        else:
            payload = request.get_json(silent=True) or {}
            sample_name = payload.get("sample")
            if not sample_name:
                return jsonify({"error": "No image uploaded and no sample selected."}), 400
            sample_path = config.SAMPLE_IMAGES_DIR / sample_name
            if not sample_path.is_file():
                return jsonify({"error": f"Unknown sample image: {sample_name}"}), 400
            source = str(sample_path)

        display_image, tensor = preprocessing.preprocess(source)

        prediction: PredictionResult = predict(_MODEL, tensor, _IS_TRAINED)

        class_index = config.CLASS_NAMES.index(prediction.predicted_class)
        gradcam_result: GradCAMResult = generate_gradcam(
            _MODEL, display_image, tensor, class_index, prediction.predicted_class
        )

        session_id = str(uuid.uuid4())
        _SESSIONS[session_id] = {
            "prediction": prediction,
            "gradcam": gradcam_result,
            "chat_history": [],
        }

        prob_rows = sorted(prediction.probabilities.items(), key=lambda kv: kv[1], reverse=True)

        # Community Dataset Expansion (Future Work item D), auto-harvested from
        # every REAL upload (not the built-in placeholder samples) through this
        # main classify flow, not just the dedicated /contribute panel. Uses the
        # model's own top prediction as the "claimed" label (source=
        # "auto_classify"), so it is accepted automatically only when the SAME
        # >=50% confidence rule from src/contributions.py is met — otherwise it
        # is queued for manual review, exactly like an explicit submission.
        # Skipped for the demo placeholder samples, which add no new data.
        contribution_info = None
        if is_real_upload:
            contribution = submit_contribution(
                display_image, prediction.predicted_class, prediction, source="auto_classify"
            )
            contribution_info = {
                "decision": contribution.decision,
                "reason": contribution.reason,
            }

        return jsonify({
            "session_id": session_id,
            "is_trained": _IS_TRAINED,
            "is_dual_modality": _IS_DUAL_MODALITY,
            "predicted_class": prediction.predicted_class,
            "confidence": round(prediction.confidence, 2),
            "probabilities": [{"class": c, "percent": round(p, 2)} for c, p in prob_rows],
            "target_layer": gradcam_result.target_layer,
            "highlight_color": "#%02x%02x%02x" % config.CLASS_COLORS.get(prediction.predicted_class, (255, 255, 255)),
            "images": {
                "original": _image_to_base64(display_image),
                "heatmap_overlay": _image_to_base64(gradcam_result.overlay_image),
                "highlighted_region": _image_to_base64(gradcam_result.highlighted_region),
            },
            "structured_context": chatbot.build_structured_context(
                prediction, gradcam_result, is_dual_modality=_IS_DUAL_MODALITY
            ),
            "contribution": contribution_info,
        })

    except Exception as exc:  # noqa: BLE001 - return a clean error to the UI
        logger.exception("classify() failed")
        return jsonify({"error": f"Classification failed: {exc}"}), 500


@app.route("/match", methods=["POST"])
def match_images():
    """Multi-source image matching (paper's Future Work item — implemented):
    compares two SAR images via cosine similarity between deep feature
    embeddings extracted from the SAME trained ResNet50 backbone used for
    classification above (see src/matching.py).

    Accepts, independently for each side, either a multipart file upload
    (fields "image_a" / "image_b") or a sample-image name (form field or JSON
    body "sample_a" / "sample_b") — the two sides can mix file upload and
    sample selection.
    """
    try:
        payload = request.get_json(silent=True) or {}

        def _resolve(side: str):
            file_field = f"image_{side}"
            sample_field = f"sample_{side}"
            if file_field in request.files and request.files[file_field].filename:
                return request.files[file_field].read()
            sample_name = request.form.get(sample_field) or payload.get(sample_field)
            if not sample_name:
                return None
            sample_path = config.SAMPLE_IMAGES_DIR / sample_name
            if not sample_path.is_file():
                raise ValueError(f"Unknown sample image: {sample_name}")
            return str(sample_path)

        source_a = _resolve("a")
        source_b = _resolve("b")
        if source_a is None or source_b is None:
            return jsonify({
                "error": "Both Image A and Image B are required (upload a file or pick a sample for each)."
            }), 400

        display_a, tensor_a = preprocessing.preprocess(source_a)
        display_b, tensor_b = preprocessing.preprocess(source_b)

        prediction_a: PredictionResult = predict(_MODEL, tensor_a, _IS_TRAINED)
        prediction_b: PredictionResult = predict(_MODEL, tensor_b, _IS_TRAINED)

        result: MatchResult = match(
            _MODEL, tensor_a, tensor_b, prediction_a=prediction_a, prediction_b=prediction_b
        )

        return jsonify({
            "is_trained": _IS_TRAINED,
            "similarity": result.similarity,
            "similarity_percent": result.similarity_percent,
            "verdict": result.verdict,
            "class_a": result.class_a,
            "class_b": result.class_b,
            "confidence_a": result.confidence_a,
            "confidence_b": result.confidence_b,
            "same_predicted_class": result.same_predicted_class,
            "embedding_dim": result.embedding_dim,
            "images": {
                "a": _image_to_base64(display_a),
                "b": _image_to_base64(display_b),
            },
        })

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001 - return a clean error to the UI
        logger.exception("match_images() failed")
        return jsonify({"error": f"Matching failed: {exc}"}), 500


@app.route("/inspect", methods=["POST"])
def inspect_route():
    """Modality Detection + GeoTIFF Support (Future Work items — implemented,
    see src/modality.py). Accepts a multipart file upload (field "image") or
    a JSON/form body {"sample": "<filename in data/sample_images>"}.

    Detects the real file format (GeoTIFF vs. plain raster) from the file's
    own tags, reads any embedded georeferencing metadata, and surfaces raw
    pixel statistics as informational context. Does NOT attempt to auto-
    classify SAR vs. optical — see src/modality.py for why that is left as
    future work rather than faked.
    """
    try:
        payload = request.get_json(silent=True) or {}

        if "image" in request.files and request.files["image"].filename:
            source = request.files["image"].read()
            filename = request.files["image"].filename
        else:
            sample_name = request.form.get("sample") or payload.get("sample")
            if not sample_name:
                return jsonify({"error": "No image uploaded and no sample selected."}), 400
            sample_path = config.SAMPLE_IMAGES_DIR / sample_name
            if not sample_path.is_file():
                return jsonify({"error": f"Unknown sample image: {sample_name}"}), 400
            source = str(sample_path)
            filename = sample_name

        result: InspectionResult = inspect_image(source, filename=filename)

        return jsonify({
            "filename": result.filename,
            "detected_format": result.detected_format,
            "routing_recommendation": result.routing_recommendation,
            "geotiff": {
                "is_geotiff": result.geotiff.is_geotiff,
                "width": result.geotiff.width,
                "height": result.geotiff.height,
                "band_count": result.geotiff.band_count,
                "dtype": result.geotiff.dtype,
                "crs": result.geotiff.crs,
                "pixel_scale": result.geotiff.pixel_scale,
                "tie_point": result.geotiff.tie_point,
                "bounding_box": result.geotiff.bounding_box,
                "capture_datetime": result.geotiff.capture_datetime,
                "place_description": result.geotiff.place_description,
                "note": result.geotiff.note,
            },
            "exif": {
                "has_gps": result.exif.has_gps,
                "latitude": result.exif.latitude,
                "longitude": result.exif.longitude,
                "capture_datetime": result.exif.capture_datetime,
                "place_description": result.exif.place_description,
                "note": result.exif.note,
            },
            "signals": {
                "channel_correlation": result.signals.channel_correlation,
                "mean_saturation": result.signals.mean_saturation,
                "note": result.signals.note,
            },
        })

    except Exception as exc:  # noqa: BLE001 - return a clean error to the UI
        logger.exception("inspect_route() failed")
        return jsonify({"error": f"Inspection failed: {exc}"}), 500


@app.route("/contribute", methods=["POST"])
def contribute():
    """Community-Driven Dataset Expansion (Future Work item — implemented,
    see src/contributions.py). Accepts a multipart file upload (field
    "image"), a claimed class label (form field "label"), and an optional
    free-text "note". Runs the image back through the trained classifier and
    auto-accepts it into the contribution pool only if the model's own
    confidence in the SUBMITTED label is >= 50%; otherwise it is queued for
    manual review. Never retrains the model itself.
    """
    try:
        if "image" not in request.files or not request.files["image"].filename:
            return jsonify({"error": "No image uploaded."}), 400
        claimed_label = (request.form.get("label") or "").strip()
        if not claimed_label:
            return jsonify({"error": "No label selected for this submission."}), 400

        file_bytes = request.files["image"].read()
        display_image, tensor = preprocessing.preprocess(file_bytes)
        prediction: PredictionResult = predict(_MODEL, tensor, _IS_TRAINED)

        result: ContributionResult = submit_contribution(display_image, claimed_label, prediction)

        prob_rows = sorted(prediction.probabilities.items(), key=lambda kv: kv[1], reverse=True)

        return jsonify({
            "contribution_id": result.contribution_id,
            "claimed_label": result.claimed_label,
            "predicted_label": result.predicted_label,
            "confidence_in_claimed_label": result.confidence_in_claimed_label,
            "top1_confidence": result.top1_confidence,
            "decision": result.decision,
            "reason": result.reason,
            "is_trained": result.is_trained,
            "probabilities": [{"class": c, "percent": round(p, 2)} for c, p in prob_rows],
            "image": _image_to_base64(display_image),
            "pool_stats": pool_stats(),
        })

    except Exception as exc:  # noqa: BLE001
        logger.exception("contribute() failed")
        return jsonify({"error": f"Contribution failed: {exc}"}), 500


@app.route("/contributions/stats", methods=["GET"])
def contributions_stats():
    """Read-only view of the community contribution pool's current size per
    class/bucket, so the pipeline visibly grows rather than being a
    write-only black hole."""
    return jsonify(pool_stats())


_CONTRIBUTION_BUCKETS = {"accepted": ACCEPTED_DIR, "pending_review": PENDING_DIR}


@app.route("/contributions/gallery", methods=["GET"])
def contributions_gallery():
    """Read-only listing of every stored contribution image, grouped by
    bucket (accepted / pending_review) then by class, so the Contribute tab
    can show actual thumbnails instead of just counts. Each entry's "url"
    points at /contributions/image/<bucket>/<relpath>, served below."""
    galleries = {}
    for bucket_name, bucket_dir in _CONTRIBUTION_BUCKETS.items():
        by_class: dict[str, list[dict]] = {}
        if bucket_dir.is_dir():
            for png_path in sorted(bucket_dir.rglob("*.png")):
                rel = png_path.relative_to(bucket_dir)
                # Class names can contain "/" (e.g. "Sea/Lake"), which nests
                # on disk as a real subdirectory — rel.parent reconstructs it.
                class_name = str(rel.parent).replace("\\", "/")
                by_class.setdefault(class_name, []).append({
                    "filename": png_path.name,
                    "url": f"/contributions/image/{bucket_name}/{rel.as_posix()}",
                })
        galleries[bucket_name] = by_class
    return jsonify(galleries)


@app.route("/contributions/image/<bucket>/<path:relpath>", methods=["GET"])
def contributions_image(bucket, relpath):
    """Serves one stored contribution image. `bucket` must be "accepted" or
    "pending_review"; `relpath` is resolved and checked to stay strictly
    inside that bucket's own directory before being served, so this route
    can never be used to read an arbitrary file off disk."""
    bucket_dir = _CONTRIBUTION_BUCKETS.get(bucket)
    if bucket_dir is None:
        return jsonify({"error": f"Unknown bucket '{bucket}'."}), 404

    bucket_dir_resolved = bucket_dir.resolve()
    target = (bucket_dir / relpath).resolve()
    try:
        target.relative_to(bucket_dir_resolved)
    except ValueError:
        return jsonify({"error": "Invalid path."}), 400

    if not target.is_file():
        return jsonify({"error": "Image not found."}), 404

    return send_file(target, mimetype="image/png")


@app.route("/disaster_compare", methods=["POST"])
def disaster_compare():
    """Before/after flood-extent mapping from a co-registered SAR pair.

    Open water is radar-dark (specular reflection away from the sensor), so
    water is segmented by thresholding low backscatter rather than by asking
    the land-cover classifier. One Otsu threshold is computed over both images
    together so the two masks are comparable; thresholding each image
    separately makes added water shift the cut and reports phantom recession.

    Expects multipart fields "before" and "after". Returns the per-image water
    fractions, the newly-flooded and receded fractions, an overlay, and the
    method's limitations.
    """
    try:
        for field in ("before", "after"):
            if field not in request.files or not request.files[field].filename:
                return jsonify({"error": f"Missing the '{field}' image. "
                                         f"Upload a co-registered pair."}), 400

        before = Image.open(io.BytesIO(request.files["before"].read()))
        after = Image.open(io.BytesIO(request.files["after"].read()))

        try:
            result = flood_compare(before, after)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        zoom = flood_crop(after, result)
        images = {
            "before": _image_to_base64(before.convert("RGB")),
            "after": _image_to_base64(after.convert("RGB")),
            "overlay": _image_to_base64(flood_annotate(after, result)),
        }
        px_ha = (result.pixel_size_m ** 2) / 10000.0
        regions = [{"box_px": [x0, y0, x1, y1],
                    "hectares": round(n * px_ha, 2),
                    "width_m": round((x1 - x0) * result.pixel_size_m, 1),
                    "height_m": round((y1 - y0) * result.pixel_size_m, 1)}
                   for x0, y0, x1, y1, n in flood_regions(result.masks["newly_flooded"])[:12]]
        zoom_info = None
        if zoom is not None:
            crop_img, box, crop_pct = zoom
            images["flood_zoom"] = _image_to_base64(crop_img)
            side_m = (box[2] - box[0]) * result.pixel_size_m
            zoom_info = {
                "box_px": list(box),
                "side_m": round(side_m, 1),
                "flooded_pct_of_crop": crop_pct,
            }

        # receded is retained only as a validity signal: in a real flood water
        # appears, it does not vanish, so a large receded figure means the two
        # images are not a matched pair. It is not reported as a finding.
        consistent = result.receded_fraction <= max(0.5, result.newly_flooded_fraction * 0.5)

        return jsonify({
            "width": result.width,
            "height": result.height,
            "threshold": result.threshold,
            "threshold_db": result.threshold_db,
            "pixel_size_m": result.pixel_size_m,
            "water_fraction_before": result.water_fraction_before,
            "water_fraction_after": result.water_fraction_after,
            "flooded_fraction": result.newly_flooded_fraction,
            "flooded_hectares": result.newly_flooded_ha,
            "water_before_ha": result.water_before_ha,
            "water_after_ha": result.water_after_ha,
            "scene_area_ha": result.scene_area_ha,
            "normalisation_gain": result.normalisation_gain,
            "geometry_warning": result.geometry_warning,
            "pair_consistent": consistent,
            "consistency_note": (
                "Passed - almost no water disappeared, as expected in a flood."
                if consistent else
                f"FAILED - {result.receded_fraction}% of the scene lost water while "
                f"{result.newly_flooded_fraction}% gained it. In a real flood water "
                f"appears, it does not vanish. These two images are probably not a "
                f"matched before/after pair, so the flooded figure is unreliable."),
            "verdict": result.verdict,
            "method": result.method,
            "limitations": result.limitations,
            "zoom": zoom_info,
            "flood_regions": regions,
            "flood_region_count": len(regions),
            "images": images,
        })

    except Exception as exc:  # noqa: BLE001
        logger.exception("disaster_compare() failed")
        return jsonify({"error": f"Flood comparison failed: {exc}"}), 500


@app.route("/flood_photo", methods=["POST"])
def flood_photo():
    """Segment flooding in ordinary PHOTOGRAPHS (not satellite imagery).

    Each photo is segmented on its own. Ground photos are taken from slightly
    different positions and zoom levels, so no pixel corresponds to the same
    ground point and differencing them would be meaningless -- see
    src/flood_photo.py.
    """
    try:
        from src import flood_photo as fphoto

        after_file = request.files.get("after")
        if after_file is None or not after_file.filename:
            return jsonify({"error": "An 'after' photo is required."}), 400

        out_images, out_stats = {}, {}
        for key in ("before", "after"):
            f = request.files.get(key)
            if f is None or not f.filename:
                continue
            img = Image.open(f.stream).convert("RGB")
            res = fphoto.segment(img)
            out_images[key] = _image_to_base64(img)
            out_images[key + "_labelled"] = _image_to_base64(fphoto.annotate(img, res))
            out_stats[key] = {
                "water_percent_of_frame": res.water_fraction,
                "water_pixels": res.water_pixels,
                "region_count": res.region_count,
                "regions": [{"box_px": [x0, y0, x1, y1], "pixels": n}
                            for x0, y0, x1, y1, n in res.regions],
                "width": res.width, "height": res.height,
                "saturation_cut": res.saturation_cut,
                "notes": res.notes,
            }

        verdict = None
        if "before" in out_stats and "after" in out_stats:
            b = out_stats["before"]["water_percent_of_frame"]
            a = out_stats["after"]["water_percent_of_frame"]
            verdict = (
                f"Water covers {a}% of the after photo against {b}% of the before "
                f"photo. These are two independent measurements of two different "
                f"views, NOT a change measured on the ground -- the photos are not "
                f"aligned, so the difference is indicative only."
            )
        else:
            a = out_stats["after"]["water_percent_of_frame"]
            verdict = f"Water covers {a}% of the photo."

        return jsonify({
            "mode": "photograph",
            "verdict": verdict,
            "stats": out_stats,
            "images": out_images,
            "limitations": [
                "This segments large washed-out smooth regions. It is not a "
                "trained flood model and has no learned notion of 'flood'.",
                "It cannot tell floodwater from a river that is always there.",
                "Area is percent of the frame only. A photograph has no ground "
                "scale, so hectares and square metres cannot be computed.",
                "Backlit or hazy foliage against bright sky can be segmented as "
                "water; a false positive of roughly 1-2% of frame was measured.",
                "Urban street scenes FAIL: dry asphalt is grey and "
                "desaturated like water. Measured on a paired street scene, "
                "27.2% 'water' on the dry photo vs 26.0% on the flooded one. "
                "Use natural scenes (rivers, fields), not roads.",
                "Measured on 120 real photographs (AIDER): flooded photos "
                "average 52.8% segmented water, non-flooded 30.5%. As a "
                "flood/no-flood decision that is precision 0.81, recall 0.87, "
                "F1 0.84 at a 40% threshold.",
                "That is a whole-photo decision, not pixel accuracy. No pixel "
                "masks exist for these images, so how closely the highlighted "
                "region matches the real water is not measured.",
            ],
        })

    except Exception as exc:  # noqa: BLE001
        logger.exception("flood_photo() failed")
        return jsonify({"error": f"Photo flood segmentation failed: {exc}"}), 500


@app.route("/chat", methods=["POST"])
def chat():
    """Grounded chatbot turn: uses the ResNet50+Grad-CAM results stored for
    this session_id as the only source of truth, sent to Groq via chatbot.ask().
    """
    payload = request.get_json(silent=True) or {}
    session_id = payload.get("session_id")
    question = (payload.get("question") or "").strip()

    if not session_id or session_id not in _SESSIONS:
        return jsonify({"error": "No classification found for this session. Classify an image first."}), 400
    if not question:
        return jsonify({"error": "Empty question."}), 400

    session = _SESSIONS[session_id]
    prediction: PredictionResult = session["prediction"]
    gradcam_result: GradCAMResult = session["gradcam"]
    history: list[dict] = session["chat_history"]

    result = chatbot.ask(question, prediction, gradcam_result, history=history)

    if not result.success:
        return jsonify({"error": result.error}), 502

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": result.reply})

    return jsonify({"reply": result.reply})


if __name__ == "__main__":
    if not _IS_TRAINED:
        logger.warning(
            "No fine-tuned model found at %s — running with an ImageNet-"
            "backboned ResNet50 and an UNTRAINED 7-class head. Predictions "
            "are for pipeline demonstration only. Run train.py on real SAR "
            "data to produce a trained model.",
            config.DEFAULT_MODEL_PATH,
        )
    elif _IS_DUAL_MODALITY:
        logger.info(
            "Dual-modality model loaded from %s — trained on both real SAR "
            "and real optical images (see models/evaluation_report_dual.json "
            "for accuracy on each modality separately).",
            config.DUAL_MODEL_PATH,
        )
    else:
        logger.info(
            "SAR-only model loaded from %s. Run train_dual_modality.py to "
            "also train on the real optical data now available under "
            "data/train_optical/ if you want one model that handles both.",
            config.DEFAULT_MODEL_PATH,
        )
    if not config.has_valid_groq_key():
        logger.warning(
            "GROQ_API_KEY is not set — the chatbot will report a configuration "
            "error until a valid key is added to your local .env file."
        )
    # macOS claims port 5000 for AirPlay Receiver and answers requests to it
    # with HTTP 403, which looks exactly like the app refusing you. Allow an
    # override so there is nothing to fight:  PORT=5001 python app.py
    _port = int(os.environ.get("PORT", "5000"))
    print(f"\n  SARVision running at http://127.0.0.1:{_port}")
    if _port == 5000:
        print("  (if you get HTTP 403, macOS AirPlay Receiver has this port \u2014")
        print("   restart with:  PORT=5001 python app.py )\n")
    app.run(host="127.0.0.1", port=_port, debug=True)
