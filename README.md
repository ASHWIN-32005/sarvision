# SAR Land-Cover Classification — Review-1 Prototype

**Project:** Deep Learning Based Multi Source Satellite Image Matching
**Scope of this build:** Module 1 (ResNet50 classification + Grad-CAM),
Module 2 (Groq-powered grounded chatbot), Module 3 (multi-source image
matching via deep feature cosine similarity), Module 4 (GeoTIFF format
detection + embedded georeferencing metadata), Module 5 (community
dataset-contribution pipeline, confidence-gated at 50%), and Module 6
(before/after flood-extent mapping). Every extension from the paper's Future
Work section (Section IX) now has a working implementation. One is honestly
scoped rather than fully realized and says so in its own code: automatic
SAR-vs-optical modality classification still needs a labeled multi-modality
dataset (`src/modality.py`). Still deferred: Siamese-network-based matching
refinement and cross-sensor geometric registration.

## Status since paper submission

The paper (ID 1070, ICIIPC-2026) states in several places that the
disaster-management flood proxy is **designed but not implemented**, and marks
it with a dashed border in the architecture figure. That was accurate at
submission.

It has since been implemented, by a different and better method than the paper
anticipated. The paper describes differencing the classifier's per-class
probabilities across two dates; that approach was built, found unreliable, and
discarded. The shipped module instead segments water from SAR backscatter
physics and does not use the land-cover classifier at all. See Module 6 below.

Measured against hand-labelled flood ground truth (Sen1Floods11, 9 real
events): **precision 0.989, recall 0.181**. Full evidence, including the
limitations and three rejected alternatives, in `PROOF_PACK/6_flood_extent/`.

### Classifier retrained on clean splits (December)

Three defects were found in the data the submitted model was trained on: there
was **no held-out test split at all** (validation data was reused as if it were
a test set), 12 SAR images appeared in both train and val, and the Desert class
was separable by source dataset rather than by content. A first attempt to
build a held-out set compared *filenames* and reported 99.41% — hashing the
decoded pixels showed all 1,650 of those "unseen" images were byte-identical
duplicates of training images. That figure was retracted; the folder is
quarantined as `data/_INVALID_DO_NOT_USE_test_optical_heldout/`.

`scripts/build_clean_splits.py` rebuilt the splits and
`scripts/retrain_clean.py` retrained on them:

* **Test accuracy 97.51%, macro-F1 97.53%** on 1,928 images
  (`models/evaluation_report_dual_clean.json`).
* Train 13,889 / val 3,473 / test 1,928, verified **pixel-disjoint by MD5 over
  the decoded RGB array** — not by filename. Zero overlap in any pair, zero
  duplicates within any split.
* `--mode head`: the ResNet50 backbone stays frozen ImageNet and only the
  2048 -> 256 -> 7 head is trained. **The backbone was not adapted to satellite
  imagery.** A full fine-tune from `conv3_block4` needs a GPU and has not been
  run. State this plainly if asked.
* Largest remaining error is Highway -> River (16 of 260). The
  Highway -> Industrial confusion that prompted the retrain is down to **1 case
  in 260**.

The app prefers `models/sar_resnet50_dual_clean.keras` when present. Loading is
version-tolerant (`src/model.py`): a `.keras` archive written by a newer Keras
fails on an older one, so the loader strips the incompatible config keys and
reloads the same weights — this matters when training on one machine and
demonstrating on another.

## What this does

```
SAR Image
   |
Preprocessing (resize 224x224, ResNet50 preprocess_input)
   |
ResNet50 Classification (transfer learning, 7 classes)
   |
Predicted Class + Confidence + 7-Class Probabilities
   |
Grad-CAM (tf.GradientTape, conv5_block3_out)
   |
Class-colored Highlighted Region
   |
User Question  ---->  Structured ResNet50+Grad-CAM Results  ---->  Groq API
                                                                       |
                                                          Grounded Natural-Language Answer
```

Groq only explains the model's own results — it never re-classifies the
image and never invents land-cover categories outside the 7 trained classes.

## Project structure

```
sar-review1/
├── app.py                  # Flask backend — wires the full pipeline together
├── templates/index.html      # Web UI page (upload, results, Grad-CAM, chat)
├── static/style.css          # UI styling
├── static/app.js             # Frontend logic (fetch calls to /classify, /chat)
├── train.py                 # Fine-tuning script (run once you have real SAR data)
├── requirements.txt
├── .env.example              # Template for GROQ_API_KEY — copy to .env
├── .gitignore                # .env, models/, data/train, data/val excluded
├── src/
│   ├── config.py             # Env loading, class names, colors, constants
│   ├── preprocessing.py      # Resize + ResNet50 preprocess_input
│   ├── model.py               # ResNet50 architecture, load/predict
│   ├── gradcam.py             # Grad-CAM (tf.GradientTape) + region highlighting
│   ├── groq_client.py         # Groq SDK wrapper, safe error handling
│   ├── chatbot.py             # Grounding/guardrail prompt construction
│   ├── matching.py            # Module 3: deep-feature cosine-similarity image matching
│   ├── modality.py            # Module 4: GeoTIFF detection/metadata + image signals
│   ├── contributions.py       # Module 5: community dataset-contribution screening pipeline
│   └── disaster.py            # Module 6: before/after flood-extent proxy
├── models/contributions/       # Module 5's storage: accepted/, pending_review/, manifest.jsonl
├── data/
│   ├── sample_images/         # Small SYNTHETIC placeholder images (demo only)
│   ├── train/<ClassName>/     # Put real training images here (see below)
│   └── val/<ClassName>/       # Put real validation images here
└── models/
    └── sar_resnet50.keras     # Produced by train.py (not committed to Git)
```

## Setup

```bash
cd sar-review1
python3 -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt

cp .env.example .env
# then edit .env and paste your real key:
#   GROQ_API_KEY=your_actual_key_here
```

The API key is **never** hard-coded. `src/config.py` loads it from the
environment (via `.env`, using `python-dotenv`), and `.env` is git-ignored.
Nothing in the UI, source code, logs, or error messages prints the raw key —
`src/groq_client.py` redacts it defensively even from SDK error text.

## Running the app

```bash
python app.py
```

Open **http://127.0.0.1:5000** in a browser. This is a plain Flask web app
(HTML/CSS/JS frontend + Flask backend) — no Streamlit involved.

On first run, if you have not yet trained the model, the app **still runs
end-to-end**: it loads an ImageNet-pretrained ResNet50 backbone with a fresh
(untrained) 7-class head, so you can exercise the whole pipeline —
preprocessing, prediction UI, probability bars, Grad-CAM heatmap, highlighted
region, and the grounded chatbot — immediately. The app displays a clear
warning banner in this state, and the chatbot is told about it in its
grounding context so it discloses the caveat to the user instead of
pretending the (meaningless, untrained) prediction is reliable.

A few placeholder sample images are included under `data/sample_images/` so
you can try the pipeline without uploading anything. **These are synthetic
test patterns, not real SAR imagery** — replace with real SAR chips for
meaningful results.

## Training on real SAR data

1. Collect / label SAR image chips for the 7 classes: `Forest`, `Desert`,
   `Highway`, `Residential`, `River`, `Sea/Lake` (folder name: `Sea_Lake`),
   `Industrial`.
2. Arrange them as:
   ```
   data/train/Forest/*.png
   data/train/Desert/*.png
   ...
   data/val/Forest/*.png
   ...
   ```
3. Run:
   ```bash
   python train.py --epochs 15 --finetune-epochs 10 --batch-size 32
   ```
   This runs two-stage transfer learning (frozen-backbone head training, then
   fine-tuning the last N ResNet50 layers at a low learning rate) and saves
   `models/sar_resnet50.keras`.
4. Restart `python app.py` — it will automatically detect and load the
   trained model, and the "untrained model" warning will disappear.

## Module 1 — ResNet50 + Grad-CAM

* `src/model.py` builds ResNet50 (`weights="imagenet"`, `include_top=False`),
  adds `GlobalAveragePooling2D`, then a custom `Dense(256, relu) -> Dropout ->
  Dense(7, softmax)` head.
* `src/preprocessing.py` resizes every input to 224×224, applies
  `keras.applications.resnet50.preprocess_input`, and produces a
  `(1, 224, 224, 3)` tensor.
* `src/gradcam.py` implements Grad-CAM with `tf.GradientTape`, targeting
  `conv5_block3_out` (the final ResNet50 conv block). It outputs the original
  image, the raw heatmap overlay, and a class-colored highlighted region —
  all derived directly from the model's activations, never hand-drawn.
* Highlight colors: Forest=green, River=blue, Highway=red, Desert=orange,
  Residential=orange, Industrial=yellow, Sea/Lake=cyan (see
  `config.CLASS_COLORS`).

## Note: image preview shown immediately on upload

Previously the uploaded/selected image only appeared after a full
classify round-trip, inside the Grad-CAM panel's "Original" tile. The
"Provide a SAR Image" panel (step 1) now shows a live preview the moment a
file is chosen or a sample is picked from the dropdown — before Classify is
even clicked — using the browser's own `URL.createObjectURL` for an
uploaded file, or the existing `/sample_image/<filename>` route for a
picked sample. Browsers vary in whether they can render a raw `.tif`/`.tiff`
file directly in an `<img>` tag (Safari on macOS generally can via the OS's
own image decoder; Chrome/Firefox generally cannot) — when that preview
fails to render, the panel shows a plain-text note instead of a broken-image
icon; classification and GeoTIFF-tag reading are completely unaffected
either way, since those go through the backend, not the browser's decoder.

## Module 2 — Groq grounded chatbot

* `src/chatbot.py` serializes the ResNet50 prediction, confidence, full
  probability distribution, and Grad-CAM summary into a structured text
  block, then builds a strict system prompt instructing Groq to answer using
  **only** that data.
* Guardrails enforced in the system prompt: never override the prediction,
  never invent classes or objects outside the 7 trained categories, use real
  confidence/probability numbers, flag low-confidence uncertainty, disclose
  an untrained-model state, and refuse out-of-scope questions (e.g. "how many
  cars are in the image?").
* `src/groq_client.py` wraps the official `groq` Python SDK, reads
  `GROQ_API_KEY` from the environment, and fails gracefully (clear message,
  no key leakage) if the key is missing or invalid, or the API call fails.

## Module 3 — Multi-Source Image Matching

* `src/matching.py` builds a small sub-model that reuses the SAME trained
  ResNet50 backbone as classification, exposing the pooled `gap` layer
  (2048-d) as a feature embedding instead of running the classification head.
* Given two images, it extracts an embedding for each and computes cosine
  similarity between them (`match()`), returning a `[0, 100]` similarity
  score, a plain-language verdict, and whether the two images were also
  classified into the same land-cover class.
* Exposed via `POST /match` (multipart `image_a`/`image_b`, or JSON/form
  `sample_a`/`sample_b`, mixable) and the "Multi-Source Image Matching" panel
  in the UI.
* Honesty note (matches the paper's Future Work caveat): these are
  classification-trained features, not features fine-tuned with a
  contrastive/Siamese objective for similarity specifically, so similarity
  scores are a relative signal, not a calibrated physical-distance metric.
  The UI states this explicitly rather than implying more precision than the
  method has.

## Module 4 — GeoTIFF Support + Modality Pre-Check

* `src/modality.py` reads a TIFF's own tags (via `tifffile`) to determine
  whether it is a GeoTIFF (`ModelPixelScaleTag` / `ModelTiepointTag` /
  `GeoKeyDirectoryTag` present) and, if so, extracts real CRS, pixel-scale,
  tie-point, and a derived bounding box — never invented values.
* `src/modality.py` ALSO reads standard consumer-photo EXIF location tags
  (`read_exif_location()`) — a completely different tag system from
  GeoTIFF's GIS tags above. GeoTIFF's tags are GIS-specific and invisible to
  ordinary photo viewers; EXIF's `GPSLatitude`/`GPSLongitude` (GPS IFD),
  `DateTimeOriginal` (Exif IFD), and `ImageDescription` (0th IFD) are exactly
  what macOS Preview, Finder "Get Info", and Photos read and display as a
  location pin and capture date. This makes the Inspector symmetric: any
  uploaded JPEG/TIFF is checked for BOTH tag systems, and each is reported
  only when actually present in the file — never inferred or guessed.
* Exposed via `POST /inspect` (multipart `image`, or JSON/form `sample`) and
  the "Modality & GeoTIFF Inspector" panel in the UI, which now shows two
  independent metadata blocks side by side when both are present: "Embedded
  georeferencing metadata (GeoTIFF GIS tags)" and "Photo location tag
  (standard EXIF — same tags Preview/Finder/Photos read)".
* Automatic SAR-vs-optical classification is intentionally NOT implemented:
  an initial pixel-statistics heuristic (channel correlation + HSV
  saturation) was tested against this project's own real training crops and
  disproved — these are false-color VV/VH/ratio composites, not grayscale
  renders, so the heuristic could not reliably separate them from optical
  imagery. Rather than ship a misleading guess, the module surfaces the raw,
  real statistics as informational context and documents exactly what a
  correct version would need (a labeled multi-modality dataset + a small
  trained classification head, per the paper's Future Work section).

## Note: any image classifies -- but the model's real scope is satellite/aerial only

`preprocessing.load_image()` has no format gate and applies
`PIL.ImageOps.exif_transpose()` before conversion, so ANY image -- a real SAR
crop, a real satellite optical photo, or an ordinary ground-level personal
photo -- is auto-rotated correctly and classified into one of the 7 trained
classes like any other upload; it will never error out.

**This is a deliberate, permanent scope decision, not a temporary gap:**
after the dual-modality model (SAR + real satellite/aerial optical, see the
section below) was tested against real ground-level nature photos --
looking up through a forest canopy, a close-up of tree roots, a river at eye
level -- it confidently mis-classified every one of them as Desert. That is
NOT a bug to patch. Every image this model has ever been trained on, in
either modality, is a TOP-DOWN satellite or aerial view (SAR backscatter
composites, Sentinel-2 EuroSAT crops, RESISC45 aerial photos). Ground-level
personal photography looks like nothing in training, for any class -- so a
confident wrong answer on that kind of photo isn't the model "getting it
wrong" so much as being asked a question it was never scoped to answer.

The alternative -- collecting a third, real, labeled training domain of
ground-level nature photos per class and retraining again -- was considered
and explicitly declined: this project's scope stays satellite/aerial
land-cover classification, matching the paper's original Module 1 scope.
Ground-level personal photos are out of scope by design. A confident
prediction on one is coincidental, not evidence the model understands
ordinary photography, and the chatbot (`src/chatbot.py`'s structured
context) now carries this exact caveat and is instructed to surface it
whenever a question suggests the uploaded image might be ground-level rather
than satellite/aerial.

Every REAL upload through the main Module 1 classify flow (not the built-in
placeholder samples) is now also auto-submitted to the Module 5 contribution
pool, using the model's own top prediction as the "claimed" label
(`source: "auto_classify"` in the manifest, vs. `"manual_contribution"` for
an explicit submission on the Module 5 panel) -- so the pool grows from
ordinary use of the app, not only from someone deliberately visiting the
Contribution panel. It is still governed by the exact same >=50% confidence
rule. **Privacy note:** if this app is ever deployed somewhere other users
can reach, this means every image someone uploads to classify -- selfies
included -- gets written to local storage automatically. That is fine for
a local prototype/demo you run yourself, but worth adding a visible consent
notice or an opt-out before any public deployment.

## GeoTIFF sample images (all 7 classes, ~200 images)

`data/sample_images/` includes ~29 geotagged image pairs (`.tif` + `.jpg`)
per land-cover class — 203 pairs, 406 files total — generated by
`scripts/generate_geotiff_samples.py` from this project's own real training
crops (never synthetic/invented pixels). Every crop is a real, existing
file from `data/train/<Class>/`; only the location/date METADATA differs in
how well-verified it is per class, exactly as before, just applied at
scale. They fall into two honestly-labeled categories — do not confuse
them:

**3 VERIFIED real geotags** (`*_real_geotiff.tif`) — Highway, Industrial,
River. These 3 classes were manually sourced from specific, documented real
Sentinel-1 scenes (see `models/dataset_report.json`'s "scenes_used"), so the
embedded metadata is genuinely real: a capture `DateTime` (TIFF tag 306) taken
directly from that scene's actual product ID, an `ImageDescription` (tag 270)
naming the real place, and GeoTIFF georeferencing tags anchored at that
place's real public coordinate, correct UTM zone computed with `pyproj`. The
one caveat, stated in each file's own description: the tie-point is the
place's known coordinate, not a recovered pixel-exact footprint of that one
crop (per-pixel geolocation wasn't kept separately from the exported PNG).

**4 ILLUSTRATIVE geotags** (`*_illustrative_geotiff.tif`) — Forest, Desert,
Residential, Sea/Lake. These 4 classes come from the SEN12MS benchmark
instead, and SEN12MS does not publish a lookup from its scene IDs (e.g.
"s1_103") to exact real-world coordinates — confirmed against SEN12MS's own
GitHub/paper before deciding this, rather than assumed. Inventing a precise
coordinate for a specific crop with no way to verify it would be fabrication,
so each of these 4 is tagged as illustrative instead: a real, well-known
place (Black Forest, Sahara/Merzouga, Bengaluru, Lake Geneva) used only as a
representative stand-in, with a capture time chosen within SEN12MS's real,
published 2016-2017 acquisition window rather than invented outside it. Every
one of these files says "ILLUSTRATIVE LOCATION TAG — NOT VERIFIED" in its own
`ImageDescription`, so this distinction survives even if the file is moved,
renamed, or inspected outside this app.

All of these show up automatically in every sample dropdown across the app
(Module 1 classify, Module 3 matching, Module 4's own Inspector, Module 6
before/after) since `app.py`'s sample listing globs `.tif`/`.tiff`/`.jpg`/
`.jpeg` alongside `.png` — with ~400+ files now in `data/sample_images/`,
every one of those dropdowns is correspondingly long; nothing breaks, but
expect to scroll (or type the class name to jump) rather than see a short
list. The Inspector panel (Module 4) surfaces the place name and capture
time in a readable one-line summary above the raw GeoTIFF tag dump — for
the illustrative classes, that summary line will show the "ILLUSTRATIVE"
wording directly. Re-run the generator any time with
`python scripts/generate_geotiff_samples.py` — it overwrites its own
`{Class}_{NNN}_{real|illustrative}_{geotiff.tif|geotagged.jpg}` files in
place (change `CROPS_PER_CLASS` at the top of the script to generate more
or fewer per class). It does not touch the original 7 single-sample files
from this feature's first version (`Highway_LosAngeles_I105_real_geotiff.tif`
and similar) — those remain if still present, now simply redundant with
crop "001" of their class.

Scaling this up from 1 to ~29 per class did not add any new fabricated
information; it just applies the SAME two honesty rules from above to more
crops. For the 3 real classes, every one of the ~29 crops shares that
class's single real Sentinel-1 scene, product ID, capture time, and
representative anchor coordinate — real, but not a uniquely resolved
location for that specific crop (unchanged from before, now stated per file
via each one's own `scene_note`). For the 4 illustrative classes, each
class now rotates through 6 different real, well-known places of that
land-cover type (e.g. Forest rotates through the Black Forest, Bavarian
Forest, Amazon near Manaus, Sundarbans, Olympic National Forest, and
Białowieża Forest) instead of always the exact same single stand-in — more
variety, same "ILLUSTRATIVE — NOT VERIFIED" labeling on every file.

### `.jpg` companions — for viewing the location tag OUTSIDE this app

Every `*_real_geotiff.tif` / `*_illustrative_geotiff.tif` above has a matching
`*_real_geotagged.jpg` / `*_illustrative_geotagged.jpg` file with the exact
same place name, date, and coordinates — just written using standard
consumer EXIF tags instead of GeoTIFF's GIS tags. **This is the file to open
in Preview, Finder ("Get Info" → the location will show a map), or Photos to
actually see the location and date** — GeoTIFF's `ModelPixelScaleTag` /
`ModelTiepointTag` / `GeoKeyDirectoryTag` are real and correct (verifiable
via this app's own Inspector, or `tifffile`), but they are GIS-specific tags
that ordinary photo viewers simply don't read, which is why the `.tif` files
alone looked like they had "no location" when opened normally. The `.jpg`
files embed the same data via `piexif` as `GPSLatitude`/`GPSLongitude` +
`GPSDateStamp`/`GPSTimeStamp`, `DateTimeOriginal`, and `ImageDescription` —
the tags every consumer photo app actually reads — and this app's own
Inspector panel now reads those same EXIF tags too (see Module 4 above), so
uploading a `.jpg` there shows the same place/date summary as opening it in
Preview.

On top of that, each `.jpg` also has the same place name, capture time, and
coordinates burned directly into the pixels as a visible caption band at the
bottom (confirmed independently with the `exifread` library, not just this
project's own code, and visually inspected after generation) — so the
location is visible just by looking at the picture or its thumbnail, with no
Info/Inspector panel required at all. The illustrative 4 additionally show
"ILLUSTRATIVE LOCATION TAG — NOT VERIFIED" directly on the image in yellow,
so that caveat survives even a quick glance. To make the caption legible,
the source 224×224 crop is upscaled 3x for the `.jpg` only — the `.tif`
GeoTIFF (used for classification and for testing the GeoTIFF-tag feature
itself) is left completely untouched by any of this. One honest trade-off:
because the caption band covers roughly the bottom fifth of the picture,
running one of these `.jpg` files back through this app's own Module 1
classifier sees a slightly annotated crop, not the pristine original.

**Update:** this actually caused a real, observed bug — a Highway sample
was being classified as Industrial, because the caption band's opaque
rectangle covered real scene content the model needs. Fixed properly rather
than reverting the visible caption: `generate_geotiff_samples.py` now also
writes a small machine-readable marker into the JPEG's own ImageDescription
tag, `[AppClassifyCropBottomPx=N]`, recording exactly how many pixels of
that specific file's bottom are caption, not land-cover content.
`src/preprocessing.py`'s `load_image()` looks for that exact marker and
crops those rows off before the image ever reaches the model — so
classification now runs on real scene pixels only, while the caption stays
untouched for viewing in Preview/Finder/Photos. This is opt-in per file: it
only affects files carrying this exact marker (the 7 samples this script
generates); every real upload — a phone photo, any other image — has no
such tag and is loaded completely unchanged, unaffected by this at all.

## Real optical (non-SAR) training data — all 7 classes

The app's Module 1 pipeline has always run any image through without a
format gate (see "any image classifies, not just SAR" above), but until now
that just meant "doesn't crash on an optical photo" — the trained model had
only ever seen real SAR crops, so a real optical image's prediction was
coincidental, not evidence of genuine optical support. In response to being
asked for the model to genuinely support optical imagery as well as SAR,
real optical training/validation data has now been collected for all 7
classes — see `models/optical_dataset_report.json` for the full, source-by-
source detail behind this summary:

| Class | Source | Train | Val |
|---|---|---|---|
| Forest | EuroSAT-RGB (Sentinel-2) | 2400 | 600 |
| Highway | EuroSAT-RGB (Sentinel-2) | 2000 | 500 |
| Industrial | EuroSAT-RGB (Sentinel-2) | 2000 | 500 |
| Residential | EuroSAT-RGB (Sentinel-2) | 2400 | 600 |
| River | EuroSAT-RGB (Sentinel-2) | 2000 | 500 |
| Sea/Lake | EuroSAT-RGB (Sentinel-2) | 2400 | 600 |
| Desert | NWPU-RESISC45 (via GitHub mirror) | 550 | 150 |

**EuroSAT (6 classes):** already sitting locally on this machine (cached
from a prior TFDS download), so no network fetch was needed — extracted
directly into `data/train_optical/<Class>/` and `data/val_optical/<Class>/`.
Real Sentinel-2 true-color imagery, 64×64px, ~10m/pixel. EuroSAT has no
Desert class (it's a Europe-focused dataset), which is why Desert needed a
separate source.

**Desert (1 class) — sourced differently, honestly:** the sensor-matched
option would have been SEN12MS's Sentinel-2 optical archive for the exact
same real (scene, patch) pairs already backing this project's real SAR
Desert crops — but that archive's host (`dataserv.ub.tum.de`) is network-
blocked from the environment used to assemble this data, the same
restriction that required a manual browser download for the original SAR
archive. Asked for a real image source found another way instead, this
project pulled the 700 real images of RESISC45's `desert` class (Cheng,
Han & Lu, 2017) via a public GitHub mirror, since RESISC45's own official
hosts (OneDrive/Baidu/HuggingFace/Kaggle) are blocked too —
`scripts/fetch_desert_optical_resisc45.py` does this download (all 700
images verified: correct fixed RESISC45 per-class count, valid uncorrupted
256×256 RGB, no duplicates, several spot-checked visually across the full
range — real dune fields, a wadi/riverbed pattern, an oasis pool).

**Honest caveat, not papered over:** RESISC45's desert images are Google-
Earth aerial/satellite photos at an uncontrolled ground resolution, not
calibrated Sentinel-2 reflectance bands like the other 6 classes. This is
real, correctly-labeled desert imagery, not fabricated or mislabeled — but
it is a different sensor/domain than EuroSAT, and that gap should be
disclosed to any reviewer, not treated as if all 7 optical classes were
sensor-matched.

**Now done: training + wiring, ready to run.** `train_dual_modality.py`
fine-tunes the exact same architecture as `train.py` (`src/model.py`,
unchanged) on BOTH `data/train`+`data/val` (real SAR) and
`data/train_optical`+`data/val_optical` (real optical) together, so one
model handles both modalities instead of only ever having seen SAR.

```bash
python train_dual_modality.py --epochs 25 --finetune-epochs 15
python evaluate_dual_modality.py
python app.py   # auto-detects and loads the new model, see below
```

Run this on the same machine/venv where `train.py` already works — it
needs the same working TensorFlow + ImageNet-weights access.

Why not just add `class_weight=` like `train.py` does: real SAR counts run
73-240 images/class while real optical counts run 550-2400/class — a plain
per-class weight would let optical images dominate the gradient for most
classes (roughly 10:1 in several), quietly eroding the SAR accuracy this
project already validated (93.77%, `models/evaluation_report.json`).
*(That 93.77% is a **validation** figure from the pre-December splits,
which had no held-out test set and a 12-image SAR train/val leak. It is
superseded by the 97.51% test figure above and should not be quoted.)*
Instead, `train_dual_modality.py` computes a weight per **(class, domain)**
cell — 14 cells, not 7 — so every cell contributes equal total weighted
mass; SAR and optical each pull their fair share within every class, and
no class dominates another. The two domains' training data is also
concatenated and reshuffled together (not just appended) so every epoch's
batches genuinely mix SAR and optical images rather than running through
one modality, then the other.

**Honesty check, not just a training run:** `evaluate_dual_modality.py`
reports accuracy on SAR validation data and optical validation data
**separately** (never only a blended number that could hide one modality
regressing) into `models/evaluation_report_dual.json`, and — when the
original `models/evaluation_report.json` is present — prints and saves how
the dual model's SAR accuracy compares to the original SAR-only model's,
so a real regression there is visible before you decide to trust it.

**App wiring — four-tier, backward compatible:** `app.py` prefers
`models/sar_resnet50_dual_clean.keras` (the December retrain) if present, else
`models/sar_resnet50_dual.keras`, else the original
`models/sar_resnet50.keras`, else the untrained ImageNet fallback (existing
behavior). Nothing changes until you actually run `train_dual_modality.py`
— the app keeps using today's SAR-only model exactly as before. Once the
dual model exists, restarting the app picks it up automatically, the home
page banner switches from "SAR-only model loaded" to "Dual-modality model
loaded", and every classification response's `is_dual_modality` field (next
to the existing `is_trained`) reflects which one actually served that
prediction.

**Scope note:** this trains one classifier to genuinely handle both
modalities' pixels; it does not add a separate SAR-vs-optical *router* —
that remains the honestly-shelved item described in Module 4 above (a
pixel-statistics heuristic was tried and disproved; a proper one would need
its own labeled-modality classification head, which is a distinct project
from broadening what the land-cover classifier has trained on).

## Module 5 — Community Dataset Contribution

* `src/contributions.py` implements the paper's exact spec: a user submits
  an image plus a claimed label, the image is run back through the trained
  classifier, and the submission is auto-accepted only if the model's own
  confidence in **that claimed label** (not necessarily its top-1 guess) is
  50% or higher. Below that, it is queued for manual review instead of being
  silently dropped or force-included.
* Storage is deliberately kept separate from `data/train`/`data/val` — see
  `models/contributions/accepted/<Class>/` and `.../pending_review/<Class>/`,
  with every submission logged to `models/contributions/manifest.jsonl` for
  an audit trail. Folding accepted contributions into the real training set
  is left as a manual step (re-run `train.py` once you're satisfied with
  what accumulated).
* Exposed via `POST /contribute` (multipart `image` + form `label`, optional
  `note`), `GET /contributions/stats` (pool size per class/bucket), and the
  "Community Dataset Contribution" UI panel.
* The decision logic (`contributions.decide()`) has no TensorFlow dependency
  and is unit-tested against stubbed predictions covering: high-confidence
  accept, low-confidence review, exactly-at-threshold accept, invalid label
  reject, and untrained-model-always-review.

## Module 6 — Flood Extent: Before / After

**Implemented after paper submission** (see "Status since paper submission"
above). The paper lists this as future work.

* `src/disaster.py` segments open water by thresholding low SAR backscatter.
  Calm water reflects the radar pulse away from the sensor and returns almost
  no energy, so it is radar-dark. This is the principle behind operational
  Sentinel-1 flood mapping. **The land-cover classifier is not used.**
* The earlier prototype — differencing the classifier's River + Sea/Lake
  probabilities between two dates — was removed. The model was trained for
  static single-image labelling and its probabilities carry no calibrated
  meaning across acquisitions.
* Pipeline: Lee adaptive speckle filter (7x7, median ENL gain +40.8%) ->
  relative radiometric normalisation of the second image to the first ->
  one threshold 10 dB below the scene's land reference, applied to both ->
  difference of the two water masks.
* Reports flooded area as a percentage and in hectares, with a red box and
  area label on each connected flooded region, and a crop zoomed to the flood.
* Exposed via `POST /disaster_compare` (multipart `before` / `after`) and the
  "Flood Extent" UI panel.

**Measured accuracy.** Against hand-labelled flood ground truth from 9 real
events (Sen1Floods11): precision 0.989, recall 0.181. The segmentation is
highly pure — almost everything it calls water is water — but recovers about a
fifth of hand-drawn flood extent. Two causes, both documented: the land
reference fails when water dominates a scene, and human labels include water
under vegetation that radar cannot see. Against Sentinel-2 scene
classification on 8 lake sites: precision 0.523, recall 0.790, IoU 0.459.

**Read any figure it reports as a lower bound.** Three alternatives that would
raise recall were tested and rejected — per-scene Otsu (labels ~50% of dry
scenes as water), a single absolute dB cut, and an Otsu/land-reference hybrid
gated on histogram separability (the gate cannot distinguish flood scenes from
dry ones). Numbers for each in `PROOF_PACK/6_flood_extent/`.

## Review-1 outputs checklist

For every uploaded image the app shows: original image, predicted class,
confidence percentage, 7-class probability distribution, Grad-CAM heatmap,
class-colored highlighted region, and an interactive chatbot producing
grounded natural-language answers.

## Notes on the placeholder samples

The synthetic images in `data/sample_images/` exist only so the full
pipeline (UI, Grad-CAM plumbing, chatbot grounding) can be demonstrated
before a real SAR dataset is available. They are procedurally generated
noise/gradient patterns tagged by filename — they are **not** real SAR
imagery and the model's predictions on them are for pipeline demonstration
only, not scientific evaluation.

## Independently-sourced geotag samples (`data/other_source_samples/`)

**Scale bug fixed (2026-09-17):** the first version of this batch used 300x300px (3km x 3km) optical crops and an 800x800px (8km x 8km) SAR crop. Both classified incorrectly on every upload. Root cause: `data/train_optical` is built from EuroSAT's 64x64px@10m (640m x 640m) patches, and `data/train`'s SAR patches are 224x224px@10m (2240m x 2240m) -- the first batch was 12-22x more ground area per image than either head was ever trained on, so the model was seeing an effective zoom level it had never encountered, not a domain or authenticity problem. All 7 samples were re-extracted at the correct matching scale (optical: 64x64px@10m; SAR: 224x224px@10m) from the exact same real, independent source products, re-centred where needed since the originally-chosen centre point wasn't always still inside the target feature at the tighter crop. The old, wrong-scale files were moved to `data/other_source_samples/_to_delete_wrong_scale/` (not deleted -- this environment cannot delete files in a connected folder without the user's explicit permission); safe to delete by hand.

For viva/demo use, `data/other_source_samples/` holds 7 real, precisely
geotagged sample images that are **deliberately sourced independently of
this project's training data** (`data/train/`, `data/train_optical/`) —
per the requirement that demo geotags must not just be crops recycled from
the training/validation sets.

Source products (real Sentinel scenes, downloaded but never used for
training):

| Product | Date | Region |
|---|---|---|
| `S2A_MSIL2A_..._T43PGQ_...` (L2A) | 2025-03-15 | Karnataka, near Bengaluru |
| `S2B_MSIL1C_..._T44QLG_...` (L1C) | 2026-06-01 | Rural Telangana |
| `S1A_IW_GRDH_1SDV_..._FE01` (VV) | 2025-12-30 | Karnataka, near Bengaluru |

6 optical crops (Residential, Sea/Lake, Highway, Industrial, River, Forest)
+ 1 SAR reference scene, each written as a `.tif` (GeoTIFF tags) + `.jpg`
(EXIF GPS + burned-in caption), same convention as
`scripts/generate_geotiff_samples.py`. Regenerate with:

```bash
python scripts/generate_other_source_geotags.py
```

**Coordinate provenance — real, not approximated-then-forgotten:**

* Optical crops: each coordinate is computed **exactly** from that
  product's own real UTM affine geotransform (`ULX`/`ULY`/10 m pixel size,
  read directly from its `MTD_TL.xml`), evaluated at the crop's own pixel
  position. This is stronger than a scene-level "representative place" —
  it is that specific crop's real, computed position.
* SAR crop: computed by bilinear interpolation of the product's own real
  `geolocationGridPoint` annotation grid (its official ground-control
  points, ~2010 lines / ~1278 pixels apart) — a genuinely-computed,
  approximate (km-scale) position, never invented.
* Full manifest with every coordinate, pixel box, and source product ID:
  `data/other_source_samples/other_source_samples_report.json`.
* **Named place, not just coordinates:** 3 of the 7 samples' centre coordinates were reverse-geocoded to a real named place via the geocode.xyz public API -- Residential ("Near Jayamahal Road area, Bengaluru"), Highway ("Near Hosahalli, Karnataka"), and Industrial ("Near Karadigowdandoddi, Ramanagara district, Karnataka" -- Ramanagara is real-world known for granite quarrying, consistent with what that crop shows). Each is burned into its caption and stored in `verified_nearest_place` in the manifest. Sea/Lake, River, Forest, and the SAR scene do **not** carry a verified place name -- the free reverse-geocoding services reachable from this environment (Nominatim, Photon, geocode.maps.co) block automated requests via `robots.txt`, and geocode.xyz's free tier throttles after roughly one lookup per short window, so repeated attempts for the remaining 4 kept failing within this session. Rather than guess a village/town name from general geography knowledge (which would risk being wrong for that *exact* spot), those 4 files intentionally show only the real tile-level region name (e.g. "rural Telangana") plus the exact coordinate -- accurate, just not resolved to a named place. To finish the rest: open each `.jpg` in macOS Photos (it reverse-geocodes EXIF GPS on-device using Apple's own map data), paste the `center_lon_lat` from the manifest into Google Maps, or re-run `generate_other_source_geotags.py` later, spacing out the geocode.xyz lookups.

**Desert is intentionally omitted** from this batch: none of these three
real products cover a desert region (Karnataka/Telangana are not desert),
and rather than force that label onto an unrelated real scene, the batch
simply has 6 classes instead of 7 for this specific independently-sourced
set. Desert *is* still covered elsewhere in the project by the real
RESISC45-sourced training data (see the optical training data section
above) — only this specific "other source, non-training" demo batch
excludes it.

---

## Sample images — download and try it

Direct download links for every bundled image, with its source dataset and
licence, are in **[SAMPLE_IMAGES.md](SAMPLE_IMAGES.md)** — 650 images you can
download one at a time and upload to the app without cloning anything.

| set | images | use it in | source |
|---|---:|---|---|
| `sample_images/flood_sar_pakistan2022/` | 300 | Flood Extent, **Satellite (SAR)** mode | Kuro Siwo (MIT) |
| `sample_images/flood_photos_aider/` | 90 | Flood Extent, **Photograph** mode | AIDER (CC BY 4.0) |
| `sample_images/land_cover_sar/` | 140 | Classify & Explain | SEN12MS + Copernicus |
| `sample_images/land_cover_optical/` | 120 | Classify & Explain | EuroSAT (MIT) |

**SAR or optical?** Both — 440 SAR images and 210 optical, and the deployed model is trained on both. Which folder is which sensor, how the SAR pseudo-RGB channels are built, measured per-class accuracy on the bundled optical tiles, and the two limitations of the dual-modality claim are all in **[MODALITY.md](MODALITY.md)**.

**Where the images came from** — four public datasets for the classifier (EuroSAT, SEN12MS, RESISC45, and Sentinel-1 scenes processed here) plus Kuro Siwo and AIDER for flood detection, with per-class counts and the required citations: **[SOURCES.md](SOURCES.md)**.

Provenance for **every** image this project uses — including sets not
redistributed here — is in **[IMAGE_INDEX.md](IMAGE_INDEX.md)**. Licences and
required credits are in **[ATTRIBUTION.md](ATTRIBUTION.md)**.

## Trained model

`models/sar_resnet50_dual_clean.keras` **is in this repository** (93 MB, under
GitHub's 100 MB per-file limit). Clone the repo and it is already in place.

To rebuild it instead: `python scripts/retrain_clean.py --modality dual --mode
head --epochs 60 --full-epochs --seed 42` — the seed is fixed, so this
reproduces the published result exactly.

Without weights the app still runs, on an untrained head, and says so.

## Evidence

`PROOF_PACK/` holds nine verifier scripts that recompute every headline
number from raw artefacts. Three need nothing but Python:

```bash
python3 PROOF_PACK/verify/v1_classifier.py      # accuracy from the confusion matrix
python3 PROOF_PACK/verify/v6_training.py        # epochs, LR schedule, best epoch
python3 PROOF_PACK/verify/v7_data_provenance.py # class x source, and a confound we did not fix
```

## References and image download links

**To download the exact images used and try the app:** every one of the 650
bundled images has its own direct download link in
**[SAMPLE_IMAGES.md](SAMPLE_IMAGES.md)**. Each link is a
`raw.githubusercontent.com` URL — one click downloads one image, with no
account, no sign-in and no dataset archive to unpack.

**To cite the datasets:** full citations, DOIs and open-access links are in
**[REFERENCES.md](REFERENCES.md)**. All links verified working on 10 December 2026.

| # | Dataset | Citable link | Licence |
|---|---|---|---|
| 1 | EuroSAT | [zenodo.org/records/7711810](https://zenodo.org/records/7711810) | MIT |
| 2 | SEN12MS | [doi.org/10.5194/isprs-annals-IV-2-W7-153-2019](https://doi.org/10.5194/isprs-annals-IV-2-W7-153-2019) | CC BY 4.0 |
| 3 | NWPU-RESISC45 | [doi.org/10.1109/JPROC.2017.2675998](https://doi.org/10.1109/JPROC.2017.2675998) | Research use only, not redistributed |
| 4 | Kuro Siwo | [arxiv.org/abs/2311.12056](https://arxiv.org/abs/2311.12056) | MIT |
| 5 | AIDER | [zenodo.org/records/3888300](https://zenodo.org/records/3888300) | CC BY 4.0 |
| 6 | Sen1Floods11 | [CVPRW 2020](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html) | See repository |
| 7 | Copernicus Sentinel-1/2 | [dataspace.copernicus.eu](https://dataspace.copernicus.eu/) | Copernicus open |

*Contains modified Copernicus Sentinel data (2023, 2025).*
