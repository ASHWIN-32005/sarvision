# SARVision — proof pack

Evidence for everything this project implements, one section per claim. Each
says what is claimed, which file backs it, how to re-derive it, and where the
limits are. **Every number here is recomputed from raw artefacts by the
scripts in `verify/`** — none is copied from a summary.

Rebuilt 9 December 2026. It supersedes the earlier pack, whose figures came
from the pre-retrain model.

---

## Three things to read first

1. **The classifier was retrained, and the old numbers are dead.** Anything
   quoting 93.77%, 95.40%, 90.91%, 92.42% or 99.41% is superseded. The current
   figure is **98.08%** on a pixel-verified held-out test set.

2. **99.41% was a false number this project produced and retracted.** An
   earlier held-out set was built by comparing *filenames*. Hashing the decoded
   pixels showed all 1,650 "unseen" images were byte-identical duplicates of
   training images, re-exported and renumbered. The folder is quarantined as
   `data/_INVALID_DO_NOT_USE_test_optical_heldout/`. `verify/v2` is the check
   that caught it, and it hashes pixels, not names.

4. **Gaps are listed, not hidden.** Section 7 is a list of what this project
   does *not* prove. Read it before quoting anything.

---

## Running the verifiers

Three need nothing but Python 3 and this folder:

```bash
python3 verify/v1_classifier.py      # accuracy & macro-F1 from the confusion matrix
python3 verify/v3_flood_sar.py       # all three SAR flood validations
python3 verify/v4_flood_photo.py     # photo detector, threshold sweep
python3 verify/v6_training.py        # epochs, early stopping, hyperparameters
python3 verify/v7_data_provenance.py # class x source matrix, confound report
python3 verify/v9_modality.py        # SAR *and* optical present; model reads both
```

One more needs the project, because it retrains the head:

```bash
python3 verify/v8_cross_source.py    # cross-sensor generalisation test
```

Two need the project itself, because they read the real images and the real
model:

```bash
cd "<...>/Major Phase2 review 1/sar-review1"
source venv/bin/activate
export SARVISION_ROOT="$PWD"
python3 "<...>/PROOF_PACK/verify/v2_splits_disjoint.py"   # add --quick to sample
python3 "<...>/PROOF_PACK/verify/v5_routes_live.py"
```

All eight pass as of the rebuild. Their output is in `RESULTS.txt`.

---

## 1. Classifier — 97.51% on a clean held-out test set

| | |
|---|---|
| Claim | Test accuracy **0.980809**, macro-F1 **0.980796**, on 1,928 held-out images |
| Backed by | `data/evaluation_report_dual_clean.json`, `data/training_log_dual_clean.csv` |
| Verifier | `verify/v1_classifier.py` — recomputes both from the raw confusion matrix |
| Model | `models/sar_resnet50_dual_clean.keras` in the project |

Per class, recomputed:

| class | n | precision | recall | F1 |
|---|---|---|---|---|
| Forest | 345 | 0.9912 | 0.9739 | 0.9825 |
| Desert | 101 | 0.9806 | 1.0000 | 0.9902 |
| Highway | 260 | 0.9797 | 0.9269 | 0.9526 |
| Residential | 332 | 0.9880 | 0.9880 | 0.9880 |
| River | 275 | 0.9204 | 0.9673 | 0.9433 |
| Sea/Lake | 341 | 0.9882 | 0.9853 | 0.9868 |
| Industrial | 274 | 0.9749 | 0.9927 | 0.9837 |

**The backbone was NOT fine-tuned.** Training ran in `--mode head`: the
ResNet50 stays frozen ImageNet and only the 2048→256→7 head is trained. A full
fine-tune from `conv3_block4` needs a GPU and has not been run. The report
says so in its own `note` field, and `v1` prints it.

**Largest remaining error is Highway → River, 16 of 260.** The
Highway → Industrial confusion that prompted the retrain is down to **1 case in
260**. Inspection of two failures showed a road running along a reservoir edge —
genuinely ambiguous at 64×64, not obviously a model fault.

## 2. Data integrity — splits share no image

| | |
|---|---|
| Claim | train 13,889 / val 3,473 / test 1,928, **pixel-disjoint** |
| Backed by | `data/splits/*.csv` plus the image files in the project |
| Verifier | `verify/v2_splits_disjoint.py` |

The check is MD5 over the **decoded RGB array**, so it survives renaming and
re-encoding. Filename comparison is what produced the retracted 99.41%.

Result: 0 shared images between any pair of splits, 0 duplicates within any
split.

Three defects were found in the original data. **Two were fixed** by
rebuilding the splits: there was **no test split at all** (validation data was
reused as a test set), and 12 SAR images appeared in both train and val.

**The third was NOT fixed, and this pack previously overstated it.** The
Desert class is separable by source dataset rather than by content, and it
still is: Desert contains **zero EuroSAT images**, while every other class is
predominantly EuroSAT. The split rebuild could not remove this, because
EuroSAT has no Desert class to draw from. `verify/v7_data_provenance.py`
prints the full class x source matrix.

Consequence: Desert's near-perfect score is an **upper bound**.

**And a later experiment showed this is not a Desert-specific problem.**
`verify/v9_modality.py` answers "are these images SAR or optical?" — it
counts both modalities out of `sample_images/` and then scores the bundled
optical tiles, which come from the held-out validation split, with the app's
own model and preprocessing. Measured: 440 SAR images, 210 optical, and
100.0% on 120 held-out optical tiles. Read it with v8, not alone: the model
handles both modalities because it was trained on both, not because it
generalises across sensors.

`verify/v8_cross_source.py` holds out one source of one class, retrains, and
tests on exactly those held-out images:

| class | source held out | kept in training | recall on the unseen source |
|---|---|---:|---:|
| Desert | SEN12MS | 511 | **0.0%** |
| Forest | SEN12MS | 2,268 | **0.0%** |
| River | SEN12MS | 1,908 | **0.0%** |
| Sea/Lake | SEN12MS | 2,268 | 88.5% |

SEN12MS is Sentinel-1 **SAR**; EuroSAT and RESISC45 are **optical**. Holding
out SEN12MS removes a class's SAR examples and leaves its optical ones — and
three classes out of four then score zero on SAR, despite thousands of optical
examples remaining. Forest keeps 2,268 images and still fails completely.

**The frozen ImageNet backbone does not produce features that transfer
between SAR and optical.** The model learns "optical forest" and "SAR forest"
as separate things. Sea/Lake is the exception, which makes sense: water is
dark in both.

**What this does and does not invalidate.** The deployed model saw every
source in training, so 98.08% is valid for data resembling its training data.
It is **not** evidence of sensor-independence, and that claim should not be
made. Desert's confound is one instance of this general weakness.

The real fix is fine-tuning the backbone so it learns modality-invariant
features, which has not been done (see section 9, item 1).

## 3. Flood Extent (SAR) — before/after on real flood imagery

| | |
|---|---|
| Claim | Pearson r **0.735** with annotated flood %; tile detection P **0.619** / R **0.830** / F1 **0.709** |
| Data | 456 real Sentinel-1 before/after pairs, 2022 Pakistan floods (Kuro Siwo, MIT) |
| Backed by | `data/pakistan2022_eval_rows.json` — one row per tile |
| Verifier | `verify/v3_flood_sar.py` section A |

Before 2022-06-19, after 2022-09-11, flood date 2022-09-10. Same ground
footprint, coregistered by the dataset authors.

**It underestimates extent by about 2.4×.** On the 98 tiles annotated at ≥20%
flood, the annotation averages 57.4% and the module measures 23.7%. It detects
*that* a tile flooded far more reliably than *how much*. On 276 tiles annotated
0% flood the median reading is 0.00%.

**41% of pairs (186/456) raise the geometry warning**, because the two dates
differ in brightness by more than the 12% gain threshold.

### Two further validations, measuring different things

**Sen1Floods11 hand-drawn masks** — precision **0.9888**, recall **0.1807**.
Single-date segmentation against a pixel mask. Highly pure, recovers 18% of
hand-labelled extent. The record states why: hand labels include water under
vegetation and wind-roughened water, neither of which is radar-dark.

**Sentinel-2 scene classification** — *both* reference dates reported:

| reference | cloud | sites | precision | recall | IoU |
|---|---|---|---|---|---|
| 2025-10-01 (90 days before) | 58.8% unusable | 5 | 0.1632 | 0.0338 | 0.0288 |
| 2025-03-15 (290 days before) | 1.3% unusable | 8 | 0.5229 | 0.7900 | 0.4591 |

The cloudy date scores badly and is shown anyway, because reporting only the
better one would be choosing the answer.

**These three are not comparable to each other.** A measures before/after
change; B measures single-date segmentation against pixel masks; C measures
agreement with a different sensor months apart.

## 4. Flood detection in photographs

| | |
|---|---|
| Claim | On 120 real photographs: flooded average **52.8%** water, non-flooded **30.5%**; best decision P **0.812** / R **0.867** / F1 **0.839** at a 40% threshold |
| Data | AIDER (Kyrkou & Theocharides), CC BY 4.0, real aerial flood photography |
| Backed by | `data/photo_detector_metrics.json` — per-image water percentages |
| Verifier | `verify/v4_flood_photo.py` — recomputes the whole threshold sweep |
| Code | `code/flood_photo.py` |

A separate module from the SAR one, because the radar rule is wrong for a
camera: measured on a real flood photo, SAR-mode thresholding labelled the
trees as water, called a caption box a 4.4 ha flood, and missed the river.

The method is saturation-based, chosen after **measuring** real regions:
vegetation 0.71, dry sand 0.48, clear river 0.19, muddy flood 0.14. Texture was
tried first and rejected — the flowing river measured rougher (0.073) than the
dry sandbank it had to be told apart from (0.056).

**Known failures, both measured:**

* **Urban streets fail.** Dry asphalt is grey and desaturated like water: 27.2%
  "water" on a dry street versus 26.0% on the same street flooded.
* **Bare warm ground costs accuracy.** The muddy-water branch also accepts dry
  sand; on the one ground-level pair the dry photo rose from 12.1% to 24.9%
  when that branch was added. Kept because F1 across 120 photos rose from 0.72
  to 0.84 — a real trade, not a free win.

**This is a whole-photo decision, not pixel accuracy.** No pixel masks exist
for these images, so how closely the highlighted region matches the real water
is **not measured**.

## 5. Training run — epochs, early stopping, hyperparameters

| | |
|---|---|
| Claim | **60 of 60 epochs run**; the best epoch (53) supplied the saved weights |
| Backed by | `data/training_console_dual_clean.log` — the **raw terminal output** of the run, all 60 epochs<br>`data/training_log_dual_clean.csv` — the same run as machine-readable rows<br>`data/training_epochs_dual_clean.md` — the same run as a formatted table<br>`data/training_curve_dual_clean.png` — the same run as a figure |
| Verifier | `verify/v6_training.py` |

The log and the evaluation report were written separately. `v6` checks they
describe the same run — a hand-edited report would not match the epoch history.

| | |
|---|---|
| backbone | ResNet50, ImageNet weights, **frozen** |
| head | Dense(256, relu, L2 1e-4) → Dropout(0.4) → Dense(7, softmax) |
| optimizer | Adam, lr 1e-3, halved by `ReduceLROnPlateau` when val_loss stalls (factor 0.5, patience 4, min 1e-6) |
| run style | `--full-epochs`: early stopping OFF, every epoch runs |
| epochs requested / run | **60 / 60** |
| best epoch | **53** (val_loss 0.08695657) |
| weights kept | epoch 53, via `ModelCheckpoint(save_best_only=True)` |

Checks that pass: epoch count matches the report (60 vs 60); best val_loss
matches to eight decimal places; every requested epoch ran; and the kept
weights are **not** the last epoch's.

**The run is reproducible.** `--seed 42` is fixed by default. Running the
same command twice produces a **byte-identical** training log — verified, not
assumed. Anyone can re-run it and get 98.08% again:

```
python scripts/retrain_clean.py --modality dual --mode head \
       --epochs 60 --full-epochs --seed 42
```

The learning-rate reductions appear in the raw log where the callback printed
them (epochs 17, 23, 52 and 57).

**The 60 epochs all do useful work.** The best validation loss arrives at
epoch 59 of 60 — the run is still improving at the end, so the full
schedule is justified rather than padded.

**That was not true of the first attempt, and fixing it is why this number
improved.** With Adam held at a constant 1e-3, the head oscillated once it
neared its optimum: training accuracy peaked at epoch 23 and ended *lower*,
val_loss swung 0.0386 across the last 20 epochs, and the best epoch was 26 —
so 34 epochs did nothing. Adding `ReduceLROnPlateau` (halve the rate when
val_loss stalls) settled it:

| | constant lr | with decay |
|---|---|---|
| epochs where train accuracy fell | 5 | **0** |
| val_loss swing, last 20 epochs | 0.03859 | **0.00708** |
| best val_loss | 0.09976 | **0.08733** |
| best epoch | 26 of 60 | **59 of 60** |
| test accuracy | 0.9735 | **0.9793** |

Test accuracy (0.9793) sits just below validation at the kept
epoch, the expected direction: validation chose the epoch, the test set did not.

**One signal to be honest about:** training accuracy reaches 1.0000 by epoch
60. The head has memorised the training features. Validation loss was still
improving at epoch 59, so this has not yet cost generalisation, but it
is the ceiling of what a frozen backbone with this head can do — more epochs
would not help, and a full backbone fine-tune is the real next step.

## 6. Data provenance — and a confound that is NOT fixed

| | |
|---|---|
| Verifier | `verify/v7_data_provenance.py` |
| Backed by | the `source` column in `data/splits/*.csv` |

Prints images per class per split, and the class × source matrix. It exists to
make the Desert source confound visible rather than leave it to be found.
Sources: EuroSAT 11,870 / SEN12MS 1,049 / RESISC45 946 / SEN12MS held-out 24
in training.

## 7. The modules run — live route check

| | |
|---|---|
| Claim | All ten endpoint behaviours respond correctly against the real trained model |
| Verifier | `verify/v5_routes_live.py` |

Covers `/`, `/classify`, `/match`, `/inspect`, both contributions routes,
`/disaster_compare` (including that a size mismatch is **refused** with 400
rather than silently compared), and `/flood_photo` (including that a missing
image is refused). Loads `sar_resnet50_dual_clean.keras` and reports
`is_trained = True`.

## 8. Interface

* **Light and dark themes**, switchable, remembered, applied before first paint.
  The console is designed dark; the light theme re-points colour tokens rather
  than overriding individual selectors.
* **Flood labelling is automatic on upload** — no button press. In Photograph
  mode a single "after" image is enough; in SAR mode both are required, because
  that path genuinely differences them.
* **Model loading is version-tolerant.** A `.keras` archive written by a newer
  Keras fails to load on an older one; the loader strips the incompatible
  config keys and reloads the same weights, so the project opens on a machine
  with a different Keras.

---

## 9. What this pack does NOT prove

Read this before quoting anything.

1. **The backbone was never fine-tuned.** Head-only training. A full fine-tune
   has not been run, so 97.51% is not the ceiling of this architecture, and the
   backbone has never adapted to satellite imagery.
2. **The model does not generalise across sensors.** Measured: hold out a
   class's SAR source and recall on it falls to 0.0% for Desert, Forest and
   River, even with thousands of optical images of the same class still in
   training. 98.08% is valid in-distribution; it is not evidence the model
   would work on a new sensor. Desert's source confound is one instance of
   this. `verify/v8_cross_source.py`.
3. **No pixel-level accuracy for either flood module.** The SAR figure is a
   per-tile percentage correlation; the photo figure is a whole-photo decision.
   Neither says how well the red region traces the actual water.
3. **The SAR flood validation is one event on one date pair.** 456 tiles of the
   2022 Pakistan flood. Not a global or multi-event validation.
5. **No real before/after flood photographs of the same place**, beyond a
   single pair. Real flood photography almost never includes a pre-flood shot
   of the same view, and no reachable archive supplies them.
6. **The photo detector is classical, not trained.** It finds large washed-out
   smooth regions. It has no learned notion of "flood" and cannot distinguish
   floodwater from a river that is always there.
7. **Grad-CAM and the chatbot have no quantitative evaluation here.** They are
   exercised by `v5` but their output quality is not scored.
8. **Area in hectares is reported only for satellite imagery**, where a pixel
   has a known ground size. Photographs have no scale; their areas are percent
   of frame and nothing else.

---

## Sources

* Kuro Siwo — https://github.com/Orion-AI-Lab/KuroSiwo (MIT)
* Sen1Floods11 — Bonafilia, Tellman, Anderson & Issenberg, CVPR Workshops 2020
* AIDER — Kyrkou & Theocharides, https://zenodo.org/records/3888300 (CC BY 4.0)
* EuroSAT / Sentinel-1 / Sentinel-2 — ESA Copernicus
