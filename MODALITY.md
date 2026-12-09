# Are the bundled images SAR or optical?

Both. This project is *multi-source* satellite image matching, so the
repository ships samples of each modality, and the deployed model is trained
on both.

| folder | modality | sensor / bands | images | source | licence |
|---|---|---|---|---|---|
| `sample_images/land_cover_sar/` | **SAR** (radar) | Sentinel-1 C-band, VV + VH, rendered as pseudo-RGB | 140 | SEN12MS, ESA Copernicus Sentinel-1 | CC BY 4.0 / Copernicus |
| `sample_images/land_cover_optical/` | **Optical** (visible light) | Sentinel-2 RGB, bands B4/B3/B2 | 120 | EuroSAT | MIT |
| `sample_images/flood_sar_pakistan2022/` | **SAR** | Sentinel-1 C-band, VV + VH | 300 | Kuro Siwo | MIT |
| `sample_images/flood_photos_aider/` | **Optical** | ordinary RGB photographs from aircraft / drone | 90 | AIDER | CC BY 4.0 |

## How SAR and optical are rendered differently

SAR is not a photograph. Sentinel-1 measures backscattered radar power, so
the three channels of the pseudo-RGB tiles are built explicitly:

```
R = normalise(VV  in dB,  -25 .. +5)
G = normalise(VH  in dB,  -25 .. +5)
B = normalise(VV - VH,    -10 .. +15)
```

Optical tiles need no such construction: B4/B3/B2 *are* red, green and blue.

This is why open water looks **dark** in the SAR tiles (a smooth surface
reflects the radar pulse away from the sensor, so little comes back) but
looks blue-grey in the optical tiles.

## The model handles both

`models/sar_resnet50_dual_clean.keras` is the dual-modality model: a single
ResNet50 classifier fine-tuned on real SAR crops **and** real optical images
together (`src/config.py`, `TRAIN_OPTICAL_DIR` / `VAL_OPTICAL_DIR`). The app
loads it in preference to the SAR-only model — see `app.py`, `_IS_DUAL_MODALITY`.

Measured on the 120 optical tiles bundled here, which are drawn from the
**held-out validation split** (never seen in training):

| class | n | correct | mean confidence |
|---|---|---|---|
| Forest | 20 | 100.0% | 100.0% |
| Highway | 20 | 100.0% | 99.3% |
| Industrial | 20 | 100.0% | 99.9% |
| Residential | 20 | 100.0% | 99.9% |
| River | 20 | 100.0% | 98.9% |
| Sea/Lake | 20 | 100.0% | 100.0% |
| **overall** | **120** | **100.0%** | — |

Reproduce with the model and the app's own preprocessing
(`src.preprocessing.preprocess`, which resizes to 224x224 and applies
ResNet50 `preprocess_input`).

## Two honest limitations

**1. There is no optical `Desert` folder.** EuroSAT has no Desert class. The
only optical Desert images in the project come from NWPU-RESISC45, which is
licensed for research use only and is therefore **not redistributed** in this
repository (see `ATTRIBUTION.md`). `scripts/fetch_desert_optical_resisc45.py`
fetches them from the original source if you want them locally. So the optical
set covers six of the seven classes; the SAR set covers all seven.

**2. The model does not transfer across sensors.** Training on both modalities
together is not the same as generalising from one to the other. When the model
is evaluated on a held-out *source* it has never seen, several classes collapse
(Desert, Forest and River all fall to near 0% — see
`PROOF_PACK/v8_cross_source.py`). The honest claim is that this model works on
both modalities **because it was trained on both**, not that it is
sensor-invariant.
