# SAR before/after flood pairs — Pakistan 2022

150 sites, **300 images** — one Before and one After for each site, and
nothing else.

**No labelled or pre-processed images are included.** The app draws the flood
outline itself when you upload a pair; shipping a pre-made overlay would be
redundant and could be mistaken for ground truth.

Every image is a real Sentinel-1 acquisition of a real flood. Nothing is
synthetic, simulated or AI-generated.

| | |
|---|---|
| Event | 2022 Pakistan floods (Indus basin, Sindh) |
| Flood date | 2022-09-10 |
| **Before** | **2022-06-19** (pre-monsoon) |
| **After** | **2022-09-11** (one day after the flood) |
| Sensor | Sentinel-1 GRD, VV + VH, 10 m |
| Tile | 224 x 224 px, about 2.24 x 2.24 km |
| Source | Kuro Siwo (Orion AI Lab), MIT licence |

Before and after are the **same ground footprint**, coregistered by the dataset
authors. That is what makes them a genuine pair — unlike the `flooded/` and
`not_flooded/` folders beside this one, which are unrelated photographs.

## Files

```
pakistan2022_<id>__1_BEFORE_20220619.png    upload as "Before"
pakistan2022_<id>__2_AFTER_20220911.png     upload as "After"
index.json                                  per-site dates, coordinates,
                                            annotated % and the value the
                                            module produced when measured
```

Set the Flood Extent panel to **Satellite (SAR)** for these. Photograph mode
would be wrong: it looks for washed-out colour, not radar-dark pixels.

## What is in the set

125 flooded sites and 25 **dry controls** (annotated 0% flood), so the module
can be shown not firing as well as firing.

Flood coverage of the 125 flooded sites, by the dataset's own annotation:

| annotated flood | sites |
|---|---|
| >= 50% | 52 |
| >= 30% | 82 |
| >= 20% | 98 |
| >= 10% | 121 |
| >= 5% | 125 |

Median annotated flood is 43.0%.

**Sites were chosen by the ground-truth annotation, never by how well the
module scored on them.** Choosing by the module's own output would be picking
the answer.

## Before you demo: pick a site deliberately

These eight are heavily flooded in the annotation *and* read strongly in the
module, so they show the feature working:

The "module reports" column records what the app produced when these were
measured; it is there so you can choose a site, not because any output ships
with the images.

| site | annotated | module reports | area |
|---|---|---|---|
| `...0a3cbfc1` | 98.3% | 26.6% | 134 ha |
| `...06bbe4dc` | 94.9% | 41.9% | 210 ha |
| `...05ea5882` | 94.8% | 31.4% | 157 ha |
| `...0c6d758b` | 94.6% | 38.5% | 193 ha |
| `...065be0a9` | 94.6% | 21.6% | 108 ha |
| `...0d0d1331` | 94.5% | 21.7% | 109 ha |
| `...0ab3f00c` | 92.9% | 74.9% | 376 ha |
| `...0b82b8c6` | 92.7% | 32.9% | 165 ha |

**And these read 0.0% despite being almost entirely flooded** — do not open
them in front of an examiner without expecting the question:

| site | annotated | module reports |
|---|---|---|
| `...055b2f00` | 96.4% | 0.0% |
| `...07a439cc` | 93.2% | 0.0% |
| `...01c4c929` | 89.8% | 0.0% |

This is the documented failure mode: the threshold sits 10 dB below the
scene's 80th-percentile backscatter, which assumes that percentile is land.
Where water covers almost the whole tile, the reference is water, and the cut
lands in the wrong place. It is one of the 24 false negatives behind the 0.830
recall below.

## Measured accuracy

Measured over all **456** usable pairs from this event, against the dataset's
annotated flood percentage:

| measure | value |
|---|---|
| Pearson r, measured vs annotated | **0.735** |
| Tile detection precision | **0.619** |
| Tile detection recall | **0.830** |
| Tile detection F1 | **0.709** |
| Median reading on tiles annotated 0% | **0.00%** |

A tile counts as flooded when annotated >= 5% and measured >= 2%:
TP 117, FP 72, FN 24, TN 243.

**It underestimates extent by about 2.4x.** On the 98 tiles annotated at >= 20%
flood, the annotation averages 57.4% and the module measures 23.7%. It detects
*that* a tile flooded far more reliably than *how much*.

**41% of pairs (186/456) raise the geometry warning**, because the two dates
differ in brightness by more than the 12% gain threshold. `index.json` records
which.

Recompute any of this with `verify/v3_flood_sar.py` in the proof pack.

## Limits

* **One event, one date pair.** All 150 sites are the same flood on the same
  two dates. Not a global or multi-event validation.
* **Ground truth is a per-tile percentage, not a pixel mask.** These figures
  are not pixel precision/recall and are not comparable to the Sen1Floods11
  numbers in the proof pack.
* These tiles came from the first 700 MB of one dataset shard — a near
  arbitrary slice, but not one chosen by looking at results.

## Citation

Bountos et al., *Kuro Siwo: A global multi-temporal SAR dataset for rapid
flood mapping*. https://github.com/Orion-AI-Lab/KuroSiwo — MIT licence.

