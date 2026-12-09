# Where every image came from

Short answer: **four public datasets for the classifier, two more for flood
detection. No image in this project was generated, synthesised or scraped
from the open web — every one is traceable to a named, citable dataset.**

## The classifier: 19,290 images, four sources

| source | modality | images | share | licence |
|---|---|---:|---:|---|
| [EuroSAT-RGB](https://github.com/phelber/EuroSAT) | optical (Sentinel-2) | 16,500 | 85.5% | MIT |
| [NWPU-RESISC45](https://gcheng-nwpu.github.io/) | optical (aerial) | 1,300 | 6.7% | research use only |
| [SEN12MS](https://mediatum.ub.tum.de/1474000) | SAR (Sentinel-1) | 1,196 | 6.2% | CC BY 4.0 |
| Sentinel-1 GRD scenes, processed in this project | SAR (Sentinel-1) | 294 | 1.5% | Copernicus open licence |
| **total** | | **19,290** | | |

Split sizes: 12,816 / 3,204 / 1,780 optical train/val/test and
1,073 / 269 / 148 SAR train/val/test. Disjoint by construction — proven by
`PROOF_PACK/verify/v2_splits_disjoint.py`.

### Why four sources and not one

No single dataset covers the seven classes in both modalities.

- **SEN12MS has no Highway, Industrial or River class.** Its land-cover
  scheme is IGBP, which has no such categories. Those three SAR classes were
  therefore built in this project from three real Sentinel-1 GRD (IW, GRD_HD)
  products downloaded from [ASF Vertex](https://search.asf.alaska.edu/) and
  cropped by hand — 294 tiles. They are real Sentinel-1 backscatter, not
  synthetic, and `models/dataset_report.json` records which scenes.
- **EuroSAT has no Desert class.** The optical Desert images therefore come
  from NWPU-RESISC45 — 1,300 of them, the project's only research-use-only
  data, and the reason no optical Desert tiles are redistributed in this
  repository (see `ATTRIBUTION.md`).

### Per class and source

| class | EuroSAT | SEN12MS | RESISC45 | Sentinel-1 processed here |
|---|---:|---:|---:|---:|
| Desert | 0 | 311 | 700 | 0 |
| Forest | 3,000 | 300 | 150 | 0 |
| Highway | 2,500 | 0 | 0 | 101 |
| Industrial | 2,500 | 0 | 150 | 92 |
| Residential | 3,000 | 325 | 0 | 0 |
| River | 2,500 | 0 | 150 | 101 |
| Sea/Lake | 3,000 | 260 | 150 | 0 |

The imbalance is real and worth saying out loud: optical outnumbers SAR
roughly 12:1, because EuroSAT is simply a much larger dataset than the SAR
tiles available. This is why the model's accuracy must be read per modality
rather than pooled.

## Flood detection: two further sources

| source | what it is | used for |
|---|---|---|
| [Kuro Siwo](https://github.com/Orion-AI-Lab/KuroSiwo) (MIT) | Sentinel-1 SAR, 2022 Pakistan floods, same ground footprint before and after | the before/after SAR change detection |
| [AIDER](https://zenodo.org/records/3888300) (CC BY 4.0) | real aerial photographs of real floods, plus non-flood controls | the photograph flood detector |

Two independent datasets were used to *check* the flood code rather than
train it, so the numbers are not self-reported:

- **Sen1Floods11** (Bonafilia et al., CVPR Workshops 2020) — hand-labelled
  flood masks. Measured: precision 0.9888, recall 0.1807. The segmentation is
  very pure but recovers only ~18% of labelled extent, so every flood figure
  the app reports should be read as a **lower bound**.
- **Sentinel-2 L2A scene classification** (SCL class 6 = water) — an
  independent optical reference for the SAR water mask.

## What is NOT in this project

- No synthetic, AI-generated or hand-drawn imagery anywhere in training,
  validation or test.
- No RESISC45 pixels in this repository (licence), though the splits
  reference the filenames so the experiment stays reproducible.
- No raw `.SAFE` Sentinel-1 products (2.9 GB) — download them from the
  [Copernicus Data Space](https://dataspace.copernicus.eu/).

## Required credits

If this work is cited, these datasets must be cited too — their licences
require it:

- Helber, Bischke, Dengel & Borth, *EuroSAT*, IEEE JSTARS 2019.
- Cheng, Han & Lu, *Remote Sensing Image Scene Classification*, 2017 (RESISC45).
- Schmitt, Hughes, Qiu & Zhu, *SEN12MS*, 2019.
- Bountos et al., *Kuro Siwo: A global multi-temporal SAR dataset for rapid flood mapping*.
- Kyrkou & Theocharides, *EmergencyNet* / AIDER, IEEE JSTARS 2020.
- Bonafilia et al., *Sen1Floods11*, CVPR Workshops 2020.
- Contains modified Copernicus Sentinel data (ESA).

## A known labelling error in the split files

`data/splits/sar_*.csv` has a `source` column that marks all 1,490 SAR
images as `SEN12MS` or `SEN12MS held-out scene`. For 294 of them —
the Highway, Industrial and River crops — that is **wrong**: they are
Sentinel-1 GRD scenes processed in this project, as
`models/dataset_report.json` correctly states. The pixels and the splits are
unaffected; only that one metadata column is mislabelled. The table at the
top of this file is the corrected attribution.
