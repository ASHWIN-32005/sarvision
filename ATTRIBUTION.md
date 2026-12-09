# Attribution and licences for the bundled images

The code in this repository is MIT (see `LICENSE`). The images under
`sample_images/` are **not** — each set keeps the licence of the dataset it
came from, and every one of those licences requires attribution.

| set | images | source | licence | required credit |
|---|---:|---|---|---|
| `sample_images/flood_sar_pakistan2022/` | 300 | [Kuro Siwo](https://github.com/Orion-AI-Lab/KuroSiwo) | MIT | Bountos et al., *Kuro Siwo: A global multi-temporal SAR dataset for rapid flood mapping* |
| `sample_images/flood_photos_aider/` | 90 | [AIDER](https://zenodo.org/records/3888300) | **CC BY 4.0** | Kyrkou & Theocharides, *Deep-Learning-Based Aerial Image Classification for Emergency Response Applications using UAVs*, CVPR Workshops 2019; and *EmergencyNet*, IEEE JSTARS 2020 |
| `sample_images/land_cover_sar/` | 140 | [SEN12MS](https://mediatum.ub.tum.de/1474000) and crops from ESA Copernicus Sentinel-1/2 scenes | CC BY 4.0 / Copernicus open licence | Schmitt et al., *SEN12MS*; contains modified Copernicus Sentinel data |
| `sample_images/land_cover_optical/` | 120 | [EuroSAT](https://github.com/phelber/EuroSAT) | **MIT** | Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*, IEEE JSTARS 2019; contains modified Copernicus Sentinel-2 data |

## Deliberately NOT included

**NWPU-RESISC45** is used in training but is **not redistributed here**: its
terms permit research use, not republication. This is the reason
`sample_images/land_cover_optical/` has **no Desert folder**: EuroSAT has no
Desert class, so the project's only optical Desert images are RESISC45. `data/splits/*.csv` references
those filenames so the split is reproducible, and
`scripts/fetch_desert_optical_resisc45.py` fetches them from the original
source. No RESISC45 pixels are in this repository.

**Raw Sentinel-1 products** (2.9 GB of `.SAFE` archives) are not included.
Download them from the [Copernicus Data Space](https://dataspace.copernicus.eu/).

**Trained model weights** are not in the repository — they exceed GitHub's
100 MB file limit. See the README for where to get them.

## If you use this work

Cite the source datasets above, not just this repository. The flood and
land-cover results depend entirely on them.
