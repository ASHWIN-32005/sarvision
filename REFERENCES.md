# References and image download links

Two different things are linked here, for two different purposes:

1. **To get the exact images this project uses** and upload them to the app —
   use the per-image links in `SAMPLE_IMAGES.md`. One click, one image, no
   account, no sign-in, no large download.
2. **To cite the datasets** in a report or paper — use the dataset references
   below. Each one is an open-access, permanent link that resolves without a
   login.

---

## 1. Direct per-image downloads (what to use to try the app)

**[SAMPLE_IMAGES.md](SAMPLE_IMAGES.md) — 650 images, each with its own direct
download link.** Every link is a `raw.githubusercontent.com` URL served from
this repository: clicking it downloads that single image file. No dataset
archive to unpack, no registration, no bot check.

| Set | Images | Modality | What to do with it |
|---|---:|---|---|
| `sample_images/land_cover_sar/` | 140 | SAR | Classify & Explain panel |
| `sample_images/land_cover_optical/` | 120 | Optical | Classify & Explain panel |
| `sample_images/flood_sar_pakistan2022/` | 300 | SAR | Flood Extent, Satellite (SAR) mode — before/after pairs |
| `sample_images/flood_photos_aider/` | 90 | Optical photos | Flood Extent, Photograph mode |

A link has this shape, and can be pasted straight into a browser:

```
https://raw.githubusercontent.com/ASHWIN-32005/sarvision/main/sample_images/land_cover_optical/Forest/val_eurosat_Forest_0000.png
```

This is the route to give an examiner who wants to verify the app themselves:
the images they download are byte-for-byte the ones the project used.

---

## 2. Dataset references

All seven links below were opened and confirmed working on 10 December 2026.

### EuroSAT — optical land-cover tiles (Sentinel-2)

- **Download:** https://zenodo.org/records/7711810 — `EuroSAT_RGB.zip` (94.7 MB) or `EuroSAT_MS.zip` (2.1 GB, 13 bands)
- **DOI:** 10.5281/zenodo.7711810 · **Licence:** MIT

> P. Helber, B. Bischke, A. Dengel and D. Borth, "EuroSAT: A Novel Dataset and
> Deep Learning Benchmark for Land Use and Land Cover Classification," *IEEE
> JSTARS*, vol. 12, no. 7, pp. 2217–2226, 2019. DOI: 10.1109/JSTARS.2019.2918242

### SEN12MS — co-registered Sentinel-1 SAR and Sentinel-2 optical patches

- **Paper, open access, free PDF:** https://isprs-annals.copernicus.org/articles/IV-2-W7/153/2019/
- **DOI:** 10.5194/isprs-annals-IV-2-W7-153-2019 · **Licence:** CC BY 4.0
- **Data download:** https://mediatum.ub.tum.de/1474000
- **Code and download instructions:** https://github.com/zhu-xlab/SEN12MS

> M. Schmitt, L. H. Hughes, C. Qiu and X. X. Zhu, "SEN12MS – A Curated Dataset
> of Georeferenced Multi-Spectral Sentinel-1/2 Imagery for Deep Learning and
> Data Fusion," *ISPRS Annals of the Photogrammetry, Remote Sensing and Spatial
> Information Sciences*, vol. IV-2/W7, pp. 153–160, 2019.

The mediaTUM data page runs a bot check, so an automated tool may be refused;
it opens normally in a browser. Cite the ISPRS DOI above — it is permanent,
open access, and needs no login.

### NWPU-RESISC45 — optical aerial scenes

- **Paper DOI (permanent):** https://doi.org/10.1109/JPROC.2017.2675998
- **Dataset access:** https://www.tensorflow.org/datasets/catalog/resisc45
- **Original homepage (often offline):** http://www.escience.cn/people/JunweiHan/NWPU-RESISC45.html
- **Licence:** research use only — **not redistributed in this repository**

> G. Cheng, J. Han and X. Lu, "Remote Sensing Image Scene Classification:
> Benchmark and State of the Art," *Proceedings of the IEEE*, vol. 105, no. 10,
> pp. 1865–1883, Oct. 2017. DOI: 10.1109/JPROC.2017.2675998

The authors' own homepage is hosted on escience.cn, which is frequently
unreachable. **Cite the DOI**, which always resolves. Note that none of these
images are in this repository, by licence, so nothing an examiner needs to
download to test the app depends on that link.

### Kuro Siwo — Sentinel-1 flood mapping dataset

- **Download:** https://github.com/Orion-AI-Lab/KuroSiwo
- **Paper:** https://arxiv.org/abs/2311.12056 · **Licence:** MIT

> N. I. Bountos, M. Sdraka, A. Zavras, I. Karasante, A. Karavias, T. Herekakis,
> A. Thanasou, D. Michail and I. Papoutsis, "Kuro Siwo: 33 billion m² under the
> water. A global multi-temporal satellite dataset for rapid flood mapping,"
> arXiv:2311.12056, 2023.

### AIDER — aerial disaster photographs

- **Download:** https://zenodo.org/records/3888300 — `AIDER.zip` (275.7 MB)
- **DOI:** 10.5281/zenodo.3888300 · **Licence:** CC BY 4.0

> C. Kyrkou and T. Theocharides, "EmergencyNet: Efficient Aerial Image
> Classification for Drone-Based Emergency Monitoring Using Atrous Convolutional
> Feature Fusion," *IEEE JSTARS*, vol. 13, pp. 1687–1699, 2020.

### Sen1Floods11 — hand-labelled flood masks (validation only)

- **Paper, open access:** https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html
- **Download:** https://github.com/cloudtostreet/Sen1Floods11
- Used to validate the flood segmentation. Not used for training.

> D. Bonafilia, B. Tellman, T. Anderson and E. Issenberg, "Sen1Floods11: A
> Georeferenced Dataset to Train and Test Deep Learning Flood Algorithms for
> Sentinel-1," *CVPR Workshops*, 2020, pp. 210–211.

### ESA Copernicus Sentinel-1 and Sentinel-2

Raw products used for the Highway, Industrial and River SAR classes (SEN12MS
has no such classes) and for the multi-source matching pairs.

- **Copernicus Data Space:** https://dataspace.copernicus.eu/
- **Copernicus Browser:** https://browser.dataspace.copernicus.eu/
- **ASF Vertex (Sentinel-1 GRD):** https://search.asf.alaska.edu/
- **Licence:** Copernicus open licence

Required acknowledgement: *Contains modified Copernicus Sentinel data (2023, 2025).*

---

## Summary

| # | Dataset | Citable link (always resolves) | Licence |
|---|---|---|---|
| 1 | EuroSAT | [zenodo.org/records/7711810](https://zenodo.org/records/7711810) | MIT |
| 2 | SEN12MS | [doi.org/10.5194/isprs-annals-IV-2-W7-153-2019](https://doi.org/10.5194/isprs-annals-IV-2-W7-153-2019) | CC BY 4.0 |
| 3 | NWPU-RESISC45 | [doi.org/10.1109/JPROC.2017.2675998](https://doi.org/10.1109/JPROC.2017.2675998) | Research use only |
| 4 | Kuro Siwo | [arxiv.org/abs/2311.12056](https://arxiv.org/abs/2311.12056) | MIT |
| 5 | AIDER | [zenodo.org/records/3888300](https://zenodo.org/records/3888300) | CC BY 4.0 |
| 6 | Sen1Floods11 | [CVPRW 2020 open access](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html) | See repository |
| 7 | Copernicus Sentinel-1/2 | [dataspace.copernicus.eu](https://dataspace.copernicus.eu/) | Copernicus open |
