"""
scripts/fetch_desert_optical_resisc45.py
=========================================
Real optical (non-SAR) Desert images for the dual-modality model.

Why this script exists / what it is NOT:
  The Sentinel-2 SEN12MS optical archive (the sensor-consistent match for
  our existing real SAR Desert crops) lives on dataserv.ub.tum.de, which is
  blocked from this sandbox -- same as the original SAR archive, which
  required a manual browser download. The user asked instead for a
  different real source, so this script uses NWPU-RESISC45's "desert"
  class: real Google-Earth optical aerial/satellite photographs, 256x256
  RGB, from Cheng, Han & Lu (2017), "Remote Sensing Image Scene
  Classification: Benchmark and State of the Art", Proc. IEEE 105(10).

  RESISC45's official hosts (OneDrive/Baidu/HuggingFace/Kaggle) are all
  blocked from this sandbox too, so this pulls from a public GitHub mirror
  (leewssam/NPU-RESISC45-Classification) instead. Before writing this
  script we confirmed:
    - the mirror's train/desert has exactly desert_001..desert_550 (550)
      and test/desert has exactly desert_551..desert_700 (150) -- 700
      total, matching RESISC45's well-known fixed 700-images-per-class
      count exactly, which is strong evidence this is the real,
      unmodified dataset rather than some other/altered content.
    - sample images were downloaded and visually inspected: real photos
      of sand dunes with natural ripple patterns, not corrupted, not
      placeholders.

  HONEST CAVEAT (do not lose this when writing docs/README): this data is
  a different sensor/domain than the Sentinel-2 EuroSAT images used for
  the other 6 optical classes -- RESISC45 is Google-Earth aerial/satellite
  imagery at 256x256 covering a wide, uncontrolled ground sample distance,
  not calibrated Sentinel-2 reflectance bands at a fixed ~10m/pixel. It is
  real, correctly-labeled desert imagery, but a dual-modality model trained
  on it should be evaluated on real desert holdout images of the same kind
  it will actually see, and this domain gap should be disclosed, not
  papered over.

This script only downloads real bytes and re-encodes JPEG->PNG (lossless
container change, no resize/crop/recolor) to match this project's existing
data/train_optical|val_optical/<Class>/ naming convention. It invents
nothing.
"""
import concurrent.futures
import io
import os

from PIL import Image

REPO = "leewssam/NPU-RESISC45-Classification"
BRANCH = "master"
BASE = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/NWPU-RESISC12"

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
TRAIN_OUT = os.path.join(PROJECT_ROOT, "data", "train_optical", "Desert")
VAL_OUT = os.path.join(PROJECT_ROOT, "data", "val_optical", "Desert")


def main():
    import urllib.request

    os.makedirs(TRAIN_OUT, exist_ok=True)
    os.makedirs(VAL_OUT, exist_ok=True)

    jobs = []
    for n in range(1, 551):
        jobs.append((
            f"{BASE}/train/desert/desert_{n:03d}.jpg",
            os.path.join(TRAIN_OUT, f"resisc45_Desert_{n:04d}.png"),
        ))
    for n in range(551, 701):
        jobs.append((
            f"{BASE}/test/desert/desert_{n:03d}.jpg",
            os.path.join(VAL_OUT, f"resisc45_Desert_{n:04d}.png"),
        ))

    def fetch_one(job):
        url, out_path = job
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            Image.open(io.BytesIO(raw)).verify()
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            if img.size != (256, 256):
                return (url, out_path, f"UNEXPECTED SIZE {img.size}")
            img.save(out_path, format="PNG")
            return (url, out_path, "ok")
        except Exception as exc:  # noqa: BLE001
            return (url, out_path, f"ERROR: {exc}")

    ok = 0
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for url, out_path, status in ex.map(fetch_one, jobs):
            if status == "ok":
                ok += 1
            else:
                errors.append((url, status))

    print(f"downloaded_ok={ok}/{len(jobs)}")
    if errors:
        print(f"errors={len(errors)}")
        for url, status in errors[:20]:
            print("  ", url, "->", status)
    else:
        print("no errors")


if __name__ == "__main__":
    main()
