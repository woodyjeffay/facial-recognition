"""Download and extract LFW (Labeled Faces in the Wild) into data/lfw/.

Result:
    data/lfw/images/<Person_Name>/<Person_Name>_0001.jpg ...   (one folder per person)
    data/lfw/pairs.txt                                         (verification benchmark)

We prefer the "deep-funneled" variant (faces aligned by a learned model). The
official UMass server has been offline since at least 2026, so in practice we
get the "funneled" variant from the figshare mirror that scikit-learn uses.

To fetch a different dataset, copy this script and change SOURCES. The
download/extract helpers live in facerec/download.py.

Usage:  .venv/bin/python scripts/download_lfw.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from facerec.download import fetch, fetch_first, safe_extract

ROOT = Path(__file__).resolve().parents[1]  # project root (scripts/ -> up 1)
DATA = ROOT / "data"
OUT = DATA / "lfw"

# (variant name, url), tried in order until one works
SOURCES = [
    ("lfw-deepfunneled", "http://vis-www.cs.umass.edu/lfw/lfw-deepfunneled.tgz"),
    ("lfw_funneled", "https://ndownloader.figshare.com/files/5976015"),
]
# mirrors for the standard same/different-person pairs list (used in milestone 4)
PAIRS = [
    "http://vis-www.cs.umass.edu/lfw/pairs.txt",
    "https://ndownloader.figshare.com/files/5976006",
]


def download_images() -> bool:
    """Download + unpack the image archive into OUT/images. Returns True on success."""
    for name, url in SOURCES:
        tgz = DATA / f"{name}.tgz"
        print(f"Trying {name}")
        try:
            fetch(url, tgz)
            tmp = DATA / "_extract"  # unpack somewhere temporary first
            shutil.rmtree(tmp, ignore_errors=True)
            safe_extract(tgz, tmp)
            (inner,) = [p for p in tmp.iterdir() if p.is_dir()]  # the archive holds one top folder
            OUT.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(OUT / "images", ignore_errors=True)
            inner.rename(OUT / "images")  # move it into its final place
            shutil.rmtree(tmp)
            (OUT / "VARIANT").write_text(name + "\n")  # remember which variant we got
            tgz.unlink()  # delete the archive to save disk
            return True
        except Exception as e:  # noqa: BLE001  (any failure -> try the next source)
            print(f"  failed: {e}")
            tgz.unlink(missing_ok=True)
    return False


def main() -> int:
    DATA.mkdir(exist_ok=True)

    # ---- images (skip if already downloaded)
    if (OUT / "images").is_dir() and any((OUT / "images").iterdir()):
        print(f"LFW already present at {OUT / 'images'}")
    elif not download_images():
        print("All sources failed.")
        return 1  # non-zero exit code = failure

    # ---- pairs.txt (skip if present)
    pairs = OUT / "pairs.txt"
    if not pairs.exists():
        try:
            fetch_first(PAIRS, pairs)
        except RuntimeError as e:
            print(e)

    # ---- summary
    n_people = sum(1 for p in (OUT / "images").iterdir() if p.is_dir())
    n_imgs = sum(1 for _ in (OUT / "images").rglob("*.jpg"))
    print(f"Done: {n_imgs} images of {n_people} people in {OUT / 'images'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
