"""Build one training folder from CelebA + IMDb, with LFW kept out.

data/combined/faces/
  c_00123/  -> symlinks to CelebA crops (people with >= --celeba-min photos)
  i_Tom_Hanks/  -> IMDb photos re-cropped to the same 136px window (>= --imdb-min photos)

Anyone whose name is in LFW is skipped, so LFW stays a fair test of people the
model has never seen. Both sources end up with identical framing (the centre
136px of an LFW-style 250px frame), so train.py treats them as one dataset.

Usage:  .venv/bin/python scripts/build_combined.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CELEBA, IMDB, LFW = ROOT / "data/celeba/faces", ROOT / "data/imdb/faces", ROOT / "data/lfw/images"
OUT = ROOT / "data/combined/faces"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--celeba-min", type=int, default=10)
    p.add_argument("--imdb-min", type=int, default=5)
    args = p.parse_args()

    shutil.rmtree(OUT, ignore_errors=True)  # rebuild from scratch each time
    OUT.mkdir(parents=True)
    lfw_names = {d.name for d in LFW.iterdir() if d.is_dir()}

    n_c = n_ci = 0
    for d in sorted(CELEBA.iterdir()):
        files = sorted(d.glob("*.jpg"))
        if d.is_dir() and len(files) >= args.celeba_min:
            (OUT / f"c_{d.name}").mkdir()
            for f in files:  # symlink: no extra disk space
                (OUT / f"c_{d.name}" / f.name).symlink_to(f)
            n_c, n_ci = n_c + 1, n_ci + len(files)

    n_i = n_ii = skipped = 0
    for d in sorted(IMDB.iterdir()):
        if not d.is_dir():
            continue
        if d.name in lfw_names:  # keep LFW people unseen
            skipped += 1
            continue
        files = sorted(d.glob("*.jpg"))
        if len(files) < args.imdb_min:
            continue
        (OUT / f"i_{d.name}").mkdir()
        for f in files:  # 250px frame -> centre 136px window, same as the CelebA crops
            Image.open(f).convert("RGB").crop((57, 57, 193, 193)).save(OUT / f"i_{d.name}" / f.name, "JPEG", quality=92)
        n_i, n_ii = n_i + 1, n_ii + len(files)

    print(f"CelebA: {n_c} people, {n_ci} photos | IMDb: {n_i} people, {n_ii} photos ({skipped} skipped: in LFW)")
    print(f"Total: {n_c + n_i} people, {n_ci + n_ii} photos in {OUT}")


if __name__ == "__main__":
    main()
