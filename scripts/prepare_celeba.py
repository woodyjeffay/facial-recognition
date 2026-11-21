"""Download CelebA and turn it into aligned face crops, one file at a time.

Source: Hugging Face mirror flwrlabs/celeba (images + identity labels). 25
parquet files, 11.7 GB in total. Licence: non-commercial research only, and no
redistribution.

For each downloaded file:
  1. read each image + its celebrity id
  2. detect the face and align it exactly like the web app aligns uploads
     (LFW-calibrated, see facerec/faces.py)
  3. save the centre 136px window as data/celeba/faces/<id>/<file>.jpg.
     This is the same framing as LFW's cached window, so train.py can use it
     with --load-size 136 --window 136.
  4. delete the downloaded file (disk peak ~2 GB)

Safe to stop and restart: finished files are listed in data/celeba/done.txt.

Usage:
    .venv/bin/python scripts/prepare_celeba.py                # everything
    .venv/bin/python scripts/prepare_celeba.py --max-files 1  # quick test
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import time
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from facerec.download import SSL_CTX, UA, fetch
from facerec.faces import find_and_align, load_calibration

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "celeba"
FACES = OUT / "faces"
DONE = OUT / "done.txt"
CONFIG = "img_align%2Bidentity%2Battr"  # the "img_align+identity+attr" folder, URL-encoded
API = f"https://huggingface.co/api/datasets/flwrlabs/celeba/tree/main/{CONFIG}"
BASE = "https://huggingface.co/datasets/flwrlabs/celeba/resolve/main/"
MIN_FREE_GB = 2.0  # stop rather than fill the disk

_cal = None  # per-worker calibration, loaded once


def work(job: tuple[bytes, int, str]) -> int:
    """Runs in a worker process: one image -> aligned crop on disk. Returns 1 if saved."""
    global _cal
    if _cal is None:
        import cv2

        cv2.setNumThreads(1)  # we already run one process per core
        _cal = load_calibration()
    data, cid, name = job
    frame, _, _ = find_and_align(Image.open(io.BytesIO(data)).convert("RGB"), _cal)
    if frame is None:
        return 0  # no face found: skip this image
    folder = FACES / f"{cid:05d}"
    folder.mkdir(parents=True, exist_ok=True)
    frame.crop((57, 57, 193, 193)).save(folder / name, "JPEG", quality=92)  # centre 136px of the 250px frame
    return 1


def jobs(path: Path, tag: str):
    """Yield (image bytes, celeb id, output filename) from one parquet file, 500 rows at a time."""
    i = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=500, columns=["image", "celeb_id"]):
        for img, cid in zip(batch.column("image").to_pylist(), batch.column("celeb_id").to_pylist()):
            yield img["bytes"], int(cid), f"{tag}_{i:06d}.jpg"
            i += 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max-files", type=int, default=None, help="stop after this many downloads (for testing)")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    load_calibration()  # make sure the calibration file exists before workers start
    done = set(DONE.read_text().split()) if DONE.exists() else set()

    # list the parquet files in the dataset
    req = urllib.request.Request(API, headers=UA)
    with urllib.request.urlopen(req, timeout=60, context=SSL_CTX) as r:
        files = sorted(f["path"] for f in json.load(r) if f["path"].endswith(".parquet"))
    todo = [f for f in files if f not in done][: args.max_files]
    print(f"{len(files)} files in dataset, {len(done)} already done, processing {len(todo)}")

    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        for n, rel in enumerate(todo, 1):
            free = shutil.disk_usage(OUT).free / 1e9
            if free < MIN_FREE_GB:
                print(f"only {free:.1f} GB free; stopping. Free some space and rerun to continue.")
                break
            tmp = OUT / "_download.parquet"
            for attempt in range(1, 6):  # the server sometimes stalls: retry up to 5 times
                try:
                    fetch(BASE + rel, tmp, timeout=300)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"\n  download failed ({e}); retry {attempt}/5 in 10s")
                    tmp.unlink(missing_ok=True)
                    time.sleep(10)
            else:
                print("giving up for now; rerun the script to continue where it stopped")
                break
            tag = Path(rel).stem.replace("-of-", "_")  # e.g. train-00003_00019
            t = time.perf_counter()
            results = list(pool.imap_unordered(work, jobs(tmp, tag), chunksize=32))
            tmp.unlink()  # free the disk straight away
            with DONE.open("a") as f:
                f.write(rel + "\n")
            print(
                f"[{n}/{len(todo)}] {rel.split('/')[-1]}: {sum(results)}/{len(results)} faces saved "
                f"({len(results) - sum(results)} no face) in {time.perf_counter() - t:.0f}s",
                flush=True,
            )

    people = [d for d in FACES.iterdir() if d.is_dir()] if FACES.exists() else []
    n_img = sum(len(list(d.glob("*.jpg"))) for d in people)
    print(f"Total: {n_img} faces of {len(people)} people in {FACES} ({(time.perf_counter() - t0) / 60:.0f} min)")


if __name__ == "__main__":  # required: worker processes re-import this file
    main()
