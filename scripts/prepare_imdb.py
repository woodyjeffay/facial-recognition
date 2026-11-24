"""Add IMDB-WIKI to the gallery: named people with photos up to ~2015.

    --part imdb   ~20k actors from IMDb (the default)
    --part wiki   ~20k+ people from Wikipedia, mostly 1-3 photos each

Source: https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/ (Rothe et al., 2015).
Licence: academic research only. Copyright stays with the original owners.

Steps
-----
1. meta    Download imdb_meta.tar (23 MB): name, photo year and face scores for
           460k photos. Keep single-face photos with a confident detection, up
           to --cap per person, newest first.
2. stream  Stream imdb_crop.tar (7.0 GB) *without saving it*. As each chosen
           photo arrives: detect, align to the LFW-style 250px frame (same as
           the web app), save to data/imdb/faces/<Name>/<year>_<n>.jpg.
           Folder names match LFW's (spaces -> _), so people in both merge.
3. clean   IMDb photos are sometimes of the wrong person (co-stars, posters).
           Embed each person's photos with the trained model, and delete any
           photo that doesn't resemble the rest of that person's photos.

The WIKI part is small (wiki_crop.tar, 0.8 GB) and its metadata is inside the
archive, so it is downloaded to disk, read locally, then deleted.

Usage:
    .venv/bin/python scripts/prepare_imdb.py --meta-only   # step 1 + counts
    .venv/bin/python scripts/prepare_imdb.py               # steps 1-3
    .venv/bin/python scripts/prepare_imdb.py --clean-only  # step 3 again
    .venv/bin/python scripts/prepare_imdb.py --part wiki   # Wikipedia part -> data/wiki/faces

Re-running skips photos already saved. The stream itself restarts from the
beginning, because a tar stream can't be resumed partway.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import tarfile
import time
import urllib.request
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.io
from PIL import Image

from facerec.download import SSL_CTX, UA, fetch, safe_extract
from facerec.faces import find_and_align, load_calibration

ROOT = Path(__file__).resolve().parents[1]
PART = "imdb"  # set from --part in main(): "imdb" or "wiki"
OUT = ROOT / "data" / "imdb"
FACES = OUT / "faces"
BASE = "https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/static/"


def folder_name(name: str) -> str:
    """'Tom Hanks' -> 'Tom_Hanks' (LFW style). Removes anything unsafe for a folder name."""
    return re.sub(r"[^\w.\-']+", "_", name.strip()).strip("_.")[:80]


def load_meta(cap: int, min_score: float) -> dict[str, tuple[str, str]]:
    """Choose photos. Returns {tar path: (person folder, output filename)}."""
    mat = OUT / f"{PART}.mat"
    if not mat.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        if PART == "imdb":
            tar = OUT / "imdb_meta.tar"
            fetch(BASE + "imdb_meta.tar", tar)
            safe_extract(tar, OUT / "_meta")
            next((OUT / "_meta").rglob("imdb.mat")).rename(mat)
            tar.unlink()
        else:  # wiki: the metadata file is inside the photo archive
            with tarfile.open(wiki_tar()) as tf:
                mat.write_bytes(tf.extractfile("wiki_crop/wiki.mat").read())
    m = scipy.io.loadmat(mat)[PART][0, 0]
    paths = [p[0] for p in m["full_path"][0]]
    names = [n[0] if len(n) else "" for n in m["name"][0]]
    score, second, year = m["face_score"][0], m["second_face_score"][0], m["photo_taken"][0]

    by_person = defaultdict(list)
    for p, n, s, s2, y in zip(paths, names, score, second, year):
        # face_score = detector confidence (-inf = no face found);
        # second_face_score not NaN = another face in the photo, so it's ambiguous who is meant
        if n and np.isfinite(s) and s >= min_score and np.isnan(s2):
            by_person[n].append((int(y), float(s), p))
    keep = {}
    for n, items in by_person.items():
        folder = folder_name(n)
        if not folder:
            continue
        items.sort(reverse=True)  # newest first, then most confident face
        for i, (y, _, p) in enumerate(items[:cap]):
            keep[f"{PART}_crop/{p}"] = (folder, f"{y}_{i:02d}.jpg")
    print(f"metadata: {len(paths)} photos, {len(by_person)} people with usable photos -> keeping {len(keep)} photos (cap {cap})")
    return keep


_cal = None


def work(job: tuple[bytes, str, str]) -> int:
    """Worker process: one photo -> aligned 250px frame on disk. 1 if saved."""
    global _cal
    if _cal is None:
        import cv2

        cv2.setNumThreads(1)
        _cal = load_calibration()
    data, faces, folder, fname = job
    try:
        frame, _, _ = find_and_align(Image.open(io.BytesIO(data)).convert("RGB"), _cal)
    except Exception:  # noqa: BLE001  (corrupt image)
        return 0
    if frame is None:
        return 0
    (faces / folder).mkdir(parents=True, exist_ok=True)
    frame.save(faces / folder / fname, "JPEG", quality=88)
    return 1


def stream(keep: dict, workers: int) -> None:
    """Read the 7 GB tar straight from the network; process chosen photos as they pass."""
    todo = {k: v for k, v in keep.items() if not (FACES / v[0] / v[1]).exists()}
    pos_file = OUT / "stream_offset.txt"  # byte position reached, so a rerun can resume
    start = int(pos_file.read_text()) if pos_file.exists() else 0
    print(f"streaming imdb_crop.tar (7.0 GB, not saved to disk) from {start / 1e9:.1f} GB; {len(todo)} photos still to process")
    t0 = time.perf_counter()

    def jobs():
        pos, members, failures = start, 0, 0
        while True:
            try:
                # Range header: ask the server to start at byte `pos`. pos is always the start
                # of a tar header, so tarfile can parse from there as if it were a new archive.
                req = urllib.request.Request(BASE + "imdb_crop.tar", headers={**UA, "Range": f"bytes={pos}-"})
                with urllib.request.urlopen(req, timeout=120, context=SSL_CTX) as r, tarfile.open(fileobj=r, mode="r|") as tf:
                    base = pos
                    for member in tf:  # sequential: "r|" mode reads the stream once, front to back
                        if member.isfile() and member.name in todo:
                            folder, fname = todo[member.name]
                            yield tf.extractfile(member).read(), FACES, folder, fname
                        # next header = this member's data start + its size rounded up to 512-byte blocks
                        pos = base + member.offset_data + -(-member.size // 512) * 512
                        members += 1
                        if members % 5000 == 0:
                            pos_file.write_text(str(pos))
                        if members % 25000 == 0:
                            print(f"  {pos / 1e9:4.1f}/7.0 GB streamed, {(time.perf_counter() - t0) / 60:.0f} min", flush=True)
                pos_file.write_text(str(pos))
                return  # reached the end of the archive
            except (OSError, tarfile.TarError) as e:  # timeouts, dropped connections, truncated reads
                failures += 1
                if failures > 30:
                    pos_file.write_text(str(pos))
                    print(f"too many network failures; rerun the script to resume from {pos / 1e9:.2f} GB")
                    return
                print(f"  connection problem at {pos / 1e9:.2f} GB ({type(e).__name__}); resuming in 15s", flush=True)
                time.sleep(15)

    with Pool(workers) as pool:
        saved = sum(pool.imap_unordered(work, jobs(), chunksize=16))
    print(f"stream done: {saved} faces saved in {(time.perf_counter() - t0) / 60:.0f} min")


def wiki_tar() -> Path:
    """Download wiki_crop.tar (0.8 GB) once; it is deleted after processing."""
    tar = OUT / "wiki_crop.tar"
    if not tar.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        fetch(BASE + "wiki_crop.tar", tar)
    return tar


def from_local_tar(keep: dict, workers: int) -> None:
    """WIKI: process the chosen photos from the downloaded archive."""
    todo = {k: v for k, v in keep.items() if not (FACES / v[0] / v[1]).exists()}
    print(f"reading {wiki_tar().name}; {len(todo)} photos to process")
    t0 = time.perf_counter()

    def jobs():
        with tarfile.open(wiki_tar()) as tf:
            for member in tf:
                if member.isfile() and member.name in todo:
                    folder, fname = todo[member.name]
                    yield tf.extractfile(member).read(), FACES, folder, fname

    with Pool(workers) as pool:
        saved = sum(pool.imap_unordered(work, jobs(), chunksize=16))
    print(f"done: {saved} faces saved in {(time.perf_counter() - t0) / 60:.0f} min")
    wiki_tar().unlink()  # don't keep the archive


def clean(ckpt: Path, min_sim: float) -> None:
    """Delete photos that don't look like the rest of that person's photos."""
    import torch

    from facerec.engine import pick_device
    from facerec.gallery import Embedder

    emb = Embedder(ckpt, pick_device())
    removed = checked = 0
    folders = sorted(d for d in FACES.iterdir() if d.is_dir())
    for k, d in enumerate(folders):
        files = sorted(d.glob("*.jpg"))
        if len(files) < 3:  # can't tell who is "right" with fewer than 3 photos
            continue
        E = emb.embed_paths(files)
        checked += len(files)
        total = E.sum(0)
        for f, e in zip(files, E):
            others = torch.nn.functional.normalize(total - e, dim=0)  # centroid of the *other* photos
            if (e @ others).item() < min_sim:
                f.unlink()
                removed += 1
        if k % 2000 == 0:
            print(f"  cleaned {k}/{len(folders)} people, removed {removed}", flush=True)
    for d in folders:  # drop people left with no photos
        if d.exists() and not any(d.iterdir()):
            d.rmdir()
    print(f"clean done: checked {checked} photos, removed {removed} that didn't match their person (sim < {min_sim})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=["imdb", "wiki"], default="imdb", help="which half of IMDB-WIKI")
    p.add_argument("--cap", type=int, default=10, help="max photos per person (newest first)")
    p.add_argument("--min-score", type=float, default=2.0, help="min face-detector confidence in the metadata")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--ckpt", type=Path, default=ROOT / "runs" / "lm_arcface" / "best.pt", help="model used for cleaning")
    p.add_argument("--min-sim", type=float, default=0.3, help="cleaning: drop photos less similar than this")
    p.add_argument("--meta-only", action="store_true")
    p.add_argument("--clean-only", action="store_true")
    args = p.parse_args()
    global PART, OUT, FACES
    PART, OUT = args.part, ROOT / "data" / args.part
    FACES = OUT / "faces"

    load_calibration()  # create calibration before workers start
    if not args.clean_only:
        keep = load_meta(args.cap, args.min_score)
        if args.meta_only:
            return
        if PART == "imdb":
            stream(keep, args.workers)
        else:
            from_local_tar(keep, args.workers)
    clean(args.ckpt, args.min_sim)
    people = [d for d in FACES.iterdir() if d.is_dir()]
    print(f"Total: {sum(len(list(d.glob('*.jpg'))) for d in people)} faces of {len(people)} people in {FACES}")


if __name__ == "__main__":
    main()
