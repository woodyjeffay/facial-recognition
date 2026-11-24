"""Re-align a class-folder dataset with YuNet landmark alignment (facerec/faces.py).

Input images may be 250px LFW-style frames or 136px training crops (the centre
window of such a frame). Each is placed in a 250px frame, re-aligned so its 5
landmarks match the template, and saved in the same format it came in. File and
folder names are unchanged, so train/val/test splits stay identical. Images where
YuNet finds no face are copied unchanged.

Usage:
    .venv/bin/python scripts/realign.py data/lfw/images      data/lfw_lm/images
    .venv/bin/python scripts/realign.py data/combined/faces  data/combined_lm/faces
"""

from __future__ import annotations

import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

from facerec.data import list_images
from facerec.faces import FRAME, Aligner, load_template

W = 136  # training-crop size
O = (FRAME - W) // 2  # where the crop sits inside the frame
_aligner = None


def work(job: tuple[str, str]) -> int:
    """One image. Returns 1 if re-aligned, 0 if copied unchanged."""
    global _aligner
    if _aligner is None:
        import cv2

        cv2.setNumThreads(1)  # one process per core already
        _aligner = Aligner("landmark")
    src, dst = Path(job[0]), Path(job[1])
    if dst.exists():
        return 1  # done in an earlier run
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("RGB")
    is_crop = img.size == (W, W)
    frame = img
    if is_crop:  # put the crop back where it came from inside a 250px frame
        frame = Image.new("RGB", (FRAME, FRAME))
        frame.paste(img, (O, O))
    new = _aligner.realign_frame(frame)
    if new is frame:  # no landmarks found
        shutil.copyfile(src, dst)
        return 0
    (new.crop((O, O, O + W, O + W)) if is_crop else new).save(dst, "JPEG", quality=92)
    return 1


def main() -> None:
    src_root, dst_root = Path(sys.argv[1]), Path(sys.argv[2])
    load_template()  # create the template once, before the workers start
    jobs = [
        (str(f), str(dst_root / d.name / f.name))
        for d in sorted(p for p in src_root.iterdir() if p.is_dir())
        for f in list_images(d)
    ]
    print(f"{len(jobs)} images in {src_root} -> {dst_root}", flush=True)
    t0, done, aligned = time.perf_counter(), 0, 0
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for r in pool.imap_unordered(work, jobs, chunksize=64):
            done += 1
            aligned += r
            if done % 20000 == 0:
                print(f"  {done}/{len(jobs)} ({(time.perf_counter() - t0) / 60:.0f} min)", flush=True)
    print(f"done: {aligned}/{done} re-aligned, {done - aligned} copied unchanged (no landmarks) "
          f"in {(time.perf_counter() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
