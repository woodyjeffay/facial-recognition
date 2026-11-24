"""Download classical paintings from WikiArt (huggan/wikiart on Hugging Face).

Each of the 72 parquet shards (~500 MB) is streamed to a temp file, the paintings
in classical styles are kept (resized so the short side is 160 px) and the shard
is deleted, so only a few hundred MB end up on disk.

    ../.venv/bin/python download.py            # all shards
    ../.venv/bin/python download.py --shards 3 # just the first 3 (quick test)
"""
import argparse
import io
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import requests
from PIL import Image

URL = "https://huggingface.co/datasets/huggan/wikiart/resolve/main/data/train-{:05d}-of-00072.parquet"
STYLES = {4: "Baroque", 22: "Rococo", 17: "Northern_Renaissance", 11: "High_Renaissance",
          13: "Mannerism_Late_Renaissance", 8: "Early_Renaissance"}
REMBRANDT = 20
GENRES_DROP = {0, 3, 4, 9, 1}  # abstract, illustration, landscape, still life, cityscape: we want people
OUT = Path(__file__).parent / "data" / "paintings"
SHORT = 160


def do_shard(i):
    done = OUT / f".shard{i}.done"
    if done.exists():
        return i, 0
    fd, tmp = tempfile.mkstemp(suffix=".parquet", dir=OUT)
    os.close(fd)
    try:
        for attempt in range(4):
            try:
                with requests.get(URL.format(i), stream=True, timeout=120) as r:
                    r.raise_for_status()
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
        t = pq.read_table(tmp)
        kept = 0
        for row, (img, artist, genre, style) in enumerate(zip(*(t.column(c).to_pylist() for c in ("image", "artist", "genre", "style")))):
            if artist != REMBRANDT and (style not in STYLES or genre in GENRES_DROP):
                continue
            try:
                im = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
            except Exception:
                continue
            s = SHORT / min(im.size)
            im = im.resize((max(SHORT, round(im.width * s)), max(SHORT, round(im.height * s))), Image.LANCZOS)
            tag = "rembrandt" if artist == REMBRANDT else STYLES[style].lower()
            im.save(OUT / f"{tag}_{i:02d}_{row:04d}.jpg", quality=92)
            kept += 1
        done.touch()
        return i, kept
    finally:
        os.unlink(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=72)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        for i, kept in ex.map(do_shard, range(a.shards)):
            total = len(list(OUT.glob("*.jpg")))
            print(f"shard {i:2d}: +{kept}  (total {total})", flush=True)


if __name__ == "__main__":
    main()
