"""Reusable helpers for fetching datasets: download a file, unpack an archive.

    from facerec.download import fetch, safe_extract, fetch_first
    fetch_first([url_a, url_b], Path("data/x.tgz"))   # tries mirrors in order
    safe_extract(Path("data/x.tgz"), Path("data/x"))
"""

from __future__ import annotations

import ssl
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import certifi

# Some sites block requests without a browser-like User-Agent header.
UA = {"User-Agent": "Mozilla/5.0 (facerec-learning-project)"}
# python.org builds of Python on macOS ship without system CA certificates, so
# HTTPS fails with CERTIFICATE_VERIFY_FAILED. certifi provides a trusted bundle.
SSL_CTX = ssl.create_default_context(cafile=certifi.where())


def fetch(url: str, dest: Path, timeout: int = 60) -> None:
    """Download `url` to the file `dest`, printing progress as it goes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as r, open(dest, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)  # file size, if the server says
        done = 0
        while chunk := r.read(1 << 20):  # read 1 MB at a time (1 << 20 = 1,048,576 bytes)
            f.write(chunk)
            done += len(chunk)
            # "\r" returns to the start of the line, so progress updates in place
            msg = f"{done / 1e6:6.1f} / {total / 1e6:.1f} MB" if total else f"{done / 1e6:6.1f} MB"
            print(f"\r  {msg}", end="", flush=True)
    print()  # finish the progress line


def fetch_first(urls: list[str], dest: Path) -> str:
    """Try each mirror until one works. Returns the URL that succeeded."""
    for url in urls:
        try:
            print(f"Downloading {url}")
            fetch(url, dest)
            return url
        except Exception as e:  # noqa: BLE001  (any failure -> try the next mirror)
            print(f"  failed: {e}")
            dest.unlink(missing_ok=True)  # don't leave a half-downloaded file behind
    raise RuntimeError(f"all mirrors failed for {dest.name}")


def safe_extract(archive: Path, dest: Path) -> None:
    """Unpack a .tar/.tgz/.zip into `dest`, refusing paths that escape it.
    A malicious archive could contain "../../something" to overwrite your files."""
    dest.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            root = dest.resolve()
            for member in zf.namelist():
                if not (dest / member).resolve().is_relative_to(root):
                    raise ValueError(f"unsafe path in archive: {member}")
            zf.extractall(dest)
    else:
        with tarfile.open(archive) as tf:
            tf.extractall(dest, filter="data")  # 'data' filter blocks path traversal and odd file types
