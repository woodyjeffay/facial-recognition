"""Face detection + alignment for real-world photos (used by the web app).

The problem
-----------
The model was trained on LFW frames: 250x250 images where the face sits at a
consistent size and position. An uploaded selfie or group photo looks nothing
like that. Feeding it in raw would give garbage embeddings.

The fix
-------
1. Detect the face with OpenCV's Haar cascade. This is a classical, non-deep
   detector that ships with opencv-python: no download, and it never sees
   identities. It's the one component we don't train ourselves.
2. Calibrate from LFW itself: run the same detector on a few hundred LFW frames
   and measure where, and how big, the box usually is inside the 250px frame.
3. For an upload, invert that: given the detected box, cut out the square that
   *would have been* the LFW frame, and resize it to 250x250.

The aligned frame then goes through exactly the same crop and normalisation as
training. Same detector + same calibration = uploads look like training data.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from facerec.data import LFW_IMAGES, ROOT, list_images

CALIBRATION = ROOT / "data" / "face_calibration.json"
FRAME = 250  # LFW frame size
_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


@dataclass
class Calibration:
    """Where the detector's box sits in an LFW frame, as fractions of the frame."""

    rel_size: float  # box width / frame width
    off_x: float  # (box centre x - frame centre x) / frame width
    off_y: float  # (box centre y - frame centre y) / frame width


def detect_faces(img: Image.Image, min_size: int = 40) -> list[tuple[int, int, int, int]]:
    """All face boxes (x, y, w, h) in an image, biggest first."""
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    # No cv2.equalizeHist here: on photos with large plain areas it squashed the
    # face's contrast and cut detection from 60/60 to 45/60 in testing.
    boxes = _CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_size, min_size))
    return sorted((tuple(map(int, b)) for b in boxes), key=lambda b: -b[2] * b[3])


def calibrate(n: int = 400, seed: int = 0, save: bool = True) -> Calibration:
    """Measure the typical detector box in LFW frames (median over n images)."""
    rng = random.Random(seed)
    files = [f for d in LFW_IMAGES.iterdir() if d.is_dir() for f in list_images(d)]
    sizes, dxs, dys = [], [], []
    for f in rng.sample(files, min(n, len(files))):
        boxes = detect_faces(Image.open(f), min_size=60)
        if not boxes:
            continue
        # LFW frames can contain several people; the subject is the one nearest the centre
        x, y, w, h = min(boxes, key=lambda b: abs(b[0] + b[2] / 2 - FRAME / 2) + abs(b[1] + b[3] / 2 - FRAME / 2))
        sizes.append(w / FRAME)
        dxs.append((x + w / 2 - FRAME / 2) / FRAME)
        dys.append((y + h / 2 - FRAME / 2) / FRAME)
    cal = Calibration(float(np.median(sizes)), float(np.median(dxs)), float(np.median(dys)))
    if save:
        CALIBRATION.write_text(json.dumps({**asdict(cal), "n_detected": len(sizes), "n_tried": n}, indent=1))
    return cal


def load_calibration() -> Calibration:
    """Read the saved calibration, computing it the first time (~10 s)."""
    if not CALIBRATION.exists():
        return calibrate()
    d = json.loads(CALIBRATION.read_text())
    return Calibration(d["rel_size"], d["off_x"], d["off_y"])


def open_upload(data: bytes | Path) -> Image.Image:
    """Open an uploaded image the right way up. Phone photos store rotation in
    EXIF metadata instead of rotating the pixels; exif_transpose applies it."""
    from io import BytesIO

    img = Image.open(BytesIO(data) if isinstance(data, bytes) else data)
    return ImageOps.exif_transpose(img).convert("RGB")


def align(img: Image.Image, box: tuple[int, int, int, int], cal: Calibration) -> Image.Image:
    """Cut the LFW-equivalent square around a detected face -> 250x250 frame."""
    x, y, w, h = box
    side = w / cal.rel_size  # how big the LFW frame would be for a face this size
    cx = x + w / 2 - cal.off_x * side  # where that frame's centre would be
    cy = y + h / 2 - cal.off_y * side
    left, top = cx - side / 2, cy - side / 2
    # PIL fills anything outside the photo with black, like LFW's own borders
    crop = img.crop((round(left), round(top), round(left + side), round(top + side)))
    return crop.resize((FRAME, FRAME), Image.BILINEAR)


def find_and_align(img: Image.Image, cal: Calibration | None = None) -> tuple[Image.Image | None, tuple | None, int]:
    """Detect the biggest face and align it.
    Returns (250x250 frame or None, box or None, number of faces found)."""
    boxes = detect_faces(img)
    if not boxes:
        return None, None, 0
    return align(img, boxes[0], cal or load_calibration()), boxes[0], len(boxes)


if __name__ == "__main__":
    c = calibrate()
    print(f"calibration: {c}  (saved to {CALIBRATION})")
