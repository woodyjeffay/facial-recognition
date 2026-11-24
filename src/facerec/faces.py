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


# =========================================================================== landmark alignment
#
# Haar only gives a box, so the eyes land in a slightly different spot in every
# crop. YuNet (a tiny pretrained detector from OpenCV's model zoo; it finds faces,
# it never learns identities) also gives 5 landmarks: right eye, left eye, nose
# tip, right and left mouth corner. We rotate + scale + shift each face so those
# 5 points land on a fixed TEMPLATE. Every face then has its eyes in the same
# place, so the model can spend its capacity on identity instead of pose.
#
# The template is measured on LFW itself (median landmark positions in the 250px
# frame), so aligned frames keep the same overall framing as before.

YUNET = ROOT / "data" / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
TEMPLATE_FILE = ROOT / "data" / "landmark_template.json"
_yunet = None
_yunet_lock = __import__("threading").Lock()  # one detector object, shared safely between server threads


def _detector():
    global _yunet
    if _yunet is None:
        if not YUNET.exists():
            from facerec.download import fetch

            fetch(YUNET_URL, YUNET)
        _yunet = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), score_threshold=0.7, nms_threshold=0.3, top_k=50)
    return _yunet


def detect_landmarks(img: Image.Image, min_size: int = 24) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """All faces as (box (x, y, w, h), landmarks [5, 2]), biggest first."""
    bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    with _yunet_lock:
        det = _detector()
        det.setInputSize((w, h))
        _, faces = det.detect(bgr)
    out = []
    for f in faces if faces is not None else []:
        x, y, bw, bh = (int(round(v)) for v in f[:4])
        if bw >= min_size and bh >= min_size:
            out.append(((x, y, bw, bh), f[4:14].reshape(5, 2).astype(np.float32)))
    return sorted(out, key=lambda o: -o[0][2] * o[0][3])


def calibrate_template(n: int = 800, seed: int = 0) -> np.ndarray:
    """Median landmark positions on LFW frames, made left/right symmetric. Saved to disk."""
    rng = random.Random(seed)
    files = [f for d in LFW_IMAGES.iterdir() if d.is_dir() for f in list_images(d)]
    pts = []
    for f in rng.sample(files, min(n, len(files))):
        faces = detect_landmarks(Image.open(f))
        if faces:  # the subject is the face nearest the centre of the frame
            box, lm = min(faces, key=lambda o: abs(o[0][0] + o[0][2] / 2 - FRAME / 2) + abs(o[0][1] + o[0][3] / 2 - FRAME / 2))
            pts.append(lm)
    t = np.median(np.stack(pts), axis=0)
    # symmetrise around the frame's vertical centre line: eyes level, mouth corners level, nose centred
    for a, b in ((0, 1), (3, 4)):
        dx = (abs(t[a, 0] - FRAME / 2) + abs(t[b, 0] - FRAME / 2)) / 2
        y = (t[a, 1] + t[b, 1]) / 2
        t[a], t[b] = (FRAME / 2 - dx, y), (FRAME / 2 + dx, y)
    t[2, 0] = FRAME / 2
    TEMPLATE_FILE.write_text(json.dumps({"points": t.round(2).tolist(), "n_detected": len(pts), "n_tried": n}, indent=1))
    return t


def load_template() -> np.ndarray:
    if not TEMPLATE_FILE.exists():
        return calibrate_template()
    return np.array(json.loads(TEMPLATE_FILE.read_text())["points"], dtype=np.float32)


def align_landmarks(img: Image.Image, lm: np.ndarray, template: np.ndarray) -> Image.Image:
    """Similarity transform (rotation + uniform scale + shift) that best maps the
    5 landmarks onto the template -> 250x250 frame.

    Areas outside the source image are filled by repeating its edge pixels rather
    than black. Training crops are small, so black corners would appear often in
    training but rarely at test time, and the model could learn them as a cue."""
    M, _ = cv2.estimateAffinePartial2D(lm, template, method=cv2.LMEDS)
    if M is None:  # degenerate landmarks: fall back to a plain least-squares fit
        M, _ = cv2.estimateAffinePartial2D(lm, template)
    out = cv2.warpAffine(np.array(img.convert("RGB")), M, (FRAME, FRAME), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(out)


class Aligner:
    """One interface for both alignment methods, chosen to match the model.

    method="box":      Haar box + LFW calibration (what models up to combined_arcface used)
    method="landmark": YuNet 5-point landmarks + template (falls back to box if YuNet finds nothing)
    """

    def __init__(self, method: str = "box"):
        self.method = method
        self.cal = load_calibration()
        self.template = load_template() if method == "landmark" else None

    def faces(self, img: Image.Image, limit: int = 20) -> list[tuple[tuple[int, int, int, int], Image.Image]]:
        """All faces as (box, aligned 250px frame), biggest first."""
        if self.method == "landmark":
            found = detect_landmarks(img)[:limit]
            if found:
                return [(box, align_landmarks(img, lm, self.template)) for box, lm in found]
        return [(b, align(img, b, self.cal)) for b in detect_faces(img)[:limit]]

    def first(self, img: Image.Image):
        """(frame, box, number of faces) for the biggest face, or (None, None, 0)."""
        found = self.faces(img)
        return (found[0][1], found[0][0], len(found)) if found else (None, None, 0)

    def realign_frame(self, frame: Image.Image) -> Image.Image:
        """Re-align an existing 250px frame (LFW image, enrolled face, gallery photo).
        Box method: unchanged. Landmark method: the face nearest the centre is re-aligned."""
        if self.method != "landmark":
            return frame
        found = detect_landmarks(frame)
        if not found:
            return frame  # no landmarks: keep the box-aligned version
        c = FRAME / 2
        _, lm = min(found, key=lambda o: abs(o[0][0] + o[0][2] / 2 - c) + abs(o[0][1] + o[0][3] / 2 - c))
        return align_landmarks(frame, lm, self.template)


if __name__ == "__main__":
    c = calibrate()
    print(f"calibration: {c}  (saved to {CALIBRATION})")
    t = calibrate_template()
    print(f"landmark template (eyes, nose, mouth corners in the 250px frame):\n{t.round(1)}")
