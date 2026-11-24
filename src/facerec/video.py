"""Find, track and recognise faces in a video.

Pipeline
--------
1. Read frames with OpenCV, sampling about `fps` frames per second (8 is
   plenty for smooth overlays; the browser interpolates between samples).
2. Detect every face in each sampled frame (same detector as photo uploads).
3. Track: link each box to the box it overlaps most in the previous frames
   (IoU = intersection area / union area). A face that disappears for more
   than `max_gap` samples ends its track.
4. Recognise each track by *averaging* the embeddings of all its faces. One
   blurry or side-on frame can't flip the answer, so this is more reliable
   than a single photo.

Nothing here is trained: it reuses the detector, aligner, embedder and gallery.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from PIL import Image

from facerec.faces import Aligner


def iou(a, b) -> float:
    """Overlap of two (x, y, w, h) boxes: 0 = none, 1 = identical."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


@dataclass
class Track:
    id: int
    detections: list = field(default_factory=list)  # [{"t": seconds, "box": [x, y, w, h]}]
    embeddings: list = field(default_factory=list)  # one per detection
    best_face: Image.Image | None = None  # largest aligned face, for the thumbnail
    best_area: int = 0
    last_seen: int = 0  # index of the last sampled frame with this face


def process_video(
    path: Path,
    embedder,
    gallery,
    aligner: Aligner,
    threshold: float | None,
    method: str = "centroid",
    fps: float = 8.0,
    max_seconds: float = 180.0,
    max_width: int = 960,
    max_gap: int = 4,
    min_hits: int = 3,
    progress=None,
) -> dict:
    """Analyse a video file. Returns JSON-ready dict with the frame size and all tracks.

    progress: optional function called as progress(seconds_done, seconds_total)
    every few samples, e.g. to show a progress bar. It may raise to cancel.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("could not read this video format")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    total = min(max_seconds, n_frames / src_fps) if n_frames > 0 else max_seconds
    step = max(1, round(src_fps / fps))  # analyse every `step`-th frame
    tracks: list[Track] = []
    active: list[Track] = []
    frame_i = sample_i = 0
    size = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_i / src_fps
        if t > max_seconds:
            break
        frame_i += 1
        if (frame_i - 1) % step:
            continue  # skip frames between samples

        # ---- downscale big frames: detection is much faster, boxes are relative anyway
        h, w = frame.shape[:2]
        if w > max_width:
            frame = cv2.resize(frame, (max_width, round(h * max_width / w)))
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        size = img.size

        # ---- detect + embed every face in this frame (one batch)
        found = aligner.faces(img)  # [(box, aligned frame)], box or landmark alignment to match the model
        boxes = [b for b, _ in found]
        if boxes:
            aligned = [f for _, f in found]
            embs = embedder.embed_aligned(aligned)
        # ---- match to active tracks, best overlaps first
        pairs = sorted(
            ((iou(tr.detections[-1]["box"], b), ti, bi) for ti, tr in enumerate(active) for bi, b in enumerate(boxes)),
            reverse=True,
        )
        used_t, used_b = set(), set()
        assignment = {}
        for score, ti, bi in pairs:
            if score < 0.25 or ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            assignment[bi] = active[ti]
        for bi, box in enumerate(boxes):
            tr = assignment.get(bi)
            if tr is None:  # a new face: start a track
                tr = Track(id=len(tracks) + 1)
                tracks.append(tr)
                active.append(tr)
            tr.detections.append({"t": round(t, 3), "box": list(box)})
            tr.embeddings.append(embs[bi])
            tr.last_seen = sample_i
            if box[2] * box[3] > tr.best_area:
                tr.best_area, tr.best_face = box[2] * box[3], aligned[bi]
        active = [tr for tr in active if sample_i - tr.last_seen <= max_gap]  # forget lost faces
        sample_i += 1
        if progress and sample_i % 4 == 0:
            progress(t, total)
    cap.release()

    # ---- recognise each track from its averaged embedding
    out = []
    for tr in tracks:
        if len(tr.detections) < min_hits:  # a face seen in only 1-2 frames is usually a false detection
            continue
        q = F.normalize(torch.stack(tr.embeddings).mean(0), dim=0)
        matches = gallery.identify(q, embedder.tag, k=3, method=method)
        best = matches[0] if matches else None
        accepted = best is not None and (threshold is None or best["score"] >= threshold)
        out.append(
            {
                "id": len(out) + 1,
                "name": best["name"] if accepted else None,
                "accepted": accepted,
                "score": best["score"] if best else None,
                "matches": matches,
                "thumb": _thumb(tr.best_face, embedder.geom),
                "detections": tr.detections,
            }
        )
    return {
        "frame_size": size,
        "sample_fps": src_fps / step,
        "duration": frame_i / src_fps,
        "threshold": threshold,
        "tracks": out,
    }


class LiveTracker:
    """Online tracking for a webcam or a playing video: one frame at a time.

    Same idea as process_video, but results come back immediately for each
    frame. A face needs `min_hits` sightings before it gets a name, and its name
    comes from the average of its last `window` embeddings, so it becomes more
    certain as the person stays in view.
    """

    def __init__(self, embedder, gallery, aligner, threshold, method="centroid",
                 max_gap_s: float = 1.5, min_hits: int = 3, window: int = 30):
        self.embedder, self.gallery, self.aligner = embedder, gallery, aligner
        self.threshold, self.method = threshold, method
        self.max_gap_s, self.min_hits, self.window = max_gap_s, min_hits, window
        self.reset()

    def reset(self) -> None:
        self.tracks: list[dict] = []
        self.next_id = 1

    def update(self, img: Image.Image, t: float) -> list[dict]:
        """Process one frame taken at time t (seconds). Returns the faces in it."""
        # a jump back in time (looping video, seeking) means old tracks are meaningless
        if self.tracks and t < max(tr["last_t"] for tr in self.tracks) - 0.5:
            self.reset()
        self.tracks = [tr for tr in self.tracks if t - tr["last_t"] <= self.max_gap_s]  # forget lost faces

        found = self.aligner.faces(img, limit=10)
        if not found:
            return []
        boxes = [b for b, _ in found]
        embs = self.embedder.embed_aligned([f for _, f in found])

        # greedy matching: highest box overlap first
        pairs = sorted(((iou(tr["box"], b), ti, bi) for ti, tr in enumerate(self.tracks) for bi, b in enumerate(boxes)), reverse=True)
        assigned, used = {}, set()
        for score, ti, bi in pairs:
            if score >= 0.2 and ti not in used and bi not in assigned:
                assigned[bi] = self.tracks[ti]
                used.add(ti)

        out = []
        for bi, box in enumerate(boxes):
            tr = assigned.get(bi)
            if tr is None:  # new face
                tr = {"id": self.next_id, "embs": [], "hits": 0, "first_t": t}
                self.next_id += 1
                self.tracks.append(tr)
            tr.update(box=box, last_t=t, hits=tr["hits"] + 1)
            tr["embs"] = (tr["embs"] + [embs[bi]])[-self.window :]
            face = {"id": tr["id"], "box": list(box), "hits": tr["hits"], "name": None, "accepted": False, "score": None, "closest": None}
            if tr["hits"] >= self.min_hits:  # enough evidence to name them
                q = F.normalize(torch.stack(tr["embs"]).mean(0), dim=0)
                m = self.gallery.identify(q, self.embedder.tag, k=1, method=self.method)
                if m:
                    ok = self.threshold is None or m[0]["score"] >= self.threshold
                    face.update(name=m[0]["name"] if ok else None, accepted=ok, score=m[0]["score"], closest=m[0]["name"])
            out.append(face)
        return out


def _thumb(frame: Image.Image | None, geom) -> str | None:
    """Model's view of the face (centre crop) as a small data URL."""
    if frame is None:
        return None
    o = (geom.load_size - geom.crop) // 2
    view = frame.resize((geom.load_size, geom.load_size)).crop((o, o, o + geom.crop, o + geom.crop)).resize((96, 96))
    buf = io.BytesIO()
    view.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
