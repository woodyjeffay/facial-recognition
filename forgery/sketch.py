"""Turn a painting into the kind of crude drawing someone makes on the canvas.

We have no (drawing, painting) pairs, so we fake the drawings: wobbly thick
outlines from the painting's edges, sometimes with flat colour blobs filled in,
on a white background. The generator learns to undo this.
"""
import cv2
import numpy as np

rng = np.random.default_rng()


def _wobble(img: np.ndarray, strength: float) -> np.ndarray:
    """Smooth random displacement, like an unsteady hand."""
    h, w = img.shape[:2]
    dx = cv2.resize(rng.normal(0, 1, (5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(rng.normal(0, 1, (5, 5)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + dx * strength, gy + dy * strength, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def crude_drawing(painting: np.ndarray) -> np.ndarray:
    """painting: HxWx3 uint8 RGB -> crude drawing, same shape, uint8 RGB."""
    h, w = painting.shape[:2]
    gray = cv2.cvtColor(painting, cv2.COLOR_RGB2GRAY)
    # Coarse edges only: blur hard first, then Canny with a random threshold.
    gray = cv2.GaussianBlur(gray, (0, 0), rng.uniform(1.5, 3.0))
    lo = rng.uniform(15, 45)
    edges = cv2.Canny(gray, lo, lo * 2.5)
    k = int(rng.integers(1, 4))
    edges = cv2.dilate(edges, np.ones((k, k), np.uint8))
    edges = _wobble(edges, rng.uniform(0.5, 3.0))
    # Drop some strokes: people don't draw every edge.
    keep = cv2.resize((rng.random((6, 6)) > 0.15).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    edges = (edges > 100) & keep.astype(bool)

    if rng.random() < 0.5:
        out = np.full_like(painting, 255)  # plain white canvas
    else:
        # Flat colour blobs: tiny, quantised, blown back up.
        n = int(rng.integers(6, 14))
        small = cv2.resize(painting, (n, n), interpolation=cv2.INTER_AREA)
        blobs = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)  # smooth regions...
        q = int(rng.choice([48, 64, 96]))
        blobs = (blobs // q) * q + q // 2                                  # ...posterised to a few flat colours
        blobs = _wobble(blobs, rng.uniform(2, 6))
        # Brighter and less saturated than the painting, like a quick colouring-in.
        out = np.clip(blobs.astype(np.float32) * rng.uniform(1.0, 1.4) + rng.uniform(0, 50), 0, 255).astype(np.uint8)

    ink = np.array([0, 0, 0], np.uint8) if rng.random() < 0.8 else rng.integers(0, 120, 3).astype(np.uint8)
    out[edges] = ink
    return out
