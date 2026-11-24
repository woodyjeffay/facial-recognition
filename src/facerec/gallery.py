"""The gallery: a database of known faces, searched by embedding similarity.

How identification works with embeddings
----------------------------------------
1. Every known face image is turned into an embedding (a 128-d unit vector)
   by the trained model.
2. A new photo is embedded the same way.
3. We compare it to the gallery with cosine similarity (a dot product, since the
   vectors have length 1): 1.0 = same direction, 0 = unrelated.
4. The most similar identity wins, if its score clears a threshold. Otherwise
   the answer is "unknown".

Adding a new person is just step 1 for their photos. No retraining needed.

Storage (SQLite, data/gallery.db, git-ignored: embeddings are biometric data)
-----------------------------------------------------------------------------
people      one row per identity (source = "dataset" for LFW, "user" for enrolled)
faces       one row per face image (path to an aligned 250x250 face frame)
embeddings  one row per (face, model). Tagged by model, so when you train a
            better model the gallery just re-embeds the stored faces.
"""

from __future__ import annotations

import hashlib
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from facerec.data import ROOT, ImageGeometry, eval_transform, list_images, load_window
from facerec.engine import embed_flip, load_model
from facerec.faces import Aligner

DB_PATH = ROOT / "data" / "gallery.db"
ENROLLED = ROOT / "data" / "enrolled"  # where user-uploaded face crops are kept


# --------------------------------------------------------------------------- ranking (pure function)


def rank_identities(
    q: torch.Tensor, E: torch.Tensor, ids: torch.Tensor, k: int = 5, method: str = "centroid"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score each query against each identity in the gallery.

    q:   [M, D] query embeddings (unit length)
    E:   [N, D] gallery embeddings (unit length)
    ids: [N]    identity of each gallery embedding (any integers)
    method:
      "centroid": average each identity's embeddings into one vector and compare
                  to that. Robust: one odd photo can't dominate.
      "nn":       nearest neighbour; an identity's score is its single most
                  similar photo. Good when someone's photos vary a lot (glasses / none).
    Returns (top identity ids [M, k], their scores [M, k]), best first.
    """
    uniq, inv = torch.unique(ids, return_inverse=True)  # map ids -> 0..P-1
    P = len(uniq)
    if method == "centroid":
        C = torch.zeros(P, E.shape[1]).index_add_(0, inv, E)  # sum per identity
        S = q @ F.normalize(C, dim=1).T  # [M, P] cosine to each centroid
    elif method == "nn":
        sims = q @ E.T  # [M, N] cosine to every gallery photo
        S = torch.full((len(q), P), -2.0).scatter_reduce(1, inv.expand(len(q), -1), sims, reduce="amax")
    else:
        raise ValueError(method)
    top = S.topk(min(k, P), dim=1)
    return uniq[top.indices], top.values


# --------------------------------------------------------------------------- embedder


def frame_geometry(g: ImageGeometry) -> ImageGeometry:
    """Geometry for 250px LFW-style face frames (LFW images, enrolled faces, aligned uploads).

    A model trained on CelebA stored its geometry as load_size=136, because its
    training files were already 136px windows. The *framing* is identical to
    LFW's (the centre 136px of a 250px frame), so for 250px frames we keep the
    window/crop/output sizes and set load_size back to 250."""
    return ImageGeometry(load_size=250, window=g.window, crop=g.crop, out_size=g.out_size)


def trained_on_lfw(ckpt: dict) -> bool:
    """True if this checkpoint's training data was LFW (so LFW people aren't 'unseen')."""
    root = ckpt.get("args", {}).get("data_root")
    return root is None or Path(root).resolve() == (ROOT / "data" / "lfw" / "images").resolve()


class Embedder:
    """Wraps a trained checkpoint: images -> unit embeddings, with the exact
    preprocessing used in training (same crop, same normalisation)."""

    def __init__(self, ckpt_path: Path, device: torch.device | str = "cpu"):
        self.ckpt_path = Path(ckpt_path)
        self.device = device
        self.model, self.ckpt = load_model(self.ckpt_path, device)
        self.geom = frame_geometry(ImageGeometry(**self.ckpt.get("geom", {})))
        self.transform = eval_transform(self.ckpt["mean"], self.ckpt["std"], self.geom)
        # Short fingerprint of the weights file. Embeddings from different models
        # aren't comparable, so the gallery stores them per tag.
        h = hashlib.sha1(self.ckpt_path.read_bytes()).hexdigest()[:10]
        # How faces must be aligned for this model: "box" (Haar) or "landmark" (YuNet).
        # Older checkpoints don't record it, and they were all trained on box alignment.
        self.align = self.ckpt.get("args", {}).get("align", "box")
        self.aligner = Aligner(self.align)
        # "+flip": embeddings averaged with the mirror image. A different tag means the
        # gallery re-embeds every face once, so flipped and unflipped embeddings never mix.
        self.tag = f"{self.ckpt.get('model_name', 'model')}:{h}+flip"

    @torch.no_grad()
    def embed_frames(self, frames: list[np.ndarray], batch: int = 128) -> torch.Tensor:
        """frames: [window, window, 3] uint8 arrays (from load_window) -> [N, D] unit vectors."""
        out = []
        for i in range(0, len(frames), batch):
            x = torch.stack([self.transform(torch.from_numpy(f).permute(2, 0, 1)) for f in frames[i : i + batch]])
            out.append(F.normalize(embed_flip(self.model, x.to(self.device)), dim=1).cpu())
        return torch.cat(out) if out else torch.empty(0, 0)

    def embed_paths(self, paths: list[Path], batch: int = 128) -> torch.Tensor:
        """Image files holding 250px LFW-style face frames -> embeddings.
        Gallery photos are stored box-aligned; a landmark model re-aligns them first."""
        if self.align == "landmark":
            frames = [self.aligner.realign_frame(Image.open(p).convert("RGB").resize((250, 250))) for p in paths]
            return self.embed_aligned(frames)
        return self.embed_frames([load_window(p, self.geom) for p in paths], batch)

    def embed_aligned(self, frames: list[Image.Image]) -> torch.Tensor:
        """Aligned PIL face frames (from faces.align) -> [N, D] embeddings, in one batch."""
        L, w = self.geom.load_size, self.geom.window
        o = (L - w) // 2  # same centre window as load_window
        return self.embed_frames([np.array(f.convert("RGB").resize((L, L)))[o : o + w, o : o + w] for f in frames])

    def embed_image(self, frame: Image.Image) -> torch.Tensor:
        """One aligned PIL face frame -> [D] embedding."""
        return self.embed_aligned([frame])[0]


# --------------------------------------------------------------------------- database


SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id      INTEGER PRIMARY KEY,
    name    TEXT NOT NULL,
    source  TEXT NOT NULL CHECK (source IN ('dataset', 'user')),
    created TEXT NOT NULL,
    UNIQUE (name, source)
);
CREATE TABLE IF NOT EXISTS faces (
    id         INTEGER PRIMARY KEY,
    person_id  INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    image_path TEXT NOT NULL,          -- relative to the project root
    split      TEXT,                   -- train/val/test for dataset faces, NULL for users
    created    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS embeddings (
    face_id   INTEGER NOT NULL REFERENCES faces(id) ON DELETE CASCADE,
    model_tag TEXT NOT NULL,
    vector    BLOB NOT NULL,           -- float32 bytes
    PRIMARY KEY (face_id, model_tag)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Gallery:
    """SQLite-backed gallery. Safe to share across web-server threads (one lock)."""

    def __init__(self, db_path: Path = DB_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row  # rows behave like dicts
        self.db.execute("PRAGMA foreign_keys = ON")  # make ON DELETE CASCADE work
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()
        self._cache: dict[str, tuple] = {}  # model_tag -> (E, person_ids), rebuilt after changes

    # ---- writing
    def add_person(self, name: str, source: str) -> int:
        """Get-or-create a person, return their id."""
        with self.lock, self.db:
            self.db.execute("INSERT OR IGNORE INTO people (name, source, created) VALUES (?, ?, ?)", (name, source, _now()))
            return self.db.execute("SELECT id FROM people WHERE name=? AND source=?", (name, source)).fetchone()[0]

    def add_face(self, person_id: int, image_path: Path, split: str | None = None) -> int:
        rel = str(Path(image_path).resolve().relative_to(ROOT))
        with self.lock, self.db:
            cur = self.db.execute(
                "INSERT INTO faces (person_id, image_path, split, created) VALUES (?, ?, ?, ?)",
                (person_id, rel, split, _now()),
            )
            self._cache.clear()
            return cur.lastrowid

    def set_embeddings(self, face_ids: list[int], vectors: torch.Tensor, model_tag: str) -> None:
        rows = [(fid, model_tag, v.numpy().astype(np.float32).tobytes()) for fid, v in zip(face_ids, vectors)]
        with self.lock, self.db:
            self.db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)", rows)
            self._cache.clear()

    def delete_person(self, person_id: int) -> bool:
        """Remove a person, their faces and embeddings. For enrolled users, also
        delete their stored photos from disk. Dataset images are never deleted."""
        with self.lock, self.db:
            row = self.db.execute("SELECT source FROM people WHERE id=?", (person_id,)).fetchone()
            if row is None:
                return False
            self.db.execute("DELETE FROM people WHERE id=?", (person_id,))  # cascades to faces + embeddings
            self._cache.clear()
        if row["source"] == "user":
            shutil.rmtree(ENROLLED / str(person_id), ignore_errors=True)
        return True

    # ---- reading
    def people(self, source: str | None = None) -> list[dict]:
        q = """SELECT p.id, p.name, p.source, p.created, COUNT(f.id) AS n_faces, MIN(f.id) AS thumb_face_id
               FROM people p LEFT JOIN faces f ON f.person_id = p.id
               {where} GROUP BY p.id ORDER BY p.source DESC, p.name"""
        where, args = ("WHERE p.source = ?", (source,)) if source else ("", ())
        with self.lock:
            return [dict(r) for r in self.db.execute(q.format(where=where), args)]

    def person(self, person_id: int) -> dict | None:
        """One person, plus how many faces they have and one face id to use as a thumbnail."""
        with self.lock:
            r = self.db.execute(
                """SELECT p.*, COUNT(f.id) AS n_faces, MIN(f.id) AS thumb_face_id
                   FROM people p LEFT JOIN faces f ON f.person_id = p.id WHERE p.id=? GROUP BY p.id""",
                (person_id,),
            ).fetchone()
        return dict(r) if r else None

    def face_path(self, face_id: int) -> Path | None:
        with self.lock:
            r = self.db.execute("SELECT image_path FROM faces WHERE id=?", (face_id,)).fetchone()
        return ROOT / r[0] if r else None

    def missing_embeddings(self, model_tag: str) -> list[tuple[int, Path]]:
        """Faces that have no embedding yet for this model."""
        with self.lock:
            rows = self.db.execute(
                """SELECT f.id, f.image_path FROM faces f
                   LEFT JOIN embeddings e ON e.face_id = f.id AND e.model_tag = ?
                   WHERE e.face_id IS NULL""",
                (model_tag,),
            ).fetchall()
        return [(r[0], ROOT / r[1]) for r in rows]

    def matrix(self, model_tag: str) -> tuple[torch.Tensor, torch.Tensor]:
        """All embeddings for this model as (E [N, D], person_ids [N]). Cached in memory."""
        if model_tag not in self._cache:
            with self.lock:
                rows = self.db.execute(
                    """SELECT f.person_id, e.vector FROM embeddings e JOIN faces f ON f.id = e.face_id
                       WHERE e.model_tag = ?""",
                    (model_tag,),
                ).fetchall()
            if rows:
                E = torch.from_numpy(np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows]))
                ids = torch.tensor([r[0] for r in rows])
            else:
                E, ids = torch.empty(0, 0), torch.empty(0, dtype=torch.long)
            self._cache[model_tag] = (E, ids)
        return self._cache[model_tag]

    def identify(self, q: torch.Tensor, model_tag: str, k: int = 5, method: str = "centroid") -> list[dict]:
        """One query embedding [D] -> top-k [{person_id, name, source, score}]."""
        E, ids = self.matrix(model_tag)
        if len(E) == 0:
            return []
        top_ids, top_scores = rank_identities(q[None], E, ids, k, method)
        out = []
        for pid, s in zip(top_ids[0].tolist(), top_scores[0].tolist()):
            p = self.person(pid)
            out.append(
                {"person_id": pid, "name": p["name"], "source": p["source"], "score": s,
                 "thumb_face_id": p["thumb_face_id"], "n_faces": p["n_faces"]}
            )
        return out

    # ---- keeping embeddings in sync with the model
    def prune_missing(self) -> int:
        """Remove gallery faces whose image file was deleted (e.g. by a cleaning step)."""
        with self.lock:
            rows = self.db.execute("SELECT id, image_path FROM faces").fetchall()
        gone = [(r[0],) for r in rows if not (ROOT / r[1]).exists()]
        if gone:
            with self.lock, self.db:
                self.db.executemany("DELETE FROM faces WHERE id=?", gone)  # cascades to embeddings
                self.db.execute("DELETE FROM people WHERE source='dataset' AND id NOT IN (SELECT person_id FROM faces)")
                self._cache.clear()
        return len(gone)

    def sync(self, embedder: Embedder, batch: int = 128, progress: bool = True) -> int:
        """Embed every face that lacks an embedding for this model. Returns how many."""
        todo = self.missing_embeddings(embedder.tag)
        gone = [fid for fid, p in todo if not p.exists()]  # e.g. removed by a cleaning step
        if gone:
            with self.lock, self.db:
                self.db.executemany("DELETE FROM faces WHERE id=?", [(f,) for f in gone])
                self.db.execute("DELETE FROM people WHERE source='dataset' AND id NOT IN (SELECT person_id FROM faces)")
            print(f"  removed {len(gone)} gallery faces whose image file no longer exists")
            todo = [(fid, p) for fid, p in todo if p.exists()]
        for i in range(0, len(todo), batch):
            chunk = todo[i : i + batch]
            vecs = embedder.embed_paths([p for _, p in chunk])
            self.set_embeddings([fid for fid, _ in chunk], vecs, embedder.tag)
            if progress:
                print(f"\r  embedded {min(i + batch, len(todo))}/{len(todo)} faces", end="", flush=True)
        if progress and todo:
            print()
        return len(todo)

    def populate_from_folder(self, root: Path) -> int:
        """Register every image of a class-folder dataset (one folder per person, folder
        name = person's name). Only adds images not already in the gallery."""
        with self.lock:
            have = {r[0] for r in self.db.execute("SELECT image_path FROM faces")}
        new = [
            (d.name, str(f.resolve().relative_to(ROOT)))
            for d in sorted(p for p in root.iterdir() if p.is_dir())
            for f in list_images(d)
            if str(f.resolve().relative_to(ROOT)) not in have
        ]
        if not new:
            return 0
        now = _now()
        with self.lock, self.db:  # one transaction
            self.db.executemany(
                "INSERT OR IGNORE INTO people (name, source, created) VALUES (?, 'dataset', ?)",
                [(n, now) for n in sorted({n for n, _ in new})],
            )
            pid = dict(self.db.execute("SELECT name, id FROM people WHERE source='dataset'").fetchall())
            self.db.executemany(
                "INSERT INTO faces (person_id, image_path, split, created) VALUES (?, ?, NULL, ?)",
                [(pid[n], rel, now) for n, rel in new],
            )
            self._cache.clear()
        return len(new)

    def populate_from_split(self, split: dict, parts=("train", "val", "test")) -> int:
        """Register every dataset image in the split (idempotent: skips if people already exist)."""
        with self.lock:
            n = self.db.execute("SELECT COUNT(*) FROM people WHERE source='dataset'").fetchone()[0]
        if n:
            return 0
        root = Path(split.get("root", ROOT / "data" / "lfw" / "images"))
        now, added = _now(), 0
        with self.lock, self.db:  # one transaction for thousands of rows: much faster than one commit each
            self.db.executemany(
                "INSERT OR IGNORE INTO people (name, source, created) VALUES (?, 'dataset', ?)",
                [(c, now) for c in split["classes"]],
            )
            pid = dict(self.db.execute("SELECT name, id FROM people WHERE source='dataset'").fetchall())
            rows = []
            for part in parts:
                for rel, label in split[part]:
                    path = str((root / rel).resolve().relative_to(ROOT))
                    rows.append((pid[split["classes"][label]], path, part, now))
            self.db.executemany("INSERT INTO faces (person_id, image_path, split, created) VALUES (?, ?, ?, ?)", rows)
            added = len(rows)
            self._cache.clear()
        return added
