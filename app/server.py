"""Local web app: identify a face in a photo, or enrol yourself in the gallery.

Run from the project root:
    .venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
then open http://127.0.0.1:8000

Which model? Set FACEREC_CKPT=runs/<name>/best.pt, otherwise the first of these
that exists is used: resnet_arcface, resnet, baseline_100, baseline.

Everything stays on this machine: uploads are processed locally, and enrolled
faces live in data/gallery.db and data/enrolled/ (both git-ignored).

API
---
GET    /api/status               model + gallery info
POST   /api/identify             form field `file`: one photo -> top-5 matches + decision
POST   /api/enroll               fields `name`, `consent`, `files` (several photos) -> new gallery entry
GET    /api/people?source=user   list people (user = enrolled through the app)
DELETE /api/people/{id}          delete an enrolled person + their photos
GET    /api/faces/{id}/image     thumbnail of one gallery face
"""

from __future__ import annotations

import asyncio
import base64
import io
import tempfile
import json
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import struct
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from facerec.data import LFW_IMAGES, ROOT
from facerec.engine import pick_device
from facerec.faces import open_upload
from facerec.gallery import ENROLLED, Embedder, Gallery
from facerec.video import LiveTracker, process_video

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 15 * 1024 * 1024  # 15 MB per photo
MAX_PHOTOS = 20  # per enrolment
NAME_RE = re.compile(r"^[\w .'\-]{1,60}$")  # letters, digits, spaces, . ' - (no paths or HTML)
CANDIDATES = ["lm_arcface", "combined_arcface_lm", "combined_arcface", "celeba_arcface", "resnet_arcface", "resnet", "baseline_100", "baseline"]
MAX_VIDEO = 300 * 1024 * 1024  # 300 MB

state: dict = {}  # filled at startup: gallery, embedder, calibration, threshold


def pick_checkpoint() -> Path:
    """FACEREC_CKPT if set, else the most advanced model that has been trained."""
    if env := os.environ.get("FACEREC_CKPT"):
        return Path(env)
    for name in CANDIDATES:
        if (p := ROOT / "runs" / name / "best.pt").exists():
            return p
    raise RuntimeError("No trained model found. Train one first (see src/facerec/train.py).")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Runs once at startup: load model, fill the gallery, embed anything missing."""
    ckpt = pick_checkpoint()
    print(f"model: {ckpt}")
    embedder = Embedder(ckpt, pick_device())
    gallery = Gallery()
    # Gallery = every LFW person (5,749 named people, 13,233 photos). A model trained on
    # LFW would have seen some of them, which is fine for a demo; the CelebA model saw none.
    # Plus IMDb actors (scripts/prepare_imdb.py) if prepared. Same folder naming, so a
    # person in both datasets becomes one gallery entry with all their photos.
    for root in GALLERY_SOURCES:
        if root.exists() and (n := gallery.populate_from_folder(root)):  # only adds what's new
            print(f"registered {n} new faces from {root.relative_to(ROOT)}")
    print(f"embedding gallery faces with {embedder.tag} (first time per model takes a minute)")
    gallery.sync(embedder)  # also re-embeds enrolled users when the model changes

    thr_file = ckpt.parent / "threshold.json"  # written by src/facerec/evaluate.py
    thr = json.loads(thr_file.read_text()) if thr_file.exists() else None
    state.update(
        gallery=gallery,
        embedder=embedder,
        aligner=embedder.aligner,  # box or landmark alignment, matching the model
        threshold=thr["threshold"] if thr else None,
        method=thr["method"] if thr else "centroid",
        ckpt=ckpt,
    )
    yield
    state.clear()


app = FastAPI(title="Face recognition (learning project)", lifespan=lifespan)


# --------------------------------------------------------------------------- helpers


async def read_image(f: UploadFile) -> Image.Image:
    data = await f.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"{f.filename}: larger than 15 MB")
    try:
        return open_upload(data)
    except Exception:  # noqa: BLE001
        raise HTTPException(415, f"{f.filename}: not a readable image")


def model_view(frame: Image.Image) -> str:
    """The region the model actually looks at (centre crop of the frame), as a data URL."""
    g = state["embedder"].geom
    o = (g.load_size - g.crop) // 2
    view = frame.resize((g.load_size, g.load_size)).crop((o, o, o + g.crop, o + g.crop)).resize((160, 160))
    buf = io.BytesIO()
    view.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- API


@app.get("/api/status")
def status():
    g: Gallery = state["gallery"]
    people = g.people()
    E, _ = g.matrix(state["embedder"].tag)
    return {
        "model": state["ckpt"].parent.name,
        "model_tag": state["embedder"].tag,
        "epoch": state["embedder"].ckpt.get("epoch"),
        "threshold": state["threshold"],
        "method": state["method"],
        "dataset_people": sum(p["source"] == "dataset" for p in people),
        "user_people": sum(p["source"] == "user" for p in people),
        "faces": len(E),
    }


@app.post("/api/identify")
async def identify(file: UploadFile = File(...)):
    """Every face in the photo (largest first, up to 20), each with its top-5 matches."""
    img = await read_image(file)
    found = state["aligner"].faces(img, limit=20)
    if not found:
        raise HTTPException(422, "No face found. Try a clearer, front-facing photo.")

    emb, g, thr = state["embedder"], state["gallery"], state["threshold"]
    boxes, frames = [b for b, _ in found], [f for _, f in found]
    vectors = emb.embed_aligned(frames)  # all faces in one batch
    faces = []
    for box, frame, q in zip(boxes, frames, vectors):
        matches = g.identify(q, emb.tag, k=5, method=state["method"])
        faces.append({"box": box, "model_view": model_view(frame), "matches": matches, **decide(matches, thr)})
    return {"image_size": img.size, "threshold": thr, "faces": faces}


def decide(matches: list[dict], thr: float | None) -> dict:
    """Name the best match only if it clears the "unknown" threshold."""
    best = matches[0] if matches else None
    accepted = best is not None and (thr is None or best["score"] >= thr)
    return {"name": best["name"] if accepted else None, "accepted": accepted, "score": best["score"] if best else None}


@app.websocket("/ws/live")
async def live(ws: WebSocket):
    """Live recognition for the webcam and looping videos.

    Client sends binary frames: 8 bytes (float64 little-endian, the frame's time
    in seconds) followed by a JPEG. Server replies with JSON for each frame:
    {"t": ..., "faces": [{id, box, hits, name, accepted, score, closest}], "ms": ...}.
    Send the text "reset" to forget all tracks (e.g. switching source).
    The client waits for each reply before sending the next frame, so a slow
    server simply gets fewer frames and never builds up a backlog."""
    await ws.accept()
    tracker = LiveTracker(state["embedder"], state["gallery"], state["aligner"], state["threshold"], state["method"])
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text") == "reset":
                tracker.reset()
                continue
            data = msg.get("bytes")
            if not data or len(data) < 9 or len(data) > 4 * 1024 * 1024:
                continue  # ignore malformed or oversized frames
            t = struct.unpack("<d", data[:8])[0]
            start = time.perf_counter()
            try:
                img = Image.open(io.BytesIO(data[8:])).convert("RGB")
            except Exception:  # noqa: BLE001
                continue
            faces = await asyncio.to_thread(tracker.update, img, t)  # heavy work off the event loop
            await ws.send_json({"t": t, "faces": faces, "ms": round((time.perf_counter() - start) * 1000)})
    except WebSocketDisconnect:
        pass


GALLERY_SOURCES = (LFW_IMAGES, ROOT / "data" / "imdb" / "faces", ROOT / "data" / "wiki" / "faces")
_sync_lock = asyncio.Lock()


@app.post("/api/gallery/sync")
async def gallery_sync():
    """Pick up dataset photos added (or deleted) on disk since startup, e.g. while
    scripts/prepare_imdb.py is still running. New faces are embedded right away."""
    if _sync_lock.locked():
        raise HTTPException(409, "An update is already running")
    async with _sync_lock:
        g: Gallery = state["gallery"]

        def work():
            removed = g.prune_missing()
            added = sum(g.populate_from_folder(r) for r in GALLERY_SOURCES if r.exists())
            embedded = g.sync(state["embedder"], progress=False)
            return {"added": added, "removed": removed, "embedded": embedded}

        result = await asyncio.to_thread(work)  # heavy: keep the server responsive
    return {**result, **status()}


@app.post("/api/video")
async def video(file: UploadFile = File(...)):
    """Analyse a whole video before it is played back: face tracks with per-frame
    boxes and a name per track. Processed at ~8 frames/s, up to the first 3 minutes.

    The answer is streamed as JSON lines so the page can show a progress bar:
    {"progress": 0.42} ... then {"result": {...}} (or {"error": "..."}).
    """
    suffix = Path(file.filename or "v.mp4").suffix.lower()[:8] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:  # OpenCV needs a real file
        size = 0
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_VIDEO:
                Path(tmp.name).unlink(missing_ok=True)
                raise HTTPException(413, "Video larger than 300 MB")
            tmp.write(chunk)
    path = Path(tmp.name)

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    cancelled = False

    def progress(done: float, total: float) -> None:
        if cancelled:  # the browser went away: stop analysing
            raise InterruptedError
        loop.call_soon_threadsafe(queue.put_nowait, {"progress": round(min(1.0, done / max(total, 1e-6)), 3)})

    def work() -> None:
        try:
            result = process_video(path, state["embedder"], state["gallery"], state["aligner"],
                                   state["threshold"], state["method"], progress=progress)
            msg = {"result": result}
        except InterruptedError:
            msg = None
        except ValueError as e:
            msg = {"error": str(e)}
        except Exception as e:  # report instead of silently dropping the stream
            msg = {"error": f"analysis failed: {e}"}
        finally:
            path.unlink(missing_ok=True)  # never keep uploaded videos
        loop.call_soon_threadsafe(queue.put_nowait, msg)

    async def stream():
        nonlocal cancelled
        task = asyncio.create_task(asyncio.to_thread(work))  # heavy work in a thread so the server stays responsive
        try:
            while True:
                msg = await queue.get()
                if msg is None:
                    break
                yield json.dumps(msg) + "\n"
                if "progress" not in msg:
                    break
        finally:
            cancelled = True
            await task

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/api/enroll")
async def enroll(name: str = Form(...), consent: bool = Form(False), files: list[UploadFile] = File(...)):
    name = " ".join(name.split())  # tidy whitespace
    if not consent:
        raise HTTPException(400, "Consent is required: only enrol yourself, or someone who has agreed.")
    if not NAME_RE.match(name):
        raise HTTPException(400, "Name must be 1-60 characters: letters, numbers, spaces, . ' -")
    if not files or len(files) > MAX_PHOTOS:
        raise HTTPException(400, f"Upload between 1 and {MAX_PHOTOS} photos.")

    g: Gallery = state["gallery"]
    emb: Embedder = state["embedder"]

    # detect + align every photo first, so nothing is stored if all of them fail
    frames, skipped = [], []
    for f in files:
        try:
            img = await read_image(f)
        except HTTPException as e:
            skipped.append({"file": f.filename, "reason": e.detail})
            continue
        frame, _, n = state["aligner"].first(img)
        if frame is None:
            skipped.append({"file": f.filename, "reason": "no face found"})
        else:
            frames.append((f.filename, frame, n))
    if not frames:
        raise HTTPException(422, {"message": "No usable faces in those photos.", "skipped": skipped})

    pid = g.add_person(name, "user")
    folder = ENROLLED / str(pid)
    folder.mkdir(parents=True, exist_ok=True)
    face_ids, warnings = [], []
    for fname, frame, n in frames:
        path = folder / f"{uuid.uuid4().hex[:12]}.jpg"  # random name: never trust uploaded filenames
        frame.save(path, "JPEG", quality=95)  # keep the aligned face so it can be re-embedded by future models
        face_ids.append(g.add_face(pid, path))
        if n > 1:
            warnings.append(f"{fname}: {n} faces found, used the largest")
    g.set_embeddings(face_ids, emb.embed_aligned([f for _, f, _ in frames]), emb.tag)
    return {"person_id": pid, "name": name, "added": len(face_ids), "skipped": skipped, "warnings": warnings}


def _window(frame: Image.Image):
    """Aligned 250px frame -> the cached-window array the embedder expects."""
    import numpy as np

    g = state["embedder"].geom
    arr = np.array(frame.resize((g.load_size, g.load_size)))
    o = (g.load_size - g.window) // 2
    return arr[o : o + g.window, o : o + g.window]


@app.get("/api/people")
def people(source: str | None = None):
    if source not in (None, "user", "dataset"):
        raise HTTPException(400, "source must be 'user' or 'dataset'")
    return state["gallery"].people(source)


@app.delete("/api/people/{person_id}")
def delete_person(person_id: int):
    p = state["gallery"].person(person_id)
    if p is None:
        raise HTTPException(404, "No such person")
    if p["source"] != "user":
        raise HTTPException(403, "Only people enrolled through the app can be deleted here")
    state["gallery"].delete_person(person_id)
    return {"deleted": person_id}


@app.get("/api/faces/{face_id}/image")
def face_image(face_id: int):
    """Small thumbnail of a gallery face (the face region of its frame)."""
    path = state["gallery"].face_path(face_id)
    if path is None or not path.exists():
        raise HTTPException(404, "No such face")
    img = Image.open(path).convert("RGB").resize((250, 250))
    thumb = img.crop((50, 40, 200, 190)).resize((96, 96))
    buf = io.BytesIO()
    thumb.save(buf, "JPEG", quality=85)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


# --------------------------------------------------------------------------- frontend


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
