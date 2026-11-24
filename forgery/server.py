"""Forgery Generator web app.

    ../.venv/bin/python -m uvicorn server:app --port 8010     (from this folder)

POST /forge  {"image": "<data URL of the canvas>", "every": 5}
  -> newline-delimited JSON, one line per shown iteration:
     {"iter": 5, "p_real": 0.12, "threshold": 0.4, "image": "data:image/png;base64,..."}
     ... and a last line with "done": true, "reason": "fooled" | "plateau" | "limit",
     "best_iter", "best_p" and "best_image" (the frame the judge rated most real).

Model: runs/forger.pt once it is a finished v2 checkpoint (it contains the judge J),
otherwise runs/v1/forger_v1.pt. The file is checked before every forgery, so a newly
finished training run is picked up without restarting the server.
"""
import base64
import io
import json
import os
import threading
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel

from model import SIZE, Discriminator, Generator, refine_step
from train import device, to_image

ROOT = Path(__file__).parent
CKPT = Path(os.environ.get("FORGERY_CKPT", ROOT / "runs" / "forger.pt"))
FALLBACK = ROOT / "runs" / "v1" / "forger_v1.pt"
MAX_ITERS = 150
MIN_ITERS = 10   # always paint at least this long before asking the judge
PATIENCE = 20    # stop if the judge's best score hasn't improved for this many steps

dev = device()
_lock = threading.Lock()
model = {"key": None}


def _pick():
    """Path of the model to serve: the finished v2 checkpoint if there is one, else v1."""
    if CKPT.exists():
        try:
            if "J" in torch.load(CKPT, map_location="cpu", weights_only=True, mmap=True):
                return CKPT
        except Exception:  # half-written while training saves it
            pass
    return FALLBACK if FALLBACK.exists() else CKPT


def load_model():
    """(Re)load if the checkpoint to serve, or its contents, changed."""
    with _lock:
        mt = CKPT.stat().st_mtime if CKPT.exists() else None
        if model["key"] is not None and model.get("ckpt_mtime") == mt:
            return model  # nothing new on disk
        path = _pick()
        key = (path, path.stat().st_mtime)
        if key != model["key"]:
            ck = torch.load(path, map_location=dev)
            G, J = Generator().to(dev).eval(), Discriminator().to(dev).eval()
            G.load_state_dict(ck["G"])
            J.load_state_dict(ck.get("J", ck["D"]))  # v1 has no judge: use its discriminator
            model.update(G=G, J=J, threshold=ck.get("threshold") or 0.5, key=key,
                         name=f"{path.relative_to(ROOT)} (iter {ck['iter']}, "
                              f"{'separate judge' if 'J' in ck else 'v1, judged by its own discriminator'})")
            print(f"loaded {model['name']}, stop threshold {model['threshold']:.3f}", flush=True)
        model["ckpt_mtime"] = mt
        return model


load_model()
app = FastAPI()


class Job(BaseModel):
    image: str
    every: int = 5


def data_url(t):
    buf = io.BytesIO()
    to_image(t).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/model")
def which_model():
    return {"model": load_model()["name"]}


@app.post("/forge")
def forge(job: Job):
    m = load_model()
    G, J, threshold = m["G"], m["J"], m["threshold"]
    raw = base64.b64decode(job.image.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw))
    bg = Image.new("RGB", im.size, "white")  # transparent canvas pixels -> white
    bg.paste(im, mask=im.getchannel("A") if im.mode == "RGBA" else None)
    im = bg.resize((SIZE, SIZE), Image.LANCZOS)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float().div(127.5).sub(1)
    x = x.unsqueeze(0).to(dev)
    every = max(1, job.every)

    def frames():
        nonlocal x
        best_p, best_i, best_x = -1.0, 0, x
        for i in range(1, MAX_ITERS + 1):
            x = refine_step(G, x)
            p = J.p_real(x).item()
            if i >= MIN_ITERS and p > best_p:
                best_p, best_i, best_x = p, i, x
            reason = None
            if i >= MIN_ITERS and p >= threshold:
                reason = "fooled"
            elif i >= MIN_ITERS + PATIENCE and i - best_i >= PATIENCE:
                reason = "plateau"
            elif i == MAX_ITERS:
                reason = "limit"
            if i % every == 0 or reason:
                line = {"iter": i, "p_real": round(p, 3), "threshold": round(threshold, 3),
                        "image": data_url(x[0])}
                if reason:
                    line |= {"done": True, "reason": reason, "best_iter": best_i,
                             "best_p": round(best_p, 3), "best_image": data_url(best_x[0])}
                yield json.dumps(line) + "\n"
            if reason:
                return

    return StreamingResponse(frames(), media_type="application/x-ndjson")
