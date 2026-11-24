"""Forgery Generator web app.

    ../.venv/bin/python -m uvicorn server:app --port 8010     (from this folder)

POST /forge  {"image": "<data URL of the canvas>", "every": 5}
  -> newline-delimited JSON, one line per shown iteration:
     {"iter": 5, "p_real": 0.12, "image": "data:image/png;base64,..."}
     ... and a last line with "done": true and "fooled": true/false.
"""
import base64
import io
import json
import os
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
CKPT = Path(os.environ.get("FORGERY_CKPT", ROOT / "runs" / "v1" / "forger_v1.pt"))
MAX_ITERS = 300
MIN_ITERS = 20  # always paint at least this long before asking the discriminator

dev = device()
G, D = Generator().to(dev).eval(), Discriminator().to(dev).eval()
threshold = 0.5
if CKPT.exists():
    ck = torch.load(CKPT, map_location=dev)
    G.load_state_dict(ck["G"])
    D.load_state_dict(ck["D"])
    threshold = ck.get("threshold") or 0.5
    print(f"loaded {CKPT} (iter {ck['iter']}, stop threshold {threshold:.3f})")
else:
    print(f"WARNING: no checkpoint at {CKPT}; the model is untrained")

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


@app.post("/forge")
def forge(job: Job):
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
        for i in range(1, MAX_ITERS + 1):
            x = refine_step(G, x)
            p = D.p_real(x).item()
            fooled = i >= MIN_ITERS and p >= threshold
            last = fooled or i == MAX_ITERS
            if i % every == 0 or last:
                line = {"iter": i, "p_real": round(p, 3), "threshold": round(threshold, 3),
                        "image": data_url(x[0])}
                if last:
                    line |= {"done": True, "fooled": fooled}
                yield json.dumps(line) + "\n"
            if last:
                return

    return StreamingResponse(frames(), media_type="application/x-ndjson")
