"""Train the forger, then the judge that decides when a forgery is done.

    ../.venv/bin/python train.py --init runs/forger_v1.pt   # v2: warm start from v1 -> runs/forger.pt
    ../.venv/bin/python train.py --resume                   # continue an interrupted run
    ../.venv/bin/python train.py --iters 200 --judge-iters 50 --out runs/smoke.pt   # smoke test

Generator G: drawing (or a partly-forged drawing) -> painting.
  loss_G = adversarial + 2 * L1 + 10 * feature matching
  Feature matching = make D's internal activations on the forgery match those on
  the real painting; it rewards painterly detail without forcing exact pixels.
Discriminator D (unconditional PatchGAN): real painting vs G's output.

Drawings are mostly simple shape drawings (sketch.simple_drawing), like people make.
Portraits (paintings with a detected face, cropped head-and-shoulders) and
Rembrandt are each shown 3x as often.

Chains: at draw-time G is applied up to ~150 times in a row. A replay buffer keeps
partly-forged images; each iteration half the batch is fresh drawings and half
continues a chain from the buffer one step further, so G learns to keep improving
images that are 1..40 steps along rather than only fresh drawings.

Judge J: after G is done, a separate discriminator is trained to tell real
paintings from G's forgeries (at 5..60 steps). The app stops forging when J scores
a forgery as real as the 20th percentile of held-out real paintings, or when J's
score stops improving; it shows the frame J found most real.
"""
import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model import SIZE, Discriminator, Generator, refine_step
from sketch import training_drawing

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "paintings"
RUNS = ROOT / "runs"
CHAIN_MAX = 40   # replay-buffer chains are reset after this many steps
ETA = 0.15       # step size, as in model.refine_step


def to_tensor(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(a).permute(2, 0, 1).float() / 127.5 - 1


def to_image(t: torch.Tensor) -> Image.Image:
    a = ((t.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a)


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- data ----------

def is_painting(path) -> bool:
    """Drop etchings, drawings on paper and other near-greyscale images: we want paintings."""
    hsv = np.array(Image.open(path).convert("HSV").resize((64, 64)))
    sat, val = np.median(hsv[..., 1]), np.median(hsv[..., 2])
    return bool(sat > 30 and val < 170)  # colourful, and not mostly bare paper


def find_face(path):
    """Largest frontal face (x, y, w, h) found by OpenCV's Haar cascade, or None."""
    casc = find_face.casc = getattr(find_face, "casc", None) or cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    g = np.array(Image.open(path).convert("L"))
    faces = casc.detectMultiScale(g, 1.1, 5, minSize=(20, 20))
    if not len(faces):
        return None
    return [int(v) for v in max(faces, key=lambda f: f[2])]


def load_index():
    """{filename: {"ok": bool, "face": [x,y,w,h] | None}}, cached in data/index.json."""
    cache = DATA.parent / "index.json"
    idx = json.loads(cache.read_text()) if cache.exists() else {}
    files = sorted(DATA.glob("*.jpg"))
    new = [f for f in files if f.name not in idx]
    for f in new:
        ok = is_painting(f)
        idx[f.name] = {"ok": ok, "face": find_face(f) if ok else None}
    if new:
        cache.write_text(json.dumps(idx))
    return idx


def split_files(idx=None):
    idx = idx or load_index()
    files = [f for f in sorted(DATA.glob("*.jpg")) if idx[f.name]["ok"]]
    random.Random(0).shuffle(files)
    n_val = max(16, len(files) // 20)
    return files[n_val:], files[:n_val]


class Paintings(Dataset):
    def __init__(self, files, idx, train=True):
        self.files, self.idx, self.train = files, idx, train

    def __len__(self):
        return len(self.files)

    def crop_box(self, f, w, h):
        face = self.idx[f.name]["face"]
        if face and (not self.train or random.random() < 0.8):
            # head and shoulders: square ~3x the face, face in the upper middle
            fx, fy, fw, fh = face
            s = min(min(w, h), int(fw * (random.uniform(2.4, 3.6) if self.train else 3.0)))
            cx = fx + fw / 2 + (random.uniform(-0.15, 0.15) * s if self.train else 0)
            cy = fy + fh / 2 + 0.15 * s
            x0 = int(np.clip(cx - s / 2, 0, w - s))
            y0 = int(np.clip(cy - s / 2, 0, h - s))
            return x0, y0, s
        if self.train:
            s = int(min(w, h) * random.uniform(0.75, 1.0))
            return random.randint(0, w - s), random.randint(0, h - s), s
        s = min(w, h)
        return (w - s) // 2, (h - s) // 2, s

    def __getitem__(self, i):
        f = self.files[i]
        im = Image.open(f).convert("RGB")
        x0, y0, s = self.crop_box(f, *im.size)
        a = np.array(im.crop((x0, y0, x0 + s, y0 + s)).resize((SIZE, SIZE), Image.LANCZOS))
        if self.train and random.random() < 0.5:
            a = a[:, ::-1].copy()
        return to_tensor(training_drawing(a)), to_tensor(a)


def make_loader(files, idx, batch):
    """Portraits and Rembrandt are each 3x as likely to be drawn (9x if both)."""
    w = [(3.0 if idx[f.name]["face"] else 1.0) * (3.0 if f.name.startswith("rembrandt") else 1.0) for f in files]
    sampler = WeightedRandomSampler(w, num_samples=len(files), replacement=True)
    return DataLoader(Paintings(files, idx), batch, sampler=sampler, drop_last=True,
                      num_workers=4, persistent_workers=True)


def forever(loader):
    while True:
        yield from loader


# ---------- samples & judge ----------

@torch.no_grad()
def chain(G, x, steps):
    for _ in range(steps):
        x = refine_step(G, x, ETA)
    return x


def save_samples(G, sketches, paintings, path, steps=(0, 5, 15, 40, 100)):
    """Grid: one row per example; columns = drawing after each step count, then the real painting."""
    G.eval()
    cols, x, done = [], sketches, 0
    for s in steps:
        x = chain(G, x, s - done)
        done = s
        cols.append(x)
    cols.append(paintings)
    G.train()
    to_image(torch.cat([torch.cat(list(c), 1) for c in cols], 2)).save(path)


def train_judge(G, train_files, val_files, idx, dev, iters, batch=16):
    """A fresh discriminator trained only to tell real paintings from finished forgeries."""
    G.eval()
    J = Discriminator().to(dev)
    opt = torch.optim.Adam(J.parameters(), 2e-4, betas=(0.5, 0.999))
    data = forever(make_loader(train_files, idx, batch))
    t0 = time.time()
    for it in range(1, iters + 1):
        sketch, painting = (t.to(dev) for t in next(data))
        fake = chain(G, sketch, random.randint(5, 60))
        loss = F.softplus(-J(painting)).mean() + F.softplus(J(fake)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 100 == 0:
            print(f"judge {it:5d}/{iters}  loss {loss.item():.3f}  ({it / (time.time() - t0):.1f} it/s)", flush=True)

    # Calibrate on held-out paintings: threshold = 20th percentile of real scores.
    J.eval()
    real, best = [], []
    for sketch, painting in DataLoader(Paintings(val_files, idx, train=False), 32, num_workers=2):
        sketch, painting = sketch.to(dev), painting.to(dev)
        real.append(J.p_real(painting).cpu())
        x, top = sketch, torch.zeros(len(sketch))
        for _ in range(150):
            x = refine_step(G, x, ETA)
            top = torch.maximum(top, J.p_real(x).cpu())
        best.append(top)
    real, best = torch.cat(real), torch.cat(best)
    thr = real.quantile(0.2).item()
    print(f"judge calibration: real paintings median {real.median():.3f}, 20th pct {thr:.3f}; "
          f"best forgery within 150 steps median {best.median():.3f}; "
          f"{(best >= thr).float().mean():.0%} of held-out forgeries fool the judge", flush=True)
    G.train()
    return J, thr


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--judge-iters", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--l1", type=float, default=2.0)
    ap.add_argument("--fm", type=float, default=10.0, help="feature-matching weight")
    ap.add_argument("--out", default=str(RUNS / "forger.pt"))
    ap.add_argument("--init", help="checkpoint to start G and D from (weights only)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    dev = device()
    idx = load_index()
    train_files, val_files = split_files(idx)
    n_face = sum(1 for f in train_files if idx[f.name]["face"])
    print(f"{len(train_files)} train ({n_face} portraits) / {len(val_files)} val paintings, device {dev}", flush=True)
    data = forever(make_loader(train_files, idx, a.batch))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fixed_path = out.with_name(out.stem + "_fixed.pt")  # same sample drawings across resumes
    if fixed_path.exists():
        fixed_sketch, fixed_paint = torch.load(fixed_path)
    else:
        fixed_sketch, fixed_paint = next(iter(DataLoader(Paintings(val_files, idx, train=False), 8)))
        torch.save((fixed_sketch, fixed_paint), fixed_path)
    fixed_sketch, fixed_paint = fixed_sketch.to(dev), fixed_paint.to(dev)

    G, D = Generator().to(dev), Discriminator().to(dev)
    optG = torch.optim.Adam(G.parameters(), a.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), a.lr, betas=(0.5, 0.999))
    start = 0
    if a.resume and out.exists():
        ck = torch.load(out, map_location=dev)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
        start = ck["iter"]
        print(f"resumed at iter {start}", flush=True)
    elif a.init:
        ck = torch.load(a.init, map_location=dev)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        print(f"initialised from {a.init}", flush=True)

    def save(it, **extra):
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "optG": optG.state_dict(),
                    "optD": optD.state_dict(), "iter": it, **extra}, out)

    # Replay buffer of partly-forged images: (state, target painting, steps so far)
    nb = a.batch * 4
    buf_x, buf_y = next(data)
    buf_x, buf_y = buf_x.to(dev), buf_y.to(dev)
    for _ in range(3):
        x2, y2 = next(data)
        buf_x, buf_y = torch.cat([buf_x, x2.to(dev)]), torch.cat([buf_y, y2.to(dev)])
    buf_age = torch.randint(0, CHAIN_MAX, (nb,), device=dev)
    half = a.batch // 2

    it, t0 = start, time.time()
    while it < a.iters:
        sketch, painting = (t.to(dev) for t in next(data))
        pick = torch.randint(0, nb, (a.batch - half,), device=dev)
        x = torch.cat([sketch[:half], buf_x[pick]])
        y = torch.cat([painting[:half], buf_y[pick]])

        fake = G(x)

        # advance the picked chains one step; restart finished ones from fresh drawings
        with torch.no_grad():
            buf_x[pick] = (1 - ETA) * buf_x[pick] + ETA * fake[half:].detach()
            buf_age[pick] += 1
            done = pick[buf_age[pick] >= CHAIN_MAX]
            if len(done):
                k = min(len(done), a.batch - half)
                buf_x[done[:k]], buf_y[done[:k]] = sketch[half:half + k], painting[half:half + k]
                buf_age[done[:k]] = 0

        # D step
        lossD = F.softplus(-D(y)).mean() + F.softplus(D(fake.detach())).mean()
        optD.zero_grad(set_to_none=True)
        lossD.backward()
        optD.step()

        # G step
        logit, f_fake = D(fake, feats=True)
        with torch.no_grad():
            _, f_real = D(y, feats=True)
        adv = F.softplus(-logit).mean()
        fm = sum(F.l1_loss(ff, fr) for ff, fr in zip(f_fake, f_real)) / len(f_fake)
        l1 = F.l1_loss(fake, y)
        lossG = adv + a.l1 * l1 + a.fm * fm
        optG.zero_grad(set_to_none=True)
        lossG.backward()
        optG.step()

        it += 1
        if it % 100 == 0:
            rate = (it - start) / (time.time() - t0)
            print(f"iter {it:6d}  D {lossD.item():.3f}  G_adv {adv.item():.3f}  FM {fm.item():.3f}  "
                  f"L1 {l1.item():.3f}  ({rate:.1f} it/s, ~{(a.iters - it) / rate / 60:.0f} min left)", flush=True)
        if it % 1000 == 0 or it == a.iters:
            save_samples(G, fixed_sketch, fixed_paint, out.with_name(f"samples_{it:06d}.jpg"))
            save(it)

    J, thr = train_judge(G, train_files, val_files, idx, dev, a.judge_iters)
    save(it, J=J.state_dict(), threshold=thr)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
