"""Train the forger.

    ../.venv/bin/python train.py                 # full run, checkpoint -> runs/forger.pt
    ../.venv/bin/python train.py --iters 200     # smoke test

Generator G learns: crude drawing (or a partly-painted version of one) -> painting.
  loss_G = adversarial (fool D) + lambda * L1(G(x), painting)
Discriminator D (unconditional) learns: real painting vs G's output.

So that repeatedly applying G works at draw-time, G is also trained on the
in-between images it will see then: mixes of the drawing with a painting, or
with its own earlier output.

At the end we calibrate the stop rule: score held-out real paintings with D and
store a threshold. In the app, forging stops when D scores the forgery at least
as 'real' as most real paintings (20th percentile, capped at 0.5).
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from model import SIZE, Discriminator, Generator, refine_step
from sketch import crude_drawing

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "paintings"
RUNS = ROOT / "runs"


def to_tensor(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(a).permute(2, 0, 1).float() / 127.5 - 1


def to_image(t: torch.Tensor) -> Image.Image:
    a = ((t.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(a)


class Paintings(Dataset):
    def __init__(self, files, train=True):
        self.files, self.train = files, train

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        im = Image.open(self.files[i]).convert("RGB")
        w, h = im.size
        if self.train:
            # random square crop of 75-100% of the short side, then resize
            s = int(min(w, h) * random.uniform(0.75, 1.0))
            x0, y0 = random.randint(0, w - s), random.randint(0, h - s)
        else:
            s = min(w, h)
            x0, y0 = (w - s) // 2, (h - s) // 2
        im = im.crop((x0, y0, x0 + s, y0 + s)).resize((SIZE, SIZE), Image.LANCZOS)
        a = np.array(im)
        if self.train and random.random() < 0.5:
            a = a[:, ::-1].copy()
        return to_tensor(crude_drawing(a)), to_tensor(a)


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def is_painting(path) -> bool:
    """Drop etchings, drawings on paper and other near-greyscale images: we want paintings."""
    hsv = np.array(Image.open(path).convert("HSV").resize((64, 64)))
    sat, val = np.median(hsv[..., 1]), np.median(hsv[..., 2])
    return sat > 30 and val < 170  # colourful, and not mostly bare paper


def split_files():
    cache = DATA.parent / "paintings_ok.txt"
    files = sorted(DATA.glob("*.jpg"))
    known = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            name, ok = line.split("\t")
            known[name] = ok == "1"
    for f in files:
        if f.name not in known:
            known[f.name] = is_painting(f)
    cache.write_text("".join(f"{n}\t{int(ok)}\n" for n, ok in sorted(known.items())))
    files = [f for f in files if known[f.name]]
    random.Random(0).shuffle(files)
    n_val = max(16, len(files) // 20)
    return files[n_val:], files[:n_val]


@torch.no_grad()
def calibrate(G, D, val_loader, dev, steps=40):
    """Score real held-out paintings and forgeries; pick the stop threshold."""
    G.eval()
    real, fake = [], []
    for sketch, painting in val_loader:
        sketch, painting = sketch.to(dev), painting.to(dev)
        real.append(D.p_real(painting).cpu())
        x = sketch
        for _ in range(steps):
            x = refine_step(G, x)
        fake.append(D.p_real(x).cpu())
    real, fake = torch.cat(real), torch.cat(fake)
    thr = min(0.5, real.quantile(0.2).item())
    print(f"calibration: real p={real.median():.3f} (20th pct {real.quantile(0.2):.3f}), "
          f"forgeries after {steps} steps p={fake.median():.3f}; threshold={thr:.3f}; "
          f"{(fake >= thr).float().mean():.0%} of forgeries pass")
    G.train()
    return thr


def save_samples(G, sketches, paintings, path, steps=(0, 5, 15, 40)):
    """Grid: one row per example; columns = drawing after each step count, then the real painting."""
    G.eval()
    cols, x, done = [], sketches, 0
    with torch.no_grad():
        for s in steps:
            for _ in range(s - done):
                x = refine_step(G, x)
            done = s
            cols.append(x)
    cols.append(paintings)
    G.train()
    grid = torch.cat([torch.cat(list(c), 1) for c in cols], 2)  # rows=examples, cols=steps
    to_image(grid).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--l1", type=float, default=10.0, help="weight of L1 vs adversarial loss")
    ap.add_argument("--out", default=str(RUNS / "forger.pt"))
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    dev = device()
    train_files, val_files = split_files()
    print(f"{len(train_files)} train / {len(val_files)} val paintings, device {dev}")
    # Rembrandt is only ~5% of the data: show his paintings 3x as often.
    train_files = train_files + [f for f in train_files if f.name.startswith("rembrandt")] * 2
    loader = DataLoader(Paintings(train_files), a.batch, shuffle=True, drop_last=True,
                        num_workers=4, persistent_workers=True)
    val_loader = DataLoader(Paintings(val_files, train=False), 32, num_workers=2)
    fixed_sketch, fixed_paint = next(iter(DataLoader(Paintings(val_files, train=False), 6)))
    fixed_sketch, fixed_paint = fixed_sketch.to(dev), fixed_paint.to(dev)

    G, D = Generator().to(dev), Discriminator().to(dev)
    optG = torch.optim.Adam(G.parameters(), a.lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), a.lr, betas=(0.5, 0.999))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    start = 0
    if a.resume and out.exists():
        ck = torch.load(out, map_location=dev)
        G.load_state_dict(ck["G"]); D.load_state_dict(ck["D"])
        optG.load_state_dict(ck["optG"]); optD.load_state_dict(ck["optD"])
        start = ck["iter"]
        print(f"resumed at iter {start}")

    def save(it, thr=None):
        torch.save({"G": G.state_dict(), "D": D.state_dict(), "optG": optG.state_dict(),
                    "optD": optD.state_dict(), "iter": it, "threshold": thr}, out)

    it, t0 = start, time.time()
    while it < a.iters:
        for sketch, painting in loader:
            sketch, painting = sketch.to(dev), painting.to(dev)
            b = sketch.shape[0]

            # Inputs along the path G will walk at draw-time:
            #  1/3 raw drawing, 1/3 drawing mixed with the painting, 1/3 drawing mixed with G's own output
            with torch.no_grad():
                alpha = torch.rand(b, 1, 1, 1, device=dev) * 0.9
                mode = torch.randint(0, 3, (b, 1, 1, 1), device=dev)
                own = G(sketch)
                partner = torch.where(mode == 1, painting, own)
                x = torch.where(mode == 0, sketch, (1 - alpha) * sketch + alpha * partner)

            fake = G(x)

            # D step (non-saturating BCE)
            d_real, d_fake = D(painting), D(fake.detach())
            lossD = F.softplus(-d_real).mean() + F.softplus(d_fake).mean()
            optD.zero_grad(set_to_none=True)
            lossD.backward()
            optD.step()

            # G step
            adv = F.softplus(-D(fake)).mean()
            l1 = F.l1_loss(fake, painting)
            lossG = adv + a.l1 * l1
            optG.zero_grad(set_to_none=True)
            lossG.backward()
            optG.step()

            it += 1
            if it % 100 == 0:
                rate = (it - start) / (time.time() - t0)
                print(f"iter {it:6d}  D {lossD.item():.3f}  G_adv {adv.item():.3f}  L1 {l1.item():.3f}  "
                      f"({rate:.1f} it/s, ~{(a.iters - it) / rate / 60:.0f} min left)", flush=True)
            if it % 1000 == 0 or it == a.iters:
                save_samples(G, fixed_sketch, fixed_paint, out.with_name(f"samples_{it:06d}.jpg"))
                save(it)
            if it >= a.iters:
                break

    thr = calibrate(G, D, val_loader, dev)
    save(it, thr)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
