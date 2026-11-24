# Forgery Generator

Draw on a canvas; a GAN repeatedly repaints the drawing as a classical (Rembrandt-era)
painting, showing every n-th iteration, and stops once its discriminator can no
longer tell the forgery from a real painting.

Uses the parent project's virtualenv (`../.venv`); no extra packages.

```bash
../.venv/bin/python download.py        # ~33 GB streamed, ~few hundred MB kept (data/paintings)
../.venv/bin/python train.py           # -> runs/forger.pt, sample grids runs/samples_*.jpg
../.venv/bin/python -m uvicorn server:app --port 8010   # open http://127.0.0.1:8010
```

## How it works

- **Data**: WikiArt (`huggan/wikiart`): every Rembrandt plus Baroque, Rococo and
  Renaissance paintings of people (portraits, religious, genre scenes). Etchings and
  drawings on paper are filtered out at train time (`is_painting` in `train.py`).
- **Fake drawings** (`sketch.py`): there are no drawing/painting pairs, so each
  painting is turned into a crude drawing: wobbly thick outlines, some strokes
  dropped, sometimes flat colour blobs, on white.
- **Generator** (`model.py`): U-Net, drawing → painting. Loss = adversarial + 10 × L1.
  Also trained on the in-between images it meets at draw-time (drawing mixed with the
  painting, or with its own output).
- **Discriminator**: unconditional PatchGAN with spectral norm; its mean sigmoid over
  patches is the "% real" shown in the app.
- **Forging** (`server.py`): `x ← x + 0.15·(G(x) − x)`, repeated. Stops when the
  discriminator scores the image at least as real as the 20th percentile of held-out
  real paintings (calibrated at the end of training, capped at 0.5), after at least
  20 iterations, or gives up at 300.
