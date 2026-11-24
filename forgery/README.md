# Forgery Generator

Draw on a canvas (or upload a photo); a GAN repeatedly repaints the drawing as a
classical (Rembrandt-era) painting, showing every n-th iteration, and stops once a
judge network can no longer tell the forgery from a real painting, or stops seeing
improvement. The final image is the iteration the judge rated most real.

Uses the parent project's virtualenv (`../.venv`); no extra packages.

```bash
../.venv/bin/python download.py        # ~33 GB streamed, ~200 MB kept (data/paintings)
../.venv/bin/python train.py --init runs/v1/forger_v1.pt   # -> runs/forger.pt (+ samples_*.jpg)
../.venv/bin/python -m uvicorn server:app --port 8010      # open http://127.0.0.1:8010
```

## Versions

| Branch | Model file (git-ignored) | |
|---|---|---|
| `forgery/v1-baseline` | `runs/v1/forger_v1.pt` | edge drawings, L1-heavy loss, its own discriminator decides when to stop |
| `forgery/v2-portraits-judge` | `runs/forger.pt` | this version |

Both model files stay on disk, so `git checkout` either branch and start the server
to compare. `GET /model` says which model is being served.

## How v2 works

- **Data**: WikiArt (`huggan/wikiart`): every Rembrandt plus Baroque, Rococo and
  Renaissance paintings of people. Etchings and drawings on paper are dropped
  (`is_painting`). OpenCV's face detector finds ~2,500 portraits; those are cropped
  head-and-shoulders and, like Rembrandt, shown 3x as often.
- **Training drawings** (`sketch.py`): mostly *simple* drawings like people make:
  the painting reduced to 3-6 smooth colour regions, outlined, sometimes filled
  flat. A quarter are the busier v1 edge drawings.
- **Generator** (`model.py`): U-Net, 128 px. Loss = adversarial + 2 x L1 +
  10 x feature matching (match the discriminator's internal view of the real
  painting), so it is rewarded for painterly detail rather than the blurry average.
- **Long chains**: a replay buffer of partly-forged images trains G on images 1-40
  steps along the forging chain, so it keeps improving instead of drifting.
- **Judge**: after G is trained, a separate discriminator is trained to tell real
  paintings from finished forgeries. The stop threshold is the 20th-percentile score
  of held-out real paintings.
- **Forging** (`server.py`): `x <- x + 0.15 * (G(x) - x)`, repeated. Stops when the
  judge is fooled, when its best score hasn't improved for 20 steps, or at 150.
  The server reloads `runs/forger.pt` when a finished training run replaces it.
