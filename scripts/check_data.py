"""Sanity-check the data pipeline before training anything.

Checks for:
  - leakage (the same image in train and val/test would inflate scores)
  - every class present in every split
  - trivial baselines (the score for "learning nothing")
  - tensor shapes and normalisation
  - loader speed, and what each imbalance strategy feeds the model

It also saves an augmentation preview. Defaults check LFW. Pass
--data-root/--dataset-name for another class-folder dataset.

Usage:  .venv/bin/python scripts/check_data.py
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from facerec.data import LFW_IMAGES, build_cache, denormalize, load_split, make_loaders

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=LFW_IMAGES)
    p.add_argument("--dataset-name", default="lfw")
    p.add_argument("--min-images", type=int, default=5)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "data_check")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    common = dict(root=args.data_root, name=args.dataset_name, min_images=args.min_images)
    split = load_split(args.data_root, args.dataset_name, args.min_images)
    classes = split["classes"]
    n_cls = len(classes)

    # ---- split integrity: no image in two parts, every class in every part
    parts = {p: split[p] for p in ("train", "val", "test")}
    files = {p: {f for f, _ in items} for p, items in parts.items()}
    assert not files["train"] & files["val"], "train/val overlap!"  # & = set intersection
    assert not files["train"] & files["test"], "train/test overlap!"
    assert not files["val"] & files["test"], "val/test overlap!"
    for p, items in parts.items():
        assert len({y for _, y in items}) == n_cls, f"{p} is missing classes"
    print(f"Split: {n_cls} classes | " + " | ".join(f"{p} {len(v)}" for p, v in parts.items()))
    print("  no overlap between parts; every class appears in every part  ✓")

    # ---- trivial baseline: always guess the most common class
    biggest = Counter(y for _, y in parts["train"]).most_common(1)[0][0]
    for p in ("val", "test"):
        c = Counter(y for _, y in parts[p])
        print(
            f"  always-guess-{classes[biggest]} on {p}: "
            f"accuracy {c[biggest] / len(parts[p]):.1%}, balanced accuracy {1 / n_cls:.2%}"
        )

    # ---- cache size
    images, _ = build_cache(split, args.dataset_name)
    print(f"Cache: {images.shape} {images.dtype}, {images.nbytes / 1e6:.0f} MB in RAM")

    # ---- one epoch per imbalance strategy: speed, and the biggest class's share
    print("\nOne training epoch per imbalance strategy:")
    print(f"  strategy   batches  samples  secs   {'biggest-class share':>19s}  classes seen")
    for mode in ("none", "cap", "balanced"):
        data = make_loaders(imbalance=mode, **common)
        t = time.perf_counter()
        seen, n = Counter(), 0
        for x, y in data.train:  # iterate exactly as training would
            seen.update(y.tolist())
            n += len(y)
        dt = time.perf_counter() - t
        print(
            f"  {mode:9s}  {len(data.train):7d}  {n:7d}  {dt:4.1f}   "
            f"{seen[biggest] / n:19.1%}  {len(seen):5d}/{n_cls}"
        )

    # ---- tensor sanity: normalised val batches should be ~mean 0, std 1
    x, y = next(iter(data.val))
    print(f"\nVal batch: x {tuple(x.shape)} {x.dtype}, y {tuple(y.shape)} {y.dtype}")
    print(f"  per-channel mean {x.mean((0, 2, 3)).numpy().round(2)}, std {x.std((0, 2, 3)).numpy().round(2)}")
    print(f"  train-set mean {[round(m, 3) for m in data.mean]}, std {[round(s, 3) for s in data.std]}")

    # ---- augmentation preview: 1 eval view + 7 random training views, for 4 images
    ds, eval_ds = data.train.dataset, data.val.dataset
    picks = [0, len(ds) // 3, 2 * len(ds) // 3, len(ds) - 1]
    fig, axes = plt.subplots(len(picks), 8, figsize=(12, 1.7 * len(picks)))
    torch.manual_seed(0)
    for r, i in enumerate(picks):
        img = ds.images[i]
        views = [eval_ds.transform(img)] + [ds.transform(img) for _ in range(7)]
        for c, v in enumerate(views):
            axes[r, c].imshow(denormalize(v, data.mean, data.std).permute(1, 2, 0))  # CHW -> HWC for plotting
            axes[r, c].axis("off")
        axes[r, 0].set_title("eval view", fontsize=8)
        axes[r, 1].set_title(classes[ds.labels[i]].replace("_", " "), fontsize=8, loc="left")
    fig.suptitle("Left: what val/test see. Right: 7 random training augmentations")
    fig.tight_layout()
    fig.savefig(args.out / "augmentations.png", dpi=100)
    print(f"\nSaved {args.out / 'augmentations.png'}")


if __name__ == "__main__":
    main()
