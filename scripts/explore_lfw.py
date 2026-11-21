"""Explore a class-folder image dataset before training anything.

Answers: how many classes and images? How unbalanced? What do the images look
like? Where does the subject sit in the frame, and is the proposed crop sensible?

Defaults explore LFW. For another dataset:
    .venv/bin/python scripts/explore_lfw.py --data-root data/flowers --crop 200 --load-size 224

Writes figures to runs/explore/ (or --out) and prints a summary.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files, no windows
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from facerec.data import LFW_IMAGES, ImageGeometry, list_images, load_window

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=LFW_IMAGES)
    p.add_argument("--load-size", type=int, default=250, help="shorter side resized to this")
    p.add_argument("--crop", type=int, default=120, help="proposed centre crop to visualise")
    p.add_argument("--min-images", type=int, default=5, help="classes to show in the sample grid")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "explore")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)  # same random samples every run
    L, s = args.load_size, args.crop
    square = ImageGeometry(load_size=L, window=L, crop=L, out_size=L)  # full centre square, no cropping

    # ---- count images per class
    folders = [d for d in args.data_root.iterdir() if d.is_dir()]
    files_by_class = {d.name: list_images(d) for d in folders}
    counts = Counter({k: len(v) for k, v in files_by_class.items()})
    all_files = [f for fs in files_by_class.values() for f in fs]
    vals = list(counts.values())

    # ---- headline numbers
    sizes = Counter(Image.open(f).size for f in random.sample(all_files, min(200, len(all_files))))
    print(f"Classes: {len(counts)}   Images: {len(all_files)}")
    print(f"Image sizes (200 sampled): {dict(sizes.most_common(5))}")
    print(f"Images/class: median {np.median(vals):.0f}, max {max(vals)}, min {min(vals)}")
    print(f"Classes with exactly 1 image: {sum(c == 1 for c in vals)}")
    print("\nTop 10 by image count:")
    for name, c in counts.most_common(10):
        print(f"  {c:5d}  {name}")

    # ---- what each min-images cut-off would leave us with
    print("\nIf we keep classes with >= k images:")
    print("    k  classes   images   share of images held by top-10 classes")
    for k in (2, 3, 5, 10, 20):
        kept = {n: c for n, c in counts.items() if c >= k}
        if not kept:
            continue
        top10 = sum(sorted(kept.values(), reverse=True)[:10])
        print(f"  {k:3d}  {len(kept):7d}  {sum(kept.values()):7d}   {top10 / sum(kept.values()):.0%}")

    # ---- figure 1: histogram of images per class (log scale shows the long tail)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=np.logspace(0, np.log10(max(vals) + 1), 30))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("images per class")
    ax.set_ylabel("number of classes")
    ax.set_title("Class balance")
    fig.tight_layout()
    fig.savefig(args.out / "images_per_person.png", dpi=120)
    plt.close(fig)

    # ---- figure 2: several images each of a few classes (how varied is one class?)
    eligible = [n for n, c in counts.items() if c >= args.min_images] or list(counts)
    picks = random.sample(eligible, min(6, len(eligible)))
    fig, axes = plt.subplots(len(picks), 5, figsize=(10, 2.2 * len(picks)), squeeze=False)
    for r, name in enumerate(picks):
        for c in range(5):
            axes[r, c].axis("off")
            if c < len(files_by_class[name]):
                axes[r, c].imshow(Image.open(files_by_class[name][c]))
        axes[r, 0].set_title(name.replace("_", " "), fontsize=8, loc="left")
    fig.suptitle("Same class, different images (intra-class variation)")
    fig.tight_layout()
    fig.savefig(args.out / "sample_grid.png", dpi=100)
    plt.close(fig)

    # ---- figure 3: average of up to 1000 images (where does the subject usually sit?)
    sample = random.sample(all_files, min(1000, len(all_files)))
    mean = np.mean([load_window(f, square).mean(axis=2) for f in sample], axis=0)  # grayscale average
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(mean, cmap="gray")
    ax.add_patch(plt.Rectangle(((L - s) / 2, (L - s) / 2), s, s, fill=False, ec="red", lw=2))  # proposed crop
    ax.set_title(f"Mean of {len(sample)} images ({L}x{L}); red = {s}px crop")
    fig.tight_layout()
    fig.savefig(args.out / "mean_face.png", dpi=120)
    plt.close(fig)

    # ---- figure 4: what the model would actually see with that crop
    fig, axes = plt.subplots(2, 6, figsize=(10, 3.6))
    o = (L - s) // 2
    for ax, f in zip(axes.flat, sample[:12]):
        crop = load_window(f, square)[o : o + s, o : o + s]
        ax.imshow(Image.fromarray(crop).resize((112, 112)))
        ax.axis("off")
    fig.suptitle(f"Model input preview: {s}px centre crop -> 112x112")
    fig.tight_layout()
    fig.savefig(args.out / "model_inputs.png", dpi=100)
    plt.close(fig)

    print(f"\nFigures written to {args.out}")


if __name__ == "__main__":
    main()
