"""Data pipeline for image classification, from any "one folder per class" dataset.

Expected layout (the same one torchvision's ImageFolder uses):

    root/
      class_a/  img001.jpg  img002.png ...
      class_b/  ...

LFW is just one example (root = data/lfw/images, one folder per person). For
cats vs dogs, plant diseases, etc., point ``make_loaders(root=...)`` at your own
folder.

Pipeline overview
-----------------
1. ``build_split``  Pick classes with >= ``min_images`` images, then split *each
                    class's* images into train / val / test. Every class
                    appears in all three:
                      train: what the model learns from
                      val:   what we tune on (learning rate, epochs, early stopping)
                      test:  touched only for final numbers. Tuning on it would
                             overfit our *choices* to it.
2. ``load_window``  Open an image, resize its shorter side to
                    ``geom.load_size``, and keep a centre square of
                    ``geom.window`` pixels. That square is a bit bigger than the
                    final crop, so augmentation has room to shift and rotate.
3. ``build_cache``  Do step 2 once for every image and keep the results in one
                    uint8 array in RAM (also saved to disk). Decoding JPEGs every
                    epoch is the slowest part of training on a laptop. For
                    datasets too big for RAM, pass ``cache=False`` to load
                    lazily from disk instead.
4. ``ImageDataset`` A torch Dataset: returns (transformed image, label).
5. ``make_loaders`` Train/val/test DataLoaders, with options for class imbalance.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

# ---- default locations (all git-ignored)
ROOT = Path(__file__).resolve().parents[2]  # project root (src/facerec/data.py -> up 2)
LFW_IMAGES = ROOT / "data" / "lfw" / "images"
SPLITS = ROOT / "data" / "splits"
CACHE = ROOT / "data" / "cache"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}  # file types we treat as images


@dataclass(frozen=True)
class ImageGeometry:
    """How raw images become model inputs. Defaults are tuned for LFW faces
    (see milestone 0: a 120px centre crop of the 250px image frames the face).

    load_size: resize so the shorter side is this many pixels
    window:    centre square kept in the cache (room for augmentation)
    crop:      square cut from the window (random during training, centred for eval)
    out_size:  final size fed to the model
    """

    load_size: int = 250
    window: int = 136
    crop: int = 120
    out_size: int = 112

    def __post_init__(self):
        if not self.out_size <= self.crop <= self.window <= self.load_size:
            raise ValueError(f"need out_size <= crop <= window <= load_size, got {self}")


# --------------------------------------------------------------------------- split


def list_images(folder: Path) -> list[Path]:
    """All image files directly inside `folder`, sorted (sorted = reproducible order)."""
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)


def build_split(
    root: Path = LFW_IMAGES,
    min_images: int = 5,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 0,
) -> dict:
    """Per-class train/val/test split. The same inputs always give the same split.

    Each class needs >= 3 images (1 train, 1 val, 1 test), so min_images < 3 is raised to 3.
    """
    min_images = max(min_images, 3)
    rng = random.Random(seed)  # private random generator, so nothing else disturbs it

    # ---- which classes to keep: folders with enough images
    classes = sorted(
        p.name for p in root.iterdir() if p.is_dir() and len(list_images(p)) >= min_images
    )
    if not classes:
        raise ValueError(f"no class folders with >= {min_images} images in {root}")

    split: dict[str, list[tuple[str, int]]] = {"train": [], "val": [], "test": []}
    for label, name in enumerate(classes):  # label = the integer the model predicts
        # paths are stored relative to root, e.g. "George_W_Bush/George_W_Bush_0001.jpg"
        files = [f"{name}/{f.name}" for f in list_images(root / name)]
        rng.shuffle(files)  # random order, so the split isn't by date or filename
        n = len(files)
        n_test = max(1, round(test_frac * n))  # at least one test image per class
        n_val = max(1, round(val_frac * n))  # at least one val image per class
        split["test"] += [(f, label) for f in files[:n_test]]
        split["val"] += [(f, label) for f in files[n_test : n_test + n_val]]
        split["train"] += [(f, label) for f in files[n_test + n_val :]]  # the rest

    return {
        "root": str(root),
        "min_images": min_images,
        "seed": seed,
        "val_frac": val_frac,
        "test_frac": test_frac,
        "classes": classes,  # index in this list = integer label
        **split,
    }


def load_split(root: Path = LFW_IMAGES, name: str = "lfw", min_images: int = 5, seed: int = 0, **kw) -> dict:
    """Load the saved split, creating it on first use. Saving it means every
    experiment uses exactly the same train/val/test images."""
    path = SPLITS / f"{name}_min{min_images}_seed{seed}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(build_split(root, min_images, seed=seed, **kw), indent=1))
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- loading + cache


def load_window(path: Path, geom: ImageGeometry) -> np.ndarray:
    """Open one image -> [window, window, 3] uint8 array (RGB, centre square)."""
    img = Image.open(path).convert("RGB")  # force 3 channels (handles grayscale/PNG alpha)
    w, h = img.size
    if min(w, h) != geom.load_size:  # resize only if needed (LFW is already 250px)
        scale = geom.load_size / min(w, h)
        img = img.resize((round(w * scale), round(h * scale)), Image.BILINEAR)
        w, h = img.size
    left, top = (w - geom.window) // 2, (h - geom.window) // 2  # centre the square
    # np.array (not np.asarray) makes a writable copy; torch warns about read-only arrays
    return np.array(img.crop((left, top, left + geom.window, top + geom.window)), dtype=np.uint8)


def build_cache(
    split: dict, name: str = "lfw", geom: ImageGeometry = ImageGeometry(), root: Path | None = None
) -> tuple[np.ndarray, dict[str, int]]:
    """Load every image in the split once. Returns (images[N, W, W, 3], {relpath: row}).
    `root` overrides where the images are read from (e.g. a re-aligned copy with the same file names)."""
    root = Path(root) if root else Path(split["root"]) if "root" in split else LFW_IMAGES
    files = sorted({f for part in ("train", "val", "test") for f, _ in split[part]})
    index = {f: i for i, f in enumerate(files)}  # look up an image's row by its path
    path = CACHE / f"{name}_min{split['min_images']}_w{geom.window}.npz"

    # ---- reuse the saved cache if it matches these exact files and geometry
    if path.exists():
        z = np.load(path, allow_pickle=False)
        same_geom = "geom" in z and list(z["geom"]) == list(asdict(geom).values())
        if same_geom and list(z["files"]) == files:
            return z["images"], index

    # ---- otherwise build it (slow once, ~30s for LFW)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = np.stack([load_window(root / f, geom) for f in files])
    np.savez(path, images=images, files=np.array(files), geom=np.array(list(asdict(geom).values())))
    return images, index


def channel_stats(windows: Iterable[np.ndarray], geom: ImageGeometry) -> tuple[list[float], list[float]]:
    """Per-channel (R, G, B) mean and std over the centre crop of each window.

    Feed it *training* images only: val/test must never influence any choice.

    Sums in float64. A naive float32 ``x.mean()`` over ~59M values per channel
    silently stalls at 2**24 (adding values < 1 to a float32 that large rounds
    to no change) and returned 0.282 for every channel.
    """
    o = (geom.window - geom.crop) // 2  # offset of the centre crop inside the window
    s, sq, n = np.zeros(3), np.zeros(3), 0  # running sum, sum of squares, pixel count
    for w in windows:  # w is one image [H,W,3] or a chunk of images [N,H,W,3]
        px = w[..., o : o + geom.crop, o : o + geom.crop, :].reshape(-1, 3).astype(np.float64) / 255.0
        s += px.sum(axis=0)
        sq += (px * px).sum(axis=0)
        n += len(px)
    mean = s / n
    std = np.sqrt(sq / n - mean**2)  # variance = E[x^2] - E[x]^2
    return mean.tolist(), std.tolist()


# --------------------------------------------------------------------------- transforms


def train_transform(mean, std, geom: ImageGeometry = ImageGeometry(), hflip: bool = True) -> T.Compose:
    """Augmentation = cheap extra data. Each epoch the model sees a slightly
    different version of each image, so it can't just memorise pixels.
    Set hflip=False for things where left/right matters (text, digits, road signs)."""
    steps = [
        # rotate the larger window *first*, so the crop's corners are real pixels
        # rather than black fill the model never sees at test time
        T.RandomRotation(10),  # small tilt, ±10°
        T.RandomCrop(geom.crop),  # random position inside the window (a shift)
        T.Resize(geom.out_size, antialias=True),  # to model input size
    ]
    if hflip:
        steps.append(T.RandomHorizontalFlip())  # mirror image half the time
    steps += [
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),  # lighting / camera differences
        T.RandomGrayscale(p=0.1),  # occasionally drop colour
        T.ToDtype(torch.float32, scale=True),  # uint8 0..255 -> float 0..1
        T.Normalize(mean, std),  # -> roughly mean 0, std 1 per channel (easier to train)
    ]
    return T.Compose(steps)


def eval_transform(mean, std, geom: ImageGeometry = ImageGeometry()) -> T.Compose:
    """Deterministic (no randomness): the same centre crop, every time."""
    return T.Compose(
        [
            T.CenterCrop(geom.crop),
            T.Resize(geom.out_size, antialias=True),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean, std),
        ]
    )


def denormalize(x: torch.Tensor, mean, std) -> torch.Tensor:
    """Undo Normalize so an image can be plotted. x: [..., 3, H, W]."""
    m = torch.tensor(mean).view(3, 1, 1)  # shape [3,1,1] broadcasts over H and W
    s = torch.tensor(std).view(3, 1, 1)
    return (x * s + m).clamp(0, 1)


# --------------------------------------------------------------------------- dataset


class ImageDataset(Dataset):
    """(image, label) pairs. Two modes:
      - cached:  pass `images` + `index` from build_cache (fast, needs RAM)
      - lazy:    pass `root` + `geom`; each image is read from disk when asked for
    """

    def __init__(
        self,
        items: list[tuple[str, int]],
        transform,
        images: np.ndarray | None = None,
        index: dict[str, int] | None = None,
        root: Path | None = None,
        geom: ImageGeometry = ImageGeometry(),
    ):
        self.files = [f for f, _ in items]  # relative paths
        self.labels = torch.tensor([y for _, y in items], dtype=torch.long)  # integer class per image
        self.transform = transform
        self.root, self.geom = root, geom
        if images is not None:
            rows = [index[f] for f in self.files]
            # HWC uint8 (how images are stored) -> CHW uint8 (what torch expects), done once
            self.images = torch.from_numpy(images[rows]).permute(0, 3, 1, 2).contiguous()
        else:
            self.images = None  # lazy mode

    def __len__(self) -> int:
        return len(self.files)  # DataLoader asks how many items there are

    def __getitem__(self, i: int):
        """Called by the DataLoader for each item it puts in a batch."""
        if self.images is not None:
            img = self.images[i]
        else:
            img = torch.from_numpy(load_window(self.root / self.files[i], self.geom)).permute(2, 0, 1)
        return self.transform(img), self.labels[i]


def cap_per_class(items: list[tuple[str, int]], cap: int, seed: int = 0) -> list[tuple[str, int]]:
    """Keep at most `cap` images per class (randomly chosen, reproducibly)."""
    rng = random.Random(seed)
    by_class: dict[int, list] = {}
    for it in items:  # group items by label
        by_class.setdefault(it[1], []).append(it)
    out = []
    for y in sorted(by_class):
        group = by_class[y]
        out += rng.sample(group, cap) if len(group) > cap else group
    return out


# --------------------------------------------------------------------------- loaders


@dataclass
class Data:
    """Everything a training script needs from the data side."""

    train: DataLoader
    val: DataLoader
    test: DataLoader
    classes: list[str]  # class names; index = label
    mean: list[float]  # normalisation stats (needed again at prediction time)
    std: list[float]
    geom: ImageGeometry = field(default_factory=ImageGeometry)


def make_loaders(
    root: Path = LFW_IMAGES,
    name: str = "lfw",
    min_images: int = 5,
    seed: int = 0,
    batch_size: int = 64,
    imbalance: str = "cap",  # "none" | "cap" | "balanced"
    cap: int = 50,
    geom: ImageGeometry = ImageGeometry(),
    cache: bool = True,
    hflip: bool = True,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> Data:
    """Build train/val/test DataLoaders for a class-folder dataset.

    name:      short id used for the saved split/cache filenames
    imbalance: how to handle some classes having far more images than others
      - "none":     train on everything; big classes dominate the loss.
      - "cap":      drop extra images of over-represented classes (simple, loses data).
      - "balanced": keep everything, but *sample* so each class is equally likely
                    per draw (keeps data, repeats small classes a lot).
    cache:     True = load everything into RAM once (fast). False = read from disk
               every time (for datasets bigger than RAM).
    """
    root = Path(root)
    split = load_split(root, name, min_images, seed, val_frac=val_frac, test_frac=test_frac)

    # ---- image source + normalisation stats (from TRAINING images only)
    train_files = [f for f, _ in split["train"]]
    if cache:
        images, index = build_cache(split, name, geom)
        rows = [index[f] for f in train_files]
        chunks = (images[rows[i : i + 256]] for i in range(0, len(rows), 256))  # 256 at a time saves RAM
        mean, std = channel_stats(chunks, geom)
        src = {"images": images, "index": index}
    else:
        sample = random.Random(seed).sample(train_files, min(2000, len(train_files)))  # a sample is plenty
        mean, std = channel_stats((load_window(root / f, geom) for f in sample), geom)
        src = {"root": root, "geom": geom}

    # ---- optional: limit images per class
    train_items = split["train"]
    if imbalance == "cap":
        train_items = cap_per_class(train_items, cap, seed)

    # ---- datasets: random augmentation for train, fixed crop for val/test
    train_ds = ImageDataset(train_items, train_transform(mean, std, geom, hflip), **src)
    eval_tf = eval_transform(mean, std, geom)
    val_ds = ImageDataset(split["val"], eval_tf, **src)
    test_ds = ImageDataset(split["test"], eval_tf, **src)

    # ---- training loader: shuffled, or class-balanced sampling
    g = torch.Generator().manual_seed(seed)  # reproducible shuffling
    if imbalance == "balanced":
        counts = torch.bincount(train_ds.labels, minlength=len(split["classes"])).float()
        weights = (1.0 / counts)[train_ds.labels]  # rarer class -> each image more likely
        sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True, generator=g)
        train = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    else:
        train = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

    # num_workers=0 (the default): with cached data the transforms are cheap, and
    # on macOS worker processes start slowly and copy memory. For lazy loading of a
    # big dataset on Linux/GPU, add num_workers=4+ to these DataLoaders.
    return Data(
        train=train,
        val=DataLoader(val_ds, batch_size=256),  # no shuffling needed for evaluation
        test=DataLoader(test_ds, batch_size=256),
        classes=split["classes"],
        mean=mean,
        std=std,
        geom=geom,
    )
