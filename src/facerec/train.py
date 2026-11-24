"""Command-line training script: data + model + engine, wired together.

Works for any "one folder per class" image dataset. Defaults train the LFW
face baseline.

Examples
--------
    # the milestone-2 face baseline
    .venv/bin/python src/facerec/train.py --epochs 30 --name baseline

    # a different dataset (e.g. data/flowers/<class>/*.jpg), 128px, no flips
    .venv/bin/python src/facerec/train.py --data-root data/flowers --name flowers \\
        --load-size 160 --window 150 --crop 140 --img-size 128 --no-hflip

    # milestone 3: ResNet + BatchNorm, AdamW with weight decay, cosine LR schedule
    .venv/bin/python src/facerec/train.py --model resnet --optimizer adamw \\
        --weight-decay 5e-4 --cosine --epochs 60 --name resnet

    # milestone 4: same backbone, ArcFace embeddings
    .venv/bin/python src/facerec/train.py --model resnet_arcface --optimizer adamw \\
        --weight-decay 5e-4 --cosine --epochs 60 --name resnet_arcface

    # see every option
    .venv/bin/python src/facerec/train.py --help
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from facerec.data import LFW_IMAGES, ImageGeometry, make_loaders
from facerec.engine import build_optimizer, fit, pick_device, seed_everything
from facerec.models import MODELS, build_model, count_params

RUNS = Path(__file__).resolve().parents[2] / "runs"  # results go in runs/<name>/


def parse_args() -> argparse.Namespace:
    """Every setting can be changed from the command line, so experiments don't need code edits."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # ---- data
    p.add_argument("--data-root", type=Path, default=LFW_IMAGES, help="folder containing one sub-folder per class")
    p.add_argument("--dataset-name", default=None, help="id for split/cache files (default: lfw, or the folder name)")
    p.add_argument("--min-images", type=int, default=5, help="skip classes with fewer images than this")
    p.add_argument("--imbalance", choices=["none", "cap", "balanced"], default="cap")
    p.add_argument("--cap", type=int, default=50, help="max training images per class when --imbalance cap")
    p.add_argument("--no-cache", action="store_true", help="read images from disk each time (huge datasets)")
    p.add_argument("--no-hflip", action="store_true", help="disable horizontal-flip augmentation")

    # ---- image geometry (see ImageGeometry in data.py)
    p.add_argument("--load-size", type=int, default=250, help="resize shorter side to this")
    p.add_argument("--window", type=int, default=136, help="centre square kept for augmentation")
    p.add_argument("--crop", type=int, default=120, help="crop taken from the window")
    p.add_argument("--img-size", type=int, default=112, help="model input size")

    # ---- model
    p.add_argument("--model", choices=sorted(MODELS), default="simple_cnn")
    p.add_argument("--batch-norm", action="store_true", help="add BatchNorm after each conv")
    p.add_argument("--global-pool", action="store_true", help="average-pool features instead of flattening")
    p.add_argument("--dropout", type=float, default=None, help="default: 0.5 for simple_cnn, 0.2 for resnets")
    p.add_argument("--embedding-dim", type=int, default=128, help="resnet*: size of the face embedding")
    p.add_argument("--arcface-s", type=float, default=30.0, help="resnet_arcface: logit scale")
    p.add_argument("--arcface-m", type=float, default=0.3, help="resnet_arcface: angular margin (radians)")

    # ---- optimisation
    p.add_argument("--epochs", type=int, default=30, help="full passes over the training data")
    p.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adam")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate: size of each update step")
    p.add_argument("--weight-decay", type=float, default=0.0, help="penalty on large weights (regularisation)")
    p.add_argument("--batch-size", type=int, default=64, help="images per update step")
    p.add_argument("--cosine", action="store_true", help="smoothly lower the LR to ~0 over training")
    p.add_argument("--patience", type=int, default=None, help="stop early after N epochs without improvement")
    p.add_argument("--init", type=Path, default=None, help="start from this checkpoint's weights (fine-tuning)")
    p.add_argument("--align", choices=["box", "landmark"], default="box",
                   help="how the training faces were aligned; stored in the checkpoint so the app and evaluation match it")

    # ---- bookkeeping
    p.add_argument("--name", default="baseline", help="experiment name -> runs/<name>/")
    p.add_argument("--seed", type=int, default=0, help="random seed (same seed = repeatable run)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)  # repeatable runs
    device = pick_device()  # Mac GPU if available

    # ---- data: loaders + class names + normalisation stats
    name = args.dataset_name or ("lfw" if args.data_root == LFW_IMAGES else args.data_root.name)
    geom = ImageGeometry(args.load_size, args.window, args.crop, args.img_size)
    data = make_loaders(
        root=args.data_root,
        name=name,
        min_images=args.min_images,
        seed=args.seed,
        batch_size=args.batch_size,
        imbalance=args.imbalance,
        cap=args.cap,
        geom=geom,
        cache=not args.no_cache,
        hflip=not args.no_hflip,
    )
    num_classes = len(data.classes)  # from the data, never hard-coded

    # ---- model: settings collected in one dict so the checkpoint can rebuild it later.
    # Each model builder ignores the options that don't apply to it.
    dropout = args.dropout if args.dropout is not None else (0.5 if args.model == "simple_cnn" else 0.2)
    model_kwargs = dict(
        num_classes=num_classes,
        input_size=args.img_size,
        dropout=dropout,
        batch_norm=args.batch_norm,
        global_pool=args.global_pool,
        embedding_dim=args.embedding_dim,
        arcface_s=args.arcface_s,
        arcface_m=args.arcface_m,
    )
    model = build_model(args.model, **model_kwargs)
    if args.init:
        # Fine-tuning: copy every learned weight whose shape still fits. The final
        # class layer usually doesn't (different number of people), so it starts fresh,
        # but the backbone keeps everything it already knows about faces.
        old = torch.load(args.init, map_location="cpu", weights_only=False)["model"]
        mine = model.state_dict()
        fits = {k: v for k, v in old.items() if k in mine and v.shape == mine[k].shape}
        model.load_state_dict(fits, strict=False)
        print(f"init from {args.init}: loaded {len(fits)}/{len(mine)} tensors (skipped: {sorted(set(mine) - set(fits))})")
    model = model.to(device)  # .to(device): weights onto the GPU
    print(f"{args.model}: {count_params(model):,} params | {num_classes} classes | device {device}")

    # ---- how to learn
    loss_fn = nn.CrossEntropyLoss()  # standard loss for "pick one of N classes" (ArcFace too: it only changes the logits)
    optimizer = build_optimizer(model, args.optimizer, args.lr, args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) if args.cosine else None

    # ---- train (validation only; the test set is never touched here)
    fit(
        model,
        data.train,
        data.val,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        epochs=args.epochs,
        out_dir=RUNS / args.name,
        num_classes=num_classes,
        monitor="balanced",
        scheduler=scheduler,
        patience=args.patience,
        # Everything needed to use best.pt later (e.g. in the web app) without this script:
        checkpoint_extra={
            "model_name": args.model,
            "model_kwargs": model_kwargs,
            "classes": data.classes,
            "mean": data.mean,
            "std": data.std,
            "geom": vars(data.geom),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        },
    )


if __name__ == "__main__":  # only runs when executed as a script, not when imported
    main()
