"""Generic training engine: the parts of ML that are the same for every task.

Nothing here knows about faces or LFW. Give it any PyTorch classification model
and DataLoaders that yield (inputs, integer_labels), and it will train,
evaluate, save the best checkpoint, and plot the learning curves.

Typical use
-----------
    device = pick_device()
    model = build_model("simple_cnn", num_classes=10).to(device)
    history = fit(
        model, train_loader, val_loader,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        device=device, epochs=20, out_dir=Path("runs/my_experiment"),
        num_classes=10,
    )
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")  # draw plots to files, never open a window (must precede pyplot import)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


# --------------------------------------------------------------------------- setup helpers


def pick_device() -> torch.device:
    """Best available hardware: Apple GPU (mps), NVIDIA GPU (cuda), else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Fix every random number generator so reruns give (nearly) the same result.
    Needed for fair comparisons: otherwise a "better" setting may just be a luckier start."""
    random.seed(seed)  # Python's own `random`
    np.random.seed(seed)  # NumPy
    torch.manual_seed(seed)  # PyTorch (CPU and GPU)


def build_optimizer(model: nn.Module, name: str = "adam", lr: float = 1e-3, weight_decay: float = 0.0):
    """adam:  adaptive step sizes; forgiving, a good default.
    adamw: Adam with weight decay done properly (decoupled). Best when using weight decay.
    sgd:   plain SGD with momentum; often generalises well but needs a tuned LR (try 0.05)."""
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    raise ValueError(f"unknown optimizer {name!r}")


# --------------------------------------------------------------------------- one epoch


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Callable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """One full pass over the training data. Returns (mean loss, accuracy).

    The accuracy is measured while the weights are changing and with
    augmentation/dropout on, so it's a rough signal, not the real number.
    """
    model.train()  # training mode: Dropout on, BatchNorm uses batch statistics

    total_loss, correct, n = 0.0, 0, 0  # running totals for epoch averages
    for x, y in loader:  # one batch at a time: x = inputs, y = correct labels
        x, y = x.to(device), y.to(device)  # move the batch to the same device as the model

        # forward pass: [batch, num_classes] raw scores. Margin heads (ArcFace)
        # need the true labels during training, so pass them in if the model asks.
        logits = model(x, y) if getattr(model, "wants_labels", False) else model(x)
        loss = loss_fn(logits, y)  # how wrong were we? (one number for the batch)

        # ---- the learning step
        optimizer.zero_grad()  # clear old gradients (PyTorch adds them up by default)
        loss.backward()  # backprop: compute d(loss)/d(parameter) for every weight
        optimizer.step()  # nudge every weight a little downhill

        # ---- bookkeeping (weighted by batch size: the last batch is usually smaller)
        total_loss += loss.item() * len(y)  # .item() turns a 1-element tensor into a Python float
        correct += (logits.argmax(dim=1) == y).sum().item()  # highest score = prediction
        n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()  # don't record operations for backprop: faster, less memory
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Callable,
    device: torch.device,
    num_classes: int,
    topk: int = 5,
) -> dict[str, float]:
    """Measure a classifier without training it.

    Returns a dict with:
      loss      - mean loss
      top1      - fraction where the best guess is right
      top{k}    - fraction where the right answer is in the k best guesses
      balanced  - accuracy computed per class, then averaged. Every class counts
                  equally, so one huge class can't inflate the score.
    """
    model.eval()  # evaluation mode: Dropout off, BatchNorm uses its stored statistics
    k = min(topk, num_classes)  # can't take top-5 of a 3-class problem

    total_loss, top1, topk_hits, n = 0.0, 0, 0, 0
    class_correct = torch.zeros(num_classes)  # per class: how many we got right
    class_total = torch.zeros(num_classes)  # per class: how many we saw

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item() * len(y)

        # k highest-scoring classes per input, best first: shape [batch, k]
        top_pred = logits.topk(k, dim=1).indices
        hit1 = top_pred[:, 0] == y  # was the best guess correct?
        top1 += hit1.sum().item()
        # y[:, None] reshapes [batch] -> [batch, 1] so it compares against all k guesses
        topk_hits += (top_pred == y[:, None]).any(dim=1).sum().item()

        # per-class tallies (done on CPU: tiny, and some ops are flaky on Apple GPUs)
        y_cpu, hit_cpu = y.cpu(), hit1.cpu().float()
        class_total += torch.bincount(y_cpu, minlength=num_classes)  # count of each label
        class_correct += torch.bincount(y_cpu, weights=hit_cpu, minlength=num_classes)  # correct per label
        n += len(y)

    seen = class_total > 0  # ignore classes absent from this loader (avoids 0/0)
    return {
        "loss": total_loss / n,
        "top1": top1 / n,
        f"top{k}": topk_hits / n,
        "balanced": (class_correct[seen] / class_total[seen]).mean().item(),
    }


def embed_flip(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Embedding averaged with that of the mirror image ("test-time augmentation").
    A face and its reflection are the same person, so averaging both views
    smooths out quirks of either one. It usually helps a little, and costs 2x compute."""
    return F.normalize(model.embed(x), dim=1) + F.normalize(model.embed(x.flip(3)), dim=1)  # flip(3) = left-right


@torch.no_grad()
def embed_loader(model: nn.Module, loader: DataLoader, device: torch.device, flip: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Run model.embed() over a whole loader (with flip averaging by default).
    Returns (embeddings [N, D], L2-normalised on CPU; labels [N])."""
    model.eval()
    embs, labels = [], []
    for x, y in loader:
        x = x.to(device)
        e = embed_flip(model, x) if flip else model.embed(x)
        embs.append(torch.nn.functional.normalize(e, dim=1).cpu())  # length 1: dot product = cosine
        labels.append(y)
    return torch.cat(embs), torch.cat(labels)


# --------------------------------------------------------------------------- checkpoints


def save_checkpoint(path: Path, model: nn.Module, **extra: Any) -> None:
    """Save the weights plus anything needed to use them later
    (class names, normalisation stats, settings...), all in one file."""
    torch.save({"model": model.state_dict(), **extra}, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> dict:
    """Load a checkpoint dict. Rebuild the model, then call
    model.load_state_dict(ckpt["model"])."""
    return torch.load(path, map_location=device, weights_only=False)


def load_model(path: Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild a model from a train.py checkpoint, ready for inference (eval mode).
    Returns (model, checkpoint dict). The dict holds the classes, mean/std, geometry, etc."""
    from facerec.models import build_model  # local import keeps engine.py independent of models.py

    ckpt = load_checkpoint(path, device)
    model = build_model(ckpt.get("model_name", "simple_cnn"), **ckpt.get("model_kwargs", {"num_classes": len(ckpt["classes"])}))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


# --------------------------------------------------------------------------- full training run


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_fn: Callable,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    out_dir: Path,
    num_classes: int,
    monitor: str = "balanced",
    scheduler: Any = None,
    patience: int | None = None,
    checkpoint_extra: dict | None = None,
) -> list[dict]:
    """Train for `epochs`, evaluating on validation after each one.

    Saves into out_dir:
      best.pt       - weights from the epoch with the highest val `monitor` metric
      history.json  - every epoch's numbers (compare runs without retraining)
      curves.png    - loss and accuracy plots

    Args:
        monitor:   which val metric decides "best" (higher = better).
        scheduler: optional LR scheduler, stepped once per epoch.
        patience:  stop early if `monitor` hasn't improved for this many epochs.
        checkpoint_extra: extra info stored in best.pt (e.g. class names).
    """
    out_dir.mkdir(parents=True, exist_ok=True)  # one folder per experiment
    history: list[dict] = []
    best, best_epoch = -float("inf"), 0

    for epoch in range(1, epochs + 1):
        t = time.perf_counter()  # time each epoch

        # ---- learn, then measure on data the model never trains on
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val = evaluate(model, val_loader, loss_fn, device, num_classes)
        if scheduler is not None:
            scheduler.step()  # e.g. lower the learning rate over time

        # ---- record: val metrics get a "val_" prefix (loss -> val_loss, ...)
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "train_acc": train_acc,
            **{f"val_{k}": v for k, v in val.items()},
        }
        history.append(row)

        # ---- one aligned log line per epoch (:6.1% = percent, 1 decimal, 6 wide)
        metrics = " ".join(f"{k} {v:6.1%}" for k, v in val.items() if k != "loss")
        print(
            f"epoch {epoch:3d} | train loss {train_loss:.3f} acc {train_acc:6.1%} | "
            f"val loss {val['loss']:.3f} {metrics} | {time.perf_counter() - t:.0f}s",
            flush=True,  # print immediately, even when output goes to a file
        )

        # ---- keep the best model, not the last (later epochs may be overfit)
        if val[monitor] > best:
            best, best_epoch = val[monitor], epoch
            save_checkpoint(out_dir / "best.pt", model, epoch=epoch, **(checkpoint_extra or {}))

        # ---- early stopping: give up if no improvement for `patience` epochs
        if patience is not None and epoch - best_epoch >= patience:
            print(f"no {monitor} improvement for {patience} epochs; stopping early")
            break

    # ---- save the record and the plot
    (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    plot_history(history, out_dir / "curves.png")
    print(f"best val {monitor} {best:.1%} at epoch {best_epoch} -> {out_dir / 'best.pt'}")
    return history


# --------------------------------------------------------------------------- plotting


def plot_history(history: list[dict], path: Path) -> None:
    """Two charts side by side: loss (left) and accuracy (right), train vs val.
    The gap between train and val lines is overfitting made visible."""
    ep = [h["epoch"] for h in history]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))

    # left: loss
    a.plot(ep, [h["train_loss"] for h in history], label="train")
    a.plot(ep, [h["val_loss"] for h in history], label="val")
    a.set_title("loss")
    a.set_xlabel("epoch")
    a.legend()

    # right: training accuracy + every validation accuracy metric we recorded
    b.plot(ep, [h["train_acc"] for h in history], label="train top-1")
    for key in history[0]:
        if key.startswith("val_") and key != "val_loss":
            style = "--" if key.startswith("val_top") and key != "val_top1" else "-"
            b.plot(ep, [h[key] for h in history], label=key.replace("_", " "), linestyle=style)
    b.set_title("accuracy")
    b.set_xlabel("epoch")
    b.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)  # free memory
