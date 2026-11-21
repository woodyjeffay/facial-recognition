"""Model definitions.

A CNN (convolutional neural network) for classification has two parts:
  1. Feature extractor: stacked convolution layers that turn pixels into
     features (edges -> textures -> parts like eyes -> whole objects).
  2. Classifier: turns those features into one score per class.

Reuse for other tasks
---------------------
Nothing in here is face-specific. ``SimpleCNN`` works for any image
classification problem: set ``num_classes``, ``in_channels`` (1 for grayscale,
3 for colour) and ``input_size`` to match your images.

To add a new architecture, write an ``nn.Module`` and register it in
``MODELS`` at the bottom. ``build_model("name", ...)`` (and the ``--model``
flag in train.py) will then find it.

Models
------
simple_cnn      milestone 2 baseline (plain CNN + softmax)
resnet          milestone 3: residual network + BatchNorm + softmax
resnet_arcface  milestone 4: same backbone, 128-d embedding, ArcFace margin head

Every model has ``embed(x)``, which returns a feature vector per image. The
gallery and the web app use it to compare faces by similarity.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


# --------------------------------------------------------------------------- building blocks


def conv_block(in_ch: int, out_ch: int, batch_norm: bool = False) -> nn.Sequential:
    """One "conv -> (batchnorm) -> ReLU -> pool" step. Halves height and width."""
    layers = [
        # Learns `out_ch` 3x3 filters that slide over the image.
        # padding=1 adds a 1-pixel border so height/width stay the same.
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
    ]
    if batch_norm:
        # Re-centres each channel's values per batch -> faster, more stable
        # training. Off by default so the baseline matches milestone 2.
        layers.append(nn.BatchNorm2d(out_ch))
    layers += [
        # Zero out negatives. Without a non-linearity, stacked layers collapse
        # into one big linear function.
        nn.ReLU(inplace=True),
        # Keep the max of each 2x2 patch: halves H and W, adds a little
        # tolerance to small shifts.
        nn.MaxPool2d(2),
    ]
    return nn.Sequential(*layers)  # chain the layers: output of one feeds the next


# --------------------------------------------------------------------------- models


class SimpleCNN(nn.Module):
    """Plain CNN: N conv blocks, then a fully-connected classifier.

    Defaults reproduce the milestone-2 baseline exactly (3,708,647 parameters
    for 423 classes).

    Args:
        num_classes: how many categories to predict (one output score each).
        in_channels: 3 for RGB images, 1 for grayscale.
        channels:    output channels of each conv block. One block per entry.
                     Each block halves the image size.
        input_size:  height/width of the (square) input images.
        hidden:      size of the hidden fully-connected layer.
        dropout:     fraction of hidden values zeroed during training.
        batch_norm:  add BatchNorm after each conv.
        global_pool: average each feature map to 1x1 instead of flattening.
                     Far fewer parameters and works with any input size.
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        input_size: int = 112,
        hidden: int = 256,
        dropout: float = 0.5,
        batch_norm: bool = False,
        global_pool: bool = False,
    ):
        # Must come first: sets up PyTorch's bookkeeping so every layer we
        # assign to `self` gets registered (and its weights found by the optimiser).
        super().__init__()

        # ---- feature extractor: one conv_block per entry in `channels`
        blocks = []
        prev = in_channels  # the first block takes the raw image channels
        for ch in channels:
            blocks.append(conv_block(prev, ch, batch_norm))
            prev = ch  # the next block's input = this block's output
        self.features = nn.Sequential(*blocks)

        # ---- work out how many numbers come out of the feature extractor
        if global_pool:
            # AdaptiveAvgPool2d(1) averages each channel's map to a single
            # number, so the output is just `prev` numbers, whatever the input size.
            to_vector = [nn.AdaptiveAvgPool2d(1), nn.Flatten()]
            feat_dim = prev
        else:
            # Each block halves the size: 112 -> 56 -> 28 -> 14 -> 7.
            side = input_size // 2 ** len(channels)
            if side < 1 or input_size % 2 ** len(channels):
                raise ValueError(f"input_size {input_size} can't be halved {len(channels)} times evenly")
            # Flatten turns [channels, side, side] into one long vector.
            to_vector = [nn.Flatten()]
            feat_dim = prev * side * side  # e.g. 256 * 7 * 7 = 12,544

        # ---- classifier: features -> one score (logit) per class
        self.classifier = nn.Sequential(
            *to_vector,
            nn.Linear(feat_dim, hidden),  # fully connected: every input to every output
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),  # randomly zero values while training (off in eval mode)
            # Raw scores, no softmax. CrossEntropyLoss applies softmax itself.
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, in_channels, H, W] -> [batch, num_classes] scores.
        Called for you when you write `model(x)`."""
        return self.classifier(self.features(x))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Feature vector for similarity search: everything except the final
        layer (the 256-d hidden layer). Lets the baseline work in the gallery too."""
        return self.classifier[:-1](self.features(x))  # Sequential supports slicing


# --------------------------------------------------------------------------- ResNet (milestone 3)


class BasicBlock(nn.Module):
    """Residual block: output = ReLU( F(x) + shortcut(x) ).

    F is two 3x3 convs. The "+ x" shortcut is the key idea of ResNets: each
    block only has to learn a *correction* to its input, and gradients flow
    straight back through the shortcut. That makes deeper networks trainable.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        # main path: conv -> BN -> ReLU -> conv -> BN
        # stride=2 on the first conv halves H and W (replaces max-pooling)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)  # BN has its own bias
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        # shortcut: identity if shapes match, else a 1x1 conv to match channels/size
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.shortcut(x))  # add the input back, then ReLU


class ResNetBackbone(nn.Module):
    """Image -> feature vector. A small ResNet-18-style network.

    For 112px input with default settings:
      stem  conv 3x3 stride 2      -> 32 x 56 x 56
      stage 1 (2 blocks)           -> 32 x 56 x 56
      stage 2 (2 blocks, stride 2) -> 64 x 28 x 28
      stage 3 (2 blocks, stride 2) -> 128 x 14 x 14
      stage 4 (2 blocks, stride 2) -> 256 x 7 x 7
      global average pool          -> 256
    Works with any input size thanks to the global pool.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        blocks: tuple[int, ...] = (2, 2, 2, 2),
    ):
        super().__init__()
        # stem: a quick downsample so the expensive stages run on smaller images
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        )
        # stages: the first keeps size, the rest halve it (stride 2) and change channel count
        layers, prev = [], channels[0]
        for i, (ch, n) in enumerate(zip(channels, blocks)):
            for j in range(n):
                stride = 2 if (i > 0 and j == 0) else 1
                layers.append(BasicBlock(prev, ch, stride))
                prev = ch
        self.stages = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)  # average each channel's map to one number
        self.out_dim = prev  # length of the feature vector we output

        # Start each block's last BN at zero, so every residual block begins as
        # (almost) the identity function. A known trick that helps early training.
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.stages(self.stem(x))).flatten(1)  # [batch, out_dim]


# --------------------------------------------------------------------------- embedding model (milestone 4)


class EmbeddingNet(nn.Module):
    """backbone -> embedding (e.g. 128-d) -> head (class scores).

    head="linear":  ordinary softmax classifier on top of the embedding.
    head="arcface": angular-margin head (see losses.py). It needs the labels
                    during training, so the engine calls model(x, y).

    Use .embed(x) to get L2-normalised embeddings for similarity search. Two
    photos of the same person should give embeddings with high cosine similarity.
    """

    def __init__(
        self,
        num_classes: int,
        backbone: nn.Module | None = None,
        embedding_dim: int = 128,
        head: str = "linear",
        dropout: float = 0.2,
        arcface_s: float = 30.0,
        arcface_m: float = 0.3,
    ):
        super().__init__()
        self.backbone = backbone or ResNetBackbone()
        # "BN-Dropout-FC-BN" neck, as in the ArcFace paper
        self.neck = nn.Sequential(
            nn.BatchNorm1d(self.backbone.out_dim),
            nn.Dropout(dropout),
            nn.Linear(self.backbone.out_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )
        self.head_type = head
        if head == "arcface":
            from facerec.losses import ArcFaceHead  # local import: losses.py is optional for other models

            self.head = ArcFaceHead(embedding_dim, num_classes, arcface_s, arcface_m)
        elif head == "linear":
            self.head = nn.Linear(embedding_dim, num_classes)
        else:
            raise ValueError(f"unknown head {head!r}")

    @property
    def wants_labels(self) -> bool:
        """True if forward() needs the labels while training (ArcFace margin)."""
        return self.head_type == "arcface"

    def raw_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.neck(self.backbone(x))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """L2-normalised embedding: length-1 vectors, so dot product = cosine similarity."""
        return F.normalize(self.raw_embedding(x), dim=1)

    def forward(self, x: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        e = self.raw_embedding(x)
        if self.head_type == "arcface":
            # margin only while training; evaluation gets plain scaled cosines
            return self.head(e, labels if self.training else None)
        return self.head(e)


# --------------------------------------------------------------------------- registry


def resnet(num_classes: int, dropout: float = 0.2, embedding_dim: int = 128, **kw) -> EmbeddingNet:
    """Milestone 3: ResNet + ordinary softmax classifier."""
    return EmbeddingNet(num_classes, ResNetBackbone(), embedding_dim, "linear", dropout)


def resnet_arcface(
    num_classes: int,
    dropout: float = 0.2,
    embedding_dim: int = 128,
    arcface_s: float = 30.0,
    arcface_m: float = 0.3,
    **kw,
) -> EmbeddingNet:
    """Milestone 4: ResNet + ArcFace margin head (embeddings for the gallery)."""
    return EmbeddingNet(num_classes, ResNetBackbone(), embedding_dim, "arcface", dropout, arcface_s, arcface_m)


def simple_cnn(num_classes: int, **kw) -> SimpleCNN:
    """Milestone 2 baseline. Ignores options that only apply to other models."""
    allowed = {"in_channels", "channels", "input_size", "hidden", "dropout", "batch_norm", "global_pool"}
    return SimpleCNN(num_classes, **{k: v for k, v in kw.items() if k in allowed})


# Name -> function that builds the model. Add new architectures here to make them
# available everywhere (train.py --model, the evaluation script, the web app).
MODELS: dict[str, callable] = {
    "simple_cnn": simple_cnn,
    "resnet": resnet,
    "resnet_arcface": resnet_arcface,
}


def build_model(name: str, **kwargs) -> nn.Module:
    """Create a model by name, e.g. build_model("simple_cnn", num_classes=10)."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**kwargs)


def count_params(model: nn.Module) -> int:
    """Total number of learnable numbers (weights + biases) in a model."""
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- self-test

if __name__ == "__main__":
    # Quick shape check with a fake batch of 8 random "images".
    model = build_model("simple_cnn", num_classes=423)
    x = torch.randn(8, 3, 112, 112)
    print(model(x).shape)  # expect torch.Size([8, 423])
    print(f"{count_params(model):,} parameters")  # expect 3,708,647
    small = build_model("simple_cnn", num_classes=423, global_pool=True)
    print(f"{count_params(small):,} parameters with global_pool=True")
    for name in ("resnet", "resnet_arcface"):
        m = build_model(name, num_classes=423).eval()
        print(f"{name}: logits {tuple(m(x).shape)}, embedding {tuple(m.embed(x).shape)}, {count_params(m):,} parameters")
