"""Margin-based classification heads for learning embeddings.

Why not plain softmax?
----------------------
A softmax classifier only needs each class to be *separable*: the right class
must score highest. Face recognition needs more. Photos of the same person
should sit *close together* and different people *far apart*, so that a person
the model never trained on can still be matched by distance.

ArcFace (Deng et al., 2019) does this:
  1. Normalise the embedding e and every class weight w_j to length 1, so the
     logit becomes cos(angle between e and w_j). Only direction matters.
  2. While training, add a margin m to the angle of the *correct* class:
     cos(θ + m). The model must get the correct class within a tighter angle
     than plain softmax would need. That squeezes each class into a tight cone
     and pushes classes apart.
  3. Multiply by a scale s (cosines live in [-1, 1], too small for softmax to
     become confident).

At evaluation time there is no margin: logits = s * cos(θ). You can still read
off a predicted class, and the normalised embedding is what goes in the gallery.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ArcFaceHead(nn.Module):
    """Additive angular margin head.

    Args:
        embedding_dim: size of the incoming embedding.
        num_classes:   number of identities in training.
        s: scale applied to cosines. 30 is a common choice for a few hundred
           classes; the paper uses 64 for 85k classes.
        m: angular margin in radians (0.5 ≈ 28.6° in the paper). Smaller is
           easier to train from scratch on small data; 0.3 is a safe start.
    """

    def __init__(self, embedding_dim: int, num_classes: int, s: float = 30.0, m: float = 0.3):
        super().__init__()
        # One learnable "centre direction" per class, shape [num_classes, embedding_dim]
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)  # sensible random starting directions
        self.s, self.m = s, m
        # Pre-computed constants for cos(θ + m) = cos θ·cos m − sin θ·sin m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        # Past θ > π − m, cos(θ + m) would start *increasing* again (wrong direction).
        # There we fall back to a linear penalty (the standard ArcFace trick).
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, emb: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        """emb: [batch, D]. labels: [batch] during training, None for evaluation."""
        # cosine similarity between each embedding and each class centre: [batch, num_classes]
        cos = F.linear(F.normalize(emb), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)
        if labels is None:
            return self.s * cos  # evaluation: no margin

        # ---- training: replace the correct class's cos θ with cos(θ + m)
        sin = torch.sqrt(1.0 - cos**2)  # sin θ from cos θ (θ is in [0, π], so sin ≥ 0)
        cos_margin = cos * self.cos_m - sin * self.sin_m  # cos(θ + m)
        cos_margin = torch.where(cos > self.th, cos_margin, cos - self.mm)  # stay monotonic
        one_hot = F.one_hot(labels, num_classes=cos.shape[1]).bool()  # True at the correct class only
        logits = torch.where(one_hot, cos_margin, cos)  # margin on the target, plain cos elsewhere
        return self.s * logits
