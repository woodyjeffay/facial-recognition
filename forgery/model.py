"""Generator (U-Net refiner) and discriminator (PatchGAN), both for 128x128 RGB in [-1, 1]."""
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

SIZE = 128


def down(cin, cout, norm=True):
    layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)]
    if norm:
        layers.append(nn.InstanceNorm2d(cout, affine=True))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


def up(cin, cout, dropout=False):
    layers = [nn.Upsample(scale_factor=2, mode="nearest"),  # avoids checkerboard artefacts
              nn.Conv2d(cin, cout, 3, 1, 1, bias=False),
              nn.InstanceNorm2d(cout, affine=True), nn.ReLU(inplace=True)]
    if dropout:
        layers.append(nn.Dropout(0.3))
    return nn.Sequential(*layers)


class Generator(nn.Module):
    """U-Net: 128 -> 4 and back, with skip connections. Predicts the whole painting."""

    def __init__(self, c=48):
        super().__init__()
        ch = [c, c * 2, c * 4, c * 8, c * 8, c * 8]  # 64, 32, 16, 8, 4, 2
        self.downs = nn.ModuleList([down(3, ch[0], norm=False)] +
                                   [down(ch[i], ch[i + 1]) for i in range(len(ch) - 1)])
        self.ups = nn.ModuleList()
        for i in range(len(ch) - 1, 0, -1):
            cin = ch[i] if i == len(ch) - 1 else ch[i] * 2
            self.ups.append(up(cin, ch[i - 1], dropout=i >= len(ch) - 2))
        self.out = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                 nn.Conv2d(ch[0] * 2, 3, 3, 1, 1), nn.Tanh())

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
        skips.pop()
        for u in self.ups:
            x = torch.cat([u(x), skips.pop()], 1)
        return self.out(x)


class Discriminator(nn.Module):
    """Unconditional PatchGAN: looks only at the image, so it answers 'is this a real
    classical painting?'. Returns a map of logits, one per ~46px patch."""

    def __init__(self, c=64):
        super().__init__()
        sn = spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, c, 4, 2, 1)), nn.LeakyReLU(0.2, True),          # 64
            sn(nn.Conv2d(c, c * 2, 4, 2, 1)), nn.LeakyReLU(0.2, True),      # 32
            sn(nn.Conv2d(c * 2, c * 4, 4, 2, 1)), nn.LeakyReLU(0.2, True),  # 16
            sn(nn.Conv2d(c * 4, c * 8, 4, 1, 1)), nn.LeakyReLU(0.2, True),  # 15
            sn(nn.Conv2d(c * 8, 1, 4, 1, 1)),                               # 14
        )

    def forward(self, x, feats=False):
        """Patch logits; with feats=True also the activations after each LeakyReLU
        (used for the feature-matching loss)."""
        fs = []
        for layer in self.net:
            x = layer(x)
            if isinstance(layer, nn.LeakyReLU):
                fs.append(x)
        return (x, fs) if feats else x

    @torch.no_grad()
    def p_real(self, x):
        """Probability-like score in [0, 1]: mean over patches of sigmoid(logit)."""
        return torch.sigmoid(self(x)).mean(dim=(1, 2, 3))


@torch.no_grad()
def refine_step(G, x, eta=0.15):
    """One iteration of forging: move the current image a step toward G's painting of it."""
    return (1 - eta) * x + eta * G(x)
