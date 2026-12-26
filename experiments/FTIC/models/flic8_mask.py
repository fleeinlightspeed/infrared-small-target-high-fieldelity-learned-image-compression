"""Detector preprocessing and half-resolution mask conditioning for FLIC8."""

import torch
from torch import nn
from torch.nn import functional as F


class HDNetMask(nn.Module):
    """Convert a codec RGB tensor in [0, 1] to aligned HDNet probabilities."""

    def __init__(self, hdnet):
        super().__init__()
        self.hdnet = hdnet
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, x):
        image = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        logits = self.hdnet((image - self.mean) / self.std, False)[1]
        if isinstance(logits, (list, tuple)):
            logits = logits[-1]
        if logits.shape != (x.shape[0], 1, 256, 256):
            raise ValueError(f"Unexpected HDNet logits shape {tuple(logits.shape)}")
        return F.interpolate(logits.sigmoid(), size=x.shape[-2:], mode="bilinear",
                             align_corners=False)


class MaskModulation(nn.Module):
    def __init__(self, channels, hidden=16):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(1, hidden, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(hidden, 2 * channels, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features, mask):
        pooled = F.max_pool2d(mask, 2)
        if pooled.shape != (features.shape[0], 1, *features.shape[-2:]):
            raise ValueError("Expected an aligned single-channel mask at input resolution")
        gain, bias = self.head(pooled).chunk(2, dim=1)
        return features * (1 + gain) + bias
