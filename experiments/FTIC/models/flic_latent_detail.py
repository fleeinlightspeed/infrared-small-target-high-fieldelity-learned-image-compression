"""Encoder-only local detail residual for FLIC's pre-quantization latent."""

import torch
from torch import nn
from torch.nn import functional as F


class LatentDetailEncoder(nn.Module):
    """Wrap FLIC analysis with an aligned, optionally spatially gated residual."""

    stride = 16

    def __init__(self, analysis, latent_channels=320, *, spatial_gate=True, width=32):
        super().__init__()
        self.analysis = analysis
        self.spatial_gate = spatial_gate
        self.input_projection = nn.Conv2d(self.stride**2, width, 1)
        self.context = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.residual_projection = nn.Conv2d(width, latent_channels, 1)
        self.gate_projection = nn.Conv2d(width + latent_channels, 1, 1)
        nn.init.zeros_(self.residual_projection.weight)
        nn.init.zeros_(self.residual_projection.bias)
        nn.init.zeros_(self.gate_projection.weight)
        nn.init.zeros_(self.gate_projection.bias)
        self.gate_logits = None

    @staticmethod
    def local_contrast(x):
        gray = x.mean(dim=1, keepdim=True)
        padded = F.pad(gray, (4, 4, 4, 4), mode="reflect")
        center = padded[..., 3:-3, 3:-3]
        ring_mean = (81 * F.avg_pool2d(padded, 9, 1) - 9 * F.avg_pool2d(center, 3, 1)) / 72
        ring_square = (
            81 * F.avg_pool2d(padded.square(), 9, 1)
            - 9 * F.avg_pool2d(center.square(), 3, 1)
        ) / 72
        ring_var = (ring_square - ring_mean.square()).clamp_min(0)
        return ((gray - ring_mean) / (ring_var + (2 / 255)**2).sqrt()).clamp(-4, 4) / 4

    def forward(self, x):
        y = self.analysis(x)
        phases = F.pixel_unshuffle(self.local_contrast(x), self.stride)
        detail = F.gelu(self.input_projection(phases))
        detail = detail + F.gelu(self.context(detail))
        logits = self.gate_projection(torch.cat((detail, y.detach()), dim=1))
        self.gate_logits = logits if self.training else None
        gate = logits.sigmoid()
        if not self.spatial_gate:
            gate = gate.mean(dim=(-2, -1), keepdim=True)
        return y + gate * self.residual_projection(detail)


def target_neighborhood_loss(logits, mask, stride=LatentDetailEncoder.stride):
    """Balance the target-plus-one-ring and remaining latent locations in training."""
    core = F.max_pool2d((mask > 0.5).to(logits.dtype), stride, stride)
    target = F.max_pool2d(core, 3, stride=1, padding=1)
    error = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    positive = target.sum()
    negative = target.numel() - positive
    pos_error = (error * target).sum() / positive.clamp_min(1)
    neg_error = (error * (1 - target)).sum() / negative.clamp_min(1)
    classes = (positive > 0).to(error.dtype) + (negative > 0).to(error.dtype)
    return (pos_error + neg_error) / classes
