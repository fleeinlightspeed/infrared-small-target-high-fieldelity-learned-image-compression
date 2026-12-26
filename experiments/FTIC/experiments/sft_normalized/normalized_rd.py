"""Per-image normalized version of Song et al.'s spatial RD weighting."""
import torch
from torch import nn


class NormalizedQmapRD(nn.Module):
    def __init__(self, lmbda_bg=0.013, beta=1.0):
        super().__init__()
        self.lmbda_bg = lmbda_bg
        self.beta = beta

    def forward(self, output, target, qmap):
        n, _, h, w = target.shape
        if qmap.shape != (n, 1, h, w) or output["x_hat"].shape != target.shape:
            raise ValueError("Expected matching reconstructions and an aligned Bx1xHxW quality map")
        # qmap is the same fixed [0, 1] conditioning map as the encoder input.
        dtype = torch.float64 if target.dtype == torch.float64 else torch.float32
        err = (output["x_hat"].to(dtype) - target.to(dtype)).square()
        # T(q) = 0.001 exp(4.382 q). The constant cancels in the normalization.
        relative = torch.exp(4.382 * qmap.detach().to(dtype))
        full = err.mean((1, 2, 3))
        weighted = (err * relative).mean((1, 2, 3))
        with torch.no_grad():
            scale = full / weighted.clamp_min(torch.finfo(dtype).tiny)
        distortion = (scale * weighted).mean()
        rate = sum(-p.to(dtype).log2().sum() for p in output["likelihoods"].values()) / (n*h*w)
        return dict(loss=self.beta*rate + self.lmbda_bg*255**2*distortion,
                    bpp_loss=rate, d_norm=distortion, d_full=full.mean().detach(),
                    scale=scale)
