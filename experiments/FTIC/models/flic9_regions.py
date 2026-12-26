"""Native-resolution target features and gated fusion along the analysis transform."""

import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F


def _expand_interval(start, end, limit):
    length = end - start
    size = min(limit, (5 * length + 3) // 4)  # ceil(1.25 * length)
    left = min(max(0, start - (size - length) // 2), limit - size)
    return left, left + size


def component_boxes(mask):
    """One tight box per 8-connected component, expanded about its center.

    Coordinates are (top, left, bottom, right), with exclusive ends. At the
    image edge shift the box inward before reducing its requested size.
    """
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    boxes = []
    for rows, cols in ndimage.find_objects(labels):
        top, bottom = _expand_interval(rows.start, rows.stop, mask.shape[0])
        left, right = _expand_interval(cols.start, cols.stop, mask.shape[1])
        boxes.append((top, left, bottom, right))
    return boxes


class TargetPatchFeatures(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.width = width
        self.extract = nn.Sequential(nn.Conv2d(1, width, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(width, width, 3, padding=1), nn.GELU())
        self.reduce = nn.Conv2d(4 * width, width, 1, bias=False)

    def forward(self, image, probabilities):
        batch, _, h, w = image.shape
        oh, ow = (h + 1) // 2, (w + 1) // 2
        gray = image.mean(dim=1, keepdim=True)
        groups = {}
        for b, mask in enumerate((probabilities[:, 0] >= 0.5).detach().cpu().numpy()):
            for t, l, d, r in component_boxes(mask):
                # Match native patch shape and global pixel-unshuffle phase.
                key = (d - t, r - l, t % 2, l % 2)
                groups.setdefault(key, []).append((b, t, l))

        values, indices = [], []
        for (height, width, dy, dx), locations in groups.items():
            patches = torch.stack([gray[b, :, t:t+height, l:l+width] for b, t, l in locations])
            local = self.extract(patches)
            aligned = F.pad(local, (dx, (dx + width) % 2, dy, (dy + height) % 2))
            tiles = self.reduce(F.pixel_unshuffle(aligned, 2))
            th, tw = tiles.shape[-2:]
            offsets = (torch.arange(th, device=image.device)[:, None] * ow
                       + torch.arange(tw, device=image.device))
            origins = torch.tensor([b * oh * ow + (t // 2) * ow + l // 2
                                    for b, t, l in locations], device=image.device)
            indices.append((origins[:, None, None] + offsets).reshape(-1))
            values.append(tiles.permute(0, 2, 3, 1).reshape(-1, self.width))

        if not values:
            return image.new_zeros(batch, self.width, oh, ow)
        values, indices = torch.cat(values), torch.cat(indices)
        sums = values.new_zeros(batch * oh * ow, self.width).index_add_(0, indices, values)
        counts = torch.bincount(indices, minlength=batch * oh * ow).clamp_min(1)
        return (sums / counts[:, None].to(sums.dtype)).view(
            batch, oh, ow, self.width).permute(0, 3, 1, 2)


class ContentWeightedFusion(nn.Module):
    """FLIC9 adaptation of CWAM using pooled row and column attention."""

    def __init__(self, channels=96, width=16):
        super().__init__()
        self.mix = nn.Conv2d(channels + width, width, 1)
        self.attend = nn.MultiheadAttention(width, 4, batch_first=True)
        self.weight = nn.Conv2d(width, channels, 1)

    def forward(self, full, local):
        mixed = self.mix(torch.cat((full, local), dim=1))
        rows, cols = mixed.mean(dim=3), mixed.mean(dim=2)
        tokens = torch.cat((rows, cols), dim=2).transpose(1, 2)
        context, _ = self.attend(tokens, tokens, tokens, need_weights=False)
        rows, cols = context.transpose(1, 2).split(mixed.shape[-2:], dim=2)
        return self.weight(F.gelu(mixed + rows.unsqueeze(3) + cols.unsqueeze(2))).sigmoid()


class TargetScaleFusion(nn.Module):
    """Coarsen the aligned local features and inject them at the next scale."""

    def __init__(self, channels, width):
        super().__init__()
        self.reduce = nn.Conv2d(4 * width, width, 1, bias=False)
        self.project = nn.Conv2d(width, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)
        self.gate = ContentWeightedFusion(channels, width)

    def forward(self, full, local):
        h, w = local.shape[-2:]
        if h % 2 or w % 2:
            local = F.pad(local, (0, w % 2, 0, h % 2))
        local = self.reduce(F.pixel_unshuffle(local, 2))
        return full + self.gate(full, local) * self.project(local), local
