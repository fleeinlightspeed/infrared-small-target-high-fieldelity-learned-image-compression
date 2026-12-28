"""Encoder-only FTIC student for the single-symbol moves in balance.Balance.

All feature grids use BCHW. Action grids use B,2,C,H,W with directions (-1,+1).
The two outputs are marginal changes relative to the supplied state.
"""
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class State(NamedTuple):
    y: Tensor           # original unrounded main latent
    q: Tensor           # current integer symbols stored as floats
    mu: Tensor          # TCA parameters evaluated at q
    sigma: Tensor
    image: Tensor       # RGB [0,1], including replicated infrared
    core: Tensor        # full-resolution predicted mask
    box: Tensor         # expanded mask used by the encoder


class Values(NamedTuple):
    gain: Tensor        # weighted SSE before minus after, 0..255 luminance
    bits: Tensor        # estimated bits after minus before


@torch.no_grad()
def ftic_state(model, image, core, box):
    """Adapt src/base.Model A or L. Return state and unchanged hyper-indices for Coder."""
    if model.name not in ("A", "L"):
        raise ValueError("Expected FTIC A or L with unit quantization steps")
    box = box.to(image)
    y, centered_z = model.enc(image, box)
    q, r = y.round(), centered_z.round()
    net = model.net
    zhat = r + model.med
    h = torch.cat((net.h_mean_s(zhat), net.h_scale_s(zhat)), dim=1)
    mu, sigma, _ = net.tca(h, q)
    return State(y, q, mu, sigma, image, core, box), r


def _signed_log(x):
    return x.sign() * x.abs().log1p()


class InvertedResidual(nn.Module):
    """MobileNetV2-style stride-one block with a linear projection."""
    def __init__(self, width):
        super().__init__()
        mid = 2 * width
        self.path = nn.Sequential(
            nn.Conv2d(width, mid, 1, bias=False), nn.GroupNorm(8, mid), nn.SiLU(),
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False),
            nn.GroupNorm(8, mid), nn.SiLU(),
            nn.Conv2d(mid, width, 1, bias=False), nn.GroupNorm(8, width),
        )

    def forward(self, x):
        return x + self.path(x)


class SearchStudent(nn.Module):
    """Dense per-channel action values with a shared local shortcut for each symbol."""
    def __init__(self, channels=320, width=64):
        super().__init__()
        if width < 8 or width % 8:
            raise ValueError("width must be a positive multiple of eight")
        self.channels = channels
        self.roi = nn.Sequential(
            nn.PixelUnshuffle(16), nn.Conv2d(3 * 256, width, 1), nn.SiLU(),
        )
        self.latent = nn.Conv2d(5 * channels, width, 1)
        self.context = nn.Sequential(InvertedResidual(width), InvertedResidual(width))
        # Bypass the cross-channel bottleneck for exact local quantization information.
        self.local = nn.Sequential(nn.Conv2d(5, 12, 1), nn.SiLU(), nn.Conv2d(12, 4, 1))
        self.gain_head = nn.Conv2d(width, 2 * channels, 1)
        self.bit_head = nn.Conv2d(width, 2 * channels, 1)
        # A freshly constructed student must leave every packet alone.
        for head in (self.local[-1], self.gain_head, self.bit_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, state: State) -> Values:
        y, q, mu, sigma, image, core, box = state
        b, c, h, w = q.shape
        if c != self.channels or any(t.shape != q.shape for t in (y, mu, sigma)):
            raise ValueError("Expected matching y, q, mu and sigma grids")
        if (image.shape != (b, 3, 16*h, 16*w) or core.shape != (b, 1, 16*h, 16*w)
                or box.shape != core.shape):
            raise ValueError("RGB image and single-channel masks must align at stride 16")

        core = core.to(q)
        halo = F.max_pool2d(core, 3, 1, 1)
        weight = .8 * core + .18 * halo + .02 * box.to(q)
        gray = .299 * image[:, :1] + .587 * image[:, 1:2] + .114 * image[:, 2:3]
        contrast = gray - F.avg_pool2d(gray, 5, 1, 2, count_include_pad=False)
        roi = self.roi(torch.cat((weight, gray, contrast), dim=1))

        # FLX1 skip_local groups 256 consecutive symbols in CHW scan order.
        flat = q.flatten(1)
        if flat.size(1) % 256:
            raise ValueError("Expected complete 256-symbol groups")
        groups = flat.reshape(b, -1, 256)
        count = groups.ne(0).sum(-1, keepdim=True).to(q.dtype)
        activity = count.log1p().expand_as(groups).reshape_as(q)
        features = torch.stack((_signed_log(q), y - q, _signed_log(q - mu),
                                sigma.clamp_min(.01).log(), activity), dim=1)
        x = self.context(self.latent(features.flatten(1, 2)) + roi)
        local = self.local(features.transpose(1, 2).reshape(b*c, 5, h, w))
        local = local.reshape(b, c, 4, h, w).transpose(1, 2)
        shape = (b, 2, c, h, w)
        return Values(self.gain_head(x).reshape(shape) + local[:, :2],
                      self.bit_head(x).reshape(shape) + local[:, 2:])


@torch.no_grad()
def select_symbols(state: State, values: Values, *, k=16, price=.30, budget=0.) -> Tensor:
    """One parallel edit. Budget is predicted extra bits per image, never a byte guarantee.

    Rank one direction per symbol, then choose the best feasible prefix by total
    gain. A saving move may have negative gain. The empty prefix is always allowed.
    """
    q, mu = state.q, state.mu
    gain, bits = values
    b, c, h, w = q.shape
    if gain.shape != (b, 2, c, h, w) or bits.shape != gain.shape:
        raise ValueError("Expected two directions per symbol")
    if not 0 <= k <= c*h*w or price < 0 or budget < 0:
        raise ValueError("Invalid k, price or extra bit budget")
    if k == 0:
        return q.clone()

    # Match the teacher's spatial support without computing a decoder gradient.
    near = F.max_pool2d(F.max_pool2d(state.box.to(q), 16), 3, 1, 1).bool()
    has_target = state.core.flatten(1).any(1).reshape(b, 1, 1, 1, 1).bool()
    direction = q.new_tensor([-1., 1.]).view(1, 2, 1, 1, 1)
    toward = ((-q.sign()).unsqueeze(1) == direction) | (
        (mu.round() - q).sign().unsqueeze(1) == direction)
    saving = q.ne(0).unsqueeze(1) & toward & (bits < 0)
    allowed = has_target & (near.unsqueeze(1) | saving)
    score = gain.float() - price * bits.float()
    valid = allowed & torch.isfinite(score) & ((gain > 0) | (bits < 0))
    best, sign_id = score.masked_fill(~valid, -torch.inf).max(dim=1)
    rank, ids = best.flatten(1).topk(k, dim=1)
    sign_id = sign_id.flatten(1).gather(1, ids)
    action = sign_id * (c*h*w) + ids
    total_gain = gain.flatten(1).gather(1, action).float().cumsum(1)
    total_bits = bits.flatten(1).gather(1, action).float().cumsum(1)
    feasible = rank.isfinite() & (total_bits <= budget) & (total_gain > 0)
    best_gain, last = total_gain.masked_fill(~feasible, -torch.inf).max(1, keepdim=True)
    take = (torch.arange(k, device=q.device) <= last) & best_gain.isfinite()
    delta = ((2 * sign_id - 1) * take).to(q.dtype)
    return q.flatten(1).scatter_add(1, ids, delta).reshape_as(q)


def distillation_loss(values: Values, ids: Tensor, steps: Tensor, targets: Values,
                      *, bit_weight=.30, rank_weight=1.) -> Tensor:
    """Sparse supervision on candidates from ONE state per image.

    ids: [B,N] flattened CHW indices (-1 = padding), steps: -1 or +1.
    targets: matching [B,N] marginal gains and bits from Search.measure.
    Only compare evaluated actions within the same image and search state.
    """
    b, _, c, h, w = values.gain.shape
    if (ids.ndim != 2 or ids.size(0) != b or ids.dtype != torch.long
            or any(t.shape != ids.shape for t in (steps, *targets))):
        raise ValueError("Expected [B,N] long indices and matching candidate tables")
    valid = ids != -1
    if ((ids < -1) | (ids >= c*h*w) | (valid & (steps.abs() != 1))).any():
        raise ValueError("Invalid teacher index or direction")
    actions = ids.clamp_min(0) + (steps > 0).long() * (c*h*w)
    gain, bits = (v.flatten(1).gather(1, actions).float() for v in values)
    g, r = (t.detach().float().masked_fill(~valid, 0.) for t in targets)
    reg = (F.smooth_l1_loss(gain, g, reduction="none")
           + bit_weight * F.smooth_l1_loss(bits, r, reduction="none"))
    reg = reg.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)

    teacher_score = g - bit_weight * r
    student_score = gain - bit_weight * bits
    better = teacher_score.unsqueeze(2) > teacher_score.unsqueeze(1)
    pairs = better & valid.unsqueeze(2) & valid.unsqueeze(1)
    rank = F.softplus(student_score.unsqueeze(1) - student_score.unsqueeze(2))
    rank = rank.masked_fill(~pairs, 0.).sum() / pairs.sum().clamp_min(1)
    return reg + rank_weight * rank
