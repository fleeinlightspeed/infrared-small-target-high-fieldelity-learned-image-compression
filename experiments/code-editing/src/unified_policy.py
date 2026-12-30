"""One FTIC-L policy on all signed coefficients. No decoder or annotations here."""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


CHANNELS = 320
MAX_EDITS = 32
FORMAT = "ftic-unified-v1"


def check_steps(steps):
    if type(steps) is not int or not 1 <= steps <= MAX_EDITS:
        raise ValueError("expected 1..32 decisions")


def bit_count(q, costs):
    """The same skip_local estimate as seq_reinforce.estimated_bits."""
    live = q.ne(0).any((2, 3))
    headers = 4 * live.reshape(len(q), -1, 4).any(2).sum(1)
    return (costs.sum((2, 3)) * live).sum(1) + headers


class Inputs(NamedTuple):
    """One original image. A batch of trajectories shares only encoder inputs."""
    gray: torch.Tensor       # B=1, 1, 256, 256, luma in [0,255]
    core: torch.Tensor
    box: torch.Tensor
    y: torch.Tensor          # B=1, 320, 16, 16
    q0: torch.Tensor
    mu: torch.Tensor
    sigma: torch.Tensor
    correction: torch.Tensor
    bits: torch.Tensor       # [3,320,16,16] costs for q0, q0-1, q0+1 at initial TCA


def balance(x, q):
    # Each address is changed at most once. Recompute the header and live channels
    # from q, including the effect of activating or emptying an entire channel.
    delta = q - x.q0
    old, minus, plus = x.bits.split(1)
    costs = torch.where(delta < 0, minus, torch.where(delta > 0, plus, old))
    return bit_count(q, costs) - bit_count(x.q0, old)


@dataclass(frozen=True)
class Config:
    width: int = 128
    depth: int = 6

    def __post_init__(self):
        if self.width < 16 or self.width % 8 or self.depth < 1:
            raise ValueError("width must be a multiple of 8 >= 16 and depth positive")


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width // 8, 1), nn.SiLU(),
            nn.Conv2d(width // 8, width, 1), nn.Sigmoid())

    def forward(self, x):
        change = self.body(x)
        return x + change * self.gate(change)


class Prediction(NamedTuple):
    edits: torch.Tensor      # conditional logits [batch, 2*N], first -1, then +1
    stop: torch.Tensor       # binary STOP logit [batch]
    residual: torch.Tensor | None = None
    rate: torch.Tensor | None = None


class UnifiedPolicy(nn.Module):
    """One shared network. Only the last two heads need training targets."""
    def __init__(self, config=Config()):
        super().__init__()
        self.config = config
        w = config.width
        self.texture = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1))
        self.latent = nn.Conv2d(8 * CHANNELS, w, 1)
        self.fuse = nn.Conv2d(w + 64 + 2 + 3, w, 1)
        self.trunk = nn.Sequential(*(Block(w) for _ in range(config.depth)),
                                   nn.GroupNorm(8, w), nn.SiLU())
        self.edit = nn.Conv2d(w, 2 * CHANNELS, 1)
        self.stop = nn.Sequential(nn.Linear(2 * w + 3, w), nn.SiLU(), nn.Linear(w, 1))
        # A binary gate avoids burying STOP under 163,840 roughly equal logits.
        nn.init.constant_(self.stop[-1].bias, -2.5)
        self.residual = nn.Sequential(nn.Conv2d(w, 256, 1), nn.PixelShuffle(16))
        self.rate = nn.Conv2d(w, 2 * CHANNELS, 1)

    def forward(self, x, q, steps, *, auxiliary=False):
        check_steps(steps)
        delta = q - x.q0
        used = delta.ne(0)
        count = used.flatten(1).sum(1).to(q)
        info = torch.stack((count / MAX_EDITS, (steps - count) / MAX_EDITS,
                            (balance(x, q) / 8).asinh()), 1)
        hp = x.gray - F.avg_pool2d(x.gray, 5, stride=1, padding=2, count_include_pad=False)
        texture = self.texture(torch.cat(((x.gray - 128) / 64, (hp / 4).asinh(),
                                          x.core, x.box), 1))
        masks = F.max_pool2d(torch.cat((x.core, x.box), 1), 16)
        image = torch.cat((texture, masks), 1).expand(len(q), -1, -1, -1)
        old, minus, plus = x.bits.split(1)
        values = (q.asinh(), 2 * (x.y - q), delta, (x.q0 - x.mu).asinh(),
                  x.sigma.clamp_min(.01).log(), x.correction,
                  (minus - old).asinh(), (plus - old).asinh())
        latent = self.latent(torch.cat([v.expand_as(q) for v in values], 1))
        context = info[:, :, None, None].expand(-1, -1, *q.shape[-2:])
        hidden = self.trunk(self.fuse(torch.cat((image, latent, context), 1)))
        features = torch.cat((hidden.mean((2, 3)), hidden.amax((2, 3)), info), 1)
        stop = self.stop(features).squeeze(1)
        edits = self.edit(hidden).flatten(1).masked_fill(used.flatten(1).repeat(1, 2), -torch.inf)
        if not auxiliary:
            return Prediction(edits, stop)
        return Prediction(edits, stop, self.residual(hidden), self.rate(hidden).flatten(1))


def choose(pred, *, sample):
    """0 stops. 1..N decrement. N+1..2N increment. Flatten order is C,H,W."""
    if sample:
        stop = torch.rand_like(pred.stop) < pred.stop.sigmoid()
        scores = pred.edits - torch.empty_like(pred.edits).exponential_().log()
    else:
        stop = pred.stop >= 0
        scores = pred.edits
    return (scores.argmax(1) + 1).masked_fill(stop, 0)


def select_move(values, action):
    return values.gather(1, (action - 1).clamp_min(0)[:, None]).squeeze(1)


def log_prob(pred, action):
    conditional = select_move(pred.edits.log_softmax(1), action)
    return torch.where(action.eq(0), F.logsigmoid(pred.stop),
                       F.logsigmoid(-pred.stop) + conditional)


def apply(q, action):
    """Out of place so the state before a decision can be replayed for GRPO."""
    n = q[0].numel()
    index = (action - 1).clamp_min(0) % n
    change = ((action > n).to(q) * 2 - 1) * (action != 0)
    return q.flatten(1).scatter_add(1, index[:, None], change[:, None]).view_as(q)


def load_policy(path, device):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["format"] != FORMAT:
        raise ValueError("unexpected policy format")
    model = UnifiedPolicy(Config(**data["config"]))
    model.load_state_dict(data["policy"], strict=True)
    return model.to(device).eval().requires_grad_(False)
