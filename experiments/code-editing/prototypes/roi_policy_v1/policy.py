"""Untrained ROI-guided FTIC-L policy prototype. All positions are absolute CHW.

Only torch is needed. There are no image synthesis, teacher responses, annotations,
or training jobs here. The state stores current integer latents after each edit.
"""
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


CHANNELS, SIDE, STRIDE = 320, 16, 16
CELLS = SIDE * SIDE
MAX_EDITS = 32
STOP, LOCAL, OUTSIDE = 0, 1, 2


class Inputs(NamedTuple):
    image: Tensor     # B,1 or 3,256,256 in [0,1]
    roi: Tensor       # B,1,256,256 binary detector output, not an annotation
    y: Tensor         # B,320,16,16 before rounding (unit quantization)
    q: Tensor         # q0 = round(y) stored as floating-point integers
    mu: Tensor        # entropy parameters from the original encoding
    sigma: Tensor


class Scene(NamedTuple):
    q: Tensor
    features: Tensor  # B,64,16,16
    symbols: Tensor   # B,4,320,256
    local: Tensor     # B,256


class State(NamedTuple):
    q: Tensor         # current integer latent, including the last edit
    q0: Tensor        # reference to the original (read-only) scene.q
    stopped: Tensor   # B, bool

    @property
    def edits(self) -> Tensor:
        """The feedback for the next decision comes from the current latent."""
        return self.q - self.q0


class Move(NamedTuple):
    index: Tensor     # B, int64, c*256 + row*16 + col. -1 is STOP.
    delta: Tensor     # B, int64, -1 or +1. 0 only for STOP.


class Step(NamedTuple):
    action: Move
    log_prob: Tensor  # sum of conditional log probabilities
    state: State


def check_budget(steps: int) -> None:
    if type(steps) is not int or not 0 <= steps <= MAX_EDITS:
        raise ValueError('steps must be an integer from 0 to 32')


def regions(roi: Tensor) -> tuple[Tensor, Tensor]:
    """Return core cells and their union with the eight immediate neighbors."""
    if roi.ndim != 4 or roi.shape[1:] != (1, 256, 256):
        raise ValueError('Expected binary ROI at the original 256 x 256 resolution')
    core = F.max_pool2d(roi.float(), STRIDE, STRIDE)
    expanded = F.max_pool2d(core, 3, 1, 1)
    return core.bool(), expanded.bool()


def start(scene: Scene) -> State:
    return State(scene.q, scene.q, torch.zeros_like(scene.local[:, 0]))


def _select(logits: Tensor, forced: Tensor | None, sample: bool) -> tuple[Tensor, Tensor]:
    logp = logits.log_softmax(-1)
    if forced is None:
        choice = (torch.multinomial(logp.exp(), 1).squeeze(-1)
                  if sample else logits.argmax(-1))
    else:
        choice = forced
    return choice, logp.gather(1, choice[:, None]).squeeze(-1)


def _masked(logits: Tensor, allowed: Tensor, active: Tensor) -> Tensor:
    # In a mixed batch, a stopped row has no conditional decision to make.
    # Give it a dummy outcome with log probability 0 to avoid softmax(-inf,...).
    legal = torch.where(active[:, None], allowed,
                        (torch.arange(logits.size(1), device=logits.device) == 0)[None])
    return logits.masked_fill(~legal, -torch.inf)


def _mean(features: Tensor, mask: Tensor) -> Tensor:
    w = mask[:, None].to(features.dtype)
    return (features * w).sum(-1) / w.sum(-1).clamp_min(1)


class ROIPolicy(nn.Module):
    """One static encoder and one shared per-step decision module."""

    def __init__(self, *, allow_outside: bool = True):
        super().__init__()
        self.allow_outside = allow_outside
        self.visual = nn.Sequential(nn.Conv2d(2 * STRIDE ** 2, 48, 1), nn.SiLU())
        self.latent = nn.Sequential(nn.Conv2d(4 * CHANNELS, 48, 1), nn.SiLU())
        self.fuse = nn.Sequential(
            nn.Conv2d(48 + 48 + 2, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.SiLU())
        # Signed and unsigned edits let +1 and -1 have different learned effects.
        self.edit_map = nn.Conv2d(2 * CHANNELS, 32, 1, bias=False)
        self.update = nn.Sequential(
            nn.Conv2d(64 + 32, 48, 1), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1, groups=48), nn.SiLU(),
            nn.Conv2d(48, 48, 1))
        self.context = nn.Sequential(nn.Linear(48 * 2 + 2, 64), nn.SiLU())
        self.route = nn.Linear(64, 3)   # STOP, local, outside
        self.query = nn.Linear(64, 48)
        self.cell = nn.Conv2d(48, 1, 1)
        self.channel = nn.Embedding(CHANNELS, 16)
        self.symbol = nn.Sequential(
            nn.Linear(48 + 64 + 16 + 4, 48), nn.SiLU(),
            nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 2))

    def prepare(self, inp: Inputs) -> Scene:
        """Run once before the sequence. No image reconstruction or gradients of the codec."""
        x, roi, y, q, mu, sigma = (v.detach() for v in inp)
        if q.ndim != 4 or q.shape[1:] != (CHANNELS, SIDE, SIDE):
            raise ValueError('Expected a B x 320 x 16 x 16 latent')
        if not all(v.shape == q.shape for v in (y, mu, sigma)):
            raise ValueError('Latent shapes must agree')
        if (x.ndim != 4 or x.size(1) not in (1, 3) or x.shape[2:] != (256, 256)
                or x.size(0) != q.size(0) or roi.size(0) != q.size(0)):
            raise ValueError('Image and ROI must be aligned with the latent')
        if not torch.equal(y.round(), q) or not torch.is_floating_point(q):
            raise ValueError('Expected float-valued q0 = round(y)')
        if not ((roi == 0) | (roi == 1)).all():
            raise ValueError('ROI must contain only 0 and 1')
        if x.size(1) == 3:
            x = (x * x.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
        core, local = regions(roi)
        # Preserve within-cell target offsets. Max pooling alone would erase them.
        image = self.visual(F.pixel_unshuffle(torch.cat((x, roi.to(x)), dim=1), STRIDE))
        stats = torch.stack((q.asinh(), y - q, (q - mu).asinh(),
                             sigma.clamp_min(.01).log()), 1)
        latent = self.latent(stats.flatten(1, 2))
        grid = self.fuse(torch.cat((image, latent, core.to(q), local.to(q)), dim=1))
        return Scene(q, grid, stats.flatten(3), local.flatten(1))

    def step(self, scene: Scene, state: State, *, steps: int = MAX_EDITS,
             forced: Move | None = None, sample: bool = False) -> Step:
        """One edit or STOP. 'steps' is the whole sequence cap, not a fresh allowance.

        For checking an absolute action, pass forced. Only the selected position
        conditions the channel scores. The target channel and sign never enter them.
        """
        check_budget(steps)
        if forced is not None and sample:
            raise ValueError('Choose either a supplied move or sampling')
        delta, stopped = state.edits, state.stopped
        b = scene.q.size(0)
        device = scene.q.device
        if delta.shape != scene.q.shape or stopped.shape != (b,) or stopped.dtype != torch.bool:
            raise ValueError('State is incompatible with scene')
        batch = torch.arange(b, device=device)
        unused = delta.flatten(2).eq(0)
        count = (~unused).sum((1, 2))
        remaining = (steps - count).clamp_min(0)
        active = ~stopped & (remaining > 0) & scene.local.any(1)
        free = unused.any(1) & active[:, None]
        inside = free & scene.local
        outside = free & ~scene.local & self.allow_outside
        route_ok = torch.stack((torch.ones_like(active), inside.any(1), outside.any(1)), 1)
        route_label = cell_label = joint_label = None
        if forced is not None:
            idx, sign = forced
            if any(v.dtype != torch.long or v.shape != (b,) or v.device != device for v in forced):
                raise ValueError('Move must have two int64 vectors on the scene device')
            stop = idx == -1
            valid = (stop & (sign == 0)) | ((idx >= 0) & (idx < CHANNELS * CELLS) &
                                             ((sign == -1) | (sign == 1)))
            if not valid.all():
                raise ValueError('Invalid absolute action or direction')
            cell_label = idx.clamp_min(0) % CELLS
            channel = idx.clamp_min(0) // CELLS
            local = scene.local[batch, cell_label]
            can_edit = unused[batch, channel, cell_label] & active & (local | self.allow_outside)
            if (~stop & ~can_edit).any():
                raise ValueError('Illegal, repeated or post-STOP action')
            route_label = torch.where(stop, STOP, torch.where(local, LOCAL, OUTSIDE))
            joint_label = channel * 2 + (sign == 1).long()

        edits = self.edit_map(torch.cat((delta, delta.abs()), dim=1))
        grid = self.update(torch.cat((scene.features, edits), dim=1))
        flat = grid.flatten(2)
        progress = torch.stack((count, remaining), 1).to(grid.dtype) / MAX_EDITS
        context = self.context(torch.cat((_mean(flat, scene.local),
                                          _mean(flat, ~scene.local), progress), 1))
        region, lp_region = _select(self.route(context).masked_fill(~route_ok, -torch.inf),
                                    route_label, sample)
        move = region != STOP
        cell_ok = torch.where((region == LOCAL)[:, None], inside, outside)
        score = self.cell(F.silu(grid + self.query(context)[:, :, None, None])).flatten(1)
        cell, lp_cell = _select(_masked(score, cell_ok, move), cell_label, sample)

        # Only the selected cell needs 320 pairs of logits, not the entire grid.
        at = flat.transpose(1, 2)[batch, cell]
        symbols = scene.symbols.permute(0, 3, 2, 1)[batch, cell]
        keys = self.channel.weight[None].expand(b, -1, -1)
        cell_context = torch.cat((at, context), 1)[:, None].expand(-1, CHANNELS, -1)
        opts = self.symbol(torch.cat((cell_context, keys, symbols), 2)).flatten(1)
        available = unused.transpose(1, 2)[batch, cell].repeat_interleave(2, dim=1)
        joint, lp_symbol = _select(_masked(opts, available, move), joint_label, sample)

        index = ((joint // 2) * CELLS + cell).masked_fill(~move, -1)
        direction = ((joint % 2) * 2 - 1).masked_fill(~move, 0)
        # Out-of-place write keeps the original and previous steps intact.
        updated = state.q.flatten(1).scatter_add(
            1, index.clamp_min(0)[:, None], direction[:, None].to(state.q)).view_as(state.q)
        next_state = State(updated, state.q0, stopped | ~move | ((count + move.long()) >= steps))
        return Step(Move(index, direction), lp_region + lp_cell + lp_symbol, next_state)

    @torch.no_grad()
    def rollout(self, inp: Inputs, steps: int = MAX_EDITS) -> tuple[Tensor, list[Move]]:
        """Conditional greedy inference. A mixed batch pads stopped rows with STOP."""
        check_budget(steps)
        if steps == 0:
            return inp.q, []
        scene = self.prepare(inp)
        state = start(scene)
        actions = []
        for _ in range(steps):
            result = self.step(scene, state, steps=steps)
            actions.append(result.action)
            state = result.state
            if state.stopped.all():
                break
        return state.q, actions


@torch.no_grad()
def encode_one(policy: ROIPolicy, inp: Inputs, hyper_indices: Tensor, coder,
               steps: int = MAX_EDITS) -> tuple[bytes, Tensor]:
    """Prototype packet boundary for FTIC-L, default quantization and batch size 1.

    The caller supplies the initial encoder features. The length guard compares
    whole byte strings. It never synthesizes an image or modifies z.
    """
    check_budget(steps)
    if inp.q.size(0) != 1 or hyper_indices.size(0) != 1:
        raise ValueError('Packet guard requires one frame')
    base = coder.encode(inp.q, hyper_indices)
    if steps == 0 or not inp.roi.any():
        return base, inp.q
    q, _ = policy.rollout(inp, steps)
    if torch.equal(q, inp.q):
        return base, inp.q
    trial = coder.encode(q, hyper_indices)
    return (trial, q) if len(trial) <= len(base) else (base, inp.q)
