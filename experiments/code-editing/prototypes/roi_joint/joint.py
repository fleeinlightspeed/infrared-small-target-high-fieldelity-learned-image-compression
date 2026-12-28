"""FTIC-L dense signed policy. At inference there are no teacher tables or decoder calls."""
from pathlib import Path
import math
import sys
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

V1 = Path(__file__).resolve().parents[1] / 'roi_policy_v1'
if str(V1) not in sys.path:
    sys.path.insert(0, str(V1))
from policy import (CELLS, CHANNELS, SIDE, MAX_EDITS, Inputs, Move, ROIPolicy,
                    _mean, check_budget)

WIDTH = 2 * CHANNELS
SIZE = CELLS * WIDTH


def action_id(index, delta):
    """Absolute CHW + direction -> position-major joint action index."""
    return (index % CELLS) * WIDTH + (index // CELLS) * 2 + (delta > 0).long()


def unpack(joint):
    return Move(((joint % WIDTH) // 2) * CELLS + joint // WIDTH, 2*(joint % 2)-1)


class Encoded(NamedTuple):
    q0: Tensor         # B,C,H,W
    features: Tensor   # B,64,H,W
    local: Tensor      # B,P
    bias: Tensor       # B,P,2*C (direct, per-symbol)
    summary: Tensor    # B,C,8 (inside/outside pooled statistics)


class Prediction(NamedTuple):
    logits: Tensor     # B,P,2*C (flatten P and 2*C together to normalize)
    stop: Tensor       # B scalar stop logits, separate from conditional move distribution


class JointPolicy(ROIPolicy):
    """Shared V1 encoder and edit map. The only decision head scores all signed pairs."""
    def __init__(self, dim=32, head='pair'):
        super().__init__()
        del self.route, self.query, self.cell, self.channel, self.symbol
        if head not in ('pair','conv'):
            raise ValueError(head)
        self.head = head
        self.dim = dim
        self.point = nn.Sequential(nn.Conv2d(4, 16, 1), nn.SiLU(), nn.Conv2d(16, 2, 1))
        self.condition = nn.Linear(64, 48)
        self.stopper = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.constant_(self.stopper[-1].bias, -3.)
        if head == 'pair':
            self.query = nn.Conv2d(48, dim+1, 1)
            self.channel = nn.Embedding(CHANNELS, 16)
            self.key = nn.Sequential(nn.Linear(16 + 8 + 5, 48), nn.SiLU(),
                                     nn.Linear(48, 2 * (dim+1)))
        else:
            self.conv = nn.Conv2d(48, WIDTH, 1)

    def prepare(self, inp: Inputs) -> Encoded:
        s = super().prepare(inp)
        b = s.q.shape[0]
        # At every legal address Qt=Q0 until it is edited. At that point both
        # signs are locked. This direct local term can therefore be cached.
        direct = self.point(s.symbols.contiguous(memory_format=torch.channels_last))
        bias = direct.permute(0,3,2,1).reshape(b, CELLS, WIDTH)
        region = torch.stack((s.local, ~s.local), -1).to(s.symbols)
        region = region / region.sum(1,keepdim=True).clamp_min(1.)
        pooled = torch.bmm(s.symbols.flatten(1,2), region)
        summary = pooled.view(b,4,CHANNELS,2).transpose(1,2).reshape(b,CHANNELS,8)
        return Encoded(s.q, s.features, s.local, bias, summary)

    def predict(self, scene: Encoded, q: Tensor, cap, owner: Tensor | None = None) -> Prediction:
        # owner lets multiple teacher-forced prefixes share the same static features.
        def fetch(x):
            return x if owner is None else x.index_select(0, owner)
        b = q.shape[0]
        delta = q - fetch(scene.q0)
        used = delta.ne(0).flatten(2)
        local = fetch(scene.local)
        count = used.sum((1,2))
        progress = torch.stack((count, (cap-count).clamp_min(0)), 1).to(q) / MAX_EDITS
        edit = self.edit_map(torch.cat((delta,delta.abs()), 1))
        grid = self.update(torch.cat((fetch(scene.features), edit), 1))
        flat = grid.flatten(2)
        ctx = self.context(torch.cat((_mean(flat,local), _mean(flat,~local), progress), 1))
        x = F.silu(grid + self.condition(ctx)[:,:,None,None])
        stop = self.stopper(ctx).squeeze(-1)
        if self.head == 'pair':
            u = self.query(x).flatten(2).transpose(1,2)
            diff = delta.flatten(2)
            near = local[:,None].to(q)
            # Each key changes with edits to this channel and its current occupancy.
            state = torch.stack((diff.sum(2), diff.abs().sum(2), (diff*near).sum(2),
                                 (diff.abs()*near).sum(2), q.ne(0).flatten(2).sum(2).to(q)), -1).asinh()
            identity = self.channel.weight[None].expand(b,-1,-1)
            k = self.key(torch.cat((identity, fetch(scene.summary), state), -1))
            k = k.view(b, WIDTH, self.dim+1)
            dot = torch.bmm(u[:,:,:-1], k[:,:,:-1].transpose(1,2)) / math.sqrt(self.dim)
            pair = dot + u[:,:,-1:] + k[:,:,-1].unsqueeze(1)
        else:
            pair = self.conv(x).flatten(2).transpose(1,2)
        score = pair + fetch(scene.bias)
        # ROI is a feature, not a hard mask. Saving moves can be outside it.
        score = score.view(b, CELLS, CHANNELS, 2)
        score = score.masked_fill(used.transpose(1,2).unsqueeze(-1), -torch.inf)
        return Prediction(score.flatten(2), stop)

    def step(self, scene: Encoded, q: Tensor, active: Tensor, steps: int):
        pred = self.predict(scene, q, steps)
        values, flat_index = pred.logits.flatten(1).max(1)
        moving = active & scene.local.any(1) & (pred.stop < 0) & torch.isfinite(values)
        index, sign = unpack(flat_index)
        action = Move(index.masked_fill(~moving,-1), sign.masked_fill(~moving,0))
        q = q.flatten(1).scatter_add(1, index[:,None], action.delta[:,None].to(q)).view_as(q)
        return q, action, moving

    @torch.no_grad()
    def rollout(self, inp: Inputs, steps: int = MAX_EDITS):
        check_budget(steps)
        if steps == 0:
            return inp.q, []
        s = self.prepare(inp)
        q = s.q0
        active = s.local.any(1)
        moves = []
        for _ in range(steps):
            q, move, active = self.step(s,q,active,steps)
            moves.append(move)
            if not active.any():
                break
        return q, moves


def from_checkpoint(path, device='cpu'):
    saved = torch.load(path,map_location=device,weights_only=True)
    net = JointPolicy(**saved['arch']).to(device)
    net.load_state_dict(saved['weights'])
    return net.requires_grad_(False).eval()
