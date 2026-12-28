"""A single actor forward returns time-varying edit and STOP score functions.

The following search touches only tensors from the initial response table.
The actor has no dependency on labels, the teacher or the decoder.
"""
from typing import NamedTuple

import torch
from torch import nn

from edit_world import advance, begin, psnr_gain, weighted
from response_policy import static_features, valid_moves, Trace


class Scores(NamedTuple):
    intercept: torch.Tensor      # [B,K]
    slope: torch.Tensor          # [B,K,16]
    origin: torch.Tensor         # [B,K,16]
    stop: torch.Tensor           # [B,1]
    stop_slope: torch.Tensor     # [B,5]
    rate: torch.Tensor | None    # [B,K,2] optional rate correction and variance


def signals(obs, state, remaining):
    """The 16 changing coordinates of the original 28-dimensional feature."""
    d = state.change.transpose(-1,-2)
    e = state.error.unsqueeze(-2)
    g = psnr_gain(e+1,e+d+1)
    rate = obs.rate[:,None]
    spent = state.spent[...,None]
    marginal = (spent+rate+2).relu()-(spent+2).relu()
    items = torch.stack((g[...,0],g[...,1],g[...,2]*4,g[...,3]*100,
                         (d[...,0]/5).asinh(),(d[...,1]/10).asinh(),
                         (d[...,2]/20).asinh(),(d[...,3]/100).asinh(),
                         (weighted(d)/5).asinh(),(marginal/3).asinh(),
                         ((spent+rate)/5).asinh()),-1)
    context = torch.stack(((state.spent/5).asinh(),torch.full_like(state.spent,1/remaining),
                           (state.error[...,0].clamp_min(0)/25).log1p(),
                           (state.error[...,3].clamp_min(0)/65536).log1p(),
                           obs.area[:,0,None].expand_as(state.spent).log1p()),-1)
    return torch.cat((items,context[:,:,None].expand(*items.shape[:-1],5)),-1).clamp(-8,8)


def initial_input(obs,steps):
    s = begin(obs)
    x = torch.cat([static_features(obs),signals(obs,s,steps)[:,0]],-1)
    return x,valid_moves(obs,s,steps)[:,0]


class DynamicActor(nn.Module):
    """Shared encoder for a variable-size unordered set of action candidates."""
    def __init__(self,width=48,rate_head=False):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(28,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU())
        self.move = nn.Linear(width,1)
        self.stop = nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,1))
        self.slope = nn.Linear(28+2*width,16)
        self.stop_slope = nn.Linear(2*width,5)
        nn.init.zeros_(self.stop_slope.weight)
        nn.init.zeros_(self.stop_slope.bias)
        self.rate_head = None
        if rate_head:
            # Optional independent branch. It is evaluated only once per image.
            self.rate_head = nn.Sequential(nn.Linear(28,48),nn.SiLU(),nn.Linear(48,32),
                                           nn.SiLU(),nn.Linear(32,2))

    def basis(self,x):
        u = self.body[1](self.body[0](x))
        h = self.body[3](self.body[2](u))
        return h,torch.cat((x,u,h),-1)

    def forward(self,x,valid):
        h,basis = self.basis(x)
        mask = valid[...,None]
        avg = (h*mask).sum(-2)/mask.sum(-2).clamp_min(1)
        top = h.masked_fill(~mask,-torch.inf).amax(-2)
        pooled = torch.cat((avg,torch.where(mask.any(-2),top,torch.zeros_like(top))),-1)
        # Keep even temporarily unaffordable scores. They can be unmasked later.
        return Scores(self.move(h).squeeze(-1),self.slope(basis),x[...,12:],
                      self.stop(pooled),self.stop_slope(pooled),
                      self.rate_head(x) if self.rate_head is not None else None)


def readout(form,state,allowed):
    """Affine evaluation only. Works for [B,G,K,16] or [T,B,G,K,16]."""
    delta = state-form.origin[:,None]
    values = form.intercept[:,None]+(form.slope[:,None]*delta).sum(-1)
    context = delta[...,0,-5:]
    stop = form.stop[:,None]+(form.stop_slope[:,None]*context).sum(-1,keepdim=True)
    return torch.cat((stop,values.masked_fill(~allowed,-torch.inf)),-1)


def load_actor(path,device):
    weights = torch.load(path,map_location=device,weights_only=True)
    has_rate = any(k.startswith('rate_head.') for k in weights)
    net = DynamicActor(rate_head=has_rate).to(device)
    net.load_state_dict(weights)
    return net.requires_grad_(False).eval()


@torch.no_grad()
def trajectory(obs,actor,steps):
    if type(steps) is not int or not 0<=steps<=32:
        raise ValueError('Expected 0..32 decisions')
    if steps==0:
        return [],None
    state = begin(obs)
    form = actor(*initial_input(obs,steps))
    history = []
    for remaining in range(steps,0,-1):
        mask = valid_moves(obs,state,remaining)
        logits = readout(form,signals(obs,state,remaining),mask)
        choice = logits.argmax(-1)
        state = advance(obs,state,choice)
        history.append(Trace(choice,state.error,state.spent))
        if not state.alive.any():
            break
    return history,form
