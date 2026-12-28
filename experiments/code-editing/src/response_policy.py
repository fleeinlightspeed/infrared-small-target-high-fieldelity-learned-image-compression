"""A permutation-equivariant actor for a variable number of discrete latent edits."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from edit_world import advance, begin, psnr_gain, weighted


def static_features(obs):
    # All features come from a frozen compression model and predicted support.
    x = obs.features
    curvature = obs.distortion.cross.diagonal(dim1=1,dim2=3).transpose(1,2) * .5
    return torch.stack([
        (x[...,0]/10).asinh(), x[...,1]*2, (x[...,2]/2).asinh(), x[...,3].asinh(),
        x[...,4].clamp_min(.01).log(), x[...,5].clamp_min(0).log1p(), x[...,7].asinh(),
        x[...,8], x[...,10], obs.rate.asinh(),
        (curvature[...,0]/10).log1p(), (curvature[...,3]/100).log1p(),
    ],-1).clamp(-8,8)


def current_features(obs, state, static, remaining):
    delta = state.change.transpose(-1,-2)
    before = state.error.unsqueeze(-2)
    # Stabilize highly accurate or empty target regions.
    g = psnr_gain(before+1, before+delta+1)
    raw = weighted(delta)
    dr = obs.rate[:,None,:]
    spent = state.spent[...,None]
    price = (spent+dr+2).relu() - (spent+2).relu()
    context = torch.stack([
        state.spent.div(5).asinh(), torch.full_like(state.spent,1/remaining),
        (state.error[...,0].clamp_min(0)/25).log1p(), (state.error[...,3].clamp_min(0)/65536).log1p(),
        obs.area[:,0,None].expand_as(state.spent).log1p(),
    ],-1)
    transition = torch.stack([
        g[...,0],g[...,1],g[...,2]*4,g[...,3]*100,
        (delta[...,0]/5).asinh(),(delta[...,1]/10).asinh(),
        (delta[...,2]/20).asinh(),(delta[...,3]/100).asinh(),
        (raw/5).asinh(), (price/3).asinh(), ((spent+dr)/5).asinh(),
    ],-1)
    shape = (*transition.shape[:3],-1)
    return torch.cat([static[:,None].expand(shape), transition,
                      context[:,:,None].expand(shape)],-1).clamp(-8,8)


class ResponseActor(nn.Module):
    """Score actions with shared weights, pool feasible actions for an independent STOP."""
    def __init__(self, width=48):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(28,width), nn.SiLU(),
                                  nn.Linear(width,width), nn.SiLU())
        self.move = nn.Linear(width,1)
        self.stop = nn.Sequential(nn.Linear(2*width,width), nn.SiLU(), nn.Linear(width,1))

    def forward(self, features, valid):
        h = self.body(features)
        mask = valid[...,None]
        mean = (h * mask).sum(-2)/mask.sum(-2).clamp_min(1)
        top = h.masked_fill(~mask,-torch.inf).amax(-2)
        top = torch.where(mask.any(-2),top,torch.zeros_like(top))
        stop = self.stop(torch.cat((mean,top),-1))
        scores = self.move(h).squeeze(-1).masked_fill(~valid,-torch.inf)
        return torch.cat([stop, scores], -1)


def valid_moves(obs, state, remaining, cap=18.):
    # Intermediate debt is permitted. Late decisions have less room to repay it.
    delta = obs.rate[:,None,:]
    limit = min(cap, (remaining-1)*6.-1.)
    rate_ok = (delta+state.spent[...,None] <= limit) | (delta<0)
    return (~state.used) & state.alive[...,None] & rate_ok


def proxy_score(obs, state):
    # Fixed greedy control from predicted distortion and the running entropy balance.
    delta = state.change.transpose(-1,-2)
    def price(x):
        return .05*x+.5*(x+2).relu()+2*(x-5).relu()
    spent = state.spent[...,None]
    value = -weighted(delta) - .002*delta[...,3] - price(spent+obs.rate[:,None]) + price(spent)
    return torch.cat([torch.full_like(spent,.1),value],-1)


class Trace(NamedTuple):
    choice: torch.Tensor
    error: torch.Tensor
    spent: torch.Tensor


@torch.no_grad()
def plan(obs, actor, steps, *, start_bits=None, fixed_steps=False):
    if type(steps) is not int or not 1<=steps<=32:
        raise ValueError('Expected 1..32 policy decisions')
    s = begin(obs)
    if start_bits is not None:
        s = s._replace(spent=s.spent+start_bits)
    static = static_features(obs)
    trace = []
    for t in range(steps):
        remaining = steps-t
        mask = valid_moves(obs,s,remaining)
        if actor is None:
            logits = proxy_score(obs,s)
            logits[...,1:].masked_fill_(~mask,-torch.inf)
        else:
            logits = actor(current_features(obs,s,static,remaining),mask)
        if fixed_steps:
            logits[...,0].masked_fill_(mask.any(-1),-torch.inf)
        choice = logits.argmax(-1)
        s = advance(obs,s,choice)
        trace.append(Trace(choice, s.error, s.spent))
        if not s.alive.any():
            break
    return trace


def indicators(trace, k):
    """Build ordered prefix selection vectors, dropping the STOP column."""
    actions = torch.stack([d.choice for d in trace],0)
    return F.one_hot(actions,num_classes=k+1)[...,1:].cumsum(0)


@torch.no_grad()
def shortlist(obs, actor, steps, direct, keep, savings, *, strategy="trajectory"):
    """Choose once which responses merit a real batched render.

    Only the final stage applies edits. The provisional plan uses estimated
    responses with the same actor and its ordered prefix gives priority ranks.
    """
    if not (0<keep<=direct<=obs.valid.size(1) and 0<=savings<=obs.valid.size(1)-direct):
        raise ValueError('Invalid response budget')
    if strategy=='first':
        rank = -torch.arange(obs.valid.size(1),device=obs.valid.device)[None].expand_as(obs.valid)
        length = 0
    else:
        s = begin(obs)
        mask = valid_moves(obs,s,steps)
        if actor is None:
            score = proxy_score(obs,s)[:,0,1:].masked_fill(~mask[:,0],-torch.inf)
        else:
            score = actor(current_features(obs,s,static_features(obs),steps),mask)[:,0,1:]
        rank = score.clamp(-100,100)
        length = 1
        if strategy=='trajectory':
            trace = plan(obs,actor,steps)
            order = indicators(trace,obs.valid.size(1))[:,:,0].sum(0)
            rank = rank + 500*order
            length += len(trace)
        elif strategy!='score':
            raise ValueError('Unknown shortlist strategy')
        rank = rank.masked_fill(~obs.valid,-torch.inf)
    target = rank[:,:direct].topk(keep,dim=-1).indices
    save = rank[:,direct:].topk(savings,dim=-1).indices + direct
    return torch.cat((target,save),dim=1),length
