"""Replay candidate subsets using the frozen decoder's single-edit responses.

Each column of the local dictionary is an exact one-symbol reconstruction difference.
Pixel effects and rate deltas of different symbols are approximated as additive.
The quadratic error includes all pairwise interactions of the pixel responses.
"""
from pathlib import Path
from typing import NamedTuple

import torch


class Field(NamedTuple):
    initial: torch.Tensor       # [image, region]
    first: torch.Tensor         # [image, region, action]
    cross: torch.Tensor         # [image, action, region, action]


class Observation(NamedTuple):
    distortion: Field           # predicted masks only
    features: torch.Tensor      # [image, action, feature]
    valid: torch.Tensor
    rate: torch.Tensor
    base_rate: torch.Tensor
    area: torch.Tensor
    ids: torch.Tensor
    delta: torch.Tensor


class State(NamedTuple):
    error: torch.Tensor         # [image, sample, region]
    change: torch.Tensor        # [image, sample, region, action]
    used: torch.Tensor          # [image, sample, action]
    spent: torch.Tensor         # [image, sample]
    alive: torch.Tensor


def stack_data(root, names, device):
    data = [torch.load(Path(root)/(Path(n).stem+'.pt'),map_location='cpu',weights_only=True)
            for n in names]
    return {k:torch.stack([item[k] for item in data]).to(device) for k in data[0]}


def to_batch(item):
    return {key:t[None] for key,t in item.items()}


def subset(data, idx):
    return {k:v[idx] for k,v in data.items()}


def columns(data, direct, saving, start=64):
    # Preserve original order. Inference may construct a smaller bank directly.
    n = data['ids'].shape[1]
    if not (1 <= direct <= start <= n and 0 <= saving <= n-start):
        raise ValueError('Invalid candidate subset')
    return torch.cat((torch.arange(direct), torch.arange(start,start+saving))).to(data['ids'].device)


def field(data, ix, prefix=''):
    d0 = data[prefix+'initial']
    b = data[prefix+'linear'].index_select(-1, ix)
    gram = data[prefix+'gram'].index_select(-1,ix).index_select(-2,ix)
    return Field(d0, b+gram.diagonal(dim1=2,dim2=3), 2*gram.transpose(1,2).contiguous())


def observe(data, ix):
    # Explicit allowlist prevents training-only region annotations reaching the actor.
    def col(key):
        return data[key].index_select(1,ix)
    return Observation(field(data,ix), col('feature'), col('valid'), col('rate'),
                       data['base_rate'], data['area'], col('ids'), col('delta'))


def begin(obs, samples=1):
    initial, first, _ = obs.distortion
    valid = obs.valid[:,None,:].expand(-1,samples,-1)
    return State(initial[:,None].expand(-1,samples,-1),
                 first[:,None].expand(-1,samples,-1,-1),
                 ~valid, initial.new_zeros(len(initial),samples), valid.any(-1))


def take(values, index):
    """Select one item on the final axis for each image and trajectory."""
    return values.gather(-1, index[...,None]).squeeze(-1)


def advance_error(f, error, change, move, index):
    step = index.unsqueeze(-1).expand_as(error)
    gain = take(change, step)
    interaction = f.cross[torch.arange(len(f.initial),device=error.device)[:,None],index]
    return (error+gain*move[:,:,None], change+interaction*move[:,:,None,None])


def advance(obs, state, choice):
    """Choice zero denotes STOP. Other choices are one-based column indices."""
    move = choice.ne(0) & state.alive
    index = (choice-1).clamp_min(0)
    error, change = advance_error(obs.distortion, state.error, state.change, move,index)
    rate = take(obs.rate[:,None,:].expand_as(state.used),index)
    used = state.used | (move[...,None] & (torch.arange(len(obs.rate[0]),device=index.device)==index[...,None]))
    return State(error, change, used, state.spent+rate*move, move & ~used.all(-1))


def weighted(v):
    """ROI energy on the last axis, without the separate background constraint."""
    return .8*v[...,0]+.18*v[...,1]+.02*v[...,2]


def psnr_gain(initial, current):
    return 10*(initial.clamp_min(1.e-5).log10() - current.clamp_min(1.e-5).log10())
