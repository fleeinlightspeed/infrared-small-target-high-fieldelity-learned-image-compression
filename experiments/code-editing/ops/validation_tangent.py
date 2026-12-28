"""Update stale C16 move scores using a local affine approximation, validation only."""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch

import validation_frequency as freq
from edit_world import advance, begin
from response_policy import current_features, static_features, Trace, valid_moves


MODES = ['dense','cached2','cached4','cached16','tangent2','tangent4','tangent16']
reference_plan = freq.scheduled


def silu_prime(x):
    p = torch.sigmoid(x)
    return p*(1+x*(1-p))


class Tangent:
    """First-order response of each move logit, with a fixed STOP score."""
    def __init__(self,actor,x,valid):
        a,b,c,d = actor.body
        u = a(x)
        v = c(b(u))
        h = d(v)
        self.scores = actor.move(h).squeeze(-1)
        mask = valid[...,None]
        mean = (h*mask).sum(-2)/mask.sum(-2).clamp_min(1)
        high = h.masked_fill(~mask,-torch.inf).amax(-2)
        high = torch.where(mask.any(-2),high,torch.zeros_like(high))
        self.stop = actor.stop(torch.cat((mean,high),-1))
        # Only the last sixteen features can vary within a local plan.
        self.x = x[...,12:]
        grad = (silu_prime(v)*actor.move.weight) @ c.weight
        self.coef = (grad*silu_prime(u)) @ a.weight[:,12:]

    def __call__(self,x,valid):
        scores = self.scores + ((x[...,12:]-self.x)*self.coef).sum(-1)
        return torch.cat([self.stop,scores.masked_fill(~valid,-torch.inf)],-1)


@torch.no_grad()
def scheduled(obs,pair,steps,*,start_bits=None,fixed_steps=False):
    actor,mode,counter = pair
    if not mode.startswith('tangent'):
        trace = reference_plan(obs,pair,steps,start_bits=start_bits,fixed_steps=fixed_steps)
        counter.update(coefficients=0,linear_steps=0)
        return trace
    assert not counter and not fixed_steps and steps==16 and mode in MODES
    period = int(mode[7:])
    state = begin(obs)
    if start_bits is not None:
        state = state._replace(spent=state.spent+start_bits)
    static = static_features(obs)
    history = []
    counter.update(actor_calls=0,rule_calls=0,decisions=0,coefficients=0,linear_steps=0)
    for t in range(steps):
        mask = valid_moves(obs,state,steps-t)
        x = current_features(obs,state,static,steps-t)
        if t%period==0:
            score = Tangent(actor,x,mask)
            counter['actor_calls'] += 1
            counter['coefficients'] += 1
        else:
            counter['linear_steps'] += 1
        choice = score(x,mask).argmax(-1)
        state = advance(obs,state,choice)
        history.append(Trace(choice,state.error,state.spent))
        counter['decisions'] += 1
        if not state.alive.any():
            break
    return history


def run(a):
    import eval_response
    meta = eval_response.record_meta

    def record(params,names):
        info = meta(params,names)
        p = Path(__file__)
        info['source'][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        return info

    with patch.object(freq,'MODES',MODES), patch.object(freq,'scheduled',scheduled), \
         patch.object(eval_response,'record_meta',record):
        freq.run(a)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    run(p.parse_args())
