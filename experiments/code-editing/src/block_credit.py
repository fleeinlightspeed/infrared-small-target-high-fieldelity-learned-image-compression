"""Same-parent block policy gradients. Reward never enters the policy inputs."""
from typing import NamedTuple

import torch

from dynamic_policy import readout
from edit_world import take


ARMS = {'A1': ('return', 0.), 'A2': ('step', .9),
        'A3': ('return', .9), 'A4': ('return', 1.)}


class Sample(NamedTuple):
    # Shapes are [parents,144,...] and [decisions,parents,samples,...].
    x0: torch.Tensor
    feasible: torch.Tensor
    signals: torch.Tensor
    mask: torch.Tensor
    active: torch.Tensor
    action: torch.Tensor
    old_logp: torch.Tensor


def potential(initial, current):
    """Brightness SSE [..,GT and detected ROI]. Stabilizer is one squared gray level."""
    relative = (initial-current)/(initial+1.)
    return .7*relative[...,0]+.3*relative[...,1]


def payments(start, quality, active, delivered):
    """Return [depth,G] real increments corrected at each suffix's own terminal.

    start is the common *true* prefix quality, never a policy input.
    A STOP at the start of a block is a decision and can trigger delivery of
    a previously retained point. No inactive, padded depth receives credit.
    """
    previous = torch.cat((start.expand_as(quality[:1]),quality[:-1]),0)
    last = active & ~torch.cat((active[1:],torch.zeros_like(active[:1])),0)
    end = torch.where(last,delivered[None],quality)
    return torch.where(active,end-previous,0.)


def standardize(values, valid):
    # No extra zero comparison. A singleton or a constant group has zero gradient.
    count = valid.sum(-1,keepdim=True).clamp_min(1)
    mean = values.masked_fill(~valid,0.).sum(-1,keepdim=True)/count
    d = (values-mean).masked_fill(~valid,0.)
    sd = (d.square().sum(-1,keepdim=True)/count).sqrt()
    return d/sd.clamp_min(1e-6)


def credit(rewards, active, arm):
    """Standardize within a single shared starting state, not across images."""
    kind,gamma = ARMS[arm]
    discount = rewards.new_tensor([gamma**t for t in range(len(rewards))])[:,None]
    raw = (discount*rewards).sum(0)
    if kind=='step':
        return (discount*standardize(rewards,active)).sum(0),raw
    return standardize(raw,active[0]),raw


def join(samples):
    return Sample(*(torch.cat(field,dim=0 if i<2 else 1)
                    for i,field in enumerate(zip(*samples))))


def distribution(actor,batch):
    return readout(actor(batch.x0,batch.feasible),batch.signals,batch.mask).log_softmax(-1)


def divergence(p,q,valid):
    # Exact categorical KL on all policy-visible, feasible actions, including STOP.
    ok = torch.isfinite(p)
    diff = torch.where(ok,p,0.)-torch.where(ok,q,0.)
    return ((p.exp()*diff).sum(-1)*valid).sum()/valid.sum().clamp_min(1)


def optimize(actor, reference, optimizer, samples, advantages, passes=2, clip=.2):
    """Clipped conditional per-decision ratios, one block advantage per suffix.

    Only the first block of each sampled suffix contributes log probabilities.
    The common prefix and all later blocks are detached.
    """
    batch = join(samples)
    adv = torch.stack(advantages).to(batch.old_logp)[None]
    weight = batch.active.to(adv)
    count = weight.sum().clamp_min(1)
    with torch.no_grad():
        old = distribution(actor,batch)
        ref = distribution(reference,batch)
        diff = (take(old,batch.action)-batch.old_logp).abs().masked_fill(~batch.active,0.).max()
        if not torch.isfinite(diff) or diff>1.e-3:
            raise RuntimeError(f'On-policy likelihood mismatch {float(diff)}')
        kl0 = divergence(old,ref,weight)
        entropy = -(old.exp()*old.masked_fill(~torch.isfinite(old),0.)).sum(-1)
    for _ in range(passes):
        logp = take(distribution(actor,batch),batch.action)
        ratio = (logp-batch.old_logp).exp()
        objective = torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)
        loss = -(objective*weight).sum()/count
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        new = distribution(actor,batch)
        ratio = (take(new,batch.action)-batch.old_logp).exp()
        values = torch.stack([loss.detach(),norm,kl0,divergence(old,new,weight),
                      (entropy*weight).sum()/count,(((ratio-1).abs()>clip)*weight).sum()/count,
                      diff,count])
        if not values.isfinite().all():
            raise RuntimeError('Nonfinite policy update')
        return dict(zip(('loss','grad_norm','kl_to_frozen','update_kl','entropy',
                         'clip_fraction','old_logp_error','tokens'),values.tolist()))
