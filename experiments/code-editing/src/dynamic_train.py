"""Training-only supervision for the single-call student. No reference-policy KL."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from dynamic_policy import initial_input, readout, signals
from edit_world import advance, advance_error, begin, take
from response_policy import static_features, valid_moves
from response_train import (advantages, draw, evaluate_world, optimize, terminal_cost)


class Trajectories(NamedTuple):
    x: torch.Tensor
    mask: torch.Tensor
    valid: torch.Tensor
    choice: torch.Tensor
    old_logp: torch.Tensor
    rewards: torch.Tensor


def initialise(actor,teacher,examples,ridge=1e-3):
    """Project teacher derivatives onto a shared linear readout using only fit inputs.

    The projection is computed offline and can be dropped after training. The
    deployment network contains neither a teacher nor any automatic differentiation.
    """
    for key in ('body','stop','move'):
        getattr(actor,key).load_state_dict(getattr(teacher,key).state_dict())
    m = actor.slope.in_features+1
    dev = actor.slope.weight.device
    hh = torch.zeros((m,m),device=dev,dtype=torch.float64)
    hg = torch.zeros((m,16),device=dev,dtype=torch.float64)
    count = 0
    for obs,steps in examples:
        x,_ = initial_input(obs,steps)
        x = x[obs.valid]
        if not x.numel():
            continue
        with torch.enable_grad():
            x = x.detach().requires_grad_()
            grad, = torch.autograd.grad(teacher.move(teacher.body(x)).sum(),x)
        with torch.no_grad():
            _,basis = actor.basis(x)
            h = F.pad(basis,(0,1),value=1).double()
            hh += h.T @ h
            hg += h.T @ grad[:,12:].double()
            count += len(h)
    if count==0:
        raise ValueError('No valid fit actions')
    hh.diagonal()[:-1].add_(count*ridge)
    coef = torch.linalg.solve(hh,hg)
    with torch.no_grad():
        actor.slope.weight.copy_(coef[:-1].T)
        actor.slope.bias.copy_(coef[-1])
    return count


@torch.no_grad()
def demonstrate(actor,teacher,obs,steps,noise):
    """Teacher-forced and perturbed student trajectories with greedy expert labels."""
    x0,initial_mask = initial_input(obs,steps)
    form = actor(x0,initial_mask)
    static = static_features(obs)
    s = begin(obs,2)
    path = []
    for remaining in range(steps,0,-1):
        x = signals(obs,s,remaining)
        mask = valid_moves(obs,s,remaining)
        expert = teacher(torch.cat((static[:,None].expand(-1,2,-1,-1),x),-1),mask)
        top = expert.argmax(-1)
        choice = top.clone()
        student = readout(form,x,mask)[:,1]
        if noise:
            choice[:,1],_ = draw(student/noise)
        else:
            choice[:,1] = student.argmax(-1)
        path.append((x,mask,s.alive,top))
        s = advance(obs,s,choice)
    return x0,initial_mask,tuple(torch.stack(v) for v in zip(*path))


def imitate(actor,opt,teacher,obs,steps,noise=2.,temperature=3.):
    x0,mask0,(x,mask,alive,labels) = demonstrate(actor,teacher,obs,steps,noise)
    form = actor(x0,mask0)
    logits = readout(form,x,mask)
    weight = alive*(1.+labels.eq(0))
    lp = take((logits/temperature).log_softmax(-1),labels)
    loss = -(lp*weight).sum()/weight.sum().clamp_min(1)
    norm = optimize(actor,opt,loss)
    match = ((logits.argmax(-1)==labels)&alive).sum()/alive.sum().clamp_min(1)
    return torch.stack((loss.detach(),norm,match,labels.ne(0).float().sum(0).mean()))


@torch.no_grad()
def collect(actor,obs,gt,reward,steps,group,measured=None,temperature=1.):
    if not 1<=steps<=32 or group<2 or temperature<=0:
        raise ValueError('Invalid rollout budget')
    s = begin(obs,group)
    real = begin(measured,group) if measured is not None else None
    form = actor(*initial_input(obs,steps))
    err = gt.initial[:,None].expand(-1,group,-1)
    change = gt.first[:,None].expand(-1,group,-1,-1)
    count = torch.zeros_like(s.spent)
    prev = torch.zeros_like(count)
    path = []
    for remaining in range(steps,0,-1):
        x = signals(obs,s,remaining)
        mask = valid_moves(obs,s,remaining)
        choice,logp = draw(readout(form,x,mask)/temperature)
        active = s.alive
        move = active & choice.ne(0)
        err,change = advance_error(gt,err,change,move,(choice-1).clamp_min(0))
        s = advance(obs,s,choice)
        count = count+move
        if measured is not None:
            real = advance(measured,real,choice)
        score,risk = reward.potential(measured or obs,real or s,gt,err,count)
        path.append((x,mask,active,choice,logp,(score-prev)*move))
        prev = score
    batch = Trajectories(*(torch.stack(v) for v in zip(*path)))
    return batch._replace(rewards=terminal_cost(batch.rewards,batch.choice,risk))


def update(actor,opt,obs,batch,*,passes=2,clip=.2,discount=.9,temperature=1.,weights=None):
    adv = advantages(batch,discount)
    if weights is not None:
        adv = adv*weights[None,:,None]
    total = batch.valid.sum().clamp_min(1)
    x0,mask = initial_input(obs,len(batch.x))
    for _ in range(passes):
        form = actor(x0,mask)
        logits = readout(form,batch.x,batch.mask)/temperature
        lp = take(logits.log_softmax(-1),batch.choice)
        ratio = (lp-batch.old_logp).exp()
        gain = torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)
        loss = -gain.sum()/total
        norm = optimize(actor,opt,loss)
    clipped = ((ratio-1).abs()>clip)&batch.valid
    return torch.stack([loss.detach(),norm,batch.rewards.sum(0).mean(),
                        batch.choice.ne(0).float().sum(0).mean(),clipped.sum()/total])


@torch.no_grad()
def assess(actor,obs,gt,steps,reserve=3.,measured=None):
    """Use exactly the previous proxy metric for model selection."""
    form = actor(*initial_input(obs,steps))

    def score(features,valid):
        return readout(form,features[...,12:],valid)

    return evaluate_world(score,obs,gt,steps,reserve,measured)
