"""GRPO with dense quadratic feedback and a group-relative measured endpoint.

All endpoint measurements and rewards are training-time operations. The deployed
actor and the visited-prefix selection rule are unchanged.
"""
from typing import NamedTuple

import torch

from dynamic_policy import initial_input, readout, signals
from dynamic_train import Trajectories
from edit_world import advance, advance_error, begin, psnr_gain, take, weighted
from response_policy import valid_moves
from response_train import advantages, draw, optimize, terminal_cost


class Rollout(NamedTuple):
    batch: Trajectories
    selected: torch.Tensor
    proxy_gt: torch.Tensor
    proxy_bits: torch.Tensor


@torch.no_grad()
def sample(actor,obs,gt,measured,reward,steps,group,reserve=3.,temperature=1.,greedy=False):
    if not 1<=steps<=32 or group<1 or temperature<=0:
        raise ValueError('Invalid trajectory configuration')
    form = actor(*initial_input(obs,steps))
    state = begin(obs,group)
    actual = begin(measured,group)
    initial = obs.distortion.initial[:,None]
    err = gt.initial[:,None].expand(-1,group,-1)
    change = gt.first[:,None].expand(-1,group,-1,-1)
    count = torch.zeros_like(state.spent)
    prev = torch.zeros_like(count)
    safe = torch.zeros_like(state.alive)
    selected = torch.zeros_like(state.used)
    chosen_error = err[...,0]
    chosen_bits = torch.zeros_like(count)
    path = []
    for remaining in range(steps,0,-1):
        x = signals(obs,state,remaining)
        valid = valid_moves(obs,state,remaining)
        logits = readout(form,x,valid)/temperature
        if greedy:
            choice = logits.argmax(-1)
            logp = take(logits.log_softmax(-1),choice)
        else:
            choice,logp = draw(logits)
        active = state.alive
        move = active & choice.ne(0)
        state = advance(obs,state,choice)
        # Prefix selection sees deployment features only.
        good = move & (weighted(state.error)<weighted(initial)) & (state.error[...,3]<=1.01*initial[...,3])
        feasible = good & (state.spent<=-reserve)
        keep = feasible | (~safe & good)
        safe |= feasible
        selected = torch.where(keep[...,None],state.used & obs.valid[:,None],selected)
        # Neither measured fields nor training targets can feed back into the policy.
        actual = advance(measured,actual,choice)
        err,change = advance_error(gt,err,change,move,(choice-1).clamp_min(0))
        chosen_error = torch.where(keep,err[...,0],chosen_error)
        chosen_bits = torch.where(keep,actual.spent,chosen_bits)
        count = count+move
        score,risk = reward.potential(measured,actual,gt,err,count)
        path.append((x,valid,active,choice,logp,(score-prev)*move))
        prev = score
    batch = Trajectories(*(torch.stack(v) for v in zip(*path)))
    batch = batch._replace(rewards=terminal_cost(batch.rewards,batch.choice,risk))
    return Rollout(batch,selected,chosen_error,chosen_bits)


def terminal_utility(reward,initial,target,error,true_error,spent,proposed,overflow=None):
    """Same quality and size guards as the encoder, or a soft entropy approximation."""
    before,ref = initial[:,None],target[:,None,0]
    quality = (weighted(error)<weighted(before)) & (error[...,3]<=1.01*before[...,3])
    delta = reward.gt_mix*reward.improvement(ref,true_error)
    delta = delta+(1-reward.gt_mix)*reward.improvement(weighted(before),weighted(error))
    bg = psnr_gain(before[...,3]-ref+1,error[...,3]-true_error+1)
    delta -= reward.bg_weight*(-bg-reward.bg_tolerance).relu()
    if overflow is None:
        failure = ((spent+reward.reserve)/8).clamp(0,1)
    else:
        failure = overflow.float()
    value = torch.where(quality,delta*(1-failure),torch.zeros_like(delta))
    return value-reward.step_cost*proposed


def credit(batch,utility,mix,discount):
    """Standardize terminal returns across the image's actual trajectories only."""
    centered = utility-utility.mean(-1,keepdim=True)
    outcome = centered/centered.square().mean(-1,keepdim=True).sqrt().clamp_min(.05)
    process = advantages(batch,discount)
    # Bound the relative scale of the accumulated process advantage at early steps.
    lengths = batch.valid.float().flip(0).cumsum(0).flip(0)
    process = process/lengths.clamp_min(1).sqrt()
    return ((1-mix)*process+mix*outcome[None]).masked_fill(~batch.valid,0.)


def improve(actor,opt,obs,batch,utility,weights,*,mix=.6,temperature=1.,discount=.95,passes=2,clip=.2):
    if not (0<=mix<1 and 0<=discount<=1 and passes>=1):
        raise ValueError('Keep a nonzero process reward')
    adv = credit(batch,utility,mix,discount)*weights[None,:,None]
    x0,mask = initial_input(obs,len(batch.x))
    total = batch.valid.sum().clamp_min(1)
    for _ in range(passes):
        form = actor(x0,mask)
        logits = readout(form,batch.x,batch.mask)/temperature
        logp = take(logits.log_softmax(-1),batch.choice)
        ratio = (logp-batch.old_logp).exp()
        gain = torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)
        loss = -gain.sum()/total
        norm = optimize(actor,opt,loss)
    clipped = ((ratio-1).abs()>clip)&batch.valid
    return torch.stack([loss.detach(),norm,clipped.sum()/total])
