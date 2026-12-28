"""Process GRPO on cached decoder responses. Training targets never enter observations."""
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

from edit_world import advance, advance_error, begin, psnr_gain, take, weighted
from response_policy import current_features, proxy_score, static_features, valid_moves


class Origin(NamedTuple):
    reference: torch.Tensor        # original predicted-region SSE [image,4]
    target: torch.Tensor           # original training-only target SSE [image,1]
    offset: torch.Tensor           # measured entropy balance of current symbols [image,1]


@dataclass(frozen=True)
class Reward:
    gt_mix: float = .7
    rate_weight: float = .025
    reserve: float = 3.
    bg_tolerance: float = .015
    bg_weight: float = 12.
    step_cost: float = .004
    fail_weight: float = 1.
    linear_mix: float = 0.

    def __post_init__(self):
        if not 0 <= self.gt_mix <= 1 or not 0 <= self.linear_mix <= 1 or min(vars(self).values()) < 0:
            raise ValueError('Invalid reward parameters')

    def improvement(self, initial, current):
        # Linearize the gain at the initial distortion to reduce emphasis on
        # further improvements to already accurate pixels.
        gain = psnr_gain(initial+1, current+1)
        if not self.linear_mix:
            return gain
        linear = (10/math.log(10))*(initial-current)/(initial+1)
        return (1-self.linear_mix)*gain+self.linear_mix*linear

    def potential(self, obs, state, gt, err, edits, origin=None):
        # A unit squared gray-level floor limits unstable gains on very small targets.
        base = (obs.distortion.initial if origin is None else origin.reference)[:,None]
        target = (gt.initial if origin is None else origin.target)[:,None,0]
        pg = self.improvement(weighted(base),weighted(state.error))
        tg = self.improvement(target,err[...,0])
        gain = self.gt_mix*tg + (1-self.gt_mix)*pg
        bg = psnr_gain(base[...,3]-target+1,state.error[...,3]-err[...,0]+1)
        debt = (state.spent+self.reserve).relu()
        quality = gain - self.bg_weight*(-bg-self.bg_tolerance).relu()
        score = quality - self.rate_weight*(debt-self.reserve) - self.step_cost*edits
        # Estimated risk of losing the improvement at the hard per-file byte check.
        # Only the LAST EDIT receives this charge. A STOP action always pays zero.
        failure = self.fail_weight*quality.relu()*(debt/8).clamp_max(1)
        return score, failure


class Batch(NamedTuple):
    features: torch.Tensor       # [time, image, trajectory, move, feature]
    allowed: torch.Tensor        # feasible moves (STOP is implicit)
    valid: torch.Tensor          # trajectory active before decision
    choice: torch.Tensor
    old_logp: torch.Tensor
    rewards: torch.Tensor


def draw(logits):
    # Exponential race gives categorical samples, including when only STOP is valid.
    action = (logits - torch.empty_like(logits).exponential_().log()).argmax(-1)
    return action, take(logits.log_softmax(-1), action)


def terminal_cost(rewards, choice, cost):
    lengths = choice.ne(0).sum(0)
    delta = -(cost*(lengths>0)).unsqueeze(0)
    return rewards.scatter_add(0, (lengths-1).clamp_min(0).unsqueeze(0), delta)


@torch.no_grad()
def collect(actor, obs, gt, objective, steps=32, group=32, measured=None, origin=None):
    if not 1 <= steps <= 32 or group < 2:
        raise ValueError('Expected at least two trajectories and 1..32 decisions')
    s = begin(obs, group)
    hidden = begin(measured,group) if measured is not None else None
    static = static_features(obs)
    e = gt.initial[:, None].expand(-1, group, -1)
    change = gt.first[:, None].expand(-1, group, -1, -1)
    edits = torch.zeros_like(s.spent)
    prev = torch.zeros_like(edits)
    initial_risk = torch.zeros_like(prev)
    if origin is not None:
        s = s._replace(spent=s.spent+origin.offset)
        if hidden is not None:
            hidden = hidden._replace(spent=hidden.spent+origin.offset)
        prev,initial_risk = objective.potential(measured or obs,hidden or s,gt,e,edits,origin)
    path = []
    for remaining in range(steps, 0, -1):
        x = current_features(obs, s, static, remaining)
        mask = valid_moves(obs, s, remaining)
        choice, old = draw(actor(x, mask))
        move = s.alive & choice.ne(0)
        e, change = advance_error(gt, e, change, move, (choice-1).clamp_min(0))
        valid = s.alive
        s = advance(obs, s, choice)
        edits = edits + move
        if measured is None:
            score, failure = objective.potential(obs,s,gt,e,edits,origin)
        else:
            # An estimated world provides observations. Privileged measured
            # responses still determine rewards and cannot change sampling.
            hidden = advance(measured,hidden,choice)
            score, failure = objective.potential(measured,hidden,gt,e,edits,origin)
        path.append((x, mask, valid, choice, old, (score-prev)*move))
        prev = score
    batch = Batch(*(torch.stack(v) for v in zip(*path)))
    return batch._replace(rewards=terminal_cost(batch.rewards, batch.choice, failure-initial_risk))


def normalize(values, valid, floor=.01):
    # Per image and depth, add one zero comparison to the active group.
    count = valid.sum(-1, keepdim=True)+1
    mean = values.masked_fill(~valid, 0.).sum(-1, keepdim=True)/count
    c = (values-mean).masked_fill(~valid, 0.)
    var = (c.square().sum(-1, keepdim=True)+mean.square())/count
    return c / var.sqrt().clamp_min(floor)


def advantages(batch, discount=1.):
    if not 0 <= discount <= 1:
        raise ValueError('Expected discount in [0,1]')
    normal = normalize(batch.rewards, batch.valid)
    if discount == 1:
        return normal.flip(0).cumsum(0).flip(0).masked_fill(~batch.valid, 0.)
    result = torch.empty_like(normal)
    tail = 0.
    for t in reversed(range(len(normal))):
        tail = normal[t]+discount*tail
        result[t] = tail
    return result.masked_fill(~batch.valid, 0.)


def optimize(actor, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 5, error_if_nonfinite=True)
    opt.step()
    return norm


def update(actor, opt, batch, *, passes=2, clip=.2, discount=.9, weights=None):
    """Reuse the exact sampled support. Clipped ratios, no reference net or KL term."""
    adv = advantages(batch, discount)
    if weights is not None:
        adv = adv*weights[None, :, None]
    count = batch.valid.sum().clamp_min(1)
    for _ in range(passes):
        logits = actor(batch.features, batch.allowed)
        lp = take(logits.log_softmax(-1), batch.choice)
        ratio = (lp-batch.old_logp).exp()
        gain = torch.minimum(ratio*adv, ratio.clamp(1-clip, 1+clip)*adv)
        loss = -gain.sum()/count
        norm = optimize(actor, opt, loss)
    clipped = ((ratio-1).abs()>clip) & batch.valid
    return torch.stack([loss.detach(), norm, batch.rewards.sum(0).mean(),
                        batch.choice.ne(0).float().sum(0).mean(), clipped.sum()/count])


@torch.no_grad()
def demonstrations(obs, steps, *, samples=2, temperature=.4):
    """Populate imitation states from the analytic control and its noisy variant.

    This stage only accesses predicted support. The first rollout is greedy. The
    second can visit states with early mistakes. Targets are always greedy.
    """
    s = begin(obs, samples)
    static = static_features(obs)
    history = []
    for remaining in range(steps, 0, -1):
        x = current_features(obs, s, static, remaining)
        mask = valid_moves(obs, s, remaining)
        logits = proxy_score(obs, s)
        logits[..., 1:].masked_fill_(~mask, -torch.inf)
        target = logits.argmax(-1)
        history.append((x, mask, target, s.alive))
        action = target.clone()
        if samples > 1:
            noisy, _ = draw(logits[:, 1:]/temperature)
            action[:, 1:] = noisy
        s = advance(obs, s, action)
    return [torch.stack(v) for v in zip(*history)]


def imitate(actor, opt, obs, steps):
    x, mask, target, valid = demonstrations(obs, steps)
    logits = actor(x, mask)
    logp = take(logits.log_softmax(-1), target)
    # STOP is only observed once per trajectory.
    w = (1.+target.eq(0))*valid
    loss = -(logp*w).sum()/w.sum().clamp_min(1.)
    norm = optimize(actor, opt, loss)
    correct = ((logits.argmax(-1)==target)&valid).sum()/valid.sum().clamp_min(1)
    return torch.stack([loss.detach(), norm, correct, target.ne(0).float().sum(0).mean()])


@torch.no_grad()
def evaluate_world(actor, obs, gt, steps, reserve=2., measured=None):
    """Validation diagnostic. Surrogate error and entropy, with NO actual packet check."""
    s = begin(obs)
    hidden = begin(measured) if measured is not None else None
    e, change = gt.initial[:, None], gt.first[:, None]
    static = static_features(obs)
    base = obs.distortion.initial
    gt_base = gt.initial[:, 0]
    history = []
    for remaining in range(steps, 0, -1):
        mask = valid_moves(obs, s, remaining)
        if actor is None:
            logits = proxy_score(obs, s)
            logits[..., 1:].masked_fill_(~mask, -torch.inf)
        else:
            logits = actor(current_features(obs, s, static, remaining), mask)
        choice = logits.argmax(-1)
        move = s.alive & choice.ne(0)
        e, change = advance_error(gt, e, change, move, (choice-1).clamp_min(0))
        s = advance(obs, s, choice)
        count = (s.used & obs.valid[:, None]).sum(-1)
        good = ((weighted(s.error[:, 0])<weighted(base)) & (s.error[:, 0, 3]<=1.01*base[:, 3]))
        safe = good & (s.spent[:, 0]<=-reserve)
        real = s
        if measured is not None:
            hidden = advance(measured,hidden,choice)
            real = hidden
        accepted = ((weighted(real.error[:,0])<weighted(base)) & (real.error[:,0,3]<=1.01*base[:,3]))
        history.append((good,safe,e[:,0,0],real.spent[:,0],count[:,0],real.error[:,0,3],accepted))
    good,safe,err,rate,count,full,accepted = [torch.stack(v) for v in zip(*history)]
    time = torch.arange(1, steps+1, device=base.device)[:, None]
    last = (time*torch.where(safe.any(0), safe, good)).amax(0)
    ix = torch.arange(len(base), device=base.device)

    def chosen(v, init=0.):
        return torch.where(last>0, v[(last-1).clamp_min(0), ix], init)

    last = last*chosen(accepted, False)
    err, rate = chosen(err, gt_base), chosen(rate)
    gain = psnr_gain(gt_base.sum(), err.sum())
    bg = psnr_gain((base[:, 3]-gt_base).sum(), (chosen(full,base[:, 3])-err).sum())
    # A conservative pooled diagnostic penalizes debt without accessing a test set.
    risk = ((rate+reserve)/8).clamp(0,1)
    adjusted = err + risk*(gt_base-err).relu()
    return dict(gain=float(gain), risk_adjusted=float(psnr_gain(gt_base.sum(),adjusted.sum())),
                background=float(bg), edits=float(chosen(count).float().mean()),
                over=int((rate>0).sum()), bits=float(rate.mean()),
                unchanged=int((last==0).sum()), worse=int((err>gt_base).sum()))
