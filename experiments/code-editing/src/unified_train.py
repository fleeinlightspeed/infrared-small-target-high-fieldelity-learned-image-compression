"""Online group sampling on one image at a time with exact FTIC synthesis rewards."""
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from response_train import Reward, advantages, terminal_cost
from unified_codec import luma, symbol_bits
from unified_policy import apply, bit_count, check_steps, choose, log_prob, select_move


@torch.no_grad()
def measure(net, h, x, q, chunk):
    """Training only. No entropy coding. The policy never sees these tensors."""
    residuals, rates = [], []
    for part in q.split(chunk):
        mu, sigma, corr = net.tca(h.expand(len(part), -1, -1, -1), part)
        rec = net.g_s(part + .5 * corr.tanh()).clamp(0, 1)
        residuals.append(luma(rec) - x.gray)
        rates.append(bit_count(part, symbol_bits(net, part, mu, sigma)))
    return torch.cat(residuals), torch.cat(rates)


def regions(x, gt):
    halo = F.max_pool2d(x.core, 3, stride=1, padding=1)
    return torch.cat((x.core, halo, x.box, torch.ones_like(x.core), gt.float()), 1)[0]


def energies(err, masks):
    return err.square().flatten(1) @ masks.flatten(1).T


def potential(initial, current, bits, edits):
    # Adapt actual SSEs to the historical M07 objective. First four columns
    # are core / halo / box / full image. The last is training-only GT.
    obs = SimpleNamespace(distortion=SimpleNamespace(initial=initial[:, :4]))
    truth = SimpleNamespace(initial=initial[:, 4:])
    state = SimpleNamespace(error=current[None, :, :4], spent=bits[None])
    score, risk = Reward(linear_mix=1.).potential(
        obs, state, truth, current[None, :, 4:], edits[None])
    return score[0], risk[0]


@dataclass
class Decision:
    rows: torch.Tensor
    q: torch.Tensor
    action: torch.Tensor
    old_logp: torch.Tensor
    residual: torch.Tensor
    bit_change: torch.Tensor


@dataclass
class Rollout:
    path: list[Decision]
    rewards: torch.Tensor   # [time, image=1, group], terminal charge included
    valid: torch.Tensor     # active before the decision, including an actual STOP
    steps: int


@torch.no_grad()
def collect(policy, net, h, x, gt, *, steps, group, chunk):
    check_steps(steps)
    if group < 2 or chunk < 1 or gt.shape != x.core.shape or not x.core.any():
        raise ValueError("need a nonempty prediction, matching GT and group >= 2")
    masks = regions(x, gt)
    err0, bits0 = measure(net, h, x, x.q0, chunk)
    initial = energies(err0, masks)
    err = err0.expand(group, -1, -1, -1).clone()
    bits = bits0.expand(group).clone()
    q = x.q0.expand(group, -1, -1, -1).clone()
    previous = q.new_zeros(group)
    risk = q.new_zeros(group)
    rewards = q.new_zeros((steps, 1, group))
    valid = torch.zeros_like(rewards, dtype=torch.bool)
    choices = torch.zeros_like(rewards, dtype=torch.long)
    rows = torch.arange(group, device=q.device)
    path = []
    for t in range(steps):
        if not len(rows):
            break
        before = q[rows]
        pred = policy(x, before, steps)
        action = choose(pred, sample=True)
        old = log_prob(pred, action)
        valid[t, 0, rows] = True
        choices[t, 0, rows] = action
        residual = err[rows]  # advanced indexing copies the pre-edit label
        change = q.new_zeros(len(rows))
        move = action.ne(0)
        active = rows[move]
        if len(active):
            after = apply(before[move], action[move])
            new_err, new_bits = measure(net, h, x, after, chunk)
            score, cost = potential(initial, energies(new_err, masks), new_bits - bits0,
                                    new_bits.new_full(new_bits.shape, t + 1))
            rewards[t, 0, active] = score - previous[active]
            change[move] = new_bits - bits[active]
            q[active], err[active], bits[active] = after, new_err, new_bits
            previous[active], risk[active] = score, cost
        path.append(Decision(rows, before, action, old, residual, change))
        rows = active
    length = len(path)
    rewards = terminal_cost(rewards[:length], choices[:length], risk[None])
    return Rollout(path, rewards, valid[:length], steps)


def update(policy, optimizer, x, batch, *, chunk, passes=2, discount=.9,
           residual_weight=.1, rate_weight=.05, clip=.2):
    """Replay the same states with gradients, never resample during PPO updates."""
    if chunk < 1 or passes < 1 or not 0 < clip < 1 or min(residual_weight, rate_weight) < 0:
        raise ValueError("invalid update settings")
    adv = advantages(batch, discount)
    count = batch.valid.sum()
    moves = sum(d.action.ne(0).sum() for d in batch.path)
    roi = .8 * x.core + .18 * F.max_pool2d(x.core, 3, 1, 1) + .02 * x.box
    # Mix global and target-region supervision even for single-pixel targets.
    weights = .5 / roi.numel() + .5 * roi / roi.sum().clamp_min(1.e-6)
    for _ in range(passes):
        optimizer.zero_grad(set_to_none=True)
        totals = adv.new_zeros(4)
        for t, d in enumerate(batch.path):
            for start in range(0, len(d.rows), chunk):
                s = slice(start, start + chunk)
                action = d.action[s]
                pred = policy(x, d.q[s], batch.steps, auxiliary=True)
                ratio = (log_prob(pred, action) - d.old_logp[s]).exp()
                a = adv[t, 0, d.rows[s]]
                obj = -torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a).sum() / count
                pixel_loss = F.smooth_l1_loss(pred.residual, d.residual[s], reduction="none")
                residual = (weights * pixel_loss).sum() / count
                estimate = select_move(pred.rate, action)
                cost = F.smooth_l1_loss(estimate, d.bit_change[s].asinh(), reduction="none")
                rate = (cost * action.ne(0)).sum() / moves.clamp_min(1)
                loss = obj + residual_weight * residual + rate_weight * rate
                loss.backward()
                totals += torch.stack((obj, residual, rate, loss)).detach()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
    metrics = dict(zip(("policy", "residual", "rate", "loss"), totals.tolist()))
    return dict(metrics, norm=float(norm), reward=float(batch.rewards.sum(0).mean()),
                decisions=int(count), edits=int(moves), stops=int(count - moves))
