"""Process-supervised group relative policy optimization for FTIC edits."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import zipfile
import zlib

import torch

from base import DEVICE, HERE, Images, Model
from pack import Coder
from search import luma
from search_student import SearchStudent, State
from seq_reinforce import (MAX_STEPS, action_dist, apply_action, candidates,
                           estimated_bits, evaluate, prepare)


@dataclass(frozen=True)
class Reward:
    bg_weight: float = 1.
    bg_tolerance: float = .01
    rate_weight: float = 1.  # dB cost per percentage point of excess rate
    step_cost: float = .002

    def rate_cost(self, extra_bits, baseline_bits):
        return self.rate_weight * 100 * extra_bits.clamp_min(0) / baseline_bits

    def quality(self, initial, current):
        gain = 10 * (initial.clamp_min(1e-8).log10() - current.clamp_min(1e-8).log10())
        return gain[:, 0] - self.bg_weight * (-gain[:, 1] - self.bg_tolerance).relu()


def region_mse(net, s, corr):
    rec = net.g_s(s.q + .5 * corr.tanh()).clamp(0, 1)
    err = (luma(rec) - luma(s.image)).square()
    masks = torch.cat((s.core, 1 - s.core), dim=1)
    return (err[:, None] * masks).sum((2, 3)) / masks.sum((2, 3)).clamp_min(1)


@dataclass
class Decision:
    state: State
    actions: torch.Tensor
    choice: torch.Tensor
    old_logp: torch.Tensor
    valid: torch.Tensor


@torch.no_grad()
def collect(student, net, h, initial, packet_bits, reward, group=8, steps=MAX_STEPS):
    """Sample one image. packet_bits encodes a single q using its fixed hyperlatent."""
    if group < 2 or not 1 <= steps <= MAX_STEPS or len(initial.q) != 1:
        raise ValueError('Expected one image, at least two samples and 1..32 steps')
    s = State(*(x.expand(group, -1, -1, -1) for x in initial))
    alive = s.core.bool().flatten(1).any(1)
    used = torch.zeros_like(s.q, dtype=torch.bool)
    budget = s.q.new_zeros(group)
    prev = budget.clone()
    rate_cost = budget.clone()
    records, rewards = [], []
    for t in range(steps):
        v = student(s)
        actions = candidates(v, s, used, budget, alive)
        valid = actions[:, 0] >= 0
        if not valid.any():
            break
        dist, _ = action_dist(v, actions)
        choice = dist.sample()
        records.append(Decision(s, actions, choice, dist.log_prob(choice), valid))
        q, used, budget, alive = apply_action(s.q, v, used, budget, actions, choice)
        if not alive.any():
            rewards.append(torch.zeros_like(prev))
            break
        if t == 0:
            baseline_bits = packet_bits(initial.q)
            start_rate = estimated_bits(net, initial)
            start_mse = region_mse(net, initial, net.tca(h, initial.q)[2])
        mu, sigma, corr = net.tca(h.expand(group, -1, -1, -1), q)
        s = s._replace(q=q, mu=mu, sigma=sigma)
        rate_cost = torch.where(alive, reward.rate_cost(
            estimated_bits(net, s) - start_rate, baseline_bits), rate_cost)
        potential = reward.quality(start_mse, region_mse(net, s, corr)) - rate_cost
        rewards.append(torch.where(alive, potential - prev - reward.step_cost, 0.))
        prev = torch.where(alive, potential, prev)

    if not records:
        return [], s.q.new_empty((0, group))
    rewards = torch.stack(rewards)
    # Replace the terminal estimated excess with actual excess on the last EDIT.
    # STOP itself has zero immediate reward. No edits require no encoding.
    lengths = torch.stack([d.choice.ne(0) for d in records]).sum(0)
    for i, length in enumerate(lengths.tolist()):
        if length:
            extra = packet_bits(s.q[i:i+1]) - baseline_bits
            actual = reward.rate_cost(rewards.new_tensor(extra), baseline_bits)
            rewards[length - 1, i] += rate_cost[i] - actual
    return records, rewards


def process_advantages(rewards, valid):
    """Normalize each step before accumulating future credit. Shape [time, group]."""
    # One extra zero-reward STOP comparison per depth. It is never a sampled action.
    count = valid.sum(1, keepdim=True) + 1
    mean = rewards.masked_fill(~valid, 0).sum(1, keepdim=True) / count
    centered = (rewards - mean).masked_fill(~valid, 0)
    variance = (centered.square().sum(1, keepdim=True) + mean.square()) / count
    relative = centered / variance.sqrt().clamp_min(.01)
    return relative.flip(0).cumsum(0).flip(0).masked_fill(~valid, 0)


def clipped_gain(ratio, adv, clip):
    return torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)


def update(student, optimizer, records, rewards, passes=2, clip=.2):
    if not records:
        return 0.
    valid = torch.stack([d.valid for d in records])
    advantages = process_advantages(rewards, valid).detach()
    if not advantages.any():
        return 0.
    denominator = valid.sum()
    for _ in range(passes):
        optimizer.zero_grad(set_to_none=True)
        loss = rewards.new_zeros(())
        # Free each step's autograd graph before replaying the next state.
        for d, adv in zip(records, advantages):
            dist, _ = action_dist(student(d.state), d.actions)
            ratio = (dist.log_prob(d.choice) - d.old_logp).exp()
            term = -clipped_gain(ratio, adv, clip)[d.valid].sum() / denominator
            term.backward()
            loss += term.detach()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
    return loss.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=Path('large/student.pt'))
    parser.add_argument('--max-steps', type=int, choices=range(1, MAX_STEPS+1), default=32)
    parser.add_argument('--group', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--passes', type=int, default=2)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--clip', type=float, default=.2)
    parser.add_argument('--bg-weight', type=float, default=1.)
    parser.add_argument('--bg-tolerance', type=float, default=.01)
    parser.add_argument('--rate-weight', type=float, default=1.)
    parser.add_argument('--step-cost', type=float, default=.002)
    a = parser.parse_args()
    reward = Reward(a.bg_weight, a.bg_tolerance, a.rate_weight, a.step_cost)
    if (a.group < 2 or min(a.epochs, a.passes) < 1 or a.lr <= 0
            or not 0 < a.clip < 1 or min(vars(reward).values()) < 0):
        parser.error('Invalid optimization or reward parameters')
    random.seed(1729)
    torch.manual_seed(1729)
    split = json.loads(Path('large/split.json').read_text())
    names, val = split['train'], split['val']
    test = (HERE/'inputs/test.txt').read_text().splitlines()
    assert len(names) == 647 and len(val) == 16 and len(set(names + val)) == 663
    assert set(names + val).isdisjoint(test)
    model = Model('L')
    coder = Coder(model)
    db = Images()
    db.zip.close()
    db.zip = zipfile.ZipFile(HERE/'inputs/correction/train.zip')
    db.cores = json.loads(zlib.decompress((HERE/'inputs/correction/train_predictions.z').read_bytes()))
    student = SearchStudent().to(DEVICE)
    student.load_state_dict(torch.load(a.weights, map_location=DEVICE, weights_only=True))
    optimizer = torch.optim.AdamW(student.parameters(), lr=a.lr)
    a.out.mkdir()
    (a.out/'config.json').write_text(json.dumps(vars(a), default=str, indent=2))
    (a.out/'split.json').write_text(json.dumps(split))
    with (a.out/'training.jsonl').open('x') as log:
        for epoch in range(1, a.epochs+1):
            random.shuffle(names)
            for i, name in enumerate(names):
                s, r, h = prepare(model, db, name)
                records, rewards = collect(student, model.net, h, s,
                    lambda q: 8 * len(coder.encode(q, r)), reward, a.group, a.max_steps)
                loss = update(student, optimizer, records, rewards, a.passes, a.clip)
                edits = sum(d.choice.ne(0).sum().item() for d in records)
                row = dict(epoch=epoch, name=name, reward=rewards.sum(0).mean().item(),
                           steps=edits/a.group, loss=loss)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if i % 100 == 0:
                    print(i+1, row, flush=True)
            torch.save(student.state_dict(), a.out/f'epoch{epoch}.pt')
    evaluate(model, {'grpo': student}, db, val, a.out, False, a.max_steps)


if __name__ == '__main__':
    main()
