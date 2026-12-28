"""Single-state action probes for FTIC-L, with separable action and reward observations."""
import argparse
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from base import Model, DEVICE
from policy_data import partitions, train_images, train_labels, label
from seq_reinforce import prepare, estimated_bits
from search import luma


def regions(s):
    core = s.core.float()
    halo = F.max_pool2d(core, 3, 1, 1)
    return torch.cat([core, halo, s.box.float(), torch.ones_like(core)], 1)


@torch.no_grad()
def sensitivity(net, s, h, spatial=None):
    with torch.enable_grad():
        v = s.q.detach().requires_grad_(True)
        mu, sd, corr = net.tca(h, v)
        rec = net.g_s(v + .5 * corr.tanh()).clamp(0., 1.)
        err = luma(rec) - luma(s.image)
        masks = regions(s)
        if spatial is not None:
            masks = spatial(masks,err.detach())
        weights = masks * s.q.new_tensor([.8, .18, .02, .002])[None, :, None, None]
        grad, = torch.autograd.grad((err.square() * weights.sum(1)).sum(), v)
    return err.detach(), grad


def gather(flat, ids):
    return flat.reshape(-1).index_select(0, ids)


@torch.no_grad()
def propose(net, s, grad, direct=64, save=16, used=None):
    """Top signed derivatives and low-cost edits. Return unique valid coordinates."""
    q, y, mu, sd = s.q, s.y, s.mu, s.sigma
    assert len(q) == 1 and q.shape[-2:] == (16, 16)
    active = q.ne(0)
    counts = active.sum((2, 3), keepdim=True)
    near = F.max_pool2d(F.max_pool2d(s.box.float(), 16), 3, 1, 1).bool()
    if used is None:
        used = torch.zeros_like(q, dtype=torch.bool)
    sign = -grad.sign()
    prox = (sign*(y-q)).clamp(-.5,.5)
    priority = grad.abs() * (1 + 1.5*prox) * torch.where(counts>0, 1., .4)
    priority.masked_fill_(~near | used | (sign == 0), -torch.inf)
    a, i = priority.flatten().topk(direct)
    step = gather(sign, i)
    def bits(v):
        return -net._likelihood(v, sd, mu).clamp_min(1/65536).log2()
    old = bits(q)
    zero = q - q.sign()
    mode = q + (mu.round()-q).sign()
    zero_gain = torch.where((counts == 1) & (zero == 0),
                            old.sum((2, 3),keepdim=True), old - bits(zero))
    mode_gain = old - bits(mode)
    saving = torch.where(mode_gain > zero_gain, mode, zero) - q
    value = torch.maximum(zero_gain, mode_gain)
    close = ((y-q)*saving + .5).clamp(0, 1)
    rank = value * (.02 + close.square()) / (1+grad.abs())
    excluded = used.flatten().clone()
    excluded[i[a.isfinite()]] = True
    excluded = excluded.view_as(q)
    rank.masked_fill_(excluded | ~active | (saving == 0) | (value <= 0), -torch.inf)
    b, j = rank.flatten().topk(save)
    ids = torch.cat([i, j])
    delta = torch.cat([step, gather(saving,j)])
    valid = torch.cat([a,b]).isfinite() & s.core.bool().any()
    delta = delta * valid
    # Direction-aware features available before looking at any candidate reconstruction.
    iq, im, scale = [gather(v,ids) for v in (q,mu,sd)]
    cnt = gather(counts.expand_as(q), ids)
    after = iq + delta
    before_cost = gather(old,ids)
    after_cost = -net._likelihood(after,scale,im).clamp_min(1/65536).log2()
    inactive = gather(old.sum((2,3),keepdim=True).expand_as(q),ids)
    dr = after_cost - before_cost
    dr = torch.where((cnt == 1) & (after == 0) & (iq != 0), -inactive, dr)
    dr = torch.where(cnt == 0, dr + inactive, dr)
    feature = torch.stack([gather(grad,ids) * -delta, (gather(y,ids)-iq)*delta,
                           iq*delta, (iq-im)*delta, scale, cnt, before_cost, dr,
                           gather(near.expand_as(q),ids).float(), delta,
                           (torch.arange(len(ids),device=q.device)>=direct).float()],1)
    return dict(ids=ids, delta=delta, valid=valid, feature=feature)


def apply_moves(q, actions, chosen):
    """Construct edited latent(s) from [batch,K] indicators, never a side stream."""
    ids = actions['ids'].expand(len(chosen), -1)
    change = chosen.to(q) * actions['delta']
    return q.flatten(1).expand(len(chosen), -1).scatter_add(1, ids, change).view(-1,*q.shape[1:])


def quadratic(error, effects, masks):
    """D(u) = d0 + linear @ u + u' G u for additive pixel responses to edits."""
    e, d = error.flatten(), effects.flatten(1)
    w = masks.float().flatten(2)[0]
    wd = w[:, None, :] * d
    gram = wd @ d.T
    linear = 2 * (wd @ e)
    return dict(initial=w @ e.square(), linear=linear, gram=gram)


@torch.no_grad()
def probes(net, s, h, actions, err, chunk):
    """Compute each candidate effect once. No annotation access."""
    effects, rates = [], []
    initial = estimated_bits(net, s)
    eye = torch.eye(len(actions['ids']), device=s.q.device)
    gray = luma(s.image)
    for chosen in eye.split(chunk):
        q = apply_moves(s.q, actions, chosen)
        mu, sd, corr = net.tca(h.expand(len(q), -1, -1, -1), q)
        rec = net.g_s(q + .5*corr.tanh()).clamp(0, 1)
        effects.append(luma(rec) - gray - err)
        rates.append(estimated_bits(net,s._replace(q=q,mu=mu,sigma=sd))-initial)
    return torch.cat(effects), torch.cat(rates)


@torch.no_grad()
def build(net, s, h, direct=64, save=16, chunk=12):
    err, grad = sensitivity(net, s, h)
    actions = propose(net, s, grad, direct, save)
    effects, dr = probes(net, s, h, actions, err, chunk)
    masks = regions(s)
    info = quadratic(err, effects, masks)
    info.update(actions, rate=dr, area=masks.sum((0,2,3)), base_rate=estimated_bits(net, s))
    return info, err, effects


def collect_data(args):
    torch.manual_seed(1729)
    if DEVICE == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.32)
    split = partitions()
    names = split[args.split][args.start:][:args.count]
    assert names and set(names).isdisjoint(split['test'])
    model, db = Model('L'), train_images()
    masks = train_labels(args.masks)
    root = args.out / args.split
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for i, name in enumerate(names):
        output = root/(Path(name).stem+'.pt')
        if output.exists():
            continue
        s, r, h = prepare(model, db, name)
        bank, err, d = build(model.net, s, h, args.direct, args.save, args.chunk)
        gt = label(masks, name)
        # Only the training loss and offline diagnostic use gt_*.
        bank.update({'gt_'+k:v for k,v in quadratic(err, d, gt).items()})
        bank['gt_area'] = gt.sum().view(1)
        assert all(t.isfinite().all() for t in bank.values())
        torch.save({k:v.detach().cpu() for k,v in bank.items()},output.with_suffix('.tmp'))
        output.with_suffix('.tmp').rename(output)
        if i%32 == 0 or i+1 == len(names):
            print(args.split,i+1,len(names),name,round(time.monotonic()-start,2),
                  'valid',int(bank['valid'].sum()),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--masks', type=Path, required=True)
    p.add_argument('--split', choices=('train', 'val'), required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--count', type=int)
    p.add_argument('--direct', type=int, default=64)
    p.add_argument('--save', type=int, default=16)
    p.add_argument('--chunk', type=int, default=12)
    collect_data(p.parse_args())
