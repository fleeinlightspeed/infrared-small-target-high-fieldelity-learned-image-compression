"""First-state Z distillation pilot. Train split for fitting, test GT for separate evaluation."""
import argparse
import zlib
import io
import json
import math
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from base import HERE, DEVICE, Images, Model
from pack import Coder
from balance import Balance
from search import luma
from search_student import (SearchStudent, State, Values, distillation_loss,
                            ftic_state, select_symbols)


@torch.no_grad()
def label_actions(teacher, state, chunk=16):
    """Evaluate first-round Z proposals and additional counterfactuals."""
    q = state.q
    assert torch.equal(q, teacher.q)
    with torch.enable_grad():
        v = q.detach().requires_grad_(True)
        d0, b0, r0, _ = teacher.measure(v)
        grad, = torch.autograd.grad((d0 + .002*b0).sum(), v)
    direct, _ = teacher.options(q, grad, 16, torch.zeros_like(q, dtype=torch.bool))
    save = teacher.savings(q, grad, state.mu, state.sigma, 8)
    # Include opposite directions and random samples to reduce proposal bias.
    pool = teacher.adjacent.expand_as(q).flatten().nonzero().flatten()
    if pool.numel() == 0:
        return None
    ids = pool[torch.randperm(len(pool), device=q.device)[:16]]
    extra = q.repeat(len(ids), 1, 1, 1)
    extra.flatten(1)[torch.arange(len(ids), device=q.device), ids] += 1
    candidates = torch.cat((direct, save, 2*q-direct, extra, 2*q-extra))
    delta = (candidates-q).flatten(1)
    assert (delta.abs().sum(1) <= 1).all()
    rows, idx = delta.nonzero(as_tuple=True)
    steps = delta[rows, idx]
    actions = torch.unique(idx + (steps > 0).long()*q.numel())
    idx = actions % q.numel()
    steps = 2*(actions // q.numel()) - 1
    if not len(idx):
        return None
    moves = q.repeat(len(idx), 1, 1, 1)
    moves.flatten(1)[torch.arange(len(idx), device=q.device), idx] += steps.to(q)
    results = [teacher.measure(m) for m in moves.split(chunk)]
    d, b, r, _ = [torch.cat(t) for t in zip(*results)]
    gain = d0.detach()-d + .002*(b0.detach()-b)
    bits = r-r0
    assert torch.isfinite(gain).all() and torch.isfinite(bits).all()
    return idx[None], steps[None], Values(gain[None], bits[None])


def fit(net, data, epochs):
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    history = []
    for epoch in range(epochs):
        random.shuffle(data)
        total = 0.
        for state, (ids, steps, labels) in data:
            opt.zero_grad(set_to_none=True)
            loss = distillation_loss(net(state), ids, steps, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            total += loss.item()
        history.append(total/len(data))
        if epoch+1 in (10,20): torch.save(net.state_dict(), f"large/student{epoch+1}.pt")
        print("epoch", epoch+1, "loss", history[-1], flush=True)
    return history


@torch.no_grad()
def evaluate(model, coder, net, db, names, out, predicted=False):
    out.mkdir(exist_ok=True)
    rows = []
    net.eval()
    with zipfile.ZipFile(HERE/'inputs/gt.zip') as gt:
        for name in names:
            x, core, box = db.read([name])
            state, r = ftic_state(model, x, core, box)
            values = net(state)
            variants = {'L': state.q}
            for k in (1, 4, 16):
                variants[f'S{k}'] = select_symbols(state, values, k=k)
            decoded = {key: coder.checked(q, r) for key, q in variants.items()}
            mask = core[0,0].bool()
            if not predicted:
                with Image.open(io.BytesIO(gt.read(name))) as im:
                    mask = torch.tensor(np.asarray(im.convert('L')) > 0, device=x.device)
            for key, (packet, image) in decoded.items():
                err = (luma(x)-luma(image))[0].double().square()
                rows.append(dict(name=name, method=key, size=len(packet),
                                 edits=int((variants[key] != state.q).sum()),
                                 over=len(packet)>len(decoded['L'][0]),
                                 target=int(mask.sum()), sse=float(err[mask].sum()),
                                 bg=float(err[~mask].sum())))
    (out/'validation.json').write_text(json.dumps(rows, indent=2))
    summary = {}
    for key in variants:
        group = [row for row in rows if row['method']==key]
        def total(field):
            return sum(row[field] for row in group)
        n = len(group)
        pixels = n*256**2
        summary[key] = dict(images=n, bpp=8*total('size')/pixels,
                            edits=total('edits')/n, over=total('over'),
                            target_psnr=10*math.log10(255**2*total('target')/total('sse')),
                            bg_psnr=10*math.log10(255**2*(pixels-total('target'))/total('bg')))
    print(json.dumps(summary, indent=2), flush=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--train', type=int, default=64)
    p.add_argument('--val', type=int, default=16)
    p.add_argument('--epochs', type=int, default=10)
    args = p.parse_args()
    seed = 1729
    torch.manual_seed(seed)
    random.seed(seed)
    names = (HERE/'inputs/train.txt').read_text().splitlines()
    assert min(args.train, args.val, args.epochs)>0 and args.train+args.val <= len(names)
    assert not set(names).intersection((HERE/'inputs/test.txt').read_text().splitlines())
    random.Random(seed).shuffle(names)
    train, val = names[:args.train], names[-args.val:]
    assert not set(train).intersection(val)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out/'split.json').write_text(json.dumps(dict(train=train, val=val, seed=seed)))
    db, model = Images(), Model('L')
    db.zip.close()
    db.zip = zipfile.ZipFile(HERE/'inputs/correction/train.zip')
    db.cores = json.loads(zlib.decompress((HERE/'inputs/correction/train_predictions.z').read_bytes()))
    assert set(names) <= set(db.zip.namelist()) & set(db.cores)
    coder = Coder(model)
    net = SearchStudent().to(DEVICE)
    data = []
    for name in train:
        x, core, box = db.read([name])
        if not core.any():
            continue
        state, _ = ftic_state(model, x, core, box)
        teacher = Balance(model.net, x, box, core.bool(), coder.tmp)
        sample = label_actions(teacher, state)
        if sample:
            data.append((state, sample))
            print("labeled", name, sample[0].numel(), flush=True)
    assert data
    history = fit(net, data, args.epochs)
    torch.save(net.state_dict(), out/'student.pt')
    (out/'loss.json').write_text(json.dumps(history))
    evaluate(model, coder, net, db, val, out/'val_predicted', True)
    test = (HERE/'inputs/test.txt').read_text().splitlines()[:32]
    evaluate(model, coder, net, Images(), test, out/'test32')


if __name__ == '__main__':
    main()
