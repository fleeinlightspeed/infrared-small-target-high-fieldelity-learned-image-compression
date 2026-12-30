"""Training for the zero-synthesis texture experiment. Run from FTIC_DATA."""
import argparse
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from base import DEVICE, Model, sha
from dynamic_codec import load_manifest
from policy_data import partitions, train_images
from reduced_texture import Texture, texture_features
from search import luma
from fit_reduced_bands import sample, validate


@torch.no_grad()
def collect(model, db, names, maps, views):
    data = torch.empty(len(names)*views, 25, 256, 256, dtype=torch.float16, device=DEVICE)
    for r in range(views):
        for j in range(0, len(names), 8):
            x, core, box = [torch.rot90(t, r % 4, (-2,-1)).contiguous()
                            for t in db.read(names[j:j+8])]
            if r >= 4:
                dy, dx = 1+(r*5)%15, 1+(r*11)%15
                x, core, box = [F.pad(t.flip(3), (0,dx,0,dy), mode='reflect')[:, :, dy:, dx:]
                                .contiguous() for t in (x,core,box)]
            y, z = model.enc(x, box)
            zhat = z.round()+model.med
            q = y.round()
            net = model.net
            h = torch.cat((net.h_mean_s(zhat), net.h_scale_s(zhat)), 1)
            _, _, corr = net.tca(h, q)
            err = luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))-luma(x)
            v = texture_features(x, core, box, y, q, corr, maps)
            offset = r*len(names)+j
            data[offset:offset+len(x)].copy_(torch.cat([v, err[:,None]], 1))
        print('collected', r+1, len(names), flush=True)
    for chunk in data.split(64):
        assert torch.isfinite(chunk).all()
    return data


def fit(a):
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(1228)
    db = train_images()
    parts = partitions()
    names = parts['train'][:583]
    dev_names = parts['train'][583:]
    assert set(names+dev_names).isdisjoint(parts['test']+parts['val'])
    ckpt = Model('L')
    maps = load_manifest(a.config, Path.cwd(), method='R4')['R4'][2][0]
    dev = collect(ckpt, db, dev_names, maps, 1)
    data = collect(ckpt, db, names, maps, a.views)
    del ckpt
    torch.cuda.empty_cache()
    model = Texture().to(DEVICE, memory_format=torch.channels_last)
    meta = dict(train=names, dev=dev_names, views=a.views, seed=1228, steps=a.steps,
                weights=sum(p.numel() for p in model.parameters()),
                code=sha(Path(__file__).read_bytes()), config=sha(a.config.read_bytes()))
    (out/'fit.json').write_text(json.dumps(meta, indent=2))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=.000025)
    best = float('inf')
    start = time.monotonic()
    for step in range(1, a.steps+1):
        batch = sample(data)
        target = batch[:, 24:25]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(batch[:, :24])
        diff = pred.float()-target
        weight = 1+batch[:,23:24]*2+batch[:,22:23]*10
        loss = ((diff.square()+.04).sqrt()*weight)[:, :, 6:-6, 6:-6].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        anneal.step()
        if step in (1,50,100) or step%250 == 0 or step == a.steps:
            # The band and texture models share the masks/target layout.
            # Only their learned estimates share the same interpretation.
            metrics = {k:v for k,v in validate(model, dev).items() if k.startswith('learned_')}
            metric = metrics['learned_core'][0]+.3*metrics['learned_box'][0]
            rec = dict(step=step, score=metric, seconds=time.monotonic()-start,
                       loss=float(loss), **metrics)
            print(step, round(rec['seconds'],1), metrics['learned_core'], metrics['learned_box'],
                  flush=True)
            with (out/'learning.jsonl').open('a') as f:
                f.write(json.dumps(rec, allow_nan=False)+'\n')
            if metric < best:
                best = metric
                torch.save(dict(kind='texture', state=model.state_dict()), out/'proxy.pt')
                (out/'best.json').write_text(json.dumps(rec, indent=2))
    print('best', best, sha((out/'proxy.pt').read_bytes()), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--views', type=int, default=6)
    p.add_argument('--steps', type=int, default=7000)
    fit(p.parse_args())
