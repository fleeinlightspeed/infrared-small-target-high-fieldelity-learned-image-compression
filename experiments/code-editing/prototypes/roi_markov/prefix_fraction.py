"""Offline, exploratory action-vs-duration diagnostic on the 64 held-out images.

Freeze each original cap-32 policy. Follow its top action even after STOP so
we can compare the action models at identical per-image lengths. Check every
natural endpoint against the previously stored trajectory. Only after all
paths have been fixed do we open the annotation and reconstruct prefixes.
No test images or model updates. These intermediate states are NOT packets.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

import markov
from markov import Inputs, from_checkpoint, unpack
sys.path.insert(0, str(markov.HERE.parents[1]/'src'))
from base import DEVICE, Model, now, sha
from pack import Coder
from policy_data import train_images, train_labels, label
from search import luma


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(policy, inp, original, limit):
    scene = policy.prepare(inp)
    q = scene.q0
    actions = []
    first_stop = None
    if not bool(scene.local.any()):
        assert not original
        return []
    for t in range(limit):
        pred = policy.predict(scene, q, 32)
        best, index = pred.logits.flatten(1).max(1)
        assert best.isfinite().item()
        if first_stop is None and pred.stop.item() >= 0:
            first_stop = t
        move = unpack(index)
        i, d = int(move.index[0]), int(move.delta[0])
        assert q.flatten()[i]==scene.q0.flatten()[i]
        q = q.clone().contiguous()
        q.view(-1)[i] += d
        actions.append([i, d])
    assert first_stop == len(original) or (first_stop is None and len(original)==32), (
        first_stop, len(original))
    assert original==actions[:len(original)]
    return actions


@torch.no_grad()
def run(work, base):
    lock = read(work/'frozen_selection.json')
    tags = list(lock['checkpoints'])
    assert tags==['P']+['R%02d'%i for i in range(1, 7)]
    names = read(work/'hold/config.json')['names']
    assert len(names)==64
    stored = {}
    for part in ('hold', 'supplement'):
        assert read(work/part/'config.json')['names']==names
        for row in read(work/part/'rows.json'):
            if row['method']=='L' or row['method'].endswith('_32'):
                key = (row['name'], row['method'].split('_')[0])
                assert key not in stored or stored[key]['sha']==row['sha']
                stored[key] = row
    policies = {}
    for tag in tags:
        path = (base if tag=='P' else work/tag)/'stop/chosen.pt'
        assert digest(path)==lock['checkpoints'][tag]
        policies[tag] = from_checkpoint(path, DEVICE)
    model = Model('L')
    coder = Coder(model)
    db, masks = train_images(), train_labels(Path('overnight-1227/masks'))
    start = now()
    out = dict(protocol='hold 64. cap=32. continue argmax after natural stop. no byte guard.',
               selection=digest(work/'frozen_selection.json'), script=digest(Path(__file__)),
               step_grid=[1,2,4,6,8,10,12,14,16], data=[])
    maxerr = 0.
    for j, name in enumerate(names):
        x, core, box = db.read([name])
        y, z = model.enc(x, box)
        q0, r = y.round(), z.round()
        assert sha(coder.encode(q0, r))==stored[name,'L']['sha']
        h = r+model.med
        features = torch.cat((model.net.h_mean_s(h), model.net.h_scale_s(h)), dim=1)
        mu, sigma, _ = model.net.tca(features, q0)
        inp = Inputs(x, core, y, q0, mu, sigma)
        lengths = {tag:stored[name, tag]['attempted'] for tag in tags}
        limit = max(16, max(lengths.values())+1)
        limit = min(32, limit)
        paths = {t:generate(policies[t], inp, stored[name, t]['action_list'], limit) for t in tags}
        assert all(bool(v)==bool(paths['P']) for v in paths.values())
        gt = label(masks, name)[0,0].bool().cpu().numpy()
        gray = luma(x)[0].double()
        cache = {}
        def measure(moves):
            key = tuple(sorted(tuple(m) for m in moves))
            if key not in cache:
                q = q0.clone().contiguous()
                for idx, delta in key:
                    q.view(-1)[idx] += delta
                rec = model.run(q, r)[0]
                err = (gray-luma(rec)[0].double()).square().cpu().numpy()
                cache[key] = float(err[gt].sum())
            return cache[key]
        saved = dict(name=name, baseline=measure([]), traces={})
        assert abs(saved['baseline']-stored[name,'L']['sse'])<1.e-4
        for tag, path in paths.items():
            needed = {0, *out['step_grid'], lengths['P'], lengths[tag]}
            if tag=='P':
                needed.update(lengths.values())
            errors = {str(k):measure(path[:k]) for k in sorted(needed)}
            maxerr = max(maxerr,abs(errors[str(lengths[tag])]-stored[name,tag]['trial_sse']))
            saved['traces'][tag] = dict(n=lengths[tag], path=path, sse=errors)
        out['data'].append(saved)
        if j==0 or (j+1)%8==0:
            print(j+1,len(names), 'max endpoint error',maxerr, 'seconds',round(now()-start,2),flush=True)
    assert maxerr<1.e-4
    out['max_endpoint_error'] = maxerr
    (work/'prefix.json').write_text(json.dumps(out, allow_nan=False))
    print('verified natural endpoints', len(names)*len(tags))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--base',required=True,type=Path)
    a=p.parse_args()
    run(a.work,a.base)
