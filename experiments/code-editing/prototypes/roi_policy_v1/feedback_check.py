"""Compare free runs with and without the learned feedback path, holding masks and counts fixed."""
import argparse
import json
from pathlib import Path

import torch

from labels import groups, digest
from policy import ROIPolicy, start
from train_bc import load_cache, initial


@torch.no_grad()
def predict(model, data, ids, cap, silence=False):
    scene = initial(model, data, ids)
    state = start(scene)
    steps = []
    observed = []
    def feedback(layer, args, response):
        change = state.q - scene.q
        observed.append(((args[0][:, :320] == change) &
                         (args[0][:, 320:] == change.abs())).all())
        if silence:
            return torch.zeros_like(response)
    handle = model.edit_map.register_forward_hook(feedback)
    try:
        for _ in range(cap):
            result = model.step(scene, state, steps=cap)
            steps.append(torch.stack(result.action, dim=1))
            state = result.state
    finally:
        handle.remove()
    assert len(observed) == cap and torch.stack(observed).all()
    return torch.stack(steps, dim=1)


@torch.no_grad()
def run(a):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    net = ROIPolicy().to(a.device).eval()
    net.load_state_dict(torch.load(a.weights, weights_only=True, map_location=a.device))
    names = groups()[a.group]
    d, labels = load_cache(a.cache, names, a.group, a.device)
    result = dict(group=a.group, weights=digest(a.weights), images=len(names), budgets={})
    for cap in (1, 4, 8, 16, 32):
        stats = []
        for i in range(0, len(names), 16):
            ids = list(range(i, min(len(names), i+16)))
            base = predict(net, d, ids, cap)
            silent = predict(net, d, ids, cap, silence=True)
            assert base[:,0].equal(silent[:,0])
            for j, normal, edited in zip(ids, base.cpu().tolist(), silent.cpu().tolist()):
                def moves(seq):
                    return {tuple(m) for m in seq if m[0] >= 0}
                ref = moves(labels[j]['moves'][:cap])
                mask = [k+1 for k,(a,b) in enumerate(zip(normal, edited)) if a != b]
                stats.append(dict(name=names[j], different=len(mask), first=mask[0] if mask else None,
                                  overlap=len(moves(normal) & ref), silent_overlap=len(moves(edited) & ref),
                                  same_final=moves(normal)==moves(edited)))
        total = dict(steps_checked=cap*len(stats), changed_decisions=sum(s['different'] for s in stats),
                     changed_paths=sum(bool(s['different']) for s in stats),
                     changed_final=sum(not s['same_final'] for s in stats),
                     overlap=sum(s['overlap'] for s in stats), silent_overlap=sum(s['silent_overlap'] for s in stats))
        result['budgets'][cap] = dict(**total, rows=stats)
        print(cap, total, flush=True)
    a.out.write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--group', choices=('hold','val'), default='hold')
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())
