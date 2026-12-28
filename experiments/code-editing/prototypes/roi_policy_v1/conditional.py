"""On teacher prefixes only, locate where the staged policy loses the teacher's decision."""
import argparse
import json
from pathlib import Path

import torch
from labels import digest, groups
from policy import Move, ROIPolicy, start
from train_bc import load_cache, initial, prefix_arrays


@torch.no_grad()
def diagnose(net, d, refs, ids, cap=32):
    device = d['y'].device
    acts, counts, _ = prefix_arrays([refs[i] for i in ids], device)
    scene = initial(net, d, ids)
    state = start(scene)
    rows = []
    b = torch.arange(len(ids), device=device)
    captured = []
    # A forced move passes only its CELL to the channel head, never the label channel or sign.
    def save(layer, inputs, output):
        captured.append(output)
    for t in range(min(max(counts),cap)):
        move = Move(acts[:,t,0],acts[:,t,1])
        greedy = net.step(scene, state, steps=cap).action
        hook = net.symbol.register_forward_hook(save)
        try:
            target = net.step(scene, state, steps=cap, forced=move)
        finally:
            hook.remove()
        pos = move.index.clamp_min(0)
        c, cell, direction = pos//256, pos%256, (move.delta>0).long()
        unused = state.edits.flatten(2).transpose(1,2)[b,cell] == 0
        logits = captured.pop().masked_fill(~unused[...,None], -torch.inf)
        assert not captured
        joint = logits.flatten(1)
        chosen = joint.argmax(-1)
        wanted = 2*c+direction
        rank = (joint > joint[b,wanted,None]).sum(1) + 1
        r = scene.symbols[:,1].transpose(1,2)[b,cell]
        closest = r.abs().masked_fill(~unused, -torch.inf).argmax(-1)
        ok = move.index >= 0
        valid = greedy.index >= 0
        same = (greedy.index%256 == cell) & valid
        local = scene.local[b,cell]
        sign_correct = logits[b,c].argmax(1)==direction
        rank_r = (r.abs().masked_fill(~unused, -torch.inf) > r[b,c,None].abs()).sum(1) + 1
        values = dict(step=torch.full_like(c,t+1), row=b, local=local, cell=same,
                      exact=(greedy.index==pos) & (greedy.delta==move.delta),
                      channel_at_true_cell=chosen//2==c, joint_at_true_cell=chosen==wanted,
                      joint_top5=rank<=5, joint_top20=rank<=20,
                      sign_at_true_symbol=sign_correct,
                      round_sign=r[b,c]*move.delta>0,
                      round_joint=(closest==c) & (r[b,c]*move.delta>0),
                      round_top5=(rank_r<=5) & (r[b,c]*move.delta>0),
                      round_top20=(rank_r<=20) & (r[b,c]*move.delta>0))
        keys = list(values)
        rows.append(torch.stack([v.long() for v in values.values()],1)[ok])
        state = target.state
    out = []
    for row in torch.cat(rows).cpu().tolist():
        item = dict(zip(keys,row))
        item['name'] = refs[ids[item.pop('row')]]['name']
        out.append(item)
    return out


def metric(rows):
    if not rows:
        return dict(n=0)
    return dict(n=len(rows), **{key:sum(r[key] for r in rows) for key in rows[0] if key not in ('step','name')})


def run(a):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    names = groups()['hold']
    d, refs = load_cache(a.cache, names, 'hold', a.device)
    net = ROIPolicy().to(a.device).eval()
    result = {}
    for spec in a.weights:
        tag, fn = spec.split('=',1)
        net.load_state_dict(torch.load(fn, map_location=a.device, weights_only=True))
        rows = []
        for i in range(0,len(names),16):
            rows += diagnose(net, d, refs, list(range(i,min(len(names),i+16))))
        assert len(rows)==sum(len(r['moves']) for r in refs)
        stats = dict(all=metric(rows), first=metric([r for r in rows if r['step']==1]),
                     local=metric([r for r in rows if r['local']]),
                     outside=metric([r for r in rows if not r['local']]),
                     by_image={n:metric([r for r in rows if r['name']==n]) for n in names})
        print(tag, stats['all'], flush=True)
        result[tag] = dict(sha256=digest(fn), **stats)
    a.out.write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights', type=str, required=True, nargs='+')
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', type=Path, required=True)
    run(p.parse_args())
