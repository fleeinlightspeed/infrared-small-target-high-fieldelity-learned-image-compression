"""Separate address factors with equal edit counts, as offline teacher hints only."""
import argparse
import json
from pathlib import Path

import torch

from audit_frames import replay, digest, groups, now, sha, Coder, Model, DEVICE
from audit_frames import check_frame, score, train_labels, label
from policy import Inputs, ROIPolicy, start
from report_frames import summarize


@torch.no_grad()
def force_count(net, inp, steps, channels=None):
    """Block STOP for exactly the teacher's length. Optionally clamp the channel.

    Region and cell still use the student. Where the requested channel was used
    before, a second edit would be illegal. Mask that cell before taking argmax.
    """
    assert len(inp.q)==1 and 0<=steps<=32
    assert channels is None or len(channels)==steps
    scene = net.prepare(inp)
    state = start(scene)
    moves = []
    for t in range(steps):
        c = channels[t] if channels is not None else None
        available = (state.edits==0)
        allowed = (available.any(1) if c is None else available[:,c]).flatten(1)
        allowed_region = torch.stack([torch.zeros_like(allowed[:,0]),
                                      (allowed & scene.local).any(1),
                                      (allowed & ~scene.local).any(1)],1)
        def select_region(m, args, out):
            return out.masked_fill(~allowed_region,-torch.inf)
        def select_cell(m, args, out):
            return out.masked_fill(~allowed.view_as(out),-torch.inf)
        def select_channel(m, args, out):
            if c is None:
                return out
            mask = torch.arange(out.size(1),device=out.device) != c
            return out.masked_fill(mask[None,:,None],-torch.inf)
        hooks = [layer.register_forward_hook(f) for layer,f in
                 [(net.route,select_region),(net.cell,select_cell),(net.symbol,select_channel)]]
        try:
            step = net.step(scene,state,steps=32)
        finally:
            for hook in hooks:
                hook.remove()
        p, d = int(step.action.index[0]), int(step.action.delta[0])
        assert p >= 0 and abs(d)==1 and (c is None or p//256==c)
        moves.append([p,d])
        state = step.state
    assert state.q.equal(replay(inp.y,inp.roi,moves)[0])
    return moves


@torch.no_grad()
def run(a):
    student = ROIPolicy().to(DEVICE).eval().requires_grad_(False)
    student.load_state_dict(torch.load(a.weights,weights_only=True,map_location=DEVICE))
    coder = Coder(Model('L'))
    masks = train_labels(a.masks)
    labels = json.loads((a.cache/'labels.json').read_text())
    existing = json.loads(a.hints.read_text())
    prior = {(r['method'],r['name']):r for r in existing}
    t0 = now()
    rows = []
    for i,name in enumerate(groups()['hold']):
        item = labels[name]
        assert item['group']=='hold'
        base = prior['L',name]['sent']
        source = a.cache/'hold'/Path(name).with_suffix('.pt')
        assert digest(source)==item['cache_sha'] and base['sha']==item['original_sha']
        tensors = torch.load(source,weights_only=True,map_location='cpu')
        d = {k:v[None].to(DEVICE) for k,v in tensors.items()}
        x, roi, y, z = d['image'].float()/255., d['roi'], d['y'], d['hyper']
        inp = Inputs(x,roi,y,y.round(),d['mu'],d['sigma'])
        channels = [p//256 for p,_ in item['moves']]
        count = len(channels)
        plain = force_count(student,inp,count)
        prefix = prior['Short',name]['moves']
        assert plain[:len(prefix)] == prefix
        ch = force_count(student,inp,count,channels)
        encoded = {}
        for k,moves in [('Length',plain), ('Channels',ch)]:
            q, events = replay(y,roi,moves)
            trial = coder.encode(q,z)
            encoded[k] = (moves,trial,q,events)
        gt = label(masks,name)
        for k,(moves,trial,q,events) in encoded.items():
            rec = check_frame(coder,trial,q,z)
            result = score(name,k,x,roi,gt,trial,rec,len(moves))
            raw = {k:result[k] for k in ('sha','size','sse','bg','target','edits','luma_sha')}
            fallback = raw['size'] > base['size']
            rows.append(dict(name=name,method=k,moves=moves,raw=raw,sent=base if fallback else raw,
                             fallback=fallback,count=events))
        if (i+1)%16==0:
            print(i+1,round(now()-t0,1),flush=True)
    meta = dict(source_sha=digest(__file__),hints_sha=digest(a.hints),weights_sha=digest(a.weights),
                labels_sha=digest(a.cache/'labels.json'),rows=rows)
    a.out.write_text(json.dumps(meta,allow_nan=False))
    summary = summarize(existing+rows)
    for k in ('Length','Channels','Cells','Address'):
        v = summary['methods'][k]
        print(k,v['sent']['gain'],v['raw']['gain'],v['fallbacks'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--hints',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    run(p.parse_args())
