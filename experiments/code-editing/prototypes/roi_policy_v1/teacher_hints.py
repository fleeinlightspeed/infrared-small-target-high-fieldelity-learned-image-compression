"""Offline counterfactuals with teacher hints. Not a deployable encoder.

All paths keep a 32-step policy input. The fixed G32 length, spatial addresses
and complete symbol addresses are revealed in successive diagnostics. The
teacher's directions are never inputs to the student. No packet is selected by
its distortion. Each trajectory has its own current q and locks used symbols.
"""
import argparse
import json
from pathlib import Path

import torch

from audit_frames import replay, digest, groups, now, sha, Coder, Model, DEVICE
from audit_frames import check_frame, score, train_labels, label
from policy import Inputs, ROIPolicy, State, Move, start
from report_frames import summarize


@torch.no_grad()
def guided(net, inp, cells, channels=None):
    """At each cell choose a channel and a sign, or just a sign if channels are supplied."""
    assert len(inp.q) == 1 and len(cells) <= 32
    if channels is not None:
        assert len(channels) == len(cells)
    scene = net.prepare(inp)
    state = start(scene)
    history = []
    captured = []
    def logits(module, args, out):
        captured.append(out[0])
    hook = net.symbol.register_forward_hook(logits)
    try:
        for i, cell in enumerate(cells):
            assert 0 <= cell < 256 and not state.stopped.item()
            unused = state.edits[0].view(320,256)[:,cell] == 0
            # Only the cell enters the channel/sign predictor. Use a legal placeholder
            # address to request that cell. Discard the resulting placeholder state.
            dummy = unused.long().argmax()[None] * 256 + cell
            net.step(scene, state, forced=Move(dummy, torch.ones_like(dummy)), steps=32)
            assert len(captured) == 1
            scores = captured.pop().masked_fill(~unused[:,None], -torch.inf)
            if channels is None:
                c, sign = divmod(int(scores.flatten().argmax()),2)
            else:
                c = channels[i]
                sign = int(scores[c].argmax())
            assert unused[c]
            index = c * 256 + cell
            delta = 2 * sign - 1
            history.append([index,delta])
            q = state.q.contiguous().clone()
            q.view(-1)[index] += delta
            state = State(q, state.q0, state.stopped)
    finally:
        hook.remove()
    assert state.q.equal(replay(inp.y, inp.roi, history)[0])
    return history


def absolute_sign_rule(y, positions):
    fraction = (y-y.round()).flatten()
    return [[p,1 if fraction[p] > 0 else -1] for p in positions]


@torch.no_grad()
def run(a):
    names = groups()['hold']
    labels = json.loads((a.cache/'labels.json').read_text())
    index = {(r['method'],r['name']):r for r in json.loads(a.rows.read_text())}
    student = ROIPolicy().to(DEVICE).eval().requires_grad_(False)
    student.load_state_dict(torch.load(a.weights, weights_only=True, map_location=DEVICE))
    coder = Coder(Model('L'))
    masks = train_labels(a.masks)
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    cfg = dict(weights_sha=digest(a.weights), labels_sha=digest(a.cache/'labels.json'),
               rows_sha=digest(a.rows), script_sha=digest(__file__), group='hold', teacher_hints=True)
    (out/'config.json').write_text(json.dumps(cfg,indent=2))
    result = []
    t0 = now()
    for i, name in enumerate(names):
        ref = labels[name]
        assert ref['group']=='hold' and ref['reason']=='accepted'
        path = a.cache/'hold'/Path(name).with_suffix('.pt')
        assert ref['cache_sha']==digest(path)
        cache = torch.load(path, weights_only=True,map_location='cpu')
        data = {k:t[None].to(DEVICE) for k,t in cache.items()}
        image, roi, y, z = data['image'].float()/255., data['roi'], data['y'], data['hyper']
        inp = Inputs(image, roi, y, y.round(), data['mu'], data['sigma'])
        moves = ref['moves']
        positions = [p for p,d in moves]
        cells = [p%256 for p in positions]
        channels = [p//256 for p in positions]
        student_row = index['BC_32',name]
        short = student_row['action_list'][:len(positions)]
        paths = dict(L=[], Short=short, Cells=guided(student,inp,cells),
                     Address=guided(student,inp,cells,channels),
                     RoundSign=absolute_sign_rule(y,positions), G32=moves)
        # Freeze all trajectories and bytes first. Decode only after that.
        trials = {}
        packets = {}
        for key, seq in paths.items():
            q, count = replay(y,roi,seq)
            frame = coder.encode(q,z)
            token = sha(frame)
            if token in packets:
                assert q.equal(packets[token][1])
            packets[token] = (frame,q)
            trials[key] = (token,count)
        assert trials['L'][0]==ref['original_sha'] and trials['G32'][0]==ref['teacher_sha']
        gt = label(masks,name)
        observed = {}
        for token,(frame,q) in packets.items():
            restored = check_frame(coder,frame,q,z)
            rec = score(name,'',image,roi,gt,frame,restored,int((q!=inp.q).sum()))
            observed[token] = {k:rec[k] for k in ('sha','size','sse','bg','target','edits','luma_sha')}
        base = observed[ref['original_sha']]
        for key, (token,count) in trials.items():
            raw = observed[token]
            fallback = raw['size'] > base['size']
            sent = base if fallback else raw
            result.append(dict(name=name,method=key,raw=raw,sent=sent,moves=paths[key],
                               fallback=fallback,count=count))
        if (i+1)%8==0 or i==0:
            print(i+1,len(names),round(now()-t0,1),flush=True)
    (out/'audit.json').write_text(json.dumps(result,allow_nan=False))
    summary = summarize(result)
    for key,v in summary['methods'].items():
        rows = [r for r in result if r['method']==key]
        v['ordered'] = sum(g==m for r in rows for g,m in zip(r['moves'],labels[r['name']]['moves']))
        v['overlap'] = sum(len(set(map(tuple,r['moves']))&set(map(tuple,labels[r['name']]['moves']))) for r in rows)
        print(key,v['ordered'],v['overlap'],v['fallbacks'],v['sent']['gain'],v['raw']['gain'],flush=True)
    (out/'hints.json').write_text(json.dumps(summary,allow_nan=False,indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--rows',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    run(p.parse_args())
