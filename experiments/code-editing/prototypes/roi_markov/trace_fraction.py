"""Replay one validation example with the selected checkpoint, on CPU.

No FTIC-L synthesis, annotation, teacher policy or online candidate generation.
The encoder cache is a reproducibility fixture, not a packet transmitted by the
compressor. Any packet and reference checks happen after the rollout.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import torch
from markov import from_checkpoint, unpack
from targets import scene_input
from labels import digest


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def trace(root, image, cap, model=None):
    assert 1<=cap<=32
    torch.set_num_threads(2)
    if not model:
        model=read(root/'frozen_selection.json')['primary']
    refs=read(root/'encoded/labels.json')
    if image not in refs or refs[image]['group']!='val':
        raise ValueError('Choose an image from the archived validation split.')
    cache=root/'encoded/val'/Path(image).with_suffix('.pt')
    assert digest(cache)==refs[image]['cache_sha']
    if model=='P':
        file=root/'parent/P.pt'
        sha=read(root/'protocol.json')['parent']
        expected=root/'parent/rows.json'
    else:
        row=next(r for r in read(root/'rounds.json') if r['tag']==model)
        file=root/model/'stop/chosen.pt'
        sha=row['checkpoint']
        expected=root/model/'val/rows.json'
    assert digest(file)==sha
    policy=from_checkpoint(file)
    data=torch.load(cache,weights_only=True,map_location='cpu')
    inp=scene_input({k:v[None] for k,v in data.items()},[0])
    scene=policy.prepare(inp)
    q=scene.q0
    path=[]
    output=[]
    for t in range(cap):
        pred=policy.predict(scene,q,cap)
        best,idx=pred.logits.flatten(1).max(1)
        move=unpack(idx)
        active=bool(scene.local.any() and pred.stop[0]<0 and best.isfinite()[0])
        i,d=int(move.index[0]),int(move.delta[0])
        c,p=divmod(i,256)
        y,x=divmod(p,16)
        row=dict(image=image,model=model,cap=cap,step=t+1,action='edit' if active else 'stop',
                 channel=c if active else '',row=y if active else '',column=x if active else '',
                 before=int(q.flatten()[i]) if active else '',delta=d if active else '',
                 after=int(q.flatten()[i])+d if active else '',
                 action_logit=float(best[0]) if active else '',stop_logit=float(pred.stop[0]))
        output.append(row)
        if not active:
            break
        assert q.flatten()[i]==scene.q0.flatten()[i]
        q=q.contiguous().clone()
        q.view(-1)[i]+=d
        path.append([i,d])
    actual=policy.rollout(inp,cap)[0]
    assert q.equal(actual) and len(path)==int(actual.ne(inp.q).sum())
    relevant=[r for r in read(expected) if r['name']==image and r['method']==model+'_'+str(cap)]
    if relevant:
        assert path==relevant[0]['action_list']
        print('File decision',relevant[0]['reason'],'sent edits',relevant[0]['edits'],file=sys.stderr)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--image',default='000056.png')
    p.add_argument('--cap',type=int,default=32)
    p.add_argument('--model')
    args=p.parse_args()
    rows=trace(args.root,args.image,args.cap,args.model)
    w=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
