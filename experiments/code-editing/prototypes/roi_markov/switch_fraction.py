"""Held-out diagnostic of where a cap-32 policy loses quality.

Carry over the integer state after 2, 4 or 6 edits from one frozen policy.
Let each frozen policy choose the next edits on *that same state* until the
8th edit. Neither STOP nor the byte guard is applied. Every unswitched path is
checked against prefix.json. Reconstruction is for analysis only.
"""
import argparse
import json
from pathlib import Path
import torch
from prefix_fraction import (DEVICE, Model, Coder, read, digest, now, luma, train_images, label,
                             train_labels, sha, Inputs, from_checkpoint, unpack)


@torch.no_grad()
def run(work,base):
    lock=read(work/'frozen_selection.json')
    tags=['P',lock['primary']]
    saved=read(work/'prefix.json')
    assert saved['selection']==digest(work/'frozen_selection.json')
    assert [s['name'] for s in saved['data']]==read(work/'hold/config.json')['names']
    actors={}
    for tag in tags:
        path=(base if tag=='P' else work/tag)/'stop/chosen.pt'
        assert digest(path)==lock['checkpoints'][tag]
        actors[tag]=from_checkpoint(path,DEVICE).base
    model=Model('L')
    db,masks=train_images(),train_labels(Path('overnight-1227/masks'))
    out=dict(script=digest(Path(__file__)),source=digest(work/'prefix.json'),
             primary=tags[-1],splits=[2,4,6],images=[])
    start=now()
    for j,entry in enumerate(saved['data']):
        name=entry['name']
        x,core,box=db.read([name])
        y,z=model.enc(x,box)
        q0,r=y.round(),z.round()
        h=r+model.med
        mu,sigma,_=model.net.tca(torch.cat((model.net.h_mean_s(h),model.net.h_scale_s(h)),dim=1),q0)
        inp=Inputs(x,core,y,q0,mu,sigma)
        scenes={tag:a.prepare(inp) for tag,a in actors.items()}
        trials=[]
        for split in out['splits']:
            for first in tags:
                initial=entry['traces'][first]['path'][:split]
                assert len(initial)==split
                state=q0.clone().contiguous()
                for i,d in initial:
                    state.view(-1)[i]+=d
                for second in tags:
                    path=list(initial)
                    q=state.clone()
                    for t in range(split,8):
                        pred=actors[second].predict(scenes[second],q,32)
                        a=unpack(pred.logits.flatten(1).argmax(1))
                        i,d=int(a.index[0]),int(a.delta[0])
                        assert q.view(-1)[i]==q0.flatten()[i]
                        q.view(-1)[i]+=d
                        path.append([i,d])
                    if first==second:
                        assert path==entry['traces'][first]['path'][:8]
                    trials.append(dict(split=split,first=first,second=second,path=path,sse={}))
        gt=label(masks,name)[0,0].bool().cpu().numpy()
        gray=luma(x)[0].double()
        cache={}
        for trial in trials:
            for at in (trial['split']+1,8):
                key=tuple(sorted(map(tuple,trial['path'][:at])))
                if key not in cache:
                    q=q0.clone().contiguous()
                    for i,d in key:
                        q.view(-1)[i]+=d
                    image=model.run(q,r)[0]
                    err=(gray-luma(image)[0].double()).square().cpu().numpy()
                    cache[key]=float(err[gt].sum())
                trial['sse'][str(at)]=cache[key]
            if trial['first']==trial['second']:
                assert trial['sse']['8']==entry['traces'][trial['first']]['sse']['8']
        out['images'].append(dict(name=name,trials=trials))
        if j==0 or (j+1)%8==0:
            print(j+1,len(saved['data']),round(now()-start,2),flush=True)
    (work/'switch.json').write_text(json.dumps(out,allow_nan=False))
    print('verified original 8-edit paths')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--base',type=Path,required=True)
    a=p.parse_args()
    run(a.work,a.base)
