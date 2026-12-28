"""Diagnostic only: hard next-step log loss on fixed G32 validation prefixes.

Use the raw actor before the auxiliary STOP fit. A final state is scored
as STOP only when the original demonstration explicitly stopped there.
"""
import argparse
from pathlib import Path
import time
import torch
from torch.nn import functional as F
from shared28 import (BASE,CACHE,WORK,CAP,read,load,stamp,digest,fix_precision,from_checkpoint,
                      scene_input,write,split80)
from markov import action_id
from targets import prefix


def prepare(cache,names,device):
    items=read(cache/'labels.json')
    images=[]
    paths=torch.zeros(len(names),CAP+1,2,dtype=torch.long)
    counts=[]
    stops=[]
    for i,n in enumerate(names):
        m=items[n]
        assert m['group'] in ('val','hold')
        f=cache/m['group']/Path(n).with_suffix('.pt')
        assert digest(f)==m['cache_sha']
        x=load(f)
        images.append({k:x[k] for k in ('y','mu','sigma','image','roi')})
        moves=m['moves']
        paths[i,:len(moves)]=torch.as_tensor(moves)
        counts.append(len(moves))
        stops.append(int(m['stop']))
    inp={k:torch.stack([x[k] for x in images]).to(device) for k in images[0]}
    owner,t=torch.tensor([(i,j) for i,(n,s) in enumerate(zip(counts,stops)) for j in range(n+s)]).T
    stop=t==torch.tensor(counts)[owner]
    ids=action_id(*paths[owner,t].unbind(1))
    return (inp,paths[:,:CAP].to(device),owner.to(device),t.to(device),
            stop.to(device),ids.to(device))


@torch.no_grad()
def score_actor(actor,db,micro=28,images=8):
    inp,paths,owner,t,stop,target=db
    rows=[]
    for start in range(0,len(paths),images):
        end=min(start+images,len(paths))
        scene=actor.prepare(scene_input(inp,slice(start,end)))
        selected=torch.where((owner>=start)&(owner<end))[0]
        for ids in selected.split(micro):
            parent=owner[ids]
            q=prefix(scene.q0[parent-start],paths[parent],t[ids])
            pred=actor.predict(scene,q,CAP,owner=parent-start)
            raw=pred.logits.flatten(1)
            truth=target[ids]
            terminal=stop[ids]
            z=raw.gather(1,truth[:,None]).flatten()
            action_loss=(raw.logsumexp(1)-z).masked_fill(terminal,0.)
            stop_loss=F.binary_cross_entropy_with_logits(pred.stop,terminal.float(),reduction='none')
            nll=action_loss+stop_loss
            correct=raw.argmax(1).eq(truth)&~terminal&(pred.stop<0)
            rows.append(torch.stack((nll,action_loss,stop_loss,correct.float()),1))
    data=torch.cat(rows)
    assert data.isfinite().all() and len(data)==len(owner)
    stats={}
    for k,mask in dict(all=owner>=0,old16=owner<16,added64=owner>=16,
                       first=t==0,middle=(t>=1)&(t<16),late=t>=16).items():
        if not mask.any():
            continue
        m=data[mask]
        stats[k]=dict(count=len(m),moves=int((~stop[mask]).sum()),nll=float(m[:,0].double().mean()),
                      action=float(m[:,1].double().mean()),stop=float(m[:,2].double().mean()),
                      correct=int(m[:,3].sum()))
    return stats


def run(names,cache,root,source,device,micro):
    fix_precision()
    db=prepare(cache,names,device)
    data=[]
    for j,f in enumerate(source):
        start=time.monotonic()
        net=from_checkpoint(f,device)
        actor=getattr(net,'base',net)
        s=score_actor(actor,db,micro)
        data.append(dict(weights=digest(f),file=f.name,**s))
        if j==0 or (j+1)%5==0:
            stamp('NLL',f,j+1,'seconds',round(time.monotonic()-start,3),
                  'all',s['all']['nll'],'16',s['old16']['nll'])
    write(root,dict(names=names,code=digest(__file__),device=device,records=data))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+')
    p.add_argument('--micro',type=int,default=28)
    p.add_argument('--device',default='cuda')
    p.add_argument('--out',type=Path,default=WORK)
    p.add_argument('--cache',type=Path,default=CACHE)
    a=p.parse_args()
    names=split80()[1] if a.out==WORK else [r['name'] for r in read(a.out/'val_P.json')['rows']]
    assert len(names)==80
    for group in a.groups:
        if group=='P':
            weights=[BASE/'stop/chosen.pt' if a.out==WORK else a.out/'reference/P.pt']
        else:
            weights=[a.out/group/'action'/f'epoch_{e:03d}.pt' for e in range(1,31)]
        run(names,a.cache,a.out/(group+'_likelihood.json'),weights,a.device,a.micro)
