"""Supervised next-action learning with teacher-forced prefixes.

The full run reads only the frozen encoder states and committed labels. A separate
visual-only diagnostic can replay the first segment without the codec checkpoint.
"""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
import torch.nn.functional as F

from labels import groups, digest
from policy import ROIPolicy, Inputs, State, Move, Scene, regions, start


def load_cache(cache,names,split,device):
    records=[]
    meta=[]
    for n in names:
        p=cache/split/Path(n).stem
        r=json.loads(p.with_suffix('.json').read_text())
        assert r['group']==split and r['name']==n and digest(p.with_suffix('.pt'))==r['cache_sha']
        if split=='fit' and not (r['moves'] or r['stop']):
            continue
        x=torch.load(p.with_suffix('.pt'),map_location='cpu',weights_only=True)
        records.append({k:x[k] for k in ('image','roi','y','mu','sigma')})
        meta.append(r)
    batch={k:torch.stack([r[k] for r in records]).to(device) for k in records[0]}
    return batch,meta


def load_first(cache,names,split,device):
    items=torch.load(cache/('first8_'+split+'.pt'),map_location='cpu',weights_only=True)
    assert [m['name'] for m in items]==names
    # The reference integer is known for each observed edit. Only the signed
    # difference is visible to this control. It is invariant to the offset.
    q0=torch.zeros(len(items),320*256)
    meta=[]
    for j,v in enumerate(items):
        ids=v['position']
        q0[j,ids]=v['original_values'].float()
        moves=list(zip(ids.tolist(),v['delta'].tolist()))
        meta.append(dict(name=v['name'],moves=moves,stop=False))
    batch=dict(image=torch.stack([v['image'] for v in items]).to(device),
               roi=torch.stack([v['roi'] for v in items]).unsqueeze(1).to(device),
               reference=q0.view(len(items),320,16,16).to(device))
    return batch,meta


class VisualOnly(ROIPolicy):
    """A limited 8-step control. No initial symbol features or rate features."""
    def initial(self, image, roi, base):
        rgb=image.float()/255.
        x=(rgb*rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
        core,local=regions(roi)
        im=self.visual(F.pixel_unshuffle(torch.cat((x,roi.float()),dim=1),16))
        grid=self.fuse(torch.cat((im,torch.zeros_like(im),core.float(),local.float()),1))
        symbols=x.new_zeros(1,1,1,1).expand(len(x),4,320,256)
        return Scene(base,grid,symbols,local.flatten(1))


def initial(model,d,idx,zero=False):
    if isinstance(model,VisualOnly):
        ref=d['reference'][idx]
        return model.initial(d['image'][idx],d['roi'][idx],torch.zeros_like(ref) if zero else ref)
    y=d['y'][idx]
    return model.prepare(Inputs(d['image'][idx].float()/255.,d['roi'][idx],y,y.round(),
                                d['mu'][idx],d['sigma'][idx]))


def prefix_arrays(meta,device):
    acts=torch.zeros(len(meta),32,2,dtype=torch.long)
    acts[:,:,0]=-1
    counts=[]
    stopped=[]
    for j,m in enumerate(meta):
        moves=m['moves']
        n=len(moves)
        assert 0<=n<=32 and len(set(a[0] for a in moves))==n
        assert all(0<=pos<320*256 and sign in (-1,1) for pos,sign in moves)
        if n:
            acts[j,:n]=torch.tensor(moves)
        counts.append(n)
        stopped.append(bool(m['stop']))
    return (acts.to(device),counts,stopped)


def batch_loss(model,d,arr,ids,budget,stats=False):
    """Read the updated current q at each step, never the label for a future step."""
    act,count,stop=arr
    scene=initial(model,d,ids)
    steps=min(budget,max(count[i]+int(stop[i]) for i in ids))
    actions=act[ids,:steps]
    size=[min(budget,count[i]+int(stop[i])) for i in ids]
    mask=torch.arange(steps,device=act.device)[None,:]<torch.tensor(size,device=act.device)[:,None]
    state=start(scene)
    ll=[]
    hits=[]
    for t in range(steps):
        move=Move(actions[:,t,0],actions[:,t,1])
        if stats:
            pred=model.step(scene,state,steps=budget).action
            same=pred.index==move.index
            both=(pred.index>=0)&(move.index>=0)
            hits.append(torch.stack((same&(pred.delta==move.delta)&both,
                                     ((pred.index%256)==(move.index%256))&both,
                                     ((pred.index//256)==(move.index//256))&both,
                                     (pred.delta==move.delta)&both,
                                     move.index>=0),-1))
        out=model.step(scene,state,steps=budget,forced=move)
        ll.append(out.log_prob)
        state=out.state
    per_step=-torch.stack(ll,dim=1)
    denom=mask.sum()
    nll=(per_step*mask).sum()
    measures=torch.stack((nll.detach(),denom.float()))
    if stats:
        match=torch.stack(hits,1)
        measures=torch.cat((measures,match.sum((0,1)),match[:,0].sum(0)))
    return nll/denom.clamp_min(1),measures


@torch.no_grad()
def validation(model,data,arrays,batch,steps):
    score=[]
    model.eval()
    for j in range(0,len(arrays[1]),batch):
        ids=list(range(j,min(j+batch,len(arrays[1]))))
        if not any(arrays[1][i] for i in ids):continue
        score.append(batch_loss(model,data,arrays,ids,steps,True)[1])
    v=torch.stack(score).sum(0).cpu().tolist()
    names=['exact','cell','channel','direction']
    return dict(nll=v[0]/v[1],decisions=int(v[1]),moves=int(v[6]),
                **{k:v[i+2]/v[6] for i,k in enumerate(names)},
                **{'first_'+k:v[i+7]/v[11] for i,k in enumerate(names)})


def run(a):
    torch.manual_seed(a.seed)
    rng=random.Random(a.seed)
    torch.set_num_threads(a.threads)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    n=groups(a.split)
    pilot=a.visual_control
    cap=8 if pilot else 32
    validation_group='hold' if pilot else 'val'
    cls=VisualOnly if pilot else ROIPolicy
    model=cls().to(a.device)
    label='visual_only_first_segment' if pilot else 'full_G32'
    a.out.mkdir(parents=True,exist_ok=False)
    loader=load_first if pilot else load_cache
    data,meta=loader(a.cache,n['fit'],'fit',a.device)
    small,vmeta=loader(a.cache,n[validation_group],validation_group,a.device)
    arr=prefix_arrays(meta,a.device)
    va=prefix_arrays(vmeta,a.device)
    assert set(m['name'] for m in meta).isdisjoint(m['name'] for m in vmeta)
    cfg=dict(**vars(a),mode=label,train_names=[m['name'] for m in meta],
             dev_group=validation_group,dev_names=[m['name'] for m in vmeta],
             train_edits=sum(arr[1]),train_stop=sum(arr[2]),train_sha=digest(__file__),
             policy_sha=digest(Path(__file__).with_name('policy.py')),
             track='last' if pilot else 'lowest_validation_nll',
             budgets=[8] if pilot else [1,4,8,16,32],torch=str(torch.__version__))
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2,default=str))
    print('training',label,len(meta),sum(arr[1]),sum(arr[2]),'validation',len(vmeta),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-3)
    best=math.inf
    idx=list(range(len(meta)))
    since=time.monotonic()
    for epoch in range(a.epochs+1):
        running=[]
        if epoch:
            lr=a.lr*(.12+.88*.5*(1+math.cos(math.pi*(epoch-1)/a.epochs)))
            for group in opt.param_groups: group['lr']=lr
            model.train()
            rng.shuffle(idx)
            for j in range(0,len(idx),a.batch):
                ids=idx[j:j+a.batch]
                # Keep most full trajectories. Short prefixes end at the cap without a STOP label.
                budget=cap if pilot else rng.choice((1,4,8,16,32,32,32,32,32,32))
                opt.zero_grad(set_to_none=True)
                loss,v=batch_loss(model,data,arr,ids,budget)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                running.append(v)
        measure=validation(model,small,va,a.batch,cap)
        tr=None
        if running:
            l,c=torch.stack(running).sum(0).tolist()
            tr=l/c
        rec=dict(epoch=epoch,seconds=time.monotonic()-since,train_nll=tr,**measure)
        print(json.dumps(rec),flush=True)
        with (a.out/'progress.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
        if epoch in (0,1,2,4,8,12,16,24,32,a.epochs):
            torch.save(model.state_dict(),a.out/f'epoch_{epoch:03d}.pt')
        if epoch and (measure['nll']<best or pilot):
            best=measure['nll']
            torch.save(model.state_dict(),a.out/'chosen.pt')
            (a.out/'chosen.json').write_text(json.dumps(rec,indent=2))
    print('Training finished',digest(a.out/'chosen.pt'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',type=Path,default=Path('large/split.json'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--visual-control',action='store_true')
    run(p.parse_args())
