"""GPU gate. Smoke tests on fit inputs only. No smoke checkpoint enters training."""
import argparse
from copy import copy
from pathlib import Path
import json
from time import monotonic
import statistics

import torch

from base import DEVICE, sha
from block_data import Bank
from block_credit import ARMS, credit, optimize
from block_feedback import feedback
from block_rollout import Point
from dynamic_cache import finish
from reduced_dynamic import proposal
from reduced_roi import encode_roi
from policy_metrics import check_frame


@torch.no_grad()
def compare(bank,start,point):
    obs=bank.sampler.observe(start,point)
    state=start.scene.state
    worst=0.
    for i in range(len(point.q)):
        q=point.q[i:i+1]
        s=state._replace(q=q,mu=point.mu[i:i+1],sigma=point.sigma[i:i+1])
        original,_,_=proposal(bank.net,s,start.masks,point.error[i:i+1],None,
                              q.ne(state.q),bank.templates,bank.options)
        for k,(a,b) in enumerate(zip((*original.distortion,*original[1:]),(*obs.distortion,*obs[1:]))):
            b=b[i:i+1]
            if a.dtype in (torch.bool,torch.int64):
                assert torch.equal(a,b),(i,k,'ids or validity changed',int((a!=b).sum()))
            else:
                torch.testing.assert_close(a,b,rtol=5.e-5,atol=1.e-4,msg=lambda m:f'field {k} '+m)
                worst=max(worst,float((a-b).abs().max()))
    return worst


def greedy(bank,name,verify=True):
    start,truth=bank.get(name)
    assert start is not None
    cache=copy(start.scene.cache)
    cache.params=cache.params.copy()
    frame,q,stats=encode_roi(bank.net,bank.coder,start.scene._replace(cache=cache),
          bank.reference,bank.options,bank.templates,job=bank.job,
          predictor=bank.predictor,refiner=bank.delta.estimate)
    called=[]
    hook=bank.net.g_s.register_forward_hook(lambda *_:called.append(1))
    try:
        path=bank.sampler.rollout(bank.reference,start,0,1,None,greedy=True)
    finally:
        hook.remove()
    assert not called
    res=feedback(bank.net,bank.coder,start,path,truth,'A4',check=verify)
    outcome=res['outcomes'][0]
    assert frame==outcome.sent and outcome.q.equal(q),(name,stats,sha(frame),sha(outcome.sent))
    assert sum(path.counts[:,0,0]).item()==stats['planned']
    assert stats['reconstructions']==int(bank.one)
    if verify:
        check_frame(bank.coder,frame,q,start.scene.r)
    return dict(name=name,calls=stats['reconstructions'],sha=sha(frame),bytes=len(frame),
                planned=stats['planned'],passes=len(path.points),reason=stats['reason'])


def run(a):
    a.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(4100)
    bank=Bank(a.config,one=a.one,graph=not a.eager)
    gen=torch.Generator(device=DEVICE).manual_seed(1029)
    opt=torch.optim.AdamW(bank.trainable(),lr=.00001,weight_decay=0.)
    names=bank.folds['fit'][:a.images]
    tests=[]
    for i,n in enumerate(names[:a.controls]):
        out=greedy(bank,n,verify=i<2)
        print('greedy',out,flush=True)
        tests.append(out)
    records=[]
    batch=[]
    advantages=[]
    updates=[]
    for i,n in enumerate(names):
        root,truth=bank.get(n)
        worst=compare(bank,root,root.initial) if i==0 else None
        called=[]
        hook=bank.net.g_s.register_forward_hook(lambda *_:called.append(1))
        try:
            torch.cuda.synchronize()
            s=monotonic()
            path=bank.sampler.rollout(bank.actor,root,i%4,a.group,gen)
            torch.cuda.synchronize()
            m=monotonic()
        finally:
            hook.remove()
        assert not called
        if i<2:
            worst=compare(bank,root,path.points[path.depth])
        t=monotonic()
        arm=list(ARMS)[(i//4)%4]
        info=feedback(bank.net,bank.coder,root,path,truth,arm,check=i<2)
        torch.cuda.synchronize()
        end=monotonic()
        vals=credit(info['rewards'],path.reached,'A4')[0]
        assert torch.isfinite(vals).all()
        for other in ARMS:
            assert torch.isfinite(credit(info['rewards'],path.reached,other)[0]).all()
        batch.append(path.sample)
        advantages.append(info['advantages'])
        row=dict(index=i,name=n,depth=path.depth,arm=arm,
              rollout_s=m-s,feedback_s=end-t,table_max=worst,real_states=info['scored'],
              accepted=sum(o.accepted for o in info['outcomes']),
              trials=sum(bool(o.trial) for o in info['outcomes']),reward_error=float(info['residual']),
              gain=info['delivered'].mean().item(),advantage_sd=info['advantages'].std().item())
        records.append(row)
        print('fork',i,path.depth,arm,round(m-s,3),round(end-t,3),row['accepted'],
              round(row['gain'],4),round(row['advantage_sd'],3),worst,flush=True)
        if len(batch)==4 or i==len(names)-1:
            update=optimize(bank.actor,bank.reference,opt,batch,advantages)
            print('update',update,flush=True)
            updates.append(update)
            batch.clear()
            advantages.clear()
    assert all(v.grad is None for mod in (bank.reference,bank.net,bank.templates[2],bank.delta)
               for v in mod.parameters())
    assert any(not p.equal(q) for p,q in zip(bank.actor.parameters(),bank.reference.parameters()))
    wall=statistics.mean(row['rollout_s']+row['feedback_s'] for row in records[2:])
    result=dict(greedy=tests,groups=records,updates=updates,mean_s=wall,
        peak_mb=torch.cuda.max_memory_allocated()/2**20,one=a.one,group=a.group)
    (a.out/'check.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('PASS',round(wall,4),'s per group',round(result['peak_mb']),'MB',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--group',type=int,default=8)
    p.add_argument('--images',type=int,default=16)
    p.add_argument('--controls',type=int,default=8)
    p.add_argument('--one',action='store_true')
    p.add_argument('--eager',action='store_true')
    run(p.parse_args())
