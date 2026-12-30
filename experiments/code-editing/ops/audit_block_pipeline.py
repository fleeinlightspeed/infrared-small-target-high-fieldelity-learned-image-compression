"""Controlled intervention on candidate generation vs ranking. Frozen, hold-only.

Z uses the zero-call initial estimate, O the true initial reconstruction. The
first letter determines the proposed signed integers. The second determines
their feature values, scoring, predicted checkpoints and final prefix. Both
sources refresh from their own L anchor and the same current q, not each other.
"""
import argparse
from copy import copy
import json
from pathlib import Path
from unittest.mock import patch

import torch

import action_bank
from action_bank import regions
from base import DEVICE,Model,sha
from block_data import init_jobs,split
from block_feedback import energy,measure
from block_rollout import TCA
from dynamic_codec import load_manifest,make_scene
from dynamic_graph import GraphActor
from dynamic_policy import initial_input,readout,signals
from edit_world import begin,weighted
from eval_block_grpo import load_checked
from pack import Coder
from policy_data import train_images,train_labels,label
from policy_metrics import check_frame,score
from reduced_delta import load_delta
from reduced_proxy import load_proxy
import reduced_dynamic
from reduced_roi import encode_roi
from search import luma
from template_world import convolutional_gradient


class TraceActor(GraphActor):
    def block(self,obs,period,offset):
        trace=super().block(obs,period,offset)
        if not self.actions:
            assert offset.abs().max()==0 and period==8
            self.initial=obs
            self.choice=int(trace[0].choice.item())
        ids=[int(h.choice.item())-1 for h in trace if int(h.choice.item())>0]
        self.actions.append([(int(obs.ids[0,i]),int(obs.delta[0,i])) for i in ids])
        return trace

    def first(self):
        obs=self.initial
        x,allowed=initial_input(obs,8)
        form=self.actor(x,allowed)
        logit=readout(form,signals(obs,begin(obs),8),allowed[:,None])[0,0]
        assert int(logit.argmax())==self.choice
        predicted=weighted(obs.distortion.first[0].T)
        ok=obs.valid[0].nonzero().flatten()
        data=torch.stack([obs.ids[0,ok].float(),obs.delta[0,ok],allowed[0,ok].float(),
             obs.rate[0,ok],predicted[ok],logit[ok+1].masked_fill(~allowed[0,ok],0.),
             (ok>=128).float()],1)
        pool=[[int(i),int(s),bool(v),cost,dp,policy,bool(save)] for i,s,v,cost,dp,policy,save in data.tolist()]
        assert len({a[0] for a in pool})==len(pool)
        return dict(pool=pool,stop_logit=float(logit[0]),actions=self.actions)


@torch.no_grad()
def path(net,coder,scene,actor,opts,templates,job,proxy,delta,arm):
    gen,scorer=arm
    assert gen in 'ZO' and scorer in 'ZO'
    actor.actions=[]
    actor.initial=None
    s=scene.state
    masks=regions(s)
    x=luma(s.image)
    original=action_bank.propose
    cache=copy(scene.cache)
    cache.params=cache.params.copy()
    counts=[]
    hook=net.g_s.register_forward_hook(lambda *_:counts.append(1))
    try:
        if gen!=scorer:
            generator0=proxy(scene,templates[0]) if gen=='Z' else measure(net,s.q,scene.corr,x)
            generator_state=[generator0]
            anchor=s.q,scene.corr,generator0
        def propose(net,state,gradient,direct,save,used):
            if gen==scorer:
                return original(net,state,gradient,direct,save,used)
            proposal_gradient=convolutional_gradient(generator_state[0],masks,templates[0])
            table=original(net,state,proposal_gradient,direct,save,used)
            # Direction and membership come from the generator. Recompute the
            # only gradient-dependent raw feature with the scorer's estimate.
            table['feature'][:,0]=gradient.flatten()[table['ids']]*(-table['delta'])
            return table
        def refine(origin,view,pixels,q,corr,templates):
            if gen!=scorer:
                generator_state[0]=delta(anchor,view,pixels,q,corr,templates)[0]
            return delta(origin,view,pixels,q,corr,templates)
        with patch.object(reduced_dynamic,'propose',propose):
            packet,q,stats=encode_roi(net,coder,scene._replace(cache=cache),actor,opts,templates,
                  job=job,predictor=proxy if scorer=='Z' else None,refiner=refine)
        assert len(counts)==int('O' in arm)
        assert len(packet)<=len(scene.packet) and cache.calls==1+int(stats['trial_bytes']>0)
        assert stats['reconstructions']==int(scorer=='O')
        info=actor.first()
        info.update(calls=len(counts),reason=stats['reason'],trial_bytes=stats['trial_bytes'],
                    planned=stats['planned'],attempted=stats['attempted'])
    finally:
        hook.remove()
    return packet,q,info


@torch.no_grad()
def probe(net,tca,scene,candidates,masks,x,gt,chunk):
    """Actual one-edit effect, without a terminal byte gate. A first step can incur debt."""
    measured=[]
    base=scene.state.q
    for start in range(0,len(candidates),chunk):
        part=candidates[start:start+chunk]
        ids,signs=zip(*part)
        q=base.repeat(len(part),1,1,1)
        q.view(len(part),-1)[torch.arange(len(part),device=q.device),list(ids)]+=q.new_tensor(signs)
        mu,sd,corr=tca(scene.h,q)
        v=energy(measure(net,q,corr,x),masks,gt)
        assert v.isfinite().all()
        for (k,s),(a,b) in zip(part,v.tolist()):
            measured.append([k,s,a,b])
    return measured


@torch.no_grad()
def run(a):
    jobs=init_jobs()
    actor,opts,templates=load_manifest(a.config,Path.cwd(),'R4')['R4']
    actor=TraceActor(actor)
    proxy=load_checked(jobs[False],'predictor',load_proxy,{})
    delta=load_checked(jobs[False],'refiner',load_delta,{})
    assert jobs[False]['refiner_sha256']==jobs[True]['refiner_sha256']
    model=Model('L')
    net=model.net
    coder=Coder(model)
    tca=TCA(net,True)
    db=train_images()
    labels=train_labels('overnight-1227/masks')
    names=split()['hold']
    a.out.mkdir(exist_ok=a.resume,parents=True)
    frames=a.out/'frames'
    frames.mkdir(exist_ok=a.resume)
    source=[Path(__file__),*[Path(__file__).parents[1]/'src'/(n+'.py') for n in
           ['action_bank','reduced_dynamic','reduced_roi','block_rollout','dynamic_graph','dynamic_policy']]]
    meta=dict(names=names,source={p.name:sha(p.read_bytes()) for p in source},
              chunk=a.chunk,config=json.loads(a.config.read_text()),jobs=[jobs[False],jobs[True]])
    cfg=a.out/'config.json'
    if cfg.is_file():
        assert meta==json.loads(cfg.read_text())
    else:
        cfg.write_text(json.dumps(meta,indent=2))
    results=[]
    arms=['ZZ','OZ','ZO','OO']
    for i,n in enumerate(names):
        dest=frames/f'{i:03d}.json'
        if dest.exists():
            result=json.loads(dest.read_text())
            assert result['name']==n
            results.append(result)
            continue
        scene=make_scene(model,coder,*db.read([n]),reuse=True)
        s=scene.state
        saved={'L':(scene.packet,s.q,{})}
        for arm in arms:
            saved[arm]=path(net,coder,scene,actor,opts,templates,jobs[arm[1]=='O'],proxy,delta,arm)
        # GT is read only after all four streams have been determined.
        gt=label(labels,n)
        masks=regions(s)
        x=luma(s.image)
        output={}
        for k,(packet,q,info) in saved.items():
            rec=check_frame(coder,packet,q,scene.r)
            r=score(n,k,s.image,s.core,gt,packet,rec,int(q.ne(s.q).sum()))
            r.update(info)
            r['roi_sse']=float(energy(luma(rec)-x,masks,gt)[0,1])
            output[k]=r
            (frames/f'{i:03d}_{k}.flx').write_bytes(packet)
        for left,right in [('ZZ','ZO'),('OO','OZ')]:
            assert [v[:2] for v in output[left]['pool']]==[v[:2] for v in output[right]['pool']]
        union=sorted({(z[0],z[1]) for arm in arms for z in output[arm]['pool']})
        probes=probe(net,tca,scene,union,masks,x,gt,a.chunk)
        result=dict(name=n,methods=output,probes=probes)
        dest.with_suffix('.partial').write_text(json.dumps(result,allow_nan=False))
        dest.with_suffix('.partial').replace(dest)
        results.append(result)
        if i==0 or (i+1)%4==0:
            print('hold',i+1,'/',len(names),'probes',sum(len(t['probes']) for t in results),flush=True)
    j=0
    for i,r in enumerate(results):
        for k,m in r['methods'].items():
            buf=(frames/f'{i:03d}_{k}.flx').read_bytes()
            assert sha(buf)==m['sha'] and len(buf)==m['size']<=r['methods']['L']['size']
            j+=1
    out=a.out/'rows.json'
    out.write_text(json.dumps(results,allow_nan=False,separators=(',',':')))
    info=dict(files=j,probes=sum(len(t['probes']) for t in results),rows=sha(out.read_bytes()))
    (a.out/'audit.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable checks')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--chunk',type=int,default=8)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())
