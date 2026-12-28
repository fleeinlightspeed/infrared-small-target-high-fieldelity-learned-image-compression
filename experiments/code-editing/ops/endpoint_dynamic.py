"""Development only. Collect pointwise gate labels or run a fitted S24 endpoint.

The online verification branch has no annotation input and no prefix loop.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from action_bank import apply_moves
from base import Model,sha,DEVICE
from dynamic_codec import load_manifest, make_scene, make_table, make_plan, select, measure
from dynamic_prefix import FEATURES,observe,choose
from edit_world import weighted
from eval_dynamic import sources
from pack import Coder
from policy_data import partitions, train_images, train_labels, label
from policy_metrics import score
from response_policy import indicators
from search import luma
from trace_dynamic import evaluate_prefix


def read(path):
    return json.loads(path.read_text())


def prepare(net,scene,policy):
    actor,opts,templates=policy
    assert opts.steps==24 and opts.rounds==1 and opts.selection=='last' and opts.spatial
    assert opts.reserve==3. and scene.dy==1.
    if not scene.state.core.any():
        return None,[],dict(x=[],gain=[],valid=[]),0
    obs=make_table(net,scene,opts,templates)
    history,form,calls=make_plan(obs,actor,opts)
    assert calls==1
    mat=indicators(history,len(obs.rate[0]))[:,0,0]
    inputs=observe(scene.state.q,scene.packet,obs,history)
    original,_=select(history,mat,form,obs.distortion.initial[0],opts)
    index=choose(inputs,'last')
    assert index==min(original,int(mat[-1].sum()))
    assert len(inputs['x'])==int(mat[-1].sum())<=24
    return obs,mat,inputs,index


def edit(scene,obs,mat,i):
    assert i>0
    q=apply_moves(scene.state.q,dict(ids=obs.ids,delta=obs.delta),mat[i-1][None])
    assert (q-scene.state.q).abs().sum().item()==i
    return q


def deploy(coder,scene,policy,model):
    """Fixed S24 path, no true reconstruction before the final selection."""
    net=coder.m.net
    obs,mat,inputs,_=prepare(net,scene,policy)
    i=choose(inputs,'calibrated',model)
    old=scene.packet,scene.state.q
    if not i:
        return old,dict(step=0,reason='stop',checks=0,trials=0)
    q=edit(scene,obs,mat,i)
    after,_,_=measure(net,scene,obs,q)
    base=obs.distortion.initial[0]
    if after[3]>1.01*base[3] or weighted(after)>=weighted(base):
        return old,dict(step=i,reason='quality',checks=1,trials=0)
    packet=coder.encode(q,scene.r)
    if len(packet)>len(scene.packet):
        return old,dict(step=i,reason='bytes',checks=1,trials=1)
    return (packet,q),dict(step=i,reason='accepted',checks=1,trials=1)


def collect(coder,scene,policy,labels,name):
    obs,mat,inputs,index=prepare(coder.m.net,scene,policy)
    # Only after the complete estimated trajectory has been saved in inputs.
    gt=label(labels,name)
    s=scene.state
    y,z,rec,dy,idx=coder.decode(scene.packet)
    assert y.equal(s.q) and z.equal(scene.r) and (dy,idx)==(1.,0)
    row=score(name,'L',s.image,s.core,gt,scene.packet,rec,0)
    base={k:row[k] for k in ('sha','luma_sha','sse','bg','size','target')}
    points=[]
    for j in range(1,len(inputs['x'])+1):
        q=edit(scene,obs,mat,j)
        got=evaluate_prefix(scene,coder,q,j,obs.distortion.initial[0],name,gt,s.image,s.core)
        points.append(got)
    return dict(name=name,original=index,inputs=inputs,base=base,points=points)


@torch.no_grad()
def run(a):
    assert sha(a.config.read_bytes())==a.lock and read(a.sources)==sources()
    split=partitions()
    order=split['train']+split['val']
    assert len(order)==663 and set(order).isdisjoint(split['test'])
    verify=a.phase=='verify'
    names=order[583:] if verify else (order[:2]+order[-2:] if a.phase=='smoke' else order)
    model=None
    if verify:
        assert a.weights and a.weight_sha==sha(a.weights.read_bytes())
        fitted=read(a.weights)
        assert fitted['config']==a.lock and fitted['training']==order[:583]
        model=fitted['calibrated']
    extra=[Path(__file__),Path(sys.modules['dynamic_prefix'].__file__),Path(sys.modules['trace_dynamic'].__file__)]
    meta=dict(phase=a.phase,names=names,config=a.lock,source={p.name:sha(p.read_bytes()) for p in extra},
              frozen=sha(a.sources.read_bytes()),device=DEVICE,torch=str(torch.__version__),
              features=list(FEATURES),weights=a.weight_sha)
    a.out.mkdir(exist_ok=True)
    info=a.out/'info.json'
    if info.exists():
        assert read(info)==meta
    else:
        info.write_text(json.dumps(meta,indent=1))
    db=train_images()
    labels=None if verify else train_labels(a.masks)
    policy=load_manifest(a.config,a.root,'S24')['S24']
    model_l=Model('L')
    coder=Coder(model_l)
    start=time.monotonic()
    total=0
    for i,name in enumerate(names):
        path=a.out/(Path(name).stem+'.json')
        if not path.is_file():
            x,core,box=db.read([name])
            scene=make_scene(model_l,coder,x,core,box)
            if verify:
                (packet,q),rec=deploy(coder,scene,policy,model)
                y,z,im,dy,idx=coder.decode(packet)
                assert (dy,idx)==(1.,0) and y.equal(q) and z.equal(scene.r)
                assert len(packet)<=len(scene.packet) and rec['trials']<=1
                rec.update(name=name,sha=sha(packet),luma_sha=sha(luma(im)[0].contiguous().cpu().numpy().tobytes()),
                           size=len(packet),baseline=sha(scene.packet))
                (a.out/(path.stem+'.flx')).write_bytes(packet)
            else:
                rec=collect(coder,scene,policy,labels,name)
            tmp=path.with_suffix('.part')
            tmp.write_text(json.dumps(rec,allow_nan=False,separators=(',',':')))
            tmp.replace(path)
        rec=read(path)
        assert rec['name']==name
        if verify:
            assert sha((a.out/(path.stem+'.flx')).read_bytes())==rec['sha']
            total+=rec['trials']
        else:
            total+=len(rec['points'])
        if i==0 or (i+1)%16==0 or i+1==len(names):
            print(a.phase,i+1,len(names),total,name,round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=('smoke','data','verify'),required=True)
    for key in ('config','sources','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    p.add_argument('--weights',type=Path)
    p.add_argument('--weight-sha')
    p.add_argument('--lock',required=True)
    run(p.parse_args())
