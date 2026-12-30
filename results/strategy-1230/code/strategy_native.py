"""Native 512 adapters for the same zero-synthesis R4 policy and the wider actors."""
from pathlib import Path
import torch
from action_bank import regions,apply_moves
from base import now
from dynamic_cache import finish
from dynamic_codec import make_scene
from dynamic_geometry import bit_count,block_header,propose_blocks
from dynamic_spatial import predict
from dynamic_rounds import one_block
from edit_world import observe,weighted
from impulse import pack_support,pad_support
from response_policy import indicators
from reduced_roi import stable_checkpoint,prefix
from template_world import convolutional_gradient
from search import luma

def get_external(split):
    from external_dynamic import external_inputs
    return external_inputs(Path('dynamic-1227/crossprep'),{'ir_test':'IRSTD-1K','si_val':'SIRST'}[split])

def observe_native(net,s,masks,err,full,used,templates):
    side=s.q.size(-1)
    grad=convolutional_gradient(err,masks,templates[0])
    act=propose_blocks(net,s,grad,128,16,used)
    header=block_header(s.q,act['ids'],act['delta'])
    actions={k:v[None] for k,v in act.items()}
    support=pad_support([pack_support(err,masks)])
    table=predict(support,actions,header[None],templates,side,(luma(s.image)+err).clamp(0,255))
    initial=(masks*err[:,None].square()).sum((2,3))
    if full is not None:initial[:,3]=full
    table.update(actions,initial=initial,area=masks.sum((2,3)),base_rate=bit_count(net,s)[:,None])
    return observe(table,torch.arange(len(act['ids']),device=err.device))

@torch.no_grad()
def decide(net,coder,scene,actor,opts,templates,gain,delta):
    """Same branches as reduced_dynamic.correct_reduced with zero, roi_only and stable_ties.
    Native changes concern proposal coordinates and entropy groups, not the schedule."""
    assert (opts.steps,opts.rounds,opts.direct,opts.saving,opts.reserve)==(32,4,128,16,3.)
    assert scene.dy==1 and opts.spatial and opts.mode=='dynamic' and opts.proposal=='raw'
    s=scene.state
    stats=dict(mode='zero',criterion='roi',observation='zero',reconstructions=0,passes=0,decisions=0,
               planned=0,attempted=0,trial_bytes=0,reason='stop',measured_guard=False)
    unchanged=(scene.packet,s.q,stats)
    x=luma(s.image)
    err=gain(scene,templates[0])
    assert err.shape==x.shape
    if not s.core.any():return unchanged
    masks=regions(s)
    anchor=(s.q,scene.corr,err)
    used=torch.zeros_like(s.q,dtype=torch.bool)
    points=[]
    full=None
    for i in range(opts.rounds):
        obs=observe_native(net,s,masks,err,full,used,templates)
        if i==0:base,rate0=obs.distortion.initial[0],obs.base_rate
        trace,_=one_block(obs,actor,'dynamic',8,obs.base_rate-rate0)
        paths=indicators(trace,obs.valid.size(1))[:,0,0]
        planned=int(paths[-1].sum())
        stats['passes']+=1
        stats['decisions']+=len(trace)
        stats['planned']+=planned
        if not planned:break
        length=prefix(trace,base,opts) if i==opts.rounds-1 else planned
        if not length:break
        chosen=paths[length-1]
        q=apply_moves(s.q,dict(ids=obs.ids,delta=obs.delta),chosen[None])
        changed=q.ne(s.q)
        assert not (used&changed).any() and int(changed.sum())==int(chosen.sum())
        assert 0<int(chosen.sum())<=length
        used|=changed
        mu,sd,corr=net.tca(scene.h,q)
        scene.cache.remember(q,mu,sd)
        s=s._replace(q=q,mu=mu,sigma=sd)
        bits=bit_count(net,s)-rate0[0]
        err,var=delta(anchor,scene,x,q,corr,templates)
        predicted=(masks*(err.square()+var)[:,None]).sum((0,2,3))
        full=predicted[3]
        points.append((q,predicted,bits,int(used.sum())))
        stats['joint_calls']=stats.get('joint_calls',0)+1
    if not points:return unchanged
    q,pred,bits,count=stable_checkpoint(points,base,opts.reserve)
    stats.update(attempted=count,rate_estimate=float(bits),predicted_delta=float(weighted(pred)-weighted(base)))
    if not torch.isfinite(pred).all() or weighted(pred)>=weighted(base):
        stats['reason']='predicted_quality'
        return unchanged
    packet=finish(scene,coder,q)
    stats['trial_bytes']=len(packet)
    if len(packet)>len(scene.packet):
        stats['reason']='bytes'
        return unchanged
    stats['reason']='accepted'
    return packet,q,stats

@torch.no_grad()
def encode_external(model,coder,policies,x,core,box,index,jobs,proxies):
    start=now()
    scene=make_scene(model,coder,x,core,box,reuse=True)
    job,=jobs
    assert job['policy']=='R4' and job['observation']=='zero' and job['stable_ties']
    packet,q,stats=decide(model.net,coder,scene,*policies['R4'],proxies[job['predictor']],proxies[job['refiner']])
    stats['seconds']=now()-start
    assert scene.cache.calls==1+int(stats['trial_bytes']>0)
    assert len(packet)<=len(scene.packet)
    return {'L':(scene.packet,scene.state.q,dict(seconds=scene.baseline_time,reconstructions=0,reason='original')),
            job['name']:(packet,q,stats)},scene.r
