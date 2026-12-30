"""Paired deployment check with original R4 logic. GT and diagnostics follow encoding."""
import argparse
from copy import copy
import json
from pathlib import Path
import zipfile

import torch

from action_bank import regions
from base import DEVICE, HERE, Images, Model, now, sha
from block_data import split
from dynamic_codec import load_manifest, make_scene
from dynamic_graph import GraphActor
from dynamic_policy import load_actor
from edit_world import weighted
from pack import Coder
from policy_data import label, train_images, train_labels
from policy_metrics import aggregate, check_frame, score
from reduced_delta import load_delta
from reduced_proxy import load_proxy
from reduced_roi import encode_roi
from search import luma


class RecordActor(GraphActor):
    def __init__(self,actor):
        super().__init__(actor)
        self.blocks=[]

    def block(self,obs,period,offset):
        trace=super().block(obs,period,offset)
        self.blocks.append((obs.ids,obs.delta,trace))
        return trace


class Changes:
    def __init__(self,model):
        self.delta=model
        self.points=[]

    def __call__(self,anchor,scene,x,q,corr,templates):
        error,var=self.delta(anchor,scene,x,q,corr,templates)
        self.points.append((anchor[2],q,corr,error,var))
        return error,var


def load_checked(job,key,loader,cache):
    path=Path(job[key])
    h=job['sha256' if key=='predictor' else key+'_sha256']
    if sha(path.read_bytes())!=h:
        raise ValueError('Mismatched '+key)
    if h not in cache:
        cache[h]=loader(path,DEVICE)
    return cache[h]


def initialize(config,jobs):
    _,opts,templates=load_manifest(config,Path.cwd(),'R4')['R4']
    cache={}
    policies={}
    for job in jobs:
        assert job['policy']=='R4' and job['mode']=='roi' and job['observation'] in ('zero','initial')
        one=job['observation']=='initial'
        assert one==('predictor' not in job) and not job.get('refresh')
        actor=load_checked(job,'actor',load_actor,cache)
        proxy=None if one else load_checked(job,'predictor',load_proxy,cache)
        change=load_checked(job,'refiner',load_delta,cache)
        policies[job['name']]=(RecordActor(actor),opts,templates,proxy,Changes(change))
    return policies


@torch.no_grad()
def encode(model,coder,inputs,i,jobs,policies):
    """Only predicted masks and input pixels are supplied to this function."""
    calls=[]
    hook=model.net.g_s.register_forward_hook(lambda *_:calls.append(1))
    try:
        t=now()
        scene=make_scene(model,coder,*inputs,reuse=True)
        setup=now()-t
        assert not calls and scene.cache.calls==1
        result={'L':(scene.packet,scene.state.q,dict(reason='original',seconds=setup,
                           passes=0,planned=0,attempted=0,decisions=0,trial_bytes=0,reconstructions=0))}
        offset=i%len(jobs)
        for job in jobs[offset:]+jobs[:offset]:
            name=job['name']
            act,opt,templates,proxy,change=policies[name]
            act.blocks.clear()
            change.points.clear()
            calls.clear()
            cache=copy(scene.cache)
            cache.params=cache.params.copy()
            start=now()
            packet,q,info=encode_roi(model.net,coder,scene._replace(cache=cache),act,opt,templates,
                                     job=job,predictor=proxy,refiner=change)
            info['seconds']=setup+now()-start
            expected=int(job['observation']=='initial' and bool(scene.state.core.any()))
            assert len(calls)==info['reconstructions']==expected
            assert len(act.blocks)==info['passes']<=4 and len(change.points)<=len(act.blocks)
            assert packet[:4]==b'FLX1' and len(packet)<=len(scene.packet) and cache.calls<=2
            assert cache.calls==1+int(info['trial_bytes']>0)
            assert (q-scene.state.q).abs().max()<=1 and q.ne(scene.state.q).sum()<=32
            result[name]=packet,q,info
    finally:
        hook.remove()
    return scene,result


def values(error,gt,masks):
    sq=error.double().square()
    return float((sq*gt[:,0]).sum()),float(weighted((masks*sq[:,None]).sum((0,2,3))))


def inspect(net,scene,act,change,gt,Lrec,masks):
    """After all decisions, measure actual distortion and drift at every reached endpoint."""
    starting=scene.state.q
    x=luma(scene.state.image)
    original=luma(Lrec)-x
    previous=list(values(original,gt,masks))
    points=change.points
    initial=points[0][0] if points else None
    result=[]
    count=0
    ids_used=set()
    for k,(ids,delta,history) in enumerate(act.blocks):
        steps=[int(h.choice.item()) for h in history]
        actions=[t-1 for t in steps if t]
        assert not any(t==0 for t in steps[:-1])
        visit=dict(block=k+1,decisions=len(steps),edits=len(actions),stop=steps[-1]==0,
                   start_target=previous[0],start_roi=previous[1],
                   actions=[[int(ids[0,j]),int(delta[0,j])] for j in actions])
        for symbol,sign in visit['actions']:
            assert sign in (-1,1) and symbol not in ids_used
            ids_used.add(symbol)
        if k<len(points):
            anchor,q,corr,pred,var=points[k]
            assert anchor is initial
            actual=luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))-x
            end_target,end_roi=values(actual,gt,masks)
            change_err=(actual-original)-(pred-initial)
            pSSE=weighted((masks*(pred.square()+var)[:,None]).sum((0,2,3)))
            total_err=values(pred-actual,gt,masks)
            diff_err=values(change_err,gt,masks)
            pre=values(initial-original,gt,masks)
            current=int(q.ne(starting).sum())
            assert count<current<=len(ids_used)
            visit.update(kept_at_endpoint=current,end_target=end_target,end_roi=end_roi,
                predicted_roi=float(pSSE),initial_error_roi=pre[1],initial_error_gt=pre[0],
                drift_roi=total_err[1],drift_gt=total_err[0],
                change_error_roi=diff_err[1],change_error_gt=diff_err[0],
                cumulative_edits=sorted([[int(t),int((q-starting).flatten()[t])] for t in
                                      q.ne(starting).flatten().nonzero().flatten().tolist()]))
            previous=[end_target,end_roi]
            count=current
        else:
            assert k==len(act.blocks)-1
        result.append(visit)
    return result


def summarize(rows,jobs):
    scores={}
    for j in ['L']+[t['name'] for t in jobs]:
        subset=[r for r in rows if r['method']==j]
        metrics=aggregate(subset)
        scores[j]=metrics
        metrics.update(gain=metrics['target']-scores['L']['target'],
                       small_gain=metrics['small']-scores['L']['small'],
                       mean_ms=1000*sum(r['seconds'] for r in subset)/len(subset),
                       byte_fallbacks=sum(r['reason']=='bytes' for r in subset),
                       calls=sum(r['reconstructions'] for r in subset))
        print(j,'gain',round(metrics['gain'],6),'small',round(metrics['small_gain'],5),
              'calls',metrics['calls'],'bytes',metrics['bytes'],'ms',round(metrics['mean_ms'],2),flush=True)
    return scores


@torch.no_grad()
def run(a):
    jobs=json.loads(a.suite.read_text())
    keys=['L']+[j['name'] for j in jobs]
    assert len(keys)==len(set(keys)) and all(k.isalnum() or k.replace('_','').isalnum() for k in keys)
    manifest=sha(a.suite.read_bytes())
    assert a.lock==manifest
    parts=split()
    if a.split=='test':
        assert not a.limit
        names=parts['test']
        db,gtfile=Images(),zipfile.ZipFile(HERE/'inputs/gt.zip')
    else:
        names=parts['hold']+parts['val'] if a.split=='dev' else parts['val']
        db,gtfile=train_images(),train_labels('overnight-1227/masks')
    if a.limit:
        names=names[:a.limit]
    models=initialize(a.config,jobs)
    ftic=Model('L')
    coder=Coder(ftic)
    a.out.mkdir(parents=True,exist_ok=a.resume)
    frames=a.out/'frames'
    frames.mkdir(exist_ok=a.resume)
    source_files=[Path(__file__),*[HERE/'src'/(n+'.py') for n in
       ('block_data','dynamic_codec','dynamic_graph','dynamic_cache','dynamic_rounds',
        'reduced_dynamic','reduced_roi','reduced_gain','reduced_delta','policy_metrics','pack')]]
    meta=dict(split=a.split,names=names,manifest=manifest,jobs=jobs,device=torch.cuda.get_device_name(),
         torch=str(torch.__version__),config=json.loads(a.config.read_text()),
         sources={f.name:sha(f.read_bytes()) for f in source_files})
    cfg=a.out/'config.json'
    if cfg.exists():
        assert json.loads(cfg.read_text())==meta
    else:
        cfg.write_text(json.dumps(meta,indent=2))
    encode(ftic,coder,db.read([names[0]]),0,jobs,models)
    rows=[]
    for i,name in enumerate(names):
        file=frames/f'{i:04d}.json'
        if file.exists():
            group=json.loads(file.read_text())
            assert [r['method'] for r in group]==keys
            for r in group:
                assert r['name']==name and sha((frames/f"{i:04d}_{r['method']}.flx").read_bytes())==r['sha']
            rows.extend(group)
            continue
        scene,outputs=encode(ftic,coder,db.read([name]),i,jobs,models)
        # No GT read until all methods for this image have committed their files.
        gt=label(gtfile,name)
        masks=regions(scene.state)
        decoded={}
        group=[]
        for key in keys:
            packet,q,stats=outputs[key]
            if packet not in decoded:
                decoded[packet]=q,check_frame(coder,packet,q,scene.r)
            saved,image=decoded[packet]
            assert saved.equal(q)
            rec=score(name,key,scene.state.image,scene.state.core,gt,packet,image,
                      int(q.ne(scene.state.q).sum()))
            rec.update(stats)
            rec['roi_sse']=values(luma(image)-luma(scene.state.image),gt,masks)[1]
            if key!='L':
                a1,_,_,_,delta=models[key]
                block=inspect(ftic.net,scene,a1,delta,gt,decoded[scene.packet][1],masks)
                rec['blocks']=block
                assert rec['planned']==sum(v['edits'] for v in block)
                if rec['attempted']:
                    hit,=[v for v in block if v.get('kept_at_endpoint')==rec['attempted']]
                    rec['pre_bytes_sse']=hit['end_target']
                    if rec['reason']=='accepted':
                        assert abs(rec['sse']-hit['end_target'])<max(.003,.0003*rec['sse'])
                else:
                    rec['pre_bytes_sse']=group[0]['sse']
            group.append(rec)
            (frames/f'{i:04d}_{key}.flx').write_bytes(packet)
        tmp=file.with_suffix('.partial')
        tmp.write_text(json.dumps(group,allow_nan=False))
        tmp.replace(file)
        rows.extend(group)
        if i==0 or (i+1)%8==0 or i+1==len(names):
            print(i+1,len(names),name,flush=True)
    (a.out/'rows.json').write_text(json.dumps(rows,separators=(',',':'),allow_nan=False))
    summary=summarize(rows,jobs)
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--lock',required=True)
    p.add_argument('--split',choices=['dev','val','test'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--limit',type=int)
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())
