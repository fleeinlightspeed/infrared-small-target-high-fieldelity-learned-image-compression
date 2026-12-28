"""Free inference with a fixed step cap, followed by offline scoring of actual packets."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

import torch
from labels import digest,groups
from policy import Inputs,ROIPolicy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from base import now,sha,DEVICE,Images,HERE,Model
from policy_data import partitions,train_images,train_labels,label
from policy_metrics import aggregate,score,check_frame
from pack import Coder


@torch.no_grad()
def choices(model,coder,x,c,box,variants):
    """The only branch after policy inference compares two actual packet lengths."""
    begin=now()
    y,z=model.enc(x,box)
    q,r=y.round(),z.round()
    reference=coder.encode(q,r)
    base=now()-begin
    start=now()
    h=r+model.med
    net=model.net
    features=torch.cat((net.h_mean_s(h),net.h_scale_s(h)),dim=1)
    mu,sigma,_=net.tca(features,q)
    inputs=Inputs(x,c,y,q,mu,sigma)
    init=now()-start
    results={'L':(reference,q,dict(seconds=base,reason='baseline',rollout=0.,attempted=0,action_list=[]))}
    for key,model_step in variants.items():
        student,steps=model_step
        t=now()
        current,moves=student.rollout(inputs,steps)
        infer=now()-t
        attempts=int((current!=q).sum())
        trial=coder.encode(current,r) if attempts else reference
        reason='stop' if not attempts else 'bytes' if len(trial)>len(reference) else 'accepted'
        frame,actual=(reference,q) if reason=='bytes' else (trial,current)
        elapsed=now()-t
        assert len(frame)<=len(reference) and attempts<=steps
        seq=[[int(m.index[0]),int(m.delta[0])] for m in moves if int(m.index[0])>=0]
        assert len(seq)==attempts and len(set(i for i,d in seq))==len(seq)
        result=dict(seconds=base+init+elapsed,rollout=infer,attempted=attempts,reason=reason,
                    trial_bytes=len(trial),trial_sha=sha(trial),action_list=seq)
        results[key]=(frame,actual,result)
    return results,r


@torch.no_grad()
def run(a):
    parts=partitions()
    test=a.group=='test'
    names=parts['test'] if test else groups()[a.group]
    assert not test or len(names)==664
    db=Images() if test else train_images()
    masks=zipfile.ZipFile(HERE/'inputs/gt.zip') if test else train_labels(a.masks)
    assert a.steps and all(1<=i<=32 for i in a.steps)
    variants={}
    model_info={}
    for entry in a.weights:
        tag,file=entry.split('=',1)
        assert tag.isalnum() and tag not in model_info
        net=ROIPolicy().to(DEVICE).eval()
        net.load_state_dict(torch.load(file,weights_only=True,map_location=DEVICE))
        net.requires_grad_(False)
        model_info[tag]=dict(sha=digest(file),path=str(file))
        for n in a.steps:
            variants[tag+'_'+str(n)]=(net,n)
            if a.local_only:
                local=ROIPolicy(allow_outside=False).to(DEVICE).eval()
                local.load_state_dict(net.state_dict())
                variants[tag+'Local_'+str(n)]=(local.requires_grad_(False),n)
    out=a.out
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(group=a.group,names=names,weights=model_info,variants=list(variants),
              teacher_free=True,script_sha=digest(__file__),policy_sha=digest(Path(__file__).with_name('policy.py')))
    cfg=out/'config.json'
    if cfg.exists():
        assert json.loads(cfg.read_text())==meta
    else:
        cfg.write_text(json.dumps(meta,indent=2))
    root=out/'frames'
    root.mkdir(exist_ok=True)
    model=Model('L')
    coder=Coder(model)
    start=now()
    rows=[]
    for j,n in enumerate(names):
        p=root/Path(n).stem
        saved=p.with_suffix('.json')
        if saved.exists():
            batch=json.loads(saved.read_text())
            assert [r['method'] for r in batch]==['L',*variants]
            for r in batch:
                assert r['name']==n and digest(root/(p.name+'_'+r['method']+'.flx'))==r['sha']
        else:
            x,c,b=db.read([n])
            done,r=choices(model,coder,x,c,b,variants)
            # Never access a reference annotation or reconstruction until all
            # actions and all transmitted packets for this image are frozen.
            gt=label(masks,n)
            batch=[]
            recon={}
            for key,(frame,q,details) in done.items():
                token=sha(frame)
                if token not in recon:
                    recon[token]=(check_frame(coder,frame,q,r),q)
                rec,prior=recon[token]
                assert prior.equal(q)
                result=score(n,key,x,c,gt,frame,rec,int((q!=done['L'][1]).sum()))
                result.update(details)
                batch.append(result)
                (root/(p.name+'_'+key+'.flx')).write_bytes(frame)
            saved.with_suffix('.tmp').write_text(json.dumps(batch,allow_nan=False))
            saved.with_suffix('.tmp').replace(saved)
        rows.extend(batch)
        if (j+1)%16==0 or j in (0,len(names)-1):
            print(j+1,len(names),n,round(now()-start,1),flush=True)
    summary={}
    baseline={r['name']:r for r in rows if r['method']=='L'}
    for key in ['L',*variants]:
        selected=[r for r in rows if r['method']==key]
        stats=aggregate(selected)
        stats.update(attempted=sum(r['attempted'] for r in selected)/len(names),
                     fallback=sum(r['reason']=='bytes' for r in selected),
                     changed=sum(r['edits']>0 for r in selected),
                     better=sum(r['sse']<baseline[r['name']]['sse'] for r in selected),
                     worse=sum(r['sse']>baseline[r['name']]['sse'] for r in selected),
                     oversize=sum(r['size']>baseline[r['name']]['size'] for r in selected),
                     mean_ms=1000*sum(r['seconds'] for r in selected)/len(names),
                     decision_ms=1000*sum(r['rollout'] for r in selected)/len(names))
        if key!='L':
            stats.update(gain=stats['target']-summary['L']['target'],
                         bg_delta=stats['bg']-summary['L']['bg'],
                         bytes_delta=stats['bytes']-summary['L']['bytes'])
        assert not stats['oversize']
        summary[key]=stats
        print(key,json.dumps(stats,allow_nan=False),flush=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/'rows.json').write_text(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--group',choices=['val','hold','test'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    p.add_argument('--weights',nargs='+',required=True,help='name=path.pt')
    p.add_argument('--steps',nargs='+',type=int,default=[1,4,8,16,32])
    p.add_argument('--local-only',action='store_true',help='add local-only ablations')
    run(p.parse_args())
