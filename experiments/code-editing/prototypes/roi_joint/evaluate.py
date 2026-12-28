"""Real FTIC-L files from free rollouts. Reconstruct only after file selection."""
import argparse
import json
import math
from pathlib import Path
import zipfile
import torch
from joint import from_checkpoint, V1
from labels import digest, groups
from eval_frames import choices
from base import DEVICE, HERE, Images, Model, now, sha
from pack import Coder
from policy_data import partitions, train_images, train_labels, label
from policy_metrics import aggregate, check_frame, score


def summarize(rows):
    base={r['name']:r for r in rows if r['method']=='L'}
    result={}
    for method in dict.fromkeys(r['method'] for r in rows):
        sample=[r for r in rows if r['method']==method]
        assert len(sample)==len(base)
        assert all(r['size']<=base[r['name']]['size'] for r in sample)
        item=aggregate(sample)
        if method!='L':
            item.update(gain=item['target']-result['L']['target'],
                        bg_delta=item['bg']-result['L']['bg'],
                        delta_bytes=item['bytes']-result['L']['bytes'],
                        fallback=sum(r['reason']=='bytes' for r in sample),
                        no_move=sum(r['attempted']==0 for r in sample),
                        trial_gain=10*math.log10(sum(r['sse'] for r in base.values())/
                                                sum(r['trial_sse'] for r in sample)),
                        attempted=sum(r['attempted'] for r in sample)/len(base),
                        changed=sum(r['edits']>0 for r in sample),
                        better=sum(r['sse']<base[r['name']]['sse'] for r in sample),
                        worse=sum(r['sse']>base[r['name']]['sse'] for r in sample),
                        policy_ms=sum(r['rollout'] for r in sample)*1000/len(base))
            print(method,'dB %.4f trial %.4f bytes %d fallback %d improved %d worse %d'%(
                item['gain'],item['trial_gain'],item['delta_bytes'],item['fallback'],
                item['better'],item['worse']),flush=True)
        result[method]=item
    return result


def forbid_reconstruction(*args):
    raise RuntimeError('Image synthesis called during joint policy inference')


@torch.no_grad()
def run(a):
    test=a.group=='test'
    names=partitions()['test'] if test else groups()[a.group]
    if test:
        assert len(names)==664 and not a.limit
    if a.limit:
        names=names[:a.limit]
    assert a.steps and all(1<=s<=32 for s in a.steps)
    variants={}
    hashes={}
    for item in a.weights:
        tag,path=item.split('=',1)
        assert tag.isalnum() and tag not in hashes
        policy=from_checkpoint(path,DEVICE)
        hashes[tag]=digest(path)
        for k in a.steps:
            variants[f'{tag}_{k}']=(policy,k)
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    files=out/'frames'
    files.mkdir(exist_ok=True)
    spec=dict(weights=hashes,variants=list(variants),names=names,group=a.group,
              policy_sha=digest(Path(__file__).with_name('joint.py')),
              encoder_sha=digest(V1/'eval_frames.py'),eval_sha=digest(__file__))
    cfg=out/'config.json'
    if cfg.exists():
        assert json.loads(cfg.read_text())==spec
    else:
        cfg.write_text(json.dumps(spec,indent=2))
    model=Model('L')
    coder=Coder(model)
    db=Images() if test else train_images()
    masks=zipfile.ZipFile(HERE/'inputs/gt.zip') if test else train_labels(a.masks)
    rows=[]
    start=now()
    for j,name in enumerate(names):
        stem=Path(name).stem
        path=files/(stem+'.json')
        if path.exists():
            batch=json.loads(path.read_text())
            assert [r['method'] for r in batch]==['L',*variants]
            for r in batch:
                assert r['name']==name and digest(files/(stem+'_'+r['method']+'.flx'))==r['sha']
        else:
            x,core,box=db.read([name])
            hook=model.net.g_s.register_forward_pre_hook(forbid_reconstruction)
            try:
                chosen,z=choices(model,coder,x,core,box,variants)
            finally:
                hook.remove()
            # All packets have been fixed. Only now open the ground-truth mask.
            gt=label(masks,name)
            q0=chosen['L'][1]
            batch=[]
            decoded={}
            def offline(packet,q):
                key=sha(packet)
                if key not in decoded:
                    rec=check_frame(coder,packet,q,z)
                    decoded[key]=(q,score(name,'',x,core,gt,packet,rec,int(q.ne(q0).sum())))
                prior,row=decoded[key]
                assert q.equal(prior)
                return row
            for tag,(packet,q,details) in chosen.items():
                row=dict(offline(packet,q),method=tag,**details)
                if tag!='L':
                    trial_q=q0.clone().contiguous()
                    for ix,delta in row['action_list']:
                        assert abs(delta)==1 and 0<=ix<trial_q.numel()
                        trial_q.view(-1)[ix]+=delta
                    if row['reason']=='bytes':
                        assert q.equal(q0)
                        trial=coder.encode(trial_q,z)
                        assert len(trial)>len(packet)
                    else:
                        assert q.equal(trial_q)
                        trial=packet
                    assert sha(trial)==row['trial_sha'] and len(trial)==row['trial_bytes']
                    before=offline(trial,trial_q)
                    row.update(trial_sse=before['sse'],trial_bg=before['bg'])
                (files/(stem+'_'+tag+'.flx')).write_bytes(packet)
                batch.append(row)
            path.with_suffix('.part').write_text(json.dumps(batch,allow_nan=False))
            path.with_suffix('.part').replace(path)
        rows.extend(batch)
        if j==0 or (j+1)%8==0 or j+1==len(names):
            print(j+1,len(names),name,round(now()-start,2),flush=True)
    summary=summarize(rows)
    (out/'rows.json').write_text(json.dumps(rows,allow_nan=False))
    (out/'summary.json').write_text(json.dumps(summary,allow_nan=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',nargs='+',required=True)
    p.add_argument('--group',choices=['val','hold'],required=True)
    p.add_argument('--steps',type=int,nargs='+',default=[1,4,8,16,32])
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--masks',type=Path,default=Path('overnight-1227/masks'))
    run(p.parse_args())
