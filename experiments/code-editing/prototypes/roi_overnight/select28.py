"""Validate every complete (actor plus STOP) checkpoint on the same 80 images.

No test masks, test scores or test directories are opened by this script.
Best = highest pooled target PSNR gain among epochs 1..30, earliest tie.
Stable = central epoch of the highest mean-gain 5-epoch window, earliest tie.
Last = epoch 30. The next collector always uses Best, even when this dips.
"""
import argparse
from pathlib import Path
import torch
from shared28 import (WORK,BASE,CAP,EPOCHS,POINTS,bind,read,write,save,load,fix_precision,
                      digest,split80,stamp,from_checkpoint)
from protocol28 import ARMS,ARCH,POLICY,round_dir,policy_path
from dev28 import Model,DEVICE,Validator,train_stop,rows_to_stats,now
from prefix28 import CachedEndpoints


def choose(gains):
    assert len(gains)==EPOCHS
    best=max(range(1,EPOCHS+1),key=lambda e:gains[e-1])
    stable=max(range(3,EPOCHS-1),key=lambda e:sum(gains[e-3:e+2]))
    return dict(best=best,stable=stable,last=EPOCHS)


def run(arm,i):
    fix_precision()
    root=round_dir(arm,i)
    status=read(root/'action.done.json')
    for d in ('heads','endpoints','policy','epochs','verify'):
        (root/d).mkdir(exist_ok=True)
    fit,val=split80()
    assert len(fit)==563 and len(val)==80
    assert read(root/'action/config.json')['names']==fit
    start=now()
    bind(root/'criterion.json',dict(fit=fit,val=val,epochs=EPOCHS,checkpoint=list(POINTS),cap=CAP,
         metric='10log10(sum base target SSE/sum sent target SSE)',tie='earliest',
         best='maximum validation metric',last='epoch 30',next='best',
         stable='center of best consecutive five by mean metric',stop='fixed final epoch 60',
         hashes={p:digest(Path(__file__).with_name(p)) for p in
                 ['select28.py','dev28.py','prefix28.py','protocol28.py']}))
    model=Model('L')
    validator=Validator(model)
    trainer=CachedEndpoints(model,fit)
    torch.cuda.reset_peak_memory_stats()
    stats=[]
    for e in range(1,EPOCHS+1):
        tag=f'{root.name}E{e:02d}'
        prefix=f'epoch_{e:03d}'
        af=root/'action'/f'{prefix}.pt'
        ep=root/'endpoints'/f'{prefix}.pt'
        hf=root/'heads'/f'{prefix}.pt'
        pf=policy_path(root,e)
        out=root/'epochs'/f'{prefix}.json'
        assert digest(af)==status['hashes'][e]
        if out.exists():
            ev=read(out)
            for k,f in [('policy_sha',pf),('head_sha',hf),('endpoints_sha',ep),('action_sha',af)]:
                assert digest(f)==ev[k]
            assert rows_to_stats(ev['rows'])==ev['stats']
            trainer.ingest(load(ep))
            stats.append(ev['stats'])
            stamp('VALIDATED_ALREADY',tag,stats[-1]['gain'])
            continue
        t0=now()
        actor=from_checkpoint(af,DEVICE)
        r=trainer.collect(actor)
        save(ep,r)
        policy,hist=train_stop(actor,r)
        assert len(hist['heads'])==61 and len(hist['loss'])==60
        save(hf,hist)
        save(pf,dict(arch=POLICY,epoch=e,weights=policy.state_dict(),stop_epoch=60,
                     seed=hist['seed'],action_sha=digest(af)))
        policy=from_checkpoint(pf,DEVICE)
        val_result=validator.evaluate(policy,tag=tag)
        assert [r['name'] for r in val_result['rows']]==val
        peak=round(torch.cuda.max_memory_allocated()/2**20)
        extra=dict(action_sha=digest(af),policy_sha=digest(pf),head_sha=digest(hf),
                   endpoints_sha=digest(ep),epoch=e,head_loss=hist['loss'][-1],
                   stop_target_mean=float(r['target'].float().mean()),
                   base_edits_mean=float(r['length'].float().mean()),
                   cache=r['cache'],peak_mib=peak,all_seconds=round(now()-t0,3))
        write(out,dict(val_result,**extra))
        rec=val_result['stats']
        stats.append(rec)
        stamp('VAL',tag,'gain %.6f'%rec['gain'],'before %.6f'%rec['trial_gain'],
              'B',rec['delta_bytes'],'revert',rec['fallback'],'edits %.2f'%rec['mean_edits'],
              'new',r['cache']['new'],'s',extra['all_seconds'],'peak',peak)
    selected=choose([s['gain'] for s in stats])
    for e in sorted(set(selected.values())):
        tag=f'{root.name}E{e:02d}'
        previous=read(root/'epochs'/f'epoch_{e:03d}.json')
        policy=from_checkpoint(policy_path(root,e),DEVICE)
        confirm=validator.evaluate(policy,check=True,out=root/'verify'/tag,tag=tag)
        assert previous['rows']==confirm['rows'] and previous['stats']==confirm['stats']
        write(root/'verify'/f'{tag}.json',confirm)
        stamp('ROUNDTRIP',tag,len(confirm['rows']))
    shas={k+'_sha':digest(policy_path(root,e)) for k,e in selected.items()}
    lock=dict(arm=arm,round=i,**selected,**shas,stats=stats,criterion=digest(root/'criterion.json'),
              action_done=digest(root/'action.done.json'))
    bind(root/'selection.json',lock)
    stamp('LOCKED',root.name,selected,'gains',{k:stats[e-1]['gain'] for k,e in selected.items()},
          'seconds',now()-start)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=list(ARMS))
    p.add_argument('round',type=int)
    a=p.parse_args()
    run(a.arm,a.round)
