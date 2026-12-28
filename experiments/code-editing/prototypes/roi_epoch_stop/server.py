"""Fit only the 273-parameter stopping head. Use the original FTIC-L evaluation harness."""
from argparse import ArgumentParser
from pathlib import Path
import torch
from design import S,WORK,read,digest,bind,TIMES,EXTRA,ACTORS,PRIMARY,EXPROOT,name,spec
from shared28 import fix_precision,stamp,write,load,save,from_checkpoint
from dev28 import train_stop,Validator,Model,DEVICE
from test28 import test_locked

def match(a,b):
    assert set(a)==set(b)
    for k in a: assert torch.equal(a[k],b[k]),k

def fit(row,folder):
    tag,rule,epoch=row
    src=WORK/tag
    stem=f'epoch_{epoch:03d}'
    proof=read(src/'epochs'/f'{stem}.json')
    for d,k in [('policy','policy'),('action','action'),('heads','head'),('endpoints','endpoints')]:
        assert digest(src/d/f'{stem}.pt')==proof[k+'_sha']
    orig=src/'policy'/f'{stem}.pt'
    actor=from_checkpoint(src/'action'/f'{stem}.pt',DEVICE)
    base=load(orig)
    assert base['stop_epoch']==60
    original=load(src/'heads'/f'{stem}.pt')
    observed=load(src/'endpoints'/f'{stem}.pt')
    assert len(observed['names'])==563
    out=folder/'checkpoints'
    out.mkdir(exist_ok=True,parents=True)
    files={e:orig if e==60 else out/f'S{e}.pt' for e in TIMES}
    if (folder/'head.json').exists():
        locked=read(folder/'head.json')
        assert all(digest(f)==locked['sha'][str(e)] for e,f in files.items())
        assert digest(folder/'head.pt')==locked['head_sha']
        return files
    policy,history=train_stop(actor,observed,epochs=240,seed=1729)
    assert len(history['heads'])==241 and len(history['loss'])==240
    for e in range(61):
        match(history['heads'][e],original['heads'][e])
    assert history['loss'][:60]==original['loss']
    match(policy.base.state_dict(),actor.cpu().state_dict())
    assert sum(p.numel() for p in policy.head.parameters())==273
    for e,f in files.items():
        policy.head.load_state_dict(history['heads'][e])
        if e==60:
            match(policy.state_dict(),base['weights'])
        else:
            save(f,dict(base,weights=policy.state_dict(),stop_epoch=e))
        test=load(f)
        assert test['stop_epoch']==e
        match({k:v for k,v in test['weights'].items() if k.startswith('base.')},
              {k:v for k,v in base['weights'].items() if k.startswith('base.')})
    save(folder/'head.pt',{e:history['heads'][e] for e in TIMES})
    bind(folder/'head.json',dict(tag=tag,epoch=epoch,rule=rule,matched=61,seed=1729,
         action_sha=proof['action_sha'],endpoint_sha=proof['endpoints_sha'],loss=history['loss'],
         sha={str(e):digest(f) for e,f in files.items()},head_sha=digest(folder/'head.pt')))
    stamp('MATCHED_FIRST_60',name(row),[round(history['loss'][e-1],6) for e in TIMES])
    return files

def run(mode):
    if not __debug__: raise RuntimeError('Assertions required')
    fix_precision()
    manifest=spec(WORK)
    assert manifest==read(EXPROOT/'plan.json')
    assert digest(Path(__file__))==read(EXPROOT/'source.json')['server.py']
    if mode=='test':
        d=EXPROOT/'primary'
        files=fit(PRIMARY,d)
        bind(d/'selection.json',dict(plan=digest(EXPROOT/'plan.json'),report=digest(d/'head.json'),
             policies={str(e):digest(f) for e,f in files.items()},name=name(PRIMARY)))
        test_locked(d,{'S'+str(e):f for e,f in files.items()},d/'selection.json')
        pred=read(d/'test/rows.json')
        past=read(WORK/'N02/test/rows.json')
        s60=[r for r in pred if r['method']=='S60_32']
        previous=[r for r in past if r['method']=='Best_32']
        assert len(s60)==len(previous)==664
        for a,b in zip(s60,previous):
            for k in ('name','sha','size','sse','bg','action_list','trial_bytes','trial_sse','trial_sha'):
                assert a[k]==b[k],(a['name'],k)
        stamp('HISTORICAL_TEST_REPRODUCED',len(s60))
    else:
        validator=Validator(Model('L'))
        # Alternate groups, keeping the peak and last pair together.
        chosen=[r for i,r in enumerate(ACTORS) if (i//2)%2==int(mode[-1])]
        for row in chosen:
            d=EXPROOT/'validation'/name(row)
            files=fit(row,d)
            for e in EXTRA:
                doc=d/f'S{e}.json'
                if doc.exists():
                    assert read(doc)['sha']==digest(files[e])
                    continue
                pol=from_checkpoint(files[e],DEVICE)
                results=validator.evaluate(pol,cap=32,check=True,out=d/f'S{e}',tag=name(row)+'S'+str(e))
                assert len(results['rows'])==80 and results['roundtrip']
                write(doc,dict(results,sha=digest(files[e])))
                s=results['stats']
                stamp('STOP_VAL',name(row),e,round(s['gain'],6),s['fallback'],round(s['mean_attempted'],3))
            bind(d/'done.json',{str(e):digest(d/f'S{e}.json') for e in EXTRA})
    stamp('FINISHED',mode)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=['test','val0','val1'])
    run(p.parse_args().mode)
