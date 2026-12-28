"""After both selections, isolate changes in the two parts of the policy.

No additional training and no test access. The two mixed policies are
diagnostics only. The extra head uses features computed by the actor, so
a frozen head does not imply a fixed stopping time.
"""
from pathlib import Path
import argparse
import torch
from shared28 import WORK,read,write,digest,fix_precision,from_checkpoint,stamp,load
from measure_fraction import values,write_csv,gain
from compare28 import columns

COMBOS=('seed','base_changed','head_changed','updated')


def sources(root,trial=None):
    dest=root/'grpo'
    s=read(root/'rl_seed.json')['seed']
    lock=read(dest/'selection.json')
    if trial is None:
        ref=lock['best']
        filename='modules.json'
    else:
        choices=[row for row in lock['candidates'] if row['trial']==trial]
        ref=max(choices,key=lambda r:r['gain'])
        filename='modules_'+trial+'.json'
    old=root/s['group']
    new=dest/ref['trial']
    c=read(new/'config.json')
    # Comparisons are always to the DAgger seed. Secondary trials may derive
    # their starting point from a different block trained on that same seed.
    paths=(old/'policy'/f"epoch_{s['epoch']:03d}.pt",new/f"block_{ref['block']:04d}.pt")
    logs=(old/'epochs'/f"epoch_{s['epoch']:03d}.json",new/f"validation_{ref['block']:04d}.json")
    assert digest(paths[0])==s['sha']==lock['seed']
    assert digest(paths[1])==ref['sha']
    assert digest(logs[1])==ref['measure']
    assert not c['test_access']
    meta=dict(seed=s,trained=ref,source=c['start'],tune=c['options']['tune'],
              provenance=digest(dest/'selection.json'),script=digest(__file__))
    return paths,logs,meta,dest/filename


def same_module(weights,name):
    x,y=weights
    assert x.keys()==y.keys()
    keys=[k for k in x if k.startswith(name+'.')]
    assert keys
    return all(torch.equal(x[k],y[k]) for k in keys)


def run(trial=None):
    from dev28 import DEVICE,Model,Validator
    fix_precision()
    paths,logs,meta,target=sources(WORK,trial)
    assert not target.exists()
    weights=[load(p)['weights'] for p in paths]
    meta.update(base_equal=same_module(weights,'base'),head_equal=same_module(weights,'head'))
    old,new=map(read,logs)
    val=Validator(Model('L'))
    mixed={}
    for key in COMBOS[1:3]:
        a,b=(1,0) if key=='base_changed' else (0,1)
        student=from_checkpoint(paths[a],DEVICE)
        student.head.load_state_dict(from_checkpoint(paths[b],DEVICE).head.state_dict())
        for k,v in student.state_dict().items():
            assert torch.equal(v.cpu(),weights[b if k.startswith('head.') else a][k])
        report=val.evaluate(student,check=True,tag=key)
        mixed[key]=report
        stamp('MIXED_MODULE',key,'gain',report['stats']['gain'],'edits',report['stats']['mean_edits'])
    write(target,dict(meta=meta,mixed=mixed))
    stamp('MIXED_DONE',target,digest(target))


def summarize(root,out,trial=None):
    from audit28 import verify_validation
    paths,logs,meta,target=sources(root,trial)
    data=read(target)
    weights=[load(p)['weights'] for p in paths]
    meta.update(base_equal=same_module(weights,'base'),head_equal=same_module(weights,'head'))
    assert meta==data['meta']
    baseline=read(root/'val_P.json')['rows']
    old,new=map(read,logs)
    groups={'seed':old,**data['mixed'],'updated':new}
    assert set(groups)==set(COMBOS)
    assert all(groups[k]['roundtrip'] for k in COMBOS[1:3])
    if meta['base_equal']:
        assert [r['sha'] for r in old['rows']]==[r['sha'] for r in groups['base_changed']['rows']]
        assert [r['sha'] for r in new['rows']]==[r['sha'] for r in groups['head_changed']['rows']]
    if meta['head_equal']:
        assert [r['sha'] for r in old['rows']]==[r['sha'] for r in groups['head_changed']['rows']]
        assert [r['sha'] for r in new['rows']]==[r['sha'] for r in groups['base_changed']['rows']]
    tab=[]
    for k in COMBOS:
        doc=groups[k]
        rows=doc['rows']
        g=verify_validation(rows,baseline)
        assert abs(g-doc['stats']['gain'])<1.e-8
        # Changing only the head cannot change a prefix up to a common length.
        r0=old if k in ('seed','head_changed') else new
        for a,b in zip(rows,r0['rows']):
            j=min(a['attempted'],b['attempted'])
            assert a['action_list'][:j]==b['action_list'][:j]
        shifted=sum(a['attempted']!=b['attempted'] for a,b in zip(rows,old['rows']))
        tab.append(dict(combination=k,trial=meta['trained']['trial'],block=meta['trained']['block'],
                        base_equal=meta['base_equal'],head_equal=meta['head_equal'],
                        gain_db=g,changed_lengths=shifted,attempts=values(rows,'attempted').mean(),
                        applied=values(rows,'edits').mean(),fallback=doc['stats']['fallback'],
                        delta_bytes=doc['stats']['delta_bytes'],
                        **columns('vs_seed_db',values(old['rows'],'sse'),values(rows,'sse'))))
    write_csv(out/(target.stem+'.csv'),tab)
    return tab


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trial')
    p.add_argument('--summary',type=Path,nargs=2)
    a=p.parse_args()
    if a.summary:
        print(summarize(*a.summary,trial=a.trial))
    else:
        run(a.trial)
