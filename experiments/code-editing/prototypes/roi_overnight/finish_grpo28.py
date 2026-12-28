"""Lock a trained GRPO checkpoint by validation, then run one blind-to-selection test."""
import argparse
from pathlib import Path
from shared28 import (BASE,WORK,P_SHA,CAP,bind,read,write,stamp,digest,fix_precision,from_checkpoint)
from dev28 import Validator,Model,DEVICE
from lock28 import seed_path
from train_grpo28 import paths,get_start


def pick(root):
    candidates=[]
    for config in sorted(root.glob('*/config.json')):
        run=config.parent
        cfg=read(config)
        assert cfg['options']['cap']==CAP and cfg['kl_penalty']==0
        assert cfg['source_sha']==digest(get_start(cfg['start']))
        assert cfg['seed_lock']==digest(WORK/'rl_seed.json')
        files=sorted(run.glob('validation_*.json'))
        for k,f in enumerate(files,1):
            v=read(f)
            pf,trace,fp=paths(run,k)
            assert v['block']==k and f==fp and v['train']['updates']>0
            assert digest(pf)==v['sha'] and digest(trace)==v['trace_sha']
            assert v['stats']['images']==80 and v['cap']==CAP
            candidates.append(dict(trial=run.name,block=k,epoch=v['epoch'],sha=v['sha'],
                                   gain=v['stats']['gain'],measure=digest(f)))
    assert candidates
    best=max(candidates,key=lambda r:r['gain'])
    end=[r for r in candidates if r['trial']==best['trial']][-1]
    return dict(candidates=candidates,seed=digest(seed_path()),best=best,last=end,
                criterion='highest sent-packet validation gain among updated policies, never test',
                tie='trial lexicographic then earliest block',parent=digest(WORK/'rl_seed.json'))


def models(root,lock):
    def checkpoint(x):
        p=paths(root/x['trial'],x['block'])[0]
        assert digest(p)==x['sha']
        return p
    weights={'Imit':seed_path(),'Grpo':checkpoint(lock['best'])}
    if lock['last']['sha']!=lock['best']['sha']:
        weights['End']=checkpoint(lock['last'])
    return weights


def freeze():
    root=WORK/'grpo'
    result=pick(root)
    val=Validator(Model('L'))
    for name,p in models(root,result).items():
        if name=='Imit':
            continue
        x=result['best' if name=='Grpo' else 'last']
        old=read(paths(root/x['trial'],x['block'])[2])
        rerun=val.evaluate(from_checkpoint(p,DEVICE),check=True,out=root/'verify'/name,tag=old['tag'])
        assert old['rows']==rerun['rows'] and old['stats']==rerun['stats']
        write(root/'verify'/(name+'.json'),rerun)
    bind(root/'selection.json',result)
    stamp('GRPO_LOCKED',result['best'],result['last'])


def test(steps):
    from test28 import test_locked
    root=WORK/'grpo'
    lock=read(root/'selection.json')
    assert lock==pick(root)
    test_locked(root,models(root,lock),root/'selection.json',steps)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('freeze','test'))
    p.add_argument('--steps',nargs='+',type=int,default=[32])
    a=p.parse_args()
    fix_precision()
    if a.stage=='freeze':
        freeze()
    else:
        test(a.steps)
