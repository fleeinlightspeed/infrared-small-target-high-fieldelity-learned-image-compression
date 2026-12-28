"""Freeze the RL seed using validation-only evidence and test-completion markers."""
import argparse
from pathlib import Path
from shared28 import WORK,BASE,P_SHA,EPOCHS,digest,read,bind,stamp
from protocol28 import ARMS,policy_path


def lock_seed(groups):
    assert len(set(groups))==len(groups)
    assert {g[0] for g in groups}>=set(ARMS)
    candidates=[]
    for tag in groups:
        root=WORK/tag
        assert tag.isalnum() and (root/'test.done.json').is_file()
        lock=read(root/'selection.json')
        assert read(root/'test.done.json')['decision']==digest(root/'selection.json')
        e=lock['best']
        assert len(lock['stats'])==EPOCHS
        assert e==1+max(range(EPOCHS),key=lambda j:lock['stats'][j]['gain'])
        f=policy_path(root,e)
        assert digest(f)==lock['best_sha'] and lock['stats'][e-1]['images']==80
        candidates.append(dict(group=tag,epoch=e,score=lock['stats'][e-1]['gain'],
                               sha=lock['best_sha'],proof=digest(root/'selection.json')))
    best=max(candidates,key=lambda x:x['score'])
    bind(WORK/'rl_seed.json',dict(choices=candidates,seed=best,metric='pooled validation gain, cap 32',
                                  actual_files=True,images=80))
    stamp('RL_SEED_LOCKED',best)


def seed_path():
    selected=read(WORK/'rl_seed.json')['seed']
    f=policy_path(WORK/selected['group'],selected['epoch'])
    assert digest(f)==selected['sha']
    return f


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('groups',nargs='+')
    lock_seed(p.parse_args().groups)
