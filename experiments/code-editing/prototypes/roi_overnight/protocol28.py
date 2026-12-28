"""DAgger data and validation protocol. Train and test have separate entry points."""
from shared28 import (BASE, WORK, P_SHA, CAP, EPOCHS, ROUNDS, digest, read, split80)

ARMS={'C':'always ignore STOP','N':'respect STOP','M':'ignore STOP for half the trajectories'}
DEMO=10844
EXTRA=DEMO//4
PER_EPOCH=DEMO+EXTRA
QUERY=3603
ARCH=dict(kind='aligned',width=24)
POLICY=dict(kind='prefix',base=ARCH)
assert 5*EXTRA==PER_EPOCH and EPOCHS==30 and CAP==32

def round_dir(arm,i):
    assert arm in ARMS and 1<=i<=ROUNDS
    return WORK/f'{arm}{i:02d}'

def policy_path(root,e):
    return root/'policy'/f'epoch_{e:03d}.pt'

def source(arm,i):
    if i==1:
        f=BASE/'stop/chosen.pt'
        assert digest(f)==P_SHA
        return f
    root=round_dir(arm,i-1)
    lock=read(root/'selection.json')
    f=policy_path(root,lock['best'])
    assert digest(f)==lock['best_sha']
    return f

def assert_manifest(arm,i):
    folder=round_dir(arm,i)/'visits'
    m=read(folder/'manifest.json')
    p=read(folder/'plan.json')
    c=read(folder/'complete.json')
    assert m['student']==p['student']==digest(source(arm,i))
    assert m['names']==split80()[0] and m['groups']==['fit'] and m['caps']==[CAP]
    assert m['seed']==p['seed']==20100+i
    assert c['manifest']==digest(folder/'manifest.json') and c['plan']==digest(folder/'plan.json')
    stats=c['totals']['fit']
    assert stats['states']==stats['selected']==p['selected']==min(QUERY,p['visited'])
    assert stats['visited']==p['visited']==sum(min(len(a)+1,CAP) for a in p['paths'].values())
    assert m.get('arm','C')==arm
    return c
