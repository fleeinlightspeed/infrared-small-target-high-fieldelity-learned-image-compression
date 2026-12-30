"""Match prefixes, sample streams, checksums and budgets for the end-to-end controls."""
from report import ROOT,read,save_csv
from check_orders import load
from check_legacy import hashfile,logs
import sys
def fit(arm):return ROOT/'runs'/arm/'fit'
def check_teacher(a,b):
    x=fit(a); y=fit(b)
    c=read(x/'config.json');e=read(y/'config.json')
    assert all(c[k]==e[k] for k in ('fit','hold','observations_sha256','init_sha256','source'))
    assert c['args']['seed']==e['args']['seed']
    assert all(hashfile(x/f'bc_{n:03d}.pt')==hashfile(y/f'bc_{n:03d}.pt') for n in range(1,19))
    assert all(hashfile(y/r['weights'])==r['sha256'] for r in logs(y) if r.get('weights'))
    assert c['args']['warm']==e['args']['warm']==18 and e['args']['epochs']==14
    print('teacher paired BC',a,b,18,'seed',c['args']['seed'],'total updates',18*37+14*49*2)
def check_chain(bc,t,mid,last,direct):
    check_teacher(bc,t)
    p,g,a=load(mid)
    q,k,b=load(last)
    r,u,c=load(direct)
    source=read(fit(t)/'config.json')
    assert p['teacher']==hashfile(fit(t)/'grpo_014.pt')
    assert q['initial']==hashfile(fit(mid)/'final.pt') and p['projected']==83952
    assert all(p['args']['seed']==x['args']['seed'] for x in [q,r,source])
    assert all(x['fit']==p['fit'] and x['hold']==p['hold'] for x in [q,r,source])
    assert q['bank']==r['bank']==p['bank']
    assert q['source']==r['source']==p['source']
    assert g[-1]['updates']==300 and u[-1]['updates']==k[-1]['updates']==1036
    for key in ('reward','batch','lr','weight_decay','passes','group','discount'):
        assert q[key]==r[key]
    assert b==c
    sec=logs(fit(t))[-1]['seconds']+g[-1]['seconds']+k[-1]['seconds']
    print('identical 518-batch schedule',last,direct,'total seconds',round(sec,3),'direct',u[-1]['seconds'])
    return dict(teacher=t,distill=mid,final=last,direct=direct,seed=p['args']['seed'],seconds=sec,short_s=u[-1]['seconds'])
def check_long(arm):
    ref={'M07':'U08','M08':'U18','M09':'U19'}[arm]
    p,l,o=load(ref)
    x=fit(arm)
    m=read(x/'config.json')
    z=logs(x)
    assert z[-1]['updates']==3374 and z[-1]['samples']==45*583+352
    assert p['init_tensor_sha']==m['init_tensor_sha'] and p['bank']==m['bank']
    assert m['args']['seed']==p['args']['seed'] and m['reward']==p['reward']
    assert read(x/'orders.json')[:15]==o
    assert all(row['sha']==z[j]['sha']==hashfile(x/f'epoch_{j:03d}.pt') for j,row in enumerate(l))
    print('step budget',z[-1]['updates'],'elapsed',z[-1]['seconds'],'identical checkpoints to 1036 updates')
def audit():
    from seeds import measure
    groups=[('T01','T02','U05','U15','U08'),('T05','M01','M02','M03','U18'),('T06','M04','M05','M06','U19')]
    rows=[check_chain(*g) for g in groups]
    save_csv(ROOT/'multi_checks.csv',rows)
    keys=[list(t) for t in zip(*groups)]
    for i,j in [(1,0),(2,1),(3,2),(3,4),(3,0)]:measure(keys[i],keys[j])
if __name__=='__main__':
    args=sys.argv[1:]
    if len(args)==2: check_teacher(*args)
    elif len(args)==5: check_chain(*args)
    elif len(args)==1: check_long(*args)
    else: audit()

