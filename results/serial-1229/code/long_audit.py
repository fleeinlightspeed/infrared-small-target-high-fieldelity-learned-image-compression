"""Compare same seeds for short, long and four-stage training, holding endpoint fixed."""
import sys,json,hashlib,numpy as np
from report import read,load,aligned,save_csv,ROOT
from seeds import measure
from check_multi import check_long
from check_legacy import hashfile,logs
def main():
    records=[]
    for k,m in zip(('M07','M08','M09'),('U08','U18','U19')):
        check_long(k)
        d=ROOT/'runs'/k/'fit'
        c=read(d/'config.json')
        assert c['teacher'] is None and c['initial'] is None and c['projected']==0
        assert not c['args']['constant'] and c['args']['start']=='scratch'
        logs0=logs(d)
        assert len(logs0)==47
        order=read(d/'orders.json')
        for j,epoch in enumerate(order):
            r=logs0[j]
            assert r['order_sha']==hashlib.sha256(json.dumps(epoch).encode()).hexdigest()
            ids=[i for batch,n,t in epoch for i in batch]
            if 0<j<46: assert sorted(ids)==list(range(583))
            elif j==46: assert len(set(ids))==352
            assert hashfile(d/f'epoch_{j:03d}.pt')==r['sha']
            records.append(dict(arm=k,seed=c['args']['seed'],epoch=j,seconds=r['seconds'],updates=r['updates'],
                                proxy_score=r['score'],sha=r['sha']))
    save_csv(ROOT/'long_checks.csv',records)
    ids=['M07','M08','M09']
    for ref in (['U08','U18','U19'],['U15','M03','M06'],['E00']*3,['T01','T05','T06']):measure(ids,ref)
def direct(arm):
    x=ROOT/'runs'/arm/'fit'
    y=ROOT/'runs/M07/fit'
    now=[json.loads(r) for r in (x/'progress.jsonl').read_text().splitlines()]
    legacy=logs(y)[1:]
    assert len(now)==len(legacy)==46
    assert all(v['sha']==w['sha']==hashfile(x/('epoch_%03d.pt'%v['epoch'])) for v,w in zip(now,legacy))
    assert hashfile(x/'final.pt')==hashfile(y/'final.pt')
    assert now[13]['updates']==1036 and now[-1]['updates']==3374
    assert hashfile(x/'epoch_014.pt')==hashfile(ROOT/'runs/U08/fit/final.pt')
    assert read(x/'config.json')['bank']==hashfile(ROOT/'runs/K01/hashes.json')
    assert read(ROOT/'runs/K01/audit.json')['same_content']==1166
    for a,b in zip(load(arm,'hold'),load('M07','hold')):aligned(a,b,True)
    print('direct minimal reproduces 46 snapshots and 64 files, training',now[-1]['seconds'],'s')
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else: direct(sys.argv[1])

