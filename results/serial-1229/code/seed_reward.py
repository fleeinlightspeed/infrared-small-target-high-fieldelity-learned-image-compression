"""Separate the training criterion from checkpoint scoring, keeping seeds paired."""
from report import ROOT,read,save_csv,load,vector,aligned,compare
from factors import contrast
from seeds import measure
from check_legacy import hashfile,logs
from pair_reward import paired
import numpy as np
def audit():
    # Columns: linear7, log7, linear14, log14. 1729 e7 selected in old data.
    designs={1729:['D04','D08','D05','D06'],2718:['V01','V02','V03','V04'],3141:['V05','V06','V07','V08']}
    base=ROOT/'runs'
    paths={'D08':'D06','D05':'D04','V03':'V01','V04':'V02','V07':'V05','V08':'V06'}
    rows=[];summary=[]
    for seed,ids in designs.items():
        paired(ids[0],paths.get(ids[1],ids[1]))
        for ix,k in enumerate(ids):
            src=paths.get(k,k)
            d=base/src/'fit'
            cfg=read(d/'config.json')
            assert cfg['args']['seed']==seed and cfg['args']['linear_mix']==1-ix%2
            ep=7 if ix<2 else 14
            data=[v for v in logs(d) if v['stage']=='grpo']
            row=data[ep-1]
            assert len(data)==14 and row['epoch']==ep
            assert hashfile(d/f'grpo_{ep:03d}.pt')==row['sha']
            assert read(base/k/'manifest.json')[-1]['weights_sha256']==row['sha']
            assert cfg['initial']==hashfile(base/'D02/fit/distill_best.pt')
            m=read(base/k/'hold/verified.json')['metrics']
            rows.append(dict(seed=seed,arm=k,reward='linear' if ix%2==0 else 'log',epoch=ep,
                        gain=m['gain'],worse=m['worse'],score=row['score'],best_proxy=max(data,key=lambda r:r['score'])['epoch']))
    save_csv(ROOT/'reward_fixed.csv',rows)
    cols=[list(t) for t in zip(*designs.values())]
    for i,j in [(0,1),(2,3),(2,0),(3,1)]:
        a=measure(cols[i],cols[j])
        summary.append(dict(group=str(i)+'-'+str(j),**a))
    did={k:w/3 for v in designs.values() for k,w in zip(v,[1,-1,-1,1])}
    r=contrast(did)
    print('early minus late interaction',r)
    save_csv(ROOT/'reward_seeds.csv',summary)
    save_csv(ROOT/'factor_reward_3seeds.csv',[r])
if __name__=='__main__':audit()

