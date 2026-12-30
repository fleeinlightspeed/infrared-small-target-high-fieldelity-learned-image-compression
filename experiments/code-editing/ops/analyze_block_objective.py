"""Study the fixed held-out GT reward component vs the aggregate objective at every epoch."""
import argparse
from pathlib import Path

import numpy as np

from audit_block_grpo import close,load,write
from report_block_grpo import gain


def run(root,arms,out):
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for arm in arms:
        folder=root/arm
        history=load(folder/'history.json')
        for e,rec in enumerate(history):
            r=load(folder/f'hold-{e:02d}.json')
            L=np.array([item['L_sse'] for item in r])
            now=np.array([item['sse'] for item in r])
            if e==0:
                ref=now
                names=[item['name'] for item in r]
            assert [item['name'] for item in r]==names and len(names)==64
            normalized=(L-now)/(L+1)
            savings=ref-now
            delta=savings/(L+1)
            deleted=(delta.sum()-delta)/(len(names)-1)
            loo_gain=10*np.log10((ref.sum()-ref)/(now.sum()-now))
            actual=gain(L.sum(),now.sum())
            close(actual,rec['validation']['gain'])
            stat=rec.get('training',{})
            head=np.argsort(-abs(delta))[:1]
            rows.append(dict(arm=arm,epoch=e,GT_gain_dB=actual,
                GT_change_dB=gain(ref.sum(),now.sum()),GT_loo_min=loo_gain.min(),GT_loo_max=loo_gain.max(),
                norm_GT_mean=normalized.mean(),norm_GT_change=delta.mean(),
                norm_GT_loo_min=deleted.min(),norm_GT_loo_max=deleted.max(),
                SSE_saved=savings.sum(),better=int((savings>0).sum()),worse=int((savings<0).sum()),
                high_influence_image=names[int(head[0])] if e else '',
                high_influence_norm_share=(abs(delta[head]).sum()/abs(delta).sum() if abs(delta).sum() else 0),
                actual_edits=rec['validation']['edits'],KL_to_seed=stat.get('kl_to_frozen',0),
                KL_per_batch=stat.get('update_kl',0),clip_fraction=stat.get('clip_fraction',0)))
    write(out/'epoch-objectives.csv',rows)
    comparison=[]
    for i,left in enumerate(arms):
        if left=='B1':
            continue
        for right in arms[i+1:]:
            if right=='B1':
                continue
            count=min(len(load(root/a/'history.json')) for a in (left,right))
            for e in range(count):
                x,y=[load(root/a/f'hold-{e:02d}.json') for a in (left,right)]
                assert [v['name'] for v in x]==[v['name'] for v in y]
                pair=list(zip(x,y))
                same=sum(v['sha']==w['sha'] for v,w in pair)
                if e==0:
                    assert same==64
                comparison.append(dict(left=left,right=right,epoch=e,same_sha=same,
                    same_edits=sum(v['edits']==w['edits'] for v,w in pair),
                    same_sse=sum(v['sse']==w['sse'] for v,w in pair),
                    left_minus_right_dB=gain(sum(v['sse'] for v in y),sum(v['sse'] for v in x))))
    write(out/'epoch-pairs.csv',comparison)
    for k in arms:
        best=max((r for r in rows if r['arm']==k and r['epoch']>0),key=lambda r:r['GT_gain_dB'])
        print(k,best['epoch'],'GT dB',round(best['GT_change_dB'],5),'normalized',
             round(best['norm_GT_change'],6),'SSE saved',round(best['SSE_saved'],3))
    return rows


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('arms',nargs='+')
    a=p.parse_args()
    run(a.root,a.arms,a.out)
