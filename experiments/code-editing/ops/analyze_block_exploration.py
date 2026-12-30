"""Exact one-decision sampling probabilities and *separate* observed block-level statistics.

The former use frozen logits on the 64 held images. The latter come from
training groups on the 583 fit images. No action IDs were logged in those
training groups. Equal qualities need not imply identical trajectories.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from analyze_block_pipeline import action
from audit_block_grpo import close, digest, load, write


EPS=1.e-6


def draws(p,q,g):
    """For g i.i.d. draws, include the network's STOP among the actions."""
    assert g>=1 and (p>=0).all() and p.shape==q.shape
    close(p.sum(),1.)
    # Avoid loss of precision for small p in 1-(1-p)**g.
    with np.errstate(divide='ignore'):
        hit=lambda x:-np.expm1(g*np.log1p(-np.clip(x,0.,1.)))
        support=hit(p).sum()
        best=hit(p[q>=q.max()-EPS].sum())
        positive=hit(p[q>EPS].sum())
        improved=hit(p[q>q[p.argmax()]+EPS].sum())
    order=np.argsort(q,kind='stable')
    cdf=np.cumsum(p[order])
    cdf[-1]=1.
    prob=np.diff(np.clip(cdf,0,1)**g,prepend=0.)
    close(prob.sum(),1.)
    mean_best=prob@q[order]
    mean_floor=prob@q[order].clip(min=0)
    same=np.sum(p**g)
    assert 1.-1e-8<=support<=g+1.e-8
    assert p@q-1e-9<=mean_best<=mean_floor+1e-9
    assert mean_floor<=max(0.,q.max())+1.e-9 and same+improved<=2.+1.e-9
    return dict(mean_distinct=support,all_same=same,hit_best=best,hit_positive=positive,
                hit_better_than_greedy=improved,one_draw_Q=p@q,best_draw_Q=mean_best,
                best_draw_or_stop_Q=mean_floor)


def probabilities(item,arm,T,g):
    m=item['methods'][arm]
    base=item['methods']['L']
    keys=[None]+[tuple(r[:2]) for r in m['pool'] if r[2]]
    logits=np.array([m['stop_logit']]+[r[5] for r in m['pool'] if r[2]],float)
    assert keys[logits.argmax()]==action(m)
    probe={(i,s):.7*(base['sse']-x)/(1+base['sse'])+
                   .3*(base['roi_sse']-y)/(1+base['roi_sse']) for i,s,x,y in item['probes']}
    probe[None]=0.
    q=np.array([probe[k] for k in keys])
    p=np.exp((logits-logits.max())/T)
    p/=p.sum()
    top_q=q[logits.argmax()]
    order=np.argsort(-logits[1:],kind='stable')+1
    return dict(method=arm,T=T,draws=g,name=item['name'],feasible=len(keys)-1,
                max_p=p.max(),greedy_Q=top_q,negative=top_q<-EPS,
                p_over_99=p.max()>.99,can_improve=q.max()>top_q+EPS,
                best_Q=q.max(),best_top8_or_stop_Q=max(q[order[:8]].max(),0.),
                **draws(p,q,g))


def one_step(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    assert digest(folder/'rows.json')==load(folder/'audit.json')['rows']
    raw=load(folder/'rows.json')
    assert [r['name'] for r in raw]==load(folder/'config.json')['names']
    assert len(raw)==64
    # Sensitivity calculations only. No new actor trained and no policy chosen.
    rows=[]
    detail=[]
    for arm in ('ZZ','ZO','OO'):
        for T,g in [(1,8),(1,32),(1,128),(2,8),(4,8),(8,8)]:
            data=[probabilities(item,arm,T,g) for item in raw]
            if T==1 and g==8:
                detail.extend(data)
            for group,subset in [('all',data),('negative',[x for x in data if x['negative']]),
                                 ('can_improve',[x for x in data if x['can_improve']])]:
                if not subset:
                    continue
                avg={k:np.mean([x[k] for x in subset]) for k in data[0] if k not in (
                    'name','method','T','draws','negative','p_over_99','can_improve')}
                row=dict(method=arm,T=T,draws=g,subset=group,images=len(subset),
                    p_over_99=sum(r['p_over_99'] for r in subset),
                    median_max_p=np.median([r['max_p'] for r in subset]),**avg)
                rows.append(row)
                if group=='all' and T==1 and g==8:
                    print(arm,'first step expected distinct',round(row['mean_distinct'],4),
                          'same',round(row['all_same'],4),'expected best with stop',
                          round(row['best_draw_or_stop_Q'],4))
    write(out/'sampling-by-image.csv',detail)
    write(out/'sampling.csv',rows)
    return rows


def record(row):
    # quality contains the common prefix, whereas reached, steps and rewards do not.
    d=row['depth']
    value=np.asarray(row['quality'][d])
    end=np.asarray(row['returned'])
    adv=np.asarray(row['advantages'])
    assert len(end)==len(value)==len(adv)==8
    assert np.abs(adv.sum())<1e-6
    no_spread=np.ptp(value)<=EPS
    later=np.ptp(end)>EPS
    different=len(set(row['sent_sha']))
    return dict(first_endpoint_flat=int(no_spread),flat_then_different_Q=int(no_spread and later),
                varying_endpoint_same_file=int(not no_spread and different==1),
                flat_final=int(not later),zero_advantage=int(np.max(abs(adv))<=EPS),
                distinct_files=different,constant_file=int(different==1),
                first_block_stop_count=sum(int(steps[0]==0) for steps in row['steps'][0]))


def logged(root,arms,out):
    out.mkdir(exist_ok=True,parents=True)
    rows=[]
    for arm in arms:
        by=defaultdict(list)
        meta=load(root/arm/'config.json')
        assert meta['temperature']==1 and meta['group']==meta['block']==8
        for rec in load(root/arm/'history.json')[1:]:
            e=rec['epoch']
            with (root/arm/f'groups-{e:02d}.jsonl').open() as f:
                current=[json.loads(l) for l in f]
            assert len(current)==rec['groups']
            for r in current:
                item=record(r)
                by['all','all'].append(item)
                by['all',str(r['depth'])].append(item)
                by[str(e),'all'].append(item)
        for (ep,d),part in by.items():
            vals={k:sum(t[k] for t in part) for k in part[0]}
            row=dict(arm=arm,epoch=ep,depth=d,groups=len(part),
                     mean_distinct_files=vals.pop('distinct_files')/len(part),**vals)
            rows.append(row)
            if d=='all' and ep=='all':
                print(arm,'train',row)
    write(out/'training-diversity.csv',rows)
    return rows


def run(root,arms,out):
    one_step(root/'pipeline',out/'pipeline-report')
    logged(root,arms,out/'checks')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('arms',nargs='+')
    a=p.parse_args()
    run(a.root,a.arms,a.out)
