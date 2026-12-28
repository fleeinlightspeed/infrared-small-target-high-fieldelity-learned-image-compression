"""Post-selection diagnostics of why a lower training loss need not improve files."""
from pathlib import Path
import math
import numpy as np
from shared28 import read,write,digest
from measure_fraction import values,gain,write_csv


def split_changes(left,right):
    assert [r['name'] for r in left]==[r['name'] for r in right]
    x=values(left,'sse')
    y=values(right,'sse')
    b=values(left,'base_sse')
    raw=gain(values(left,'trial_sse'),values(right,'trial_sse'))
    sent=gain(x,y)
    delta=y-x
    # Recompute the paired difference without the most influential image(s).
    top=np.argsort(np.abs(delta))[::-1]
    weights=np.abs(delta)
    actions=[(v['action_list'],w['action_list']) for v,w in zip(left,right)]
    def overlap(u,v):
        j=0
        while j<min(len(u),len(v)) and u[j]==v[j]:
            j+=1
        return j
    cover=[overlap(a,d) for a,d in actions]
    trial=gain(values(left,'trial_sse'),values(right,'trial_sse'))
    return dict(gain_a=gain(b,x),gain_b=gain(b,y),change_db=sent,trial_change=raw,
                guard_component=sent-trial,first_changed=sum(a[:1]!=d[:1] for a,d in actions),
                trajectories_changed=sum(a!=d for a,d in actions),
                identical_streams=sum(v['sha']==w['sha'] for v,w in zip(left,right)),
                steps_changed=sum(len(a)!=len(d) for a,d in actions),
                mean_same_start=float(np.mean(cover)),
                guard_flips=sum((v['reason']=='bytes')!=(w['reason']=='bytes') for v,w in zip(left,right)),
                improved=int((y<x).sum()),degraded=int((y>x).sum()),
                top_name=left[top[0]]['name'],top_abs=float(weights[top[0]]),
                top3_share=float(weights[top[:3]].sum()/max(weights.sum(),1.e-12)),
                omit_top_change=gain(x[top[1:]],y[top[1:]]),
                omit_top3_change=gain(x[top[3:]],y[top[3:]]))


def corr(a,b):
    x,y=np.asarray(a),np.asarray(b)
    if min(float(x.std()),float(y.std()))<1.e-10:
        return None
    return float(np.corrcoef(x,y)[0,1])


def training_stability(evidence,tags,out):
    out.mkdir(exist_ok=True,parents=True)
    changes=[]; summary=[]; values_by_epoch=[]
    for tag in tags:
        directory=evidence/tag
        epochs=[read(directory/'epochs'/f'epoch_{e:03d}.json') for e in range(1,31)]
        estimates=read(evidence/(tag+'_likelihood.json'))
        assert len(estimates['records'])==30
        assert estimates['names']==[v['name'] for v in epochs[0]['rows']]
        g=[]; nll=[]; old=[]; train=[]
        for e,(v,n) in enumerate(zip(epochs,estimates['records']),1):
            assert n['weights']==v['action_sha']
            if e>1:
                changes.append(dict(group=tag,start=e-1,end=e,
                                    **split_changes(epochs[e-2]['rows'],v['rows'])))
            g.append(v['stats']['gain'])
            nll.append(n['all']['nll'])
            old.append(n['old16']['nll'])
            train.append(read(directory/'action'/f'epoch_{e:03d}.json')['train_nll'])
            values_by_epoch.append(dict(group=tag,epoch=e,gain_db=g[-1],nll80=nll[-1],nll16=old[-1],
                                        train=train[-1],first_top1=n['first']['correct']/n['first']['moves'],
                                        all_top1=n['all']['correct']/n['all']['moves'],
                                        late_top1=n['late']['correct']/n['late']['moves']))
        m=int(np.argmin(nll))
        prior=int(np.argmin(old))
        summary.append(dict(group=tag,minimum_nll_epoch=m+1,val_gain_at_min_nll=g[m],
                            old_nll_epoch=prior+1,val_gain_at_old=g[prior],
                            highest_gain_epoch=int(np.argmax(g))+1,peak=max(g),last=g[-1],
                            train_fit_corr=corr(-np.asarray(train),g),
                            val_fit_corr=corr(-np.asarray(nll),g),std_gain=float(np.std(g)),
                            typical_step=float(np.median(np.abs(np.diff(g))))))
    write_csv(out/'validation_swings.csv',changes)
    write_csv(out/'likelihood_vs_quality.csv',summary)
    write_csv(out/'teacher_fit.csv',values_by_epoch)
    return summary
