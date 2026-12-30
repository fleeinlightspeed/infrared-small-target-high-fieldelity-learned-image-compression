"""Within-image first-action ranking under fixed zero-call proposals, no new data."""
import argparse
from pathlib import Path
import numpy as np

from audit_block_grpo import load,write,close,digest
from report_block_grpo import interval


def one(item):
    base=item['methods']['L']
    lookup={(k,s):(a,b) for k,s,a,b in item['probes']}
    estimates={}
    actual={}
    for mode in ('ZZ','ZO'):
        r=item['methods'][mode]
        pool={(v[0],v[1]):v for v in r['pool'] if v[2]}
        estimates[mode]=pool
        actual[mode]=tuple(r['actions'][0][0]) if r['actions'][0] else None
    ids=sorted(set(estimates['ZZ'])&set(estimates['ZO']))
    assert len(ids)>0
    rows=[]
    first,last=np.triu_indices(len(ids),1)
    true_gt=np.array([lookup[key][0] for key in ids])
    true_roi=np.array([lookup[key][1] for key in ids])
    roi=(base['roi_sse']-true_roi)/(base['roi_sse']+1)
    gt=(base['sse']-true_gt)/(base['sse']+1)
    Q=.7*gt+.3*roi
    valid_pair=np.ones(len(first),bool)
    for mode in estimates:
        # Use the same subset of direct candidates for both ranking sources.
        # Enforce matched estimated bit cost independently under both views.
        cost=np.array([estimates[mode][k][3] for k in ids])
        direct=np.array([not estimates[mode][k][6] for k in ids])
        valid_pair&=direct[first]&direct[last]&(np.abs(cost[first]-cost[last])<=1.)
    for mode in estimates:
        p=estimates[mode]
        for kind,index in [('predicted_roi',4),('actor',5)]:
            score=np.array([p[k][index] for k in ids])*(-1 if index==4 else 1)
            stop=item['methods'][mode]['stop_logit'] if kind=='actor' else 0.
            order=np.argsort(-score,kind='stable')
            top=order[0]
            take=score[top]>stop
            match=(actual[mode]==ids[top] if take else actual[mode] is None)
            row=dict(name=item['name'],mode=mode,ranking=kind,candidates=len(ids),
                same_eligible=set(estimates['ZZ'])==set(estimates['ZO']),
                common_top_matches_actor=match,top_edit_Q=float(Q[top]),top_edit_ROI=float(roi[top]),
                harmful_Q=bool(take and Q[top]<-1.e-6),harmful_ROI=bool(take and roi[top]<-1.e-6),
                chose_edit=bool(take),value_including_STOP=float(Q[top] if take else 0.),
                best_Q=max(0.,Q.max()))
            if row['same_eligible'] and kind=='actor':
                assert match or np.sum(abs(score-score[top])<1.e-6)>1
            for k in (1,4,8,16,32):
                selected=order[:k]
                row[f'best_Q_top_{k}']=max(0.,Q[selected].max())
                row[f'has_Q_best_{k}']=row[f'best_Q_top_{k}']>=row['best_Q']-1.e-6
            for target,y in [('ROI',roi),('Q',Q)]:
                a,b=score[first]-score[last],y[first]-y[last]
                valid=valid_pair&(np.abs(a)>1.e-6)&(np.abs(b)>1.e-6)
                correct=(a*b>0)&valid
                row[target+'_pairs']=int(valid.sum())
                row[target+'_correct']=int(correct.sum())
                row[target+'_accuracy']=float(correct.sum()/valid.sum()) if valid.any() else None
            rows.append(row)
    return rows


def run(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    assert digest(folder/'rows.json')==load(folder/'audit.json')['rows']
    raw=load(folder/'rows.json')
    assert len(raw)==64
    byimage=[r for item in raw for r in one(item)]
    write(out/'ranking-by-image.csv',byimage)
    summary=[]
    bykey={}
    for mode in ('ZZ','ZO'):
        for kind in ('predicted_roi','actor'):
            data=[r for r in byimage if r['mode']==mode and r['ranking']==kind]
            bykey[mode,kind]=data
            row=dict(mode=mode,ranking=kind,n=len(data),common_actions=sum(x['candidates'] for x in data),
                same_eligible=sum(x['same_eligible'] for x in data))
            for name in ('chose_edit','harmful_Q','harmful_ROI','common_top_matches_actor'):
                row[name]=sum(x[name] for x in data)
            for name in ('top_edit_Q','top_edit_ROI','value_including_STOP','best_Q'):
                row[name]=np.mean([x[name] for x in data])
            for k in (1,4,8,16,32):
                value=f'best_Q_top_{k}'
                row[value]=np.mean([x[value] for x in data])
                row[f'hits_{k}']=sum(x[f'has_Q_best_{k}'] for x in data)
            for target in ('Q','ROI'):
                v=[x[target+'_accuracy'] for x in data if x[target+'_accuracy'] is not None]
                row[target+'_usable_images']=len(v)
                row[target+'_pairs']=sum(x[target+'_pairs'] for x in data)
                row[target+'_accuracy']=np.mean(v)
            summary.append(row)
            print(mode,kind,'top Q',round(row['value_including_STOP'],4),
                'top 8 best Q',round(row['best_Q_top_8'],4),'of',round(row['best_Q'],4),
                'ordering accuracy',round(row['Q_accuracy'],4),'ROI',round(row['ROI_accuracy'],4))
    write(out/'ranking.csv',summary)
    tests=[]
    for before,after in [(('ZZ','predicted_roi'),('ZO','predicted_roi')),
                         (('ZZ','actor'),('ZO','actor')),
                         (('ZZ','predicted_roi'),('ZZ','actor')),
                         (('ZO','predicted_roi'),('ZO','actor'))]:
        for col in ('value_including_STOP','best_Q_top_8','Q_accuracy','ROI_accuracy'):
            aligned=[(a[col],b[col]) for a,b in zip(bykey[before],bykey[after],strict=True)
                     if a[col] is not None and b[col] is not None]
            n=len(aligned)
            w=np.random.default_rng(122881).multinomial(n,np.ones(n)/n,5000)
            a,b=np.asarray(aligned).T
            trial=dict(before='-'.join(before),after='-'.join(after),metric=col,images=n)
            interval(trial,'change',a/n,b/n,w,log=False)
            close(trial['change'],np.mean(b-a))
            tests.append(trial)
    write(out/'ranking-pairs.csv',tests)
    return summary


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.folder,a.out)
