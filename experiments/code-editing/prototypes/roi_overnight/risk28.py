"""Descriptive paired differences for a fixed test roster. Never used for selection."""
import numpy as np
from measure_fraction import gain,values,write_csv

def impact(x,y):
    # Total foreground squared error is the primary estimand. Show how much
    # of the *change* comes from a few images, independently for each model.
    delta=x-y
    ranking=np.argsort(-np.abs(delta),kind='stable')
    masses=np.abs(delta)
    denom=masses.sum()
    frac=lambda k:float(masses[ranking[:k]].sum()/denom) if denom else 0.
    reduced=lambda k:gain(x[ranking[k:]],y[ranking[k:]])
    return dict(largest_index=int(ranking[0]),largest_share=frac(1),top5_share=frac(5),
                omit_largest_db=reduced(1),omit_top5_db=reduced(5),
                omit_top20_db=reduced(20),affected=int((masses>0).sum()))


def distribution(out,base,arms):
    names=[v['name'] for v in base]
    area=values(base,'target')
    x=values(base,'sse')
    evidence=[]
    overall=[]
    missed=np.array([any(o['missed'] for o in v['objects']) for v in base])
    sets={'all':area>=0,'1-16':(area>=1)&(area<=16),'17-64':(area>16)&(area<=64),
          '65+':area>=65,'any_missed':missed,'all_found':~missed}
    bp=values(base,'size')
    for tag,items in arms.items():
        assert [v['name'] for v in items]==names
        if tag=='Seed':
            continue
        y=values(items,'sse')
        d=values(items,'size')-bp
        fallback=np.array([v['reason']=='bytes' for v in items])
        for label,mask in sets.items():
            if not mask.any() or x[mask].sum()<=0 or y[mask].sum()<=0:
                continue
            u,v=x[mask],y[mask]
            finite=(u>0)&(v>0)
            q=10*np.log10(u[finite]/v[finite])
            p=area[mask]
            assert (p[finite]>0).all()
            equal_weight=gain(u[finite]/p[finite],v[finite]/p[finite])
            evidence.append(dict(model=tag,subset=label,images=int(mask.sum()),
                 target_pixels=int(p.sum()),base_sse_share=u.sum()/x.sum(),
                 change_sse=float((u-v).sum()),gain_db=gain(u,v),equal_image_db=equal_weight,
                 finite_images=len(q),mean_per_image_db=float(q.mean()),
                 median_db=float(np.median(q)),low_decile=float(np.quantile(q,.1)),
                 high_decile=float(np.quantile(q,.9)),
                 lost_1_db=int((q< -1.).sum()),gained_1_db=int((q>1.).sum()),
                 improved=int((v<u).sum()),worse=int((v>u).sum()),
                 bytes_delta=int(d[mask].sum()),fallback=int(fallback[mask].sum())))
        refs={'L':x}
        if tag!='P':
            refs['P']=values(arms['P'],'sse')
        if tag=='GRPO':
            refs['Seed']=values(arms['Seed'],'sse')
        for r,old in refs.items():
            s=impact(old,y)
            overall.append(dict(model=tag,reference=r,difference_db=gain(old,y),
                                largest_name=names[s['largest_index']],**s))
    assert evidence and overall
    write_csv(out/'risk_by_size.csv',evidence)
    write_csv(out/'influence_test.csv',overall)
    return evidence,overall
