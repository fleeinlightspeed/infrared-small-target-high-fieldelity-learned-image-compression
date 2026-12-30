"""Recompute signed proposal coverage, one-step measurements and crossed file effects."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit_block_grpo import close,digest,load,write
from report_block_grpo import gain,interval,micro

ARMS=['ZZ','OZ','ZO','OO']


def action(row):
    first=row['actions'][0]
    return tuple(first[0]) if first else None


def evaluate_single(item):
    data=item['methods']
    base=data['L']
    values={(k,s):(a,b) for k,s,a,b in item['probes']}
    assert len(values)==len(item['probes'])
    assert set(values)=={(v[0],v[1]) for k in ARMS for v in data[k]['pool']}
    values[None]=(base['sse'],base['roi_sse'])
    potential=lambda a,b:.7*(base['sse']-a)/(base['sse']+1)+.3*(base['roi_sse']-b)/(base['roi_sse']+1)
    scores={v:potential(*t) for v,t in values.items()}
    rows=[]
    feasible={}
    signed={}
    top=action(data['OO'])
    zero=action(data['ZZ'])
    for k in ARMS:
        row=data[k]
        assert row['size']<=base['size'] and row['calls']==int('O' in k)
        assert row['edits']<=row['attempted']<=row['planned']<=32
        assert (row['sha']==base['sha'])==(row['edits']==0)==(row['reason']!='accepted')
        close(row['sse'],sum(o['sse'] for o in row['objects']))
        assert row['planned']==sum(map(len,row['actions']))
        pool={(v[0],v[1]):v for v in row['pool']}
        assert len(pool)==len(row['pool']) and all(s in [-1,1] for _,s in pool)
        signed[k]=set(pool)
        feasible[k]={key for key,v in pool.items() if v[2]}
        logits={key:pool[key][5] for key in feasible[k]}
        logits[None]=row['stop_logit']
        choice=action(row)
        assert choice in logits
        close(logits[choice],max(logits.values()),1.e-5)
        best=max(logits,key=scores.get)
        f0=values[choice]
        rows.append(dict(name=item['name'],method=k,count=len(pool),feasible=len(feasible[k]),
            choose_stop=choice is None,saving=pool[choice][6] if choice is not None else False,
            predicted_bits=pool[choice][3] if choice is not None else 0.,
            predicted_delta=pool[choice][4] if choice is not None else 0.,
            L_sse=base['sse'],L_roi=base['roi_sse'],
            q_immediate=scores[choice],q_best=scores[best],
            actor_target=f0[0],best_q_target=values[best][0],
            actor_roi=f0[1],best_q_roi=values[best][1],
            positive=sum(scores[t]>1.e-6 for t in logits),
            actor_negative=scores[choice]<-1.e-6,actor_positive=scores[choice]>1.e-6,
            best5=sum(scores[t]>scores[choice]+1.e-6 for t in logits)<5,
            higher=sum(scores[t]>scores[choice]+1.e-6 for t in logits),
            delivered_q=potential(row['sse'],row['roi_sse']),sse=row['sse'],small=micro(row),
            bytes=row['size'],planned=row['planned'],edits=row['edits']))
    assert signed['ZZ']==signed['ZO'] and signed['OO']==signed['OZ']
    z,o=feasible['ZZ'],feasible['OO']
    united=z|o
    assert united
    best=max([None,*sorted(united)],key=scores.get)
    coords={v[0] for v in signed['ZZ']}
    any_top=top is not None
    out=dict(name=item['name'],probes=len(values)-1,valid_Z=len(z),valid_O=len(o),
        common_signed=len(z&o),common_coordinates=len(coords & {v[0] for v in o}),
        signed_union=len(united),fraction_of_O_available=len(z&o)/max(len(o),1),
        OO_edits=any_top,OO_in_Z=bool(any_top and top in z),
        OO_rate_blocked=bool(any_top and top in signed['ZZ'] and top not in z),
        OO_same_coordinate_opposite=bool(any_top and top[0] in coords and top not in signed['ZZ']),
        OO_missing_coordinate=bool(any_top and top[0] not in coords),
        ZZ_matches_OO=zero==top,
        best_union_Q=scores[best],best_in_Z=best is None or max(scores[i] for i in z|{None})>=scores[best]-1.e-6,
        best_in_O=best is None or max(scores[i] for i in o|{None})>=scores[best]-1.e-6)
    return rows,out


def pipeline(folder,out):
    out.mkdir(exist_ok=True,parents=True)
    root=folder.parent
    meta=load(folder/'config.json')
    cfg=load(root/'A4/config.json')
    assert meta['names']==cfg['hold'] and meta['config']==cfg['frozen']
    for name,h in meta['source'].items():
        p=Path(__file__).parents[1]/('ops' if name.startswith('audit_') else 'src')/name
        assert digest(p)==h
    audit=load(folder/'audit.json')
    assert digest(folder/'rows.json')==audit['rows']
    raw=load(folder/'rows.json')
    assert [v['name'] for v in raw]==meta['names']
    assert audit['probes']==sum(len(v['probes']) for v in raw) and audit['files']==len(raw)*5
    check=load(root/'A4/hold-00.json')
    same=0
    individual=[]
    covered=[]
    for item,held in zip(raw,check,strict=True):
        assert held['L_sha']==item['methods']['L']['sha']
        same+=held['sha']==item['methods']['ZZ']['sha']
        samples,info=evaluate_single(item)
        individual.extend(samples)
        covered.append(info)
    write(out/'per-image.csv',individual)
    write(out/'coverage.csv',covered)
    total=lambda key:sum(x[key] for x in covered)
    overview=dict(images=len(raw),matched_ZZ=same,**{k:total(k) for k in covered[0] if k!='name'})
    assert overview['OO_edits']==sum(overview[k] for k in
                ('OO_in_Z','OO_rate_blocked','OO_same_coordinate_opposite','OO_missing_coordinate'))
    overview['mean_fraction_of_O_available']=overview.pop('fraction_of_O_available')/len(raw)
    overview['mean_best_union_Q']=overview.pop('best_union_Q')/len(raw)
    (out/'coverage.json').write_text(json.dumps(overview,indent=2))
    print('Coverage',overview)
    w=np.random.default_rng(122888).multinomial(len(raw),np.ones(len(raw))/len(raw),5000)
    def get(k,col):
        if k=='L':
            return np.array([v['methods'][k][col] if col!='small' else micro(v['methods']['L']) for v in raw])
        return np.array([r[col] for r in individual if r['method']==k],float)
    summaries=[]
    for k in ARMS:
        row=dict(method=k,images=len(raw),bytes=int(get(k,'bytes').sum()),
                 GT_worse=int((get(k,'sse')>get('L','sse')).sum()),
                 fallbacks=sum(v['methods'][k]['reason']=='bytes' for v in raw))
        interval(row,'gain_dB',get('L','sse'),get(k,'sse'),w)
        interval(row,'small_dB',get('L','small'),get(k,'small'),w)
        for field in ['actor_target','best_q_target']:
            row[field+'_dB']=gain(get('L','sse').sum(),get(k,field).sum())
        for field in ['q_immediate','q_best','higher','edits','planned','delivered_q','positive']:
            row[field]=get(k,field).mean()
        for field in ['choose_stop','saving','actor_negative','actor_positive','best5']:
            row[field]=int(get(k,field).sum())
        summaries.append(row)
        print(k,round(row['gain_dB'],5),'first Q',round(row['q_immediate'],5),'best available Q',
              round(row['q_best'],5),'first negative',row['actor_negative'])
    write(out/'summary.csv',summaries)
    pairs=[]
    for k,b,role in [('OZ','ZZ','generator'),('OO','ZO','generator'),('ZO','ZZ','scoring'),
                     ('OO','OZ','scoring'),('OO','ZZ','both')]:
        r=dict(method=k,reference=b,replacement=role)
        interval(r,'delta_dB',get(b,'sse'),get(k,'sse'),w)
        interval(r,'small_delta_dB',get(b,'small'),get(k,'small'),w)
        interval(r,'first_Q_delta',get(b,'q_immediate')/len(raw),get(k,'q_immediate')/len(raw),w,log=False)
        pairs.append(r)
        print(k,b,round(r['delta_dB'],4),round(r['delta_dB_lo'],4),round(r['delta_dB_hi'],4))
    write(out/'contrasts.csv',pairs)
    margins=[]
    for field in ['sse','small']:
        for name,sign in [('generator',1.),('scoring',-1.)]:
            def effect(x):
                return 5*(np.log10(x['ZZ']/x['OO'])+sign*np.log10(x['ZO']/x['OZ']))
            by={k:get(k,field) for k in ARMS}
            val=effect({k:v.sum() for k,v in by.items()})
            d=effect({k:w@v for k,v in by.items()})
            lo,hi=np.percentile(d,[2.5,97.5])
            margins.append(dict(metric=field,role=name,delta_dB=val,lo=lo,hi=hi))
        close(sum(r['delta_dB'] for r in margins[-2:]),gain(get('ZZ',field).sum(),get('OO',field).sum()))
    write(out/'margins.csv',margins)
    print('Average marginal differences',margins[:2])
    return summaries,margins


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    pipeline(a.folder,a.out)
