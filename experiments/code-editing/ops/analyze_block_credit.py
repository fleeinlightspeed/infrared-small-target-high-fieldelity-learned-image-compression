"""Counterfactual credit on *the same sampled suffixes*, without rerunning training.

This describes credit assignment. It cannot estimate the expected return of an
alternative first action from a single stochastic continuation. Repeated images
are never treated as independent estimates of statistical uncertainty.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_block_grpo import close, load, write, z

EPS=1.e-6
MODES=('A1','A2','A3','A4')


def alternatives(r):
    x=np.array(r['rewards'],float)
    live=np.array(r['reached'],bool)
    assert x.shape==live.shape and live[0].all()
    step=np.zeros_like(x)
    for t,valid in enumerate(live):
        step[t,valid]=z(x[t,valid])
    discount=.9**np.arange(len(x))
    final=np.array(r['returned'])
    raw={'A1':x[0], 'A2':discount@step,'A3':discount@x,'A4':final}
    normalized={m:v if m=='A2' else z(v) for m,v in raw.items()}
    return raw,normalized


def one(r,arm):
    scores,advantages=alternatives(r)
    close(advantages[arm],r['advantages'],2e-8)
    end=scores['A4']
    k=len(end)
    i,j=np.triu_indices(k,k=1)
    diff=end[i]-end[j]
    top=end>=end.max()-EPS
    result=[]
    for m in MODES:
        val=scores[m]
        # EPS on unnormalised Q. A2 has already been standardised per step.
        best=val>=val.max()-EPS
        gap=val[i]-val[j]
        eligible=(np.abs(gap)>EPS)&(np.abs(diff)>EPS)
        opp=eligible & ((gap>0)!=(diff>0))
        a,b=advantages[m],advantages['A4']
        den=np.linalg.norm(a)*np.linalg.norm(b)
        result.append(dict(mode=m,depth=r['depth'],span=end.max()-end.min(),allpairs=len(i),
            final_pairs=np.count_nonzero(np.abs(diff)>EPS),both_pairs=eligible.sum(),
            opposite=opp.sum(),nontied_end=bool(np.ptp(end)>EPS),
            disagree=not bool((top&best).any()),ties=best.sum(),
            option_value=float(end.max()-end.mean()),
            shortfall=float(end.max()-end[best].mean()),
            over_bytes=int(r['reason'].count('bytes')),
            possible=int(den>1e-12),cosine=float(a@b/den) if den>1e-12 else 0.,
            zero_adv=int(np.max(np.abs(a))<=EPS),nonzero_end=np.count_nonzero(np.abs(b)>EPS),
            flip=np.count_nonzero((np.abs(a)>EPS)&(np.abs(b)>EPS)&((a>0)!=(b>0)))))
    return result


def aggregate(rows,run,period,subset,mode):
    total=lambda k:sum(x[k] for x in rows)
    def ratio(a,b):
        return total(a)/total(b) if total(b) else None
    return dict(run=run,epochs=period,depth=subset,mode=mode,groups=len(rows),
        constant_adv=total('zero_adv'),nonconstant_end=total('nontied_end'),
        groups_best_disjoint=total('disagree'),fraction_best_disjoint=ratio('disagree','nontied_end'),
        all_pairs=total('allpairs'),final_pairs=total('final_pairs'),comparable_pairs=total('both_pairs'),
        inverted_pairs=total('opposite'),inversion_rate=ratio('opposite','both_pairs'),
        tied_given_different_end=1-ratio('both_pairs','final_pairs') if total('final_pairs') else None,
        flips=total('flip'),fraction_adv_flip=ratio('flip','nonzero_end'),
        defined_cosines=total('possible'),mean_cosine=ratio('cosine','possible'),
        mean_best_size=total('ties')/len(rows),
        expected_shortfall_Q=total('shortfall')/len(rows),
        avg_max_minus_mean_Q=total('option_value')/len(rows),
        mean_final_spread=total('span')/len(rows))


def study(folder,out):
    out.mkdir(parents=True,exist_ok=True)
    meta=load(folder/'config.json')
    history=load(folder/'history.json')
    run=meta['run']
    by=defaultdict(list)
    for ep in history[1:]:
        e=ep['epoch']
        with (folder/f'groups-{e:02d}.jsonl').open() as f:
            for line in f:
                r=json.loads(line)
                d=r['depth']
                for item in one(r,meta['arm']):
                    k=item['mode']
                    by[('all',str(d),k)].append(item)
                    if d<3:
                        by[('all','0-2',k)].append(item)
                        by[(str(e),'0-2',k)].append(item)
                    else:
                        # With only a single remaining block, all methods coincide.
                        assert item['opposite']==0 and item['flip']==0
    full=[aggregate(items,run,*key) for key,items in sorted(by.items())]
    write(out/'credit.csv',full)
    for line in full:
        if line['depth']=='0-2' and line['epochs']=='all':
            print(run,line['mode'],line['groups'],'groups, best disjoint',
                  line['groups_best_disjoint'],'pair inversions',line['inversion_rate'],
                  'cosine',line['mean_cosine'])
    return full


def common(root,arms,out):
    """Before the first gradient update, all zero-call actors must see identical samples."""
    pairs=[]
    for name in arms:
        meta=load(root/name/'config.json')
        with (root/name/'groups-01.jsonl').open() as f:
            rows=[json.loads(next(f)) for _ in range(meta['batch'])]
        if meta['one']:
            continue
        if pairs:
            first=pairs[0][1]
            assert len(rows)==len(first)
            for a,b in zip(first,rows):
                for key in ('name','requested','depth','seed','steps','selected','reached',
                            'bytes_trial','bytes_L','sent_sha','L_sha','reason'):
                    assert a[key]==b[key],(name,a['name'],key)
                for key in ('quality','returned','rewards'):
                    close(a[key],b[key])
        pairs.append((name,rows))
    info=dict(runs=[p[0] for p in pairs],first_batch=len(pairs[0][1]),
         suffixes=sum(len(r['returned']) for r in pairs[0][1]),matching_before_update=True)
    out.write_text(json.dumps(info,indent=2))
    return info


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('arms',nargs='+')
    a=p.parse_args()
    rows=[]
    for name in a.arms:
        rows.extend(study(a.root/name,a.out/name))
    write(a.out/'credit-combined.csv',rows)
    if len(a.arms)>1:
        print(common(a.root,a.arms,a.out/'pre-update.json'))
