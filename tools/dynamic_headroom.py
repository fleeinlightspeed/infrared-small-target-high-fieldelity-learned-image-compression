"""Decompose post-hoc prefix gains by the original S24 file decision."""
import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from dynamic_controls import read,group
from verify_overnight import RESULTS,write_table


def partition(base, chosen, decisions, sample):
    assert [r['name'] for r in base]==[v['name'] for v in chosen]
    old,new=[np.array([float(r['sse']) for r in rows]) for rows in (base,chosen)]
    assert (old>0).all() and (new>0).all()
    delta=old-new
    reasons=np.array([r['reason'] for r in base])
    assert set(reasons)<={'accepted','quality','bytes','stop'}
    total=old[sample].sum(1)
    result=[]
    for key in ('accepted','quality','bytes','stop'):
        mask=reasons==key
        if not mask.any():
            continue
        n=int(mask.sum())
        eligible=earlier=prev=changed=edits=0
        for i in np.flatnonzero(mask):
            r,v=base[i],chosen[i]
            attempt=int(r['attempted'])
            use=int(v['step'])
            valid=decisions[r['name']]
            assert len(valid)==int(v['eligible'])
            assert (not use or use in valid) and (not attempt or (attempt in valid)==(key=='accepted'))
            assert int(r['edits'])==(attempt if key=='accepted' else 0)
            eligible+=bool(valid)
            earlier+=any(j<attempt for j in valid)
            prev+=attempt-1 in valid
            changed+=use!=int(r['edits'])
            edits+=use>0
        assert prev<=earlier<=eligible<=n
        contribution=100*np.where(mask,delta,0.)
        lo,hi=np.quantile(contribution[sample].sum(1)/total,[.025,.975])
        result.append(dict(reason=key,images=n,eligible=eligible,shorter=earlier,previous=prev,
                           edits=edits,changed=changed,better=int((delta[mask]>0).sum()),
                           same=int((delta[mask]==0).sum()),worse=int((delta[mask]<0).sum()),
                           before=old[mask].sum(),after=new[mask].sum(),
                           gain=10*math.log10(old[mask].sum()/new[mask].sum()),
                           contribution_pct=contribution.sum()/old.sum(),lo=lo,hi=hi,
                           share_pct=contribution.sum()/delta.sum() if delta.sum() else None))
    assert sum(r['images'] for r in result)==len(base)
    np.testing.assert_allclose(sum(r['contribution_pct'] for r in result),100*delta.sum()/old.sum())
    return result


def audit(table,folder):
    base=group(read(table/'details.csv'))['S24']
    paths=group(read(folder/'paths.csv'))
    valid=defaultdict(set)
    for r in read(folder/'decisions.csv'):
        if int(r['choice']) and r['within']=='True' and r['guard']=='True':
            valid[r['name']].add(int(r['step']))
    n=len(base)
    assert n==664 and [r['sha'] for r in base]==[r['sha'] for r in paths['S24']]
    sample=np.random.default_rng(20261227).integers(n,size=(5000,n))
    contrasts={r['method']:r for r in read(folder/'alternatives.csv') if r['reference']=='S24'}
    report=[]
    for method in ('best_predicted','best_annotated'):
        results=partition(base,paths[method],valid,sample)
        check=contrasts[method]
        for col in ('better','same','worse'):
            assert sum(r[col] for r in results)==int(check[col])
        gain=10*math.log10(sum(r['before'] for r in results)/sum(r['after'] for r in results))
        np.testing.assert_allclose(gain,float(check['gain']),atol=1.e-10)
        report.extend(dict(method=method,**r) for r in results)
        print(method,'fallback contribution %',round(sum(r['share_pct'] for r in results if
                                                          r['reason']!='accepted'),3))
    write_table(folder/'origin.csv',report)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    a=p.parse_args()
    audit(a.root/'test',a.root/'mechanism')
