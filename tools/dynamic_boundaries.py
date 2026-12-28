"""Compare old footprint neighbor errors with the same positions on decoded frames."""
import argparse
import math
from pathlib import Path

import numpy as np

from dynamic_controls import read,group
from response_edges import metrics
from verify_overnight import RESULTS,write_table,load,check_sources,sha,psnr


def audit(raw,table,out):
    meta=load(raw/'info.json')
    check_sources(meta['source'])
    earlier=RESULTS/'overnight-1227/edges/metrics.csv'
    assert sha(earlier.read_bytes())==meta['reference']
    current=load(table/'audit.json')
    assert meta['config']==current['sha256'] and meta['rows']==current['splits']['test']['files']['rows.json']
    names=meta['names']
    assert names==current['splits']['test']['names'] and len(names)==664
    assert meta['methods']==['L','S24','R2','R4']
    old=group(read(earlier))
    observations=read(raw/'metrics.csv')
    groups=group(observations)
    assert set(groups)==set(meta['methods'])
    assert len(observations)==4*len(names)
    refs=group(read(table/'details.csv'))
    for i,n in enumerate(names):
        chunk=load(raw/(Path(n).stem+'.json'))
        assert [{k:str(v) for k,v in r.items()} for r in chunk]==observations[4*i:4*i+4]
        for key,r in zip(meta['methods'],chunk,strict=True):
            ref=refs[key][i]
            anchor=old['L'][i]
            assert n==r['name']==anchor['name']==ref['name'] and key==r['method']
            assert all(str(r[k])==anchor[k] for k in ('count','outside_count','sites','support','target'))
            assert all(str(r[k])==ref[k] for k in ('sha','size','luma_sha','target'))
            assert 0<=r['outside_count']<=r['count'] and 0<=r['outside_large']<=r['large']<=r['count']
            assert 0<=r['outside_absolute']<=r['absolute']+1.e-8
            assert 0<=r['outside_squared']<=r['squared']+1.e-8
            for field in ('sse','bg'):
                assert math.isclose(r[field],float(ref[field]),rel_tol=1.e-9,abs_tol=1.e-6)
    assert groups['L']==old['L']
    for k in ('A','Slim','BudgetBlock','C16','C32','G32','Z16'):
        groups[k]=old[k]
        assert [v['name'] for v in old[k]]==names
    ix=np.random.default_rng(20261227).integers(0,len(names),(5000,len(names)))
    stats={k:metrics(v,ix) for k,v in groups.items()}
    summary=[]
    for k,data in groups.items():
        def total(field):
            return sum(int(x[field]) for x in data)
        summary.append(dict(method=k,images=len(data),bytes=total('size'),sites=total('sites'),
                         count=total('count'),outside_count=total('outside_count'),
                         target=psnr(sum(float(r['sse']) for r in data),total('target')),
                         **{f:s[0] for f,s in stats[k].items()}))
    comparisons=[]
    for ref,k in [('Slim','BudgetBlock'),*((r,m) for r in ('L','BudgetBlock','C16','C32')
                       for m in ('S24','R2','R4'))]:
        rec=dict(reference=ref,method=k)
        for label,value in stats[k].items():
            changes=value-stats[ref][label]
            rec[label]=changes[0]
            rec[label+'_lo'],rec[label+'_hi']=np.percentile(changes[1:],[2.5,97.5])
        comparisons.append(rec)
        if ref=='L' or k=='S24':
            print(ref,k,'MAE',round(rec['mae'],4),'outside',round(rec['outside_mae'],4),
                  '8-bit target',round(rec['uint_target'],4))
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/'summary.csv',summary)
    write_table(out/'changes.csv',comparisons)
    write_table(out/'by_image.csv',observations)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--table',type=Path,default=RESULTS/'dynamic-1227/test')
    p.add_argument('--out',type=Path,default=RESULTS/'dynamic-1227/edges')
    a=p.parse_args()
    audit(a.data,a.table,a.out)
