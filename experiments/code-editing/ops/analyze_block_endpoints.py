"""Additive target-error contributions of selected blocks, including early return to L.

Only actual accepted edits contribute. Counterfactual quality at diagnostic
checkpoints is not interpreted as feasible stream quality without a byte check.
"""
import argparse
from pathlib import Path

import numpy as np

from audit_block_grpo import close,load,write
from report_block_grpo import load_table


def retained(r,l):
    benefit=np.zeros(4,float)
    recent=np.zeros(4,float)
    last=0
    if r['reason']=='accepted':
        for b in r['blocks']:
            j=b['block']-1
            n=b['kept_at_endpoint']
            assert last<n<=r['edits']
            benefit[j]=b['start_target']-b['end_target']
            recent[j]=n-last
            last=n
            if n==r['edits']:
                # Match numerical rounding of the actual independent decoder.
                benefit[j]+=b['end_target']-r['sse']
                break
    assert last==r['edits'] and sum(recent)==r['edits']
    close(benefit.sum(),l['sse']-r['sse'],.003)
    return benefit,recent


def measure(table,names,out,winner):
    out.mkdir(parents=True,exist_ok=True)
    all_gains={}
    rows=[]
    counts=[]
    n=len(names)
    L=np.array([table['L'][s]['sse'] for s in names],float)
    rng=np.random.default_rng(122879)
    w=rng.multinomial(n,np.ones(n)/n,5000)
    base=w@L
    assert base.min()>0
    for k in table:
        if k=='L':
            continue
        path=[retained(table[k][s],table['L'][s]) for s in names]
        terms,edits=(np.stack(v) for v in zip(*path))
        all_gains[k]=(terms,edits)
        for j in range(4):
            value=terms[:,j]
            scale=edits[:,j]
            count=(scale>0)
            counts.append(dict(method=k,block=j+1,n=n,retained=int(count.sum()),
                edits=int(scale.sum()),mean_edits=scale.mean(),saved_sse=value.sum(),
                saved_over_L=value.sum()/L.sum(),worse=int((value<0).sum()),
                better=int((value>0).sum()),neutral=int(((value==0)&count).sum())))
    for k in all_gains:
        refs=['B0'] if k=='B1' else ['A0']
        if k=='B3' and winner:
            refs.append(winner)
        if k=='A0':
            continue
        for ref in refs:
            a,b=all_gains[k]
            x,y=all_gains[ref]
            for selection,idx in [('first',[0]),('second',[1]),('third',[2]),('fourth',[3]),
                                  ('early',[0,1]),('late',[2,3]),('all',[0,1,2,3])]:
                delta=(a-x)[:,idx].sum(1)
                count=(b-y)[:,idx].sum(1)
                lo,hi=np.percentile((w@delta)/base,[2.5,97.5])
                rows.append(dict(method=k,reference=ref,blocks=selection,images=n,
                    edit_change=count.mean(),delta_sse_saved=delta.sum(),
                    delta_over_L=delta.sum()/L.sum(),lo=lo,hi=hi,
                    extra_edits_images=int((count>0).sum()),fewer_edits_images=int((count<0).sum())))
            close(rows[-1]['delta_over_L'],rows[-2]['delta_over_L']+rows[-3]['delta_over_L'])
            close(rows[-1]['delta_sse_saved'],sum(table[ref][s]['sse']-table[k][s]['sse'] for s in names),.003)
    write(out/'retained.csv',counts)
    write(out/'contributions.csv',rows)
    return rows


def report(folder,suite,out):
    select=load(suite/'selection.json') if (suite/'selection.json').is_file() else None
    winner=select['winner'] if select else None
    meta,table=load_table(folder,select)
    names=meta['names']
    rows=measure(table,names,out,winner)
    if len(names)==80:
        measure(table,names[:64],out/'hold',winner)
        measure(table,names[64:],out/'val',winner)
    for row in rows:
        if row['blocks']=='late':
            print(row['method'],'vs',row['reference'],'blocks 3+4, edits',
                  round(row['edit_change'],3),'change in target SSE saved relative to L',
                  round(row['delta_over_L'],6))
    return rows


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','suite','out'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    report(a.folder,a.suite,a.out)
