"""Post-hoc accounting of the realized SSE difference by joint file acceptance.

The denominator is total error under the comparator, never a per-group mean.
The four mutually exclusive contributions add up on every bootstrap draw.
These are observed decisions, not causal effects of disabling a file guard.
"""
import argparse
from pathlib import Path
import numpy as np

from dynamic_controls import group, read
from verify_overnight import RESULTS, write_table


PAIRS = [('Teacher24','S24'), ('Distill24','S24'), ('C16','S24'), ('Static24','S24'),
         ('Plain24','S24'), ('Rule24','S24'), ('S32','R2'), ('S32','R4'), ('C32','R2'),
         ('C32','R4'), ('Teacher4','R4')]


def split(before, after, sample):
    n = len(before)
    names = [r['name'] for r in before]
    assert n == len(set(names)) and names == [r['name'] for r in after] and sample.shape[1] == n
    a,b = [np.array([float(v['sse']) for v in t]) for t in (before,after)]
    assert (a > 0).all() and (b > 0).all()
    ca,cb = [np.array([v['reason'] for v in t]) for t in (before,after)]
    assert set(ca) | set(cb) <= {'accepted','stop','quality','bytes'}
    accept_a, accept_b = ca=='accepted', cb=='accepted'
    delta = np.array([int(y['size'])-int(x['size']) for x,y in zip(before,after)])
    total = a[sample].sum(1)
    buckets = [('both',accept_a & accept_b), ('method_only',~accept_a & accept_b),
               ('reference_only',accept_a & ~accept_b), ('neither',~accept_a & ~accept_b)]
    assert np.array_equal(sum(mask.astype(int) for _,mask in buckets), np.ones(n))
    rows, accumulated = [], np.zeros(len(sample))
    for key,keep in buckets:
        if key=='neither':
            assert np.all(a[keep]==b[keep]) and not delta[keep].any()
        err1,err2 = a[keep].sum(),b[keep].sum()
        v = 100*((a-b)*keep)[sample].sum(1)/total
        accumulated += v
        lo,hi = np.percentile(v,[2.5,97.5])
        row = dict(subset=key, images=int(keep.sum()), better=int((a[keep]>b[keep]).sum()),
                   equal=int((a[keep]==b[keep]).sum()), worse=int((a[keep]<b[keep]).sum()),
                   reference_sse=err1, method_sse=err2, contribution_pct=100*(err1-err2)/a.sum(),
                   lo=lo, hi=hi, subset_gain=10*np.log10(err1/err2) if keep.any() else None,
                   extra_bytes=int(delta[keep].sum()))
        for label,code in [('reference',ca),('method',cb)]:
            for reason in ('quality','bytes','stop'):
                row[label+'_'+reason] = int((code[keep]==reason).sum())
        rows.append(row)
    np.testing.assert_allclose(accumulated, 100*(1-b[sample].sum(1)/total),atol=2e-12)
    return rows


def analyze(table,out):
    groups = group(read(table/'details.csv'))
    refs = {(r['reference'],r['method']):r for r in read(table/'contrasts.csv')}
    n = len(groups['L'])
    assert n == 664
    sample = np.random.default_rng(20261227).integers(0,n,(5000,n))
    results = []
    for key,method in PAIRS:
        chunks = split(groups[key],groups[method],sample)
        pair = refs[key,method]
        np.testing.assert_allclose(sum(r['contribution_pct'] for r in chunks),
                                   -float(pair['target_sse_pct']),atol=1e-11)
        for k,field in [('better','better'),('equal','same'),('worse','worse'),('extra_bytes','extra_bytes')]:
            assert sum(r[k] for r in chunks)==int(pair[field])
        results.extend(dict(reference=key,method=method,**row) for row in chunks)
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/'adoption.csv',results)
    print('Paired acceptance decomposition for', len(PAIRS), 'contrasts,', n, 'images each')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table',type=Path,default=RESULTS/'dynamic-1227/test')
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    analyze(a.table, a.out or a.table)
