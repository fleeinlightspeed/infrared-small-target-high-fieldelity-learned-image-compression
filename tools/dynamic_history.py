"""Paired descriptive comparisons with the archived exact search and gradient policy.

Calls and validation times from distinct runs are never treated as matched
measurements. Decode/file comparisons require byte parity of three shared controls.
"""
import argparse
from pathlib import Path
import numpy as np

from dynamic_controls import group,read
from verify_overnight import RESULTS,write_table,boot_delta,psnr,sha


def audit(table,old,out):
    a,b=[group(read(f/'details.csv')) for f in (table,old)]
    n=len(a['L'])
    assert n==664
    for key in ('L','C16','C32'):
        for r,s in zip(a[key],b[key],strict=True):
            assert all(r[k]==s[k] for k in ('name','sha','luma_sha','size','target'))
    groups={k:a[k] for k in ('L','C16','C32','S8','S16','S24','S32','R2','R4')}
    groups.update({k:b[k] for k in ('Z16','G32')})
    order=[r['name'] for r in a['L']]
    def values(method,key):
        return np.array([float(r[key] or 0.) for r in groups[method]])
    def sizes(k):
        return values(k,'size').astype(np.int64)
    pixels=int(values('L','target').sum())
    assert pixels==28315
    x=values('L','sse')
    stats=[]
    for key,data in groups.items():
        assert order==[r['name'] for r in data]
        assert np.array_equal(values(key,'target'),values('L','target'))
        assert (sizes(key)<=sizes('L')).all()
        error=values(key,'sse')
        stats.append(dict(method=key,archive=key in ('Z16','G32'),images=n,target=psnr(error.sum(),pixels),
                          gain=10*np.log10(x.sum()/error.sum()),bytes=sizes(key).sum(),
                          original_delta_bytes=int(sizes(key).sum()-sizes('L').sum()),
                          probes=values(key,'probes').mean(),image_backward=values(key,'image_backward').mean(),
                          rate_backward=values(key,'rate_backward').mean(),edits=values(key,'edits').mean(),
                          recorded_ms=1000*values(key,'seconds').mean()))
    sample=np.random.default_rng(20261227).integers(n,size=(5000,n))
    pairs=[]
    for ref in ('Z16','G32'):
        for k in ('S16','S24','S32','R2','R4','C16','C32'):
            base,after=values(ref,'sse'),values(k,'sse')
            gain,lo,hi=boot_delta(base,after,sample)
            bg,blo,bhi=boot_delta(values(ref,'bg'),values(k,'bg'),sample)
            pairs.append(dict(reference=ref, method=k, gain=gain, lo=lo, hi=hi,
                              bg=bg, bg_lo=blo,bg_hi=bhi,delta_bytes=int((sizes(k)-sizes(ref)).sum()),
                              better=int((after<base).sum()),worse=int((after>base).sum()),
                              equal=int((after==base).sum())))
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/'history.csv',stats)
    write_table(out/'history_pairs.csv',pairs)
    print('Aligned 3 controls and two earlier methods',sha((old/'details.csv').read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table',type=Path,default=RESULTS/'dynamic-1227/test')
    p.add_argument('--old',type=Path,default=RESULTS/'overnight-1227/test')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    audit(a.table,a.old,a.out or a.table)
