"""Object and per-image diagnostics with common paired image resampling."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from verify_overnight import psnr,write_table


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(root,out=None):
    out = out or root
    out.mkdir(exist_ok=True,parents=True)
    rows = read(root/'details.csv')
    obj = read(root/'instances.csv')
    methods = list(dict.fromkeys(r['method'] for r in rows))
    splits,images = defaultdict(list),defaultdict(list)
    for v in rows:
        images[v['method']].append(v)
    for o in obj:
        splits[o['method']].append(o)
    names = [r['name'] for r in images['L']]
    n = len(names)
    assert n==len(set(names)) and methods[0]=='L'
    lookup = {name:i for i,name in enumerate(names)}
    locations = lambda k: [(r['name'],r['id'],r['area'],r['missed']) for r in splits[k]]
    identity = locations('L')
    assert all(locations(k)==identity for k in methods)
    assert all([r['name'] for r in images[k]]==names for k in methods)
    ix = np.array([lookup[u[0]] for u in identity],dtype=int)
    area = np.array([int(u[2]) for u in identity])
    missed = np.array([u[3]=='True' for u in identity])
    assert sum(area)==sum(int(r['target']) for r in images['L'])
    if n==664:
        assert len(area)==945 and sum(area)==28315 and sum(area<=16)==368 and missed.sum()==18
    error = np.array([[float(r['sse']) for r in splits[method]] for method in methods])
    assert np.isfinite(error).all() and error.min()>=0
    def column(key):
        return np.array([[float(r[key]) for r in images[k]] for k in methods])
    for i,k in enumerate(methods):
        np.testing.assert_allclose(np.bincount(ix,weights=error[i],minlength=n),
                                   column('sse')[i],rtol=1.e-9,atol=1.e-6)
    rng = np.random.default_rng(20261227)
    sample = rng.integers(n,size=(5000,n),dtype=np.int32)
    sub = []
    for subset,keep in [('all',area>0),('small',area<=16),('large',area>16),('miss',missed),('hit',~missed)]:
        if not keep.any():
            continue
        for eq in (True,False):
            scores = error[:,keep]/(area[keep] if eq else 1.)
            denom = keep.sum() if eq else area[keep].sum()
            weights = np.array([np.bincount(ix[keep],weights=v,minlength=n) for v in scores])
            base = weights[0][sample].sum(1)
            present = base>0
            for method,v,per_image in zip(methods,scores,weights):
                gain = 10*np.log10(scores[0].sum()/v.sum())
                trial = 10*np.log10(base[present]/per_image[sample].sum(1)[present])
                n_images = len(np.unique(ix[keep]))
                lo,hi = np.percentile(trial,[2.5,97.5]) if n_images>1 else (None,None)
                sub.append(dict(method=method,subset=subset,weight='instance' if eq else 'pixel',
                            images=n_images,objects=keep.sum(),pixels=area[keep].sum(),
                            psnr=psnr(v.sum(),denom),gain=gain,lo=lo,hi=hi,replicates=len(trial),
                            better=(v<scores[0]).sum(),same=(v==scores[0]).sum(),worse=(v>scores[0]).sum()))
    write_table(out/'subgroups.csv',sub)
    sse,bg,size,targets = [column(k) for k in ('sse','bg','size','target')]
    present = targets[0]>0
    hist = []
    for i,method in enumerate(methods):
        flat = 10*np.log10(sse[0,present]/sse[i,present])
        scene = 10*np.log10(bg[0]/bg[i])
        cost = size[i]-size[0]
        if method!='A':
            assert (cost<=0).all()
        record = dict(method=method,images=n,positive=present.sum(),improved=sum(flat>0),
                      worsened=sum(flat<0),unchanged=sum(flat==0),loss1=sum(flat< -1),
                      loss3=sum(flat< -3),bg_loss01=sum(scene< -.01),bg_loss05=sum(scene< -.05),
                      shorter=sum(cost<0),longer=sum(cost>0),byte_diff=int(cost.sum()))
        for key,x in [('target',flat),('bg',scene),('extra_bytes',cost)]:
            record.update({key+'_'+str(k):v for k,v in zip([0,5,25,50,75,95,100],
                          np.percentile(x,[0,5,25,50,75,95,100]))})
        hist.append(record)
    write_table(out/'distribution.csv',hist)
    print(root.name,n,len(identity),len(methods),'methods')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path)
    args = p.parse_args()
    summarize(args.root,args.out)
