"""Aggregate same-design replications without treating n images × s seeds as independent."""
from report import ROOT,read,load,aligned,vector,save_csv
import numpy as np,sys,json

def measure(left,right,split='hold'):
    assert len(left)==len(right)
    def series(arm):
        nonlocal base
        l,r=load(arm,split)
        if base is None: base=l
        else: aligned(l,base,True)
        aligned(l,r)
        return vector(r)
    base=None
    a=np.array([series(k) for k in left]);b=np.array([series(k) for k in right])
    rng=np.random.default_rng(1229)
    def compare(u,v): return 10*np.log10(v/u)
    gains=compare(a.sum(1),vector(base).sum())
    deltas=compare(a.sum(1),b.sum(1))
    n=a.shape[1]
    draws=[]
    for _ in range(50):
        ids=rng.integers(0,n,(200,n))
        draws.extend(compare(a[:,ids].sum(2),b[:,ids].sum(2)).mean(0))
    lo,hi=np.quantile(draws,[.025,.975])
    record=dict(left=left,right=right,gains=gains.tolist(),deltas=deltas.tolist(),gain=float(gains.mean()),
                gain_sd=float(gains.std(ddof=1)),delta=float(deltas.mean()),delta_sd=float(deltas.std(ddof=1)),
                img_lo=float(lo),img_hi=float(hi),split=split,seeds=len(left))
    (ROOT/('seeds_'+'_'.join(left)+'_vs_'+'_'.join(right)+'.json')).write_text(json.dumps(record,indent=1))
    print(left,'vs',right,np.round(gains,4),np.round(deltas,4))
    print('mean {gain:+.4f} seed SD {gain_sd:.4f} paired {delta:+.4f} SD {delta_sd:.4f} image interval [{img_lo:+.4f},{img_hi:+.4f}]'.format(**record))
    return record
if __name__=='__main__':
    measure(sys.argv[1].split(','),sys.argv[2].split(','),*sys.argv[3:])

