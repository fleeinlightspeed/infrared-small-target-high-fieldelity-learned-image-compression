"""Matched factorial contrasts, image-paired uncertainty."""
from report import load,aligned,vector,ROOT,save_csv
import numpy as np,json,sys
def contrast(weights,split='hold',seed=1229):
    assert abs(sum(weights.values()))<1e-7
    items=list(weights)
    x=[]
    for i,k in enumerate(items):
        l,r=load(k,split)
        if i==0: base=l
        else: aligned(base,l,True)
        x.append(vector(r))
    def f(t):
        return -10*(np.array(list(weights.values()))@np.log10(t))
    a=np.array(x)
    rng=np.random.default_rng(seed)
    z=f(a.sum(1));loo=f(a.sum(1)[:,None]-a)
    draws=[]
    for _ in range(40):
        ids=rng.integers(0,len(base),(250,len(base)))
        draws.extend(f(a[:,ids].sum(-1)))
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(value=float(z),lo=float(lo),hi=float(hi),loo_lo=float(min(loo)),loo_hi=float(max(loo)),weights=json.dumps(weights))
def factorial(label,a,b,c,d,first,second,split='hold'):
    pairs={first:{a:.5,b:-.5,c:.5,d:-.5},second:{a:.5,b:.5,c:-.5,d:-.5},
           first+'×'+second:{a:1,b:-1,c:-1,d:1}}
    results=[]
    for key,w in pairs.items():
        rec=contrast(w,split)
        results.append(dict(group=label,contrast=key,**rec))
        print(key,'{value:+.4f} [{lo:+.4f},{hi:+.4f}] LOO [{loo_lo:+.4f},{loo_hi:+.4f}]'.format(**rec))
    save_csv(ROOT/('factor_'+label+'.csv'),results)
if __name__=='__main__':
    factorial(*sys.argv[1:])

