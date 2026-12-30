"""Fixed quartiles using the untouched L reference only."""
from report import load,aligned,vector,ROOT,save_csv,ratio
import numpy as np,sys
def strata(a,b,split='hold',verbose=True):
    l,x=load(a,split)
    l2,y=load(b,split)
    aligned(l,l2,True)
    rows=[]
    for k in ('sse','target','size'):
        z=vector(l,k)
        for j,ids in enumerate(np.array_split(np.argsort(z,kind='stable'),4)):
            u,v=vector(x)[ids],vector(y)[ids]
            item=dict(reference=a,arm=b,split=split,field=k,quartile=j+1,n=len(ids),min=float(min(z[ids])),max=float(max(z[ids])),
                      delta=float(ratio(sum(u),sum(v))),saved_sse=float(sum(u-v)),
                      wins=int(sum(u>v)),losses=int(sum(u<v)))
            rows.append(item)
            if verbose and k=='sse':print(k,j+1,'dB %+.3f saved %+.2f W/L %d/%d'%(item['delta'],item['saved_sse'],item['wins'],item['losses']))
    save_csv(ROOT/('strata_%s_%s_%s.csv'%(a,b,split)),rows)
    return rows
if __name__=='__main__':
    strata(*sys.argv[1:])

