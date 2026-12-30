"""Post-hoc paired 2 x 2 using only the existing M07 deployments, no selection."""
import numpy as np
from report import ROOT,load,aligned,save_csv,ratio
from necessity import working
def run():
    names=['X01','X09','X11','X10']
    l,_=load('M07','hold')
    acts,ref=working('M07')
    groups=[l]
    for name in names:
        base,rows=load(name,'hold');aligned(l,base,True)
        actor,job=working(name)
        assert actor==acts
        r=ref.copy()
        if name in ('X11','X10'):
            r.update({key:working('X06')[1][key] for key in ['predictor','sha256']})
        if name in ('X09','X10'):
            r.update({key:working('X09')[1][key] for key in ['refiner','refiner_sha256']})
        else:
            r.pop('refiner'); r.pop('refiner_sha256')
        assert r==job
        groups.append(rows)
    trials=np.random.default_rng(1229).integers(len(l),size=(10000,len(l)))
    counts=np.stack([np.bincount(ids,minlength=len(l)) for ids in trials])
    table=[]
    for key,include in [('all',lambda n:True),('le16',lambda n:n<=16),('gt16',lambda n:n>16)]:
        s=np.array([[sum(v['sse'] for v in r['objects'] if include(v['area'])) for r in group] for group in groups])
        def contrast(x):
            a,b,c,d,e=x.T
            old=ratio(b,c);new=ratio(d,e)
            no=ratio(b,d);yes=ratio(c,e)
            assert np.allclose(new-old,yes-no,rtol=0,atol=1e-12)
            return np.array([ratio(a,b),ratio(a,c),ratio(a,d),ratio(a,e),old,new,no,yes,new-old]).T
        value=contrast(s.sum(axis=1))
        sampled=counts@s.T
        ok=(sampled>0).all(1)
        boot=contrast(sampled[ok])
        for i,component in enumerate(names+['self_delta_orig','self_delta_direct','direct_gain_no_delta','direct_gain_self_delta','interaction']):
            lo,hi=np.quantile(boot[:,i],[.025,.975])
            table.append(dict(targets=key,comparison=component,db=value[i],low=lo,high=hi,draws=int(ok.sum())))
            if i>=4:print(key,component,round(value[i],4),round(lo,4),round(hi,4))
    save_csv(ROOT/'direct_interaction.csv',table)
if __name__=='__main__':run()
