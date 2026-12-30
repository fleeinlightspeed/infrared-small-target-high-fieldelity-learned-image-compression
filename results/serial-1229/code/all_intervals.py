"""Supplementary, post-hoc 38-way simultaneous intervals for fixed weights. Keep primary 8-route analysis separate."""
from report import ROOT,read,load,aligned,vector,ratio,save_csv
from confirm_effects import testid
import numpy as np,sys
def run(split):
    assert split in ('hold','test')
    def key(a):return testid(a) if split=='test' else a
    ref=key('E00')
    l,r=load(ref,split);n=len(l)
    inputs=[read(f) for f in sorted((ROOT/'assets').glob('*-frozen.json'))]
    arms=[key(item['source']) for item in inputs]
    assert len(arms)==len(set(arms))==38 and ref not in arms
    data=[vector(r)]
    for i,a in enumerate(arms):
        assert key(inputs[i]['source'])==a
        base,z=load(a,split);aligned(base,l,True)
        data.append(vector(z))
    data=np.stack(data)
    rng=np.random.default_rng(1229)
    def score(counts):
        m=counts@data.T
        return ratio(m[:,[0]],m[:,1:])
    point=score(np.ones((1,n))).ravel()
    boot=[]
    for _ in range(50):
        draw=rng.integers(n,size=(200,n))
        boot.append(score(np.stack([np.bincount(ix,minlength=n) for ix in draw])))
    arr=np.vstack(boot)
    sd=arr.std(axis=0,ddof=1)
    assert np.min(sd)>0
    z=np.abs((arr-point)/sd).max(1);cut=np.quantile(z,.95)
    lo,hi=np.quantile(arr,[.025,.975],axis=0)
    rows=[]
    for i,k in enumerate(arms):
        v=read(ROOT/'runs'/k/split/'verified.json')
        assert abs(v['metrics']['gain']-ratio(vector(l).sum(),data[i+1].sum()))<1.e-7
        a=dict(arm=k,route=inputs[i]['source'],split=split,ref=ref,gain=v['metrics']['gain'],difference=point[i],
            se=sd[i],lo=lo[i],hi=hi[i],cut=cut,sim_lo=point[i]-cut*sd[i],sim_hi=point[i]+cut*sd[i])
        if k in sys.argv[2:]:print('{arm} {gain:+.4f} diff {difference:+.4f} [{lo:+.4f},{hi:+.4f}] family [{sim_lo:+.4f},{sim_hi:+.4f}]'.format(**a))
        rows.append(a)
    save_csv(ROOT/('all_intervals_'+split+'.csv'),rows)
    print('38 comparisons, critical value',round(float(cut),4),'positive', [r['arm'] for r in rows if r['sim_lo']>0],'above -0.10', [r['arm'] for r in rows if r['sim_lo']>=-.1])
if __name__=='__main__':run(sys.argv[1])
