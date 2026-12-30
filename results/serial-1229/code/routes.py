"""Fixed route-level paired comparisons with optional simultaneous intervals.

The deployment reference is fixed, not retrained per bootstrap sample. The
same image indices are used across methods and seeds. Each estimate averages
seed-specific, pooled log ratios. No mixture of per-image choices is scored.
"""
import sys,csv
import numpy as np
from report import ROOT,load,aligned,save_csv,read,vector,ratio
from confirm_effects import testid
GROUPS={
    'rule':['E04'], 'bc':['T01','T05','T06'], 'direct':['U08','U18','U19'],
    'whole':['U15','M03','M06'], 'long':['M07','M08','M09'],
    's24':['I01'],'r2':['I03'],'r2_plain':['I06']
}
UPDATES=dict(rule=0,bc=666,direct=1036,whole=3374,long=3374,s24=3374,r2=3374,r2_plain=3374)
def main(split):
    assert split in ('hold','test')
    ext=lambda k:k if split=='hold' else testid(k)
    key=ext('E00')
    l,r=load(key,split)
    ref=vector(r);base=vector(l)
    n=len(base)
    g=[];times=[];costs=[];extra=[]
    cost={x['arm']:x for x in csv.DictReader((ROOT/'action_cost.csv').open(encoding='utf-8-sig'))}
    for label,ids in GROUPS.items():
        rows=[];ms=[];sec=[]
        for x in ids:
            k=ext(x);ll,v=load(k,split)
            aligned(l,ll,True)
            m=read(ROOT/'runs'/k/split/'verified.json')['metrics']
            assert m['synth']==m['max_synth']==m['oversize']==0
            rows.append(vector(v))
            ms.append(m['ms'])
            c=cost[x if x in cost else 'E00']
            assert UPDATES[label]==int(c['updates'])
            sec.append(float(c['training_s']))
        g.append(np.array(rows if len(ids)==3 else rows*3))
        times.append(np.mean(ms));costs.append(np.mean(sec))
    g=np.array(g)
    assert g.shape==(len(GROUPS),3,n)
    def d(g,ref):return ratio(ref.sum(),g.sum(2)).mean(1)
    effect=d(g,ref)
    theta=ratio(base.sum(),g.sum(2))
    assert np.max(abs(theta.mean(1)-ratio(base.sum(),ref.sum())-effect))<1e-8
    loo=ratio(ref.sum()-ref,g.sum(2,keepdims=True)-g).mean(1)
    rng=np.random.default_rng(1229)
    bs=np.empty((10000,len(GROUPS)))
    for j in range(0,10000,200):
        ix=rng.integers(0,n,(200,n))
        count=np.stack([np.bincount(t,minlength=n) for t in ix])
        num=count@ref
        denom=(count@g.reshape(-1,n).T).reshape(200,len(GROUPS),3)
        bs[j:j+200]=ratio(num[:,None,None],denom).mean(2)
    sd=bs.std(0,ddof=1)
    assert np.all(sd>0)
    z=np.quantile(np.max(abs((bs-effect)/sd),axis=1),.95)
    lo,hi=np.quantile(bs,[.025,.975],axis=0)
    stat=[]
    for j,(label,ids) in enumerate(GROUPS.items()):
        item=dict(route=label,ids=' '.join(map(ext,ids)),split=split,reference=key,
            seeds=len(ids),updates=UPDATES[label],training_s=costs[j],ms=times[j],gain=theta[j].mean(),
            train_sd=theta[j].std(ddof=1) if len(ids)>1 else None,delta=effect[j],lo=lo[j],hi=hi[j],
            joint_lo=effect[j]-z*sd[j],joint_hi=effect[j]+z*sd[j],simultaneous_multiplier=z,
            loo_min=loo[j].min(),loo_max=loo[j].max(),
            win=(g[j]<ref).sum(1).mean(),tie=(g[j]==ref).sum(1).mean(),loss=(g[j]>ref).sum(1).mean(),
            worse_L=(g[j]>base).sum(1).mean(),same_L=(g[j]==base).sum(1).mean(),
            worse_L_1dB=(g[j]>=base*10**.1).sum(1).mean())
        stat.append(item)
        print('{route} {gain:+.4f} / {delta:+.4f} [{lo:+.4f},{hi:+.4f}] family [{joint_lo:+.4f},{joint_hi:+.4f}]'.format(**item))
    for f in ['sse','target','size']:
        v=vector(l,f)
        for j,ix in enumerate(np.array_split(v.argsort(kind='stable'),4)):
            gain=ratio(base[ix].sum(),g[:,:,ix].sum(2)).mean(1)
            diff=d(g[:,:,ix],ref[ix])
            for u,(label,ids) in enumerate(GROUPS.items()):
                extra.append(dict(route=label,split=split,ids=' '.join(map(ext,ids)),feature=f,quartile=j+1,
                    lo=min(v[ix]),hi=max(v[ix]),images=len(ix),gain=gain[u],delta=diff[u],
                    ref_gain=ratio(base[ix].sum(),ref[ix].sum()),extra_sse=g[u][:,ix].sum(1).mean()-ref[ix].sum(),
                    worse_L=(g[u][:,ix]>base[ix]).sum(1).mean(),worse_ref=(g[u][:,ix]>ref[ix]).sum(1).mean()))
    save_csv(ROOT/('routes_'+split+'.csv'),stat)
    save_csv(ROOT/('routes_strata_'+split+'.csv'),extra)
    for i,row in enumerate(stat):
        for k in ('sse','target','size'):
            pieces=[p for p in extra if p['route']==row['route'] and p['feature']==k]
            assert len(pieces)==4 and sum(t['images'] for t in pieces)==n
            assert abs(sum(t['extra_sse'] for t in pieces)-(g[i].sum(1).mean()-ref.sum()))<1e-5
    p=ROOT/('multi_'+split+'.csv')
    if p.is_file():
        for row in csv.DictReader(p.open(encoding='utf-8-sig')):
            if row['right']!='old':continue
            t=next(a for a in stat if a['route']==row['left'])
            for f in ('gain','lo','hi'):assert abs(t[f]-float(row[f]))<1e-6
if __name__=='__main__':main(sys.argv[1])

