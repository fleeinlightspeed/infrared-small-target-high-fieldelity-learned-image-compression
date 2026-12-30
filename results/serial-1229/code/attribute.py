"""Explain the eight-cell effect without adding overlapping single ablations."""
import json,sys
from itertools import permutations
from report import ROOT,load,read,aligned,vector,save_csv,ratio
from confirm_effects import testid
import numpy as np
# use bit values 4=pointwise, 2=learned actor, 1=Delta, in that order
codes=['W04','W07','W06','W01','E04','E02','E03','E00']
features={4:'point',2:'actor',1:'delta'}
def run(split):
    assert split in ('hold','test')
    ids=[testid(k) if split=='test' else k for k in codes]
    base,ref=load(ids[-1],split)
    n=len(base);assert n==(664 if split=='test' else 64)
    series=[];fixed=None;net=None;est=None
    for i,arm in enumerate(ids):
        path=ROOT/'runs'/arm
        cfg=read(path/split/'config.json');[j]=cfg['jobs']
        spec=next(x for x in cfg['config'] if x['name']==j['policy'])
        assert spec['config']==dict(steps=32,rounds=4,mode='dynamic' if i&2 else 'rule',spatial=True)
        assert j['observation']=='zero' and j['mode']=='roi' and j['stable_ties']
        assert ('refiner' in j)==bool(i&1) and ('weights' in spec)==bool(i&2)
        settings={k:spec[k+'_sha256'] for k in ['templates','world_weights']}
        settings['predictor']=j['sha256']
        if not fixed:fixed=settings
        assert settings==fixed
        if i&1:
            est=est or j['refiner_sha256'];assert est==j['refiner_sha256']
        if i&2:
            net=net or spec['weights_sha256'];assert net==spec['weights_sha256']
        if i!=7:
            c=read(path/'condition.json')
            assert c['world']==('spatial' if i&4 else 'no_point')
            assert not c['no_delta']==bool(i&1)
        l,v=load(arm,split);aligned(l,base,True)
        assert all(w['size']<=t['size'] and not w['reconstructions'] for t,w in zip(l,v))
        series.append(vector(v))
    ids.append('L');series=np.stack([*series,vector(base)])
    gen=np.random.default_rng(1229)
    totals=[series.sum(1)[None]]
    for j in range(40):
        z=gen.integers(0,n,(250,n))
        totals.append(np.stack([np.bincount(t,minlength=n) for t in z])@series.T)
    totals=np.concatenate(totals,0)
    saved=totals[:,[8]]-totals
    gains=ratio(totals[:,[8]],totals)
    def summary(d,ss):
        lo,hi=np.quantile(d[1:],[.025,.975])
        den=saved[:,7];ok=(den>0)
        assert ok[0]
        share=ss[ok]/den[ok];sl,sh=np.quantile(share[1:],[.025,.975])
        return dict(gain=d[0],lo=lo,hi=hi,net_SSE=ss[0],share=share[0],share_lo=sl,share_hi=sh,valid=len(share)-1)
    def diff(i,j,name):
        return dict(first=ids[i],second=ids[j],feature=name,
             **summary(gains[:,j]-gains[:,i],saved[:,j]-saved[:,i]))
    edges=[];parts=[];orders=[];path=[]
    for mask in range(7):
        for bit,name in features.items():
            if not mask&bit:
                edges.append(diff(mask,mask+bit,name))
    assert len(edges)==12
    for perm in permutations(features):
        i=0
        for t,bit in enumerate(perm):
            j=i+bit
            orders.append(dict(seq=' '.join(features[b] for b in perm),slot=t+1,**diff(i,j,features[bit])))
            i=j
    assert len(orders)==18
    total=gains[:,0].copy();st=saved[:,0].copy()
    for seq in [(8,0,'core'),(0,4,'point'),(8,4,'rule_with_point'),(4,7,'add_actor_and_delta'),(8,7,'deployed')]:
        path.append(diff(*seq))
    for bit,name in features.items():
        slices=[i for i in range(8) if not i&bit]
        w=np.array([1/3 if i in (0,7-bit) else 1/6 for i in slices])
        add=np.array(slices)+bit
        d=(gains[:,add]-gains[:,slices])@w
        ss=(saved[:,add]-saved[:,slices])@w
        mx=np.array([q['gain'] for q in orders if q['feature']==name])
        assert abs(mx.mean()-d[0])<1e-10
        parts.append(dict(feature=name,min=mx.min(),max=mx.max(),**summary(d,ss)))
        total+=d;st+=ss
    assert np.allclose(total,gains[:,7],atol=1e-10) and np.allclose(st,saved[:,7])
    for k,rows in [('edges',edges),('order',orders),('average',parts),('path',path)]:
        save_csv(ROOT/('attribution_'+k+'_'+split+'.csv'),rows)
        if k not in ('path','average'):continue
        for r in rows:
            print('{feature} {gain:+.4f} [{lo:+.4f},{hi:+.4f}] SSE {net_SSE:+.1f} {share:.2%} [{share_lo:.2%},{share_hi:.2%}] {valid}'.format(**r))
if __name__=='__main__':run(sys.argv[1])
