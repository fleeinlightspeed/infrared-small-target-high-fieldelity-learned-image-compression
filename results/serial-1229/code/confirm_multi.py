"""Paired seed estimates, resampling image IDs jointly across seed pairs, with an extra sensitivity interval."""
import json,sys
from pathlib import Path
import numpy as np
from report import ROOT,read,load,vector,aligned,save_csv
def audit(a,b,split):
    assert len(a)==len(b)==3
    bas=load(a[0],split)[0]
    def mat(ids):
        out=[]
        for k in ids:
            l,r=load(k,split)
            aligned(l,bas,True)
            aligned(l,r)
            out.append(vector(r))
        return np.array(out)
    left,right=mat(a),mat(b)
    n=left.shape[1]
    rng=np.random.default_rng(1229)
    rng2=np.random.default_rng(1229+7)
    both=[];image=[];loss=[]
    for _ in range(50):
        index=rng.integers(0,n,(200,n))
        seeds=rng2.integers(0,3,(3,200))
        arr=10*np.log10(right[:,index].sum(2)/left[:,index].sum(2))
        image.extend(arr.mean(0))
        both.extend(arr[seeds,np.arange(200)].mean(0))
        loss.extend((((left>vector(bas))*1.-(right>vector(bas))*1.)[:,index].mean(2)).mean(0))
    def q(x): return list(map(float,np.quantile(x,[.025,.975])))
    lo,hi=q(image);l,h=q(both);low,high=q(loss)
    v=10*np.log10(right.sum(1)/left.sum(1))
    g=10*np.log10(vector(bas).sum()/left.sum(1))
    d=dict(arms=' '.join(a),reference=' '.join(b),split=split,gain=float(g.mean()),sd=float(g.std(ddof=1)),
           gain1=g[0],gain2=g[1],gain3=g[2],diff=float(v.mean()),sd_diff=float(v.std(ddof=1)),lo=lo,hi=hi,
           diff1=v[0],diff2=v[1],diff3=v[2],both_lo=l,both_hi=h,
           pass_img=lo>=-.1,pass_both=l>=-.1,loss_left=(left>vector(bas)).mean(),loss_right=(right>vector(bas)).mean(),
           change_lo=low,change_hi=high)
    return d
def main(split):
    assert split in ('hold','test')
    code='C' if split=='test' else ''
    lines={'old':['E01' if code else 'E00']*3,'rule':[code+('04' if code else 'E04')]*3,
           'bc':['T01','T05','T06'],'direct':['U08','U18','U19'],
           'whole':['U15','M03','M06'],'long':['M07','M08','M09']}
    if code:
        for k in ('bc','direct','whole','long'):
            lines[k]=[code+x for x in lines[k]]
    jobs=[(a,'old') for a in ('bc','direct','whole','long')]+[('whole','direct'),('long','direct'),('direct','bc'),
          ('direct','rule'),('whole','bc'),('long','whole'),('bc','rule'),('whole','rule')]
    rows=[]
    for k,q in jobs:
        if not all((ROOT/'runs'/x/split/'verified.json').exists() for x in lines[k]+lines[q]):continue
        result=audit(lines[k],lines[q],split)
        rows.append(dict(left=k,right=q,**result))
        print(k,q,'{gain:+.4f} {diff:+.4f} [{lo:+.4f},{hi:+.4f}] both [{both_lo:+.4f},{both_hi:+.4f}]'.format(**result))
    save_csv(ROOT/('multi_'+split+'.csv'),rows)
if __name__=='__main__':main(sys.argv[1])
