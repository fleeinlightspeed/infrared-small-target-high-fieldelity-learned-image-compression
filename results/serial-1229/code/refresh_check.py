"""Check requested, logical and actual network calls for each independent repeated-forecast run."""
from report import ROOT,read,load,aligned,save_csv,vector
import numpy as np
import sys
def run(ids):
    al,e=load('E00','hold')
    table=[]
    for name in ids:
        d=ROOT/'runs'/name
        cfg=read(d/'refresh.json')
        raw=read(d/'hold/config.json')
        j=raw['jobs'][0]
        m=read(d/'hold/verified.json')['metrics']
        b,r=load(name,'hold');aligned(b,al,True)
        if name=='F01':aligned(e,r,True)
        assert j['observation']=='zero' and j['stable_ties'] and m['max_synth']==0
        spec=next(t for t in raw['config'] if t['name']==j['policy'])
        assert spec['name']=='R4'
        schedule=cfg['rounds']
        for t in r:
            assert 0<=t['passes']<=schedule and 0<=t['decisions']<=32
            assert t['full_calls']+t['delta_calls']==t.get('joint_calls',0)+int(t['full_calls']>0)
            if cfg['method']=='full': assert t['delta_calls']==0
            if cfg.get('horizon',0):assert t['horizon']==8 and t['passes']==t['decisions']
        a=dict(arm=name,method=cfg['method'],rounds=schedule,horizon=cfg.get('horizon',0) or 32//schedule,
               gain=m['gain'],ms=m['ms'],median_ms=m['ms50'],p90_ms=m['ms90'],worse=m['worse'],actor=m['blocks'],
               full=vector(r,'full_calls').mean(),delta=vector(r,'delta_calls').mean(),
               max_full=max(t['full_calls'] for t in r),max_delta=max(t['delta_calls'] for t in r),
               max_actor=max(t['passes'] for t in r),decisions=m['choices'],kept=m['edits'],reverted=m['L_equal'],synth=m['synth'])
        table.append(a)
        print('{arm} Δ{gain:+.4f} {ms:.1f}ms (median {median_ms:.1f}), full {full:.2f}/{max_full}, delta {delta:.2f}/{max_delta}, actor {actor:.2f}/{max_actor}, edits {kept:.1f}'.format(**a))
    save_csv(ROOT/'refresh.csv',table)
if __name__=='__main__':run(sys.argv[1:])
