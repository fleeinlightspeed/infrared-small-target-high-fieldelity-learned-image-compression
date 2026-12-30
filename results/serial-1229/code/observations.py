"""Disentangle the first measured residual, the measured checkpoints and the final check."""
from report import ROOT,read,load,aligned,compare,save_csv
from collections import Counter
from pathlib import Path
import sys,numpy as np
def work():
    root=ROOT/'runs'
    arms=['E00','E03','O01','O02','O03','O04','O05','O06','O07','O08','O09','O10','O11','O11B','O12']
    comparisons=[('O01','P09'),('O01','E00'),('O02','E03'),('O01','O02'),('O03','O02'),('O04','O03'),
                 ('O05','O10'),('O05','O04'),('O06','O01'),('O07','E00'),('O07','O01'),('O08','O02'),('O09','O02'),
                 ('O03','O08'),('O03','O09'),('O10','O03'),('O11','O03'),('O11','O04'),('O11B','O04'),('O12','O01'),('O12','O03')]
    table=[];details=[];g={}
    for k in arms+['P09']:
        d=root/k/'hold'
        if not (d/'verified.json').exists(): continue
        l,r=load(k,'hold')
        if k=='E00':bas=l
        aligned(bas,l,True)
        g[k]=r
        m=read(d/'verified.json')['metrics']
        j=read(d/'config.json')['jobs'][0]
        h=Counter([t['reconstructions'] for t in r])
        table.append(dict(arm=k,mode=j['observation'],refresh=' '.join(map(str,j.get('refresh',[]))),
                     delta='refiner' in j,initial='predictor' in j,gain=m['gain'],ms=m['ms'],synth=m['synth'],
                     synthesis_hist=str(dict(sorted(h.items()))),worse=m['worse'],edits=m['edits'],
                     measured_end=sum(t.get('measured_guard',False) for t in r),
                     unchanged=m['L_equal'],overlong_proposals=m['byte_returns'],bg=m['bg'],full=m['full']))
    for k,z in comparisons:
        if k not in g or z not in g:continue
        c=compare(g[z],g[k])
        details.append(dict(arm=k,ref=z,**c))
        print(k,z,'{delta:+.4f} [{lo:+.4f},{hi:+.4f}] {win}/{tie}/{loss}'.format(**c))
    save_csv(ROOT/'observations.csv',table)
    save_csv(ROOT/'observation_pairs.csv',details)
if __name__=='__main__':work()
