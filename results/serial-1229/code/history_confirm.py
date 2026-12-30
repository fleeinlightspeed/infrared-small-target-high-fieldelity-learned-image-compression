"""Confirm reproducibility of the observation diagnosis in archival held-out records."""
import sys
from report import ROOT,read,load,save_csv,aligned,compare,vector,ratio
from collections import defaultdict
import numpy as np
def work():
    root=ROOT.parent/'reduced-followup/roi664'
    l,r=load('E01','test')
    cfg=read(root/'config.json')
    methods=defaultdict(list)
    for row in read(root/'rows.json'):methods[row['method']].append(row)
    aligned(l,methods['L'],True)
    lookup={'O01':'one_joint','O02':'one','O03':'two','O04':'three','O05':'ref','O10':'four','O11B':'three_blocks','P09':'zero_scaled'}
    g=dict(E01=r,L=l)
    table=[]
    for k,z in lookup.items():
        res=read(ROOT/'runs'/k/'historical.json')
        name='R4_roi_'+z
        assert res['reference']==name
        j=next(t for t in cfg['jobs'] if t['name']==name)
        cur=read(ROOT/'runs'/k/'hold/config.json')['jobs'][0]
        assert all(j[x]==cur[x] for x in set(cur)|set(j) if x!='name')
        v=methods[name]
        aligned(l,v)
        assert all(a['size']<=b['size'] for a,b in zip(v,l))
        g[k]=v
    for k,z in [('P09','E01'),('O01','P09'),('O02','P09'),('O01','O02'),('O03','O02'),
                ('O04','O03'),('O11B','O03'),('O10','O03'),('O05','O10'),('O05','O03')]:
        w=g[k];n=compare(g[z],w)
        t=dict(condition=k,reference=z,source='archive',gain=ratio(vector(l).sum(),vector(w).sum()),
               synthesis=vector(w,'reconstructions').mean(),bad=sum(vector(w)>vector(l)),**n)
        table.append(t)
        print(k,z,'{gain:+.4f} Δ {delta:+.4f} [{lo:+.4f},{hi:+.4f}] equal {identical}'.format(**t))
    save_csv(ROOT/'history_confirm.csv',table)
if __name__=='__main__':work()
