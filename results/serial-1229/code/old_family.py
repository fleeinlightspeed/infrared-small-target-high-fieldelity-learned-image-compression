"""Independently recompute earlier held-out scores from archived files. No new codecs."""
from report import ROOT,read,load,aligned,save_csv,vector,compare,ratio
from pathlib import Path
from collections import defaultdict
from check_legacy import hashfile
import numpy as np,csv,sys
origin=ROOT.parent/'strategy-review-1228/evidence'
def recompute():
    folders={'policy':'dynamic-1227/test/test','teacher':'overnight-1227/test_final','z':'overnight-1227/test_z',
             'dagger':'roi-dagger30-1228/run1/test','N01':'roi-random-grpo-1228/primary/N01/test',
             'N02':'roi-random-grpo-1228/primary/N02/test','stop':'roi-random-grpo-1228/primary/stop0950/primary/test'}
    arrays={};scores=[];pairs=[]
    l=load('E01','test')[0]
    for code,folder in folders.items():
        path=origin/folder/'rows.json'
        stamp=hashfile(path)
        group=defaultdict(list)
        for r in read(path):group[r['method']].append(r)
        base=group['L']
        assert len(base)==len(l)==664
        aligned(base,l)
        for m in ('sha','luma_sha','target','predicted','size'):
            assert all(x[m]==y[m] for x,y in zip(base,l)),(code,m)
        for m in ('sse','bg'):
            assert np.allclose(vector(l,m),vector(base,m),atol=1e-7,rtol=1e-10)
        for k,chunk in group.items():
            aligned(base,chunk)
            assert len(chunk)==664
            assert all(abs(sum(o['sse'] for o in r['objects'])-r['sse'])<1.e-5 for r in chunk)
            a=vector(chunk,'size');b=vector(base,'size')
            assert a.sum()<=b.sum() and not np.any(a>b),(code,k,int(sum(a>b)))
            z=compare(base,chunk)
            d=dict(branch=code,method=k,n=len(base),baseline_bytes=int(b.sum()),bytes=int(a.sum()),
                full=ratio((vector(base,'bg')+vector(base)).sum(),(vector(chunk,'bg')+vector(chunk)).sum()),
                bg=ratio(vector(base,'bg').sum(),vector(chunk,'bg').sum()),edits=vector(chunk,'edits').mean(),
                gain=z['delta'],win=z['win'],tie=z['tie'],loss=z['loss'],lo=z['lo'],hi=z['hi'],source=folder,source_sha=stamp)
            scores.append(d)
            arrays[code,k]=chunk
        print(code,len(group),len(group)*len(base),'verified archival rows',' '.join(group) if code in ('dagger','stop') else '')
    def pair(k,x,y):
        if (k,x) not in arrays or (k,y) not in arrays:raise KeyError((k,x,y))
        c=compare(arrays[k,y],arrays[k,x])
        pairs.append(dict(branch=k,candidate=x,reference=y,**c))
    for k in ('C16','C32','G32'):
        pair('teacher',k+'_bc',k+'_rule')
        pair('teacher',k,k+'_bc')
    for a,b in [('Init24','Rule24'),('Distill24','Init24'),('Log24','Distill24'),('S24','Distill24'),
            ('S32','S24'),('R2','S32'),('R4','R2'),('S24','Static24'),('S24','Plain24')]:
        pair('policy',a,b)
    for k in ['N01','N02']:
        for q in ('Best','Stable'):pair(k,q+'_32','Last_32')
    for trial in ['S30','S120','S240']:pair('stop',trial+'_32','S60_32')
    save_csv(ROOT/'legacy664.csv',scores);save_csv(ROOT/'legacy664_pairs.csv',pairs)
    print(len(scores),'historical series',len(pairs),'contrasts')
if __name__=='__main__':recompute()
