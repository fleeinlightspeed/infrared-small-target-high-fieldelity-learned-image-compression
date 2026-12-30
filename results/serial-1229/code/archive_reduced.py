"""Recalculate all archived development ablation cells. Keep limits and holdouts separate."""
from report import ROOT,read,vector,aligned,save_csv,compare,load
from check_legacy import hashfile
from collections import defaultdict
from pathlib import Path
import sys,math,json,numpy as np
def run(split='dev'):
    cur=load('E00','hold')[0]
    rows=[]
    for f in sorted(ROOT.parent.glob('reduced-*/*/summary.json')):
        d=f.parent
        c=read(d/'config.json')
        n=len(c['names'])
        if (n==664)!=(split=='test'):continue
        summary=read(f)
        data=read(d/'rows.json')
        groups=defaultdict(list)
        for r in data:groups[r['method']].append(r)
        l=groups['L'];expected={'L',*summary.keys()}
        assert set(groups)==expected and len(l)==n and c['names']==[v['name'] for v in l]
        if n==64:aligned(cur,l,True)
        jobs={r['name']:r for r in c.get('jobs',[])}
        digest=hashfile(d/'rows.json')
        for k,r in groups.items():
            if k=='L':continue
            aligned(l,r)
            assert len(r)==n and sum(t['size'] for t in r)==summary[k]['bytes']
            oversize=sum(a['size']>b['size'] for a,b in zip(r,l))
            assert oversize==0
            delta=10*math.log10(sum(vector(l))/sum(vector(r)))
            assert abs(delta-summary[k]['gain'])<1e-8,(k,delta,summary[k]['gain'])
            t=jobs.get(k,{})
            mode=t.get('mode','legacy')
            rows.append(dict(folder=d.parent.name,series=d.name,method=k,group=c['split'],n=n,
                roi_only=mode=='roi',mode=mode,obs=t.get('observation',''),policy=t.get('policy',''),
                gain=delta,worse=int(sum(vector(r)>vector(l))),bytes=sum(a['size'] for a in r),oversize=oversize,
                mean_synth=vector(r,'reconstructions').mean(),mean_ms=1000*vector(r,'seconds').mean(),
                edits=vector(r,'edits').mean(),source=digest,job=json.dumps(t,sort_keys=True)))
    save_csv(ROOT/('archive_reduced_'+split+'.csv'),rows)
    for n in sorted({d['n'] for d in rows}):
        ts=[d for d in rows if d['n']==n]
        print('archive',n,len(ts),'cells',sum(y['roi_only'] for y in ts),'ROI,',len(set(y['series'] for y in ts)),'series')
if __name__=='__main__':run(*sys.argv[1:])
