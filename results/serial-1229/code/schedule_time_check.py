"""Compare serial timings with image-level paired intervals, no test evaluation."""
from report import ROOT,read,save_csv,load,vector
from check_legacy import hashfile
from collections import Counter
import numpy as np,sys
def run(k):
    result=read(ROOT/'runs'/k/'timings.json')
    assert result['source']==hashfile(ROOT/'code/schedule_time.py')
    allrows=result['rows'];keys=list(result['jobs'])
    assert len(allrows)==512
    stats=[];times={};diffs=[];pred=Counter()
    for j,(a,b) in enumerate(zip(allrows,allrows[1:])):
        if (j+1)%8:
            assert a['name']==b['name']
            pred[a['arm'],b['arm']]+=1
    assert len(pred)==56 and set(pred.values())=={8}
    for tag in keys:
        rows=[r for r in allrows if r['arm']==tag]
        l,z=load(tag,'hold')
        assert len(rows)==64 and Counter(r['pos'] for r in rows)=={i:8 for i in range(8)}
        assert all(r['name']==v['name'] and r['sha']==v['sha'] and r['blocks']==v['passes'] for r,v in zip(rows,z))
        x=vector(rows,'ms');base=vector(rows,'base')
        item=dict(arm=tag,mean=x.mean(),p50=np.median(x),p90=np.percentile(x,90),base=base.mean(),edits_ms=(x-base).mean())
        item.update({name:vector(rows,name).mean() for name in ('edits','blocks','decisions','delta')})
        stats.append(item)
        print('{arm} {mean:.2f} ms / L {base:.2f} edit {edits_ms:.2f}'.format(**item))
        times[tag]=x
    ix=np.random.default_rng(1229).integers(0,64,(10000,64))
    for tag,ref in [(tag,'E00') for tag in keys[1:]]+[('I02','I01'),('I03','I02'),('I05','I01'),('I06','I03'),('I06','E03'),('I01','I04')]:
        y=times[tag]-times[ref];lo,hi=np.quantile(y[ix].mean(1),[.025,.975])
        item=dict(arm=tag,ref=ref,delta=y.mean(),lo=lo,hi=hi,faster=(y<0).sum())
        diffs.append(item)
        if tag in ('I01','I03','I06'): print('{arm}-{ref} {delta:+.2f} [{lo:+.2f},{hi:+.2f}]'.format(**item))
    save_csv(ROOT/'timing_schedule.csv',stats)
    save_csv(ROOT/'timing_schedule_diff.csv',diffs)
if __name__=='__main__':run(sys.argv[1])
