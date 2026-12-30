"""Check bit identity and paired timing on DEV frames. Intervals resample 64 whole frames."""
import sys,numpy as np
from collections import defaultdict,Counter
from report import ROOT,read,load,save_csv
from check_legacy import hashfile
def describe(a):
    return dict(mean=np.mean(a),median=np.median(a),p90=np.quantile(a,.90),p95=np.quantile(a,.95))
def run(k):
    p=ROOT/'runs'/k
    meta=read(p/'info.json')
    assert meta['source']==hashfile(ROOT/'code/latency_paired.py')
    names=meta['names'];n=len(names)
    assert n==len(set(names))==64 and (p/'status').read_text().strip()=='0'
    arms=meta['order'];frm=read(p/'full.json')
    assert len(frm)==4*n and len(set((x['arm'],x['name']) for x in frm))==4*n
    times={};out=[];stats=[]
    for a in arms:
        rows=[t for t in frm if t['arm']==a]
        l,r=load(a,'hold')
        assert len(rows)==n and [t['name'] for t in rows]==[v['name'] for v in r]==names
        assert Counter(x['pos'] for x in rows)=={i:n//4 for i in range(4)}
        assert all(t['sha']==v['sha'] and t['reason']==v['reason'] and t['blocks']==v['passes'] for t,v in zip(rows,r))
        times[a]=np.array([t['ms'] for t in rows])
        times[a+'_L']=np.array([t['L_ms'] for t in rows])
        times[a+'_edit']=times[a]-times[a+'_L']
        stats.append(dict(arm=a,n=n,**describe(times[a]),L_ms=times[a+'_L'].mean(),edit_ms=times[a+'_edit'].mean(),
                          blocks=np.mean([t['blocks'] for t in rows])))
        print('{arm} {mean:.2f} median {median:.2f} p90 {p90:.2f} L {L_ms:.2f} edit {edit_ms:.2f} blocks {blocks:.3f}'.format(**stats[-1]))
    micro=read(p/'micro.json');m=defaultdict(dict)
    for t in micro:
        key=(t['name'],t['arm'],t['i'],t['which'])
        assert t['rep'] not in m[key] and 2<=t['rep']<10 and t['ms']>0
        m[key][t['rep']]=t['ms']
    assert all(len(v)==8 for v in m.values())
    raw=[];block_results=[]
    for scorer in ['learned','rule']:
        avg=[];sums=[]
        for j,nm in enumerate(names):
            arm=arms[j%4]
            cnt=next(x['blocks'] for x in frm if x['arm']==arm and x['name']==nm)
            step=[]
            for ix in range(cnt):
                v=list(m[nm,arm,ix,scorer].values())
                assert len(v)==8
                step.append(np.mean(v))
                raw.append(dict(arm=arm,name=nm,i=ix,scorer=scorer,**describe(v)))
            sums.append(sum(step));avg.append(np.mean(step))
        w=[v['ms'] for v in micro if v['which']==scorer]
        times[scorer]=np.array(avg)
        times[scorer+'_all']=np.array(sums)
        item=dict(scorer=scorer,blocks=len(w)//8,calls=len(w),**describe(w),
                  mean_image_block=np.mean(avg),total_ms=np.mean(sums))
        block_results.append(item)
        print('{scorer} {blocks} blocks {calls} trials mean {mean:.4f} median {median:.4f} p90 {p90:.4f} ms/blk, {total_ms:.3f} total/image'.format(**item))
    assert len(raw)*8==len(micro)
    b=np.random.default_rng(1229).integers(0,n,size=(10000,n))
    for a,c in [('E02','E00'),('E04','E03'),('E03','E00'),('E04','E02'),('E04','E00'),
                ('E02_edit','E00_edit'),('E04_edit','E03_edit'),('rule','learned'),('rule_all','learned_all')]:
        diff=times[a]-times[c]
        lo,hi=np.quantile(diff[b].mean(1),[.025,.975])
        out.append(dict(arm=a,ref=c,mean=diff.mean(),median=np.median(diff),lo=lo,hi=hi,smaller=(diff<0).sum()))
        print('{arm}-{ref} {mean:+.4f} [{lo:+.4f},{hi:+.4f}] {smaller} faster'.format(**out[-1]))
    for name,rows in [('full',stats),('summary',block_results),('per_block',raw),('diff',out)]:
        save_csv(ROOT/('timing_'+name+'.csv'),rows)
if __name__=='__main__':run(sys.argv[1])
