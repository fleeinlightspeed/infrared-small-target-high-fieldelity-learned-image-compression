"""Secondary diagnostics on exactly the primary table's images, kept separate from selection."""
from analyze import *
from collections import defaultdict
def read(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def compare(pth):
    p=root/'tables'/pth
    info=json.loads((p/'stats.json').read_text())
    ordered=info['names'];n=len(ordered)
    valid=set(ordered)
    pos={name:i for i,name in enumerate(ordered)}
    candidates=read(p/'candidates.csv')
    methods=sorted(set(x['tag']for x in candidates))
    ref=info['rows'][0]['label'];origin=methods[0]
    obs={}
    idx=np.random.default_rng(20261226).integers(n,size=(5000,n))
    for tag in methods:
        for row in read(run/tag/'objects.csv'):
            if row['name'] not in valid:continue
            key=tag+'_'+row['kind']
            if row['kind']=='base':
                if tag!=origin:continue
                key=ref
            if key=='Zlocal_cap':continue
            ind=(row['name'],int(row['obj']))
            assert ind not in obs.setdefault(key,{})
            obs[key][ind]=(int(row['area']),int(row['hit']),float(row['mse']))
    rows=[];base=obs[ref]
    for subset,condition in [('全部',lambda a,h:True),('命中',lambda a,h:h==1),('漏检',lambda a,h:h==0),('不超过16像素',lambda a,h:a<=16),('超过16像素',lambda a,h:a>16)]:
        keep=[i for i,(a,h,_)in base.items() if condition(a,h)]
        if not keep:continue
        inst0=np.zeros(n);sse0=np.zeros(n)
        for k in keep:
            a,h,mse=base[k];i=pos[k[0]]
            inst0[i]+=mse;sse0[i]+=a*mse
        for label,items in obs.items():
            assert base.keys()==items.keys()
            inst=np.zeros(n);sse=np.zeros(n);px=0
            for k in keep:
                a,h,mse=items[k];i=pos[k[0]]
                assert (a,h)==base[k][:2]
                inst[i]+=mse;sse[i]+=a*mse;px+=a
            cover=np.count_nonzero(inst0)
            def delta(b,y):
                if cover<2:return (None,None)
                m0=b[idx].sum(1);m1=y[idx].sum(1)
                good=(m0>0)&(m1>0)
                return ci(10*np.log10(m0[good]/m1[good]))
            c1,c2=delta(inst0,inst);d1,d2=delta(sse0,sse)
            rows.append(dict(label=label,subset=subset,images=int(cover),n=len(keep),pixels=px,
                instance=ps(inst.sum(),len(keep)),instance_gain=10*np.log10(inst0.sum()/inst.sum()),inst_lo=c1,inst_hi=c2,
                target=ps(sse.sum(),px),target_gain=10*np.log10(sse0.sum()/sse.sum()),target_lo=d1,target_hi=d2))
    output(p/'subgroups.csv',rows)
    groups=defaultdict(lambda:defaultdict(list))
    for x in candidates:groups[x['tag']][x['name']].append(x)
    gates=[]
    for tag,g in groups.items():
        assert len(g)==n
        def count(*ks):
            return len([1 for seq in g.values()if any(all(int(t[k])for k in ks)for t in seq)])
        last=[x for r in g.values()for x in r if int(x['raw'])==1];assert len(last)==n
        gates.append(dict(tag=tag,n=n,distinct_trials=sum(len(x)for x in g.values()),size=count('size_ok'),
            full=count('error_ok'),both=count('size_ok','error_ok'),pred=count('pred_better'),
            all_three=count('size_ok','error_ok','pred_better'),used=count('cap'),
            raw_size=sum(int(x['size_ok'])for x in last),raw_full=sum(int(x['error_ok'])for x in last),
            raw_better=sum(int(x['pred_better'])for x in last),raw_median_dy=float(np.median([float(x['dy'])for x in last])),
            raw_max_growth=max(int(x['delta_bytes'])for x in last),raw_min_growth=min(int(x['delta_bytes'])for x in last),
            raw_extra100=sum(int(x['delta_bytes'])>=100 for x in last)))
    output(p/'gates.csv',gates)
    summary={r['label']:r for r in info['rows']}
    for r in rows:
        if r['subset']=='全部':
            assert abs(summary[r['label']]['target']-r['target'])<1e-7
            assert abs(summary[r['label']]['instance']-r['instance'])<1e-7
    (p/'details.json').write_text(json.dumps(dict(subgroups=rows,gates=gates),allow_nan=False,indent=1))
    print(pth,n,len(base),'objects',len(groups),'methods verified')
if __name__=='__main__':
    for p in sys.argv[1:]:compare(p)
