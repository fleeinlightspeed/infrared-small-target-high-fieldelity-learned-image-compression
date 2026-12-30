"""Descriptive GT audit only. Multiple targets on one image share one resampling unit."""
from report import ROOT,read,load,save_csv,aligned,ratio,vector
import numpy as np
from collections import defaultdict

def run():
    l,r=load('E01','test')
    h=ROOT.parent/'reduced-followup/roi664'
    vault=defaultdict(list)
    for row in read(h/'rows.json'):vault[row['method']].append(row)
    aligned(l,vault['L'],True)
    keys=['P09','O01','O02','O03','O10','O05']
    values={'L':l,'E01':r}
    for tag in keys:
        key=read(ROOT/'runs'/tag/'historical.json')['reference']
        values[tag]=vault[key];aligned(values[tag],l)
        assert all(t['size']<=u['size'] for t,u in zip(values[tag],l))
    n=len(l);rows=[];frames=[]
    for ix,ref in enumerate(l):
        m={k:v[ix] for k,v in values.items()}
        for tag,s in m.items():
            assert len(s['objects'])==len(ref['objects'])
            assert abs(sum(o['sse'] for o in s['objects'])-s['sse'])<1.e-6
        for j,b in enumerate(ref['objects']):
            obs=dict(frame=ix,name=ref['name'],instance=b['id'],area=b['area'],missing=b['missed'],
                     objects=len(ref['objects']))
            for tag,s in m.items():
                t=s['objects'][j]
                assert all(t[x]==b[x] for x in ('id','area','missed')) and t['sse']>=0
                obs[tag]=t['sse']
            rows.append(obs)
        z=[t['sse']-u['sse'] for t,u in zip(ref['objects'],r[ix]['objects'])]
        frames.append(dict(name=ref['name'],num=len(z),detector_misses=sum(b['missed'] for b in ref['objects']),
             frame_saved=sum(z),objects_better=sum(v>0 for v in z),objects_worse=sum(v<0 for v in z),
             any_one_dB_loss=any(b['sse']>0 and a['sse']>=b['sse']*10**.1 for a,b in zip(r[ix]['objects'],ref['objects'])),
             mixed=bool(max(z)>0 and min(z)<0),win_but_loss=bool(sum(z)>0 and min(z)<0)))
    ref=vector(rows,'L');at=vector(rows,'frame').astype('int64');area=vector(rows,'area')
    missed=vector(rows,'missing').astype(bool)
    groups={'all':np.ones(len(rows),dtype=bool),'overlap':~missed,'miss':missed,'<=16':area<=16,
            '>16':area>16,'single':vector(rows,'objects')==1,'multiple':vector(rows,'objects')>1}
    tabs=[]
    gen=np.random.default_rng(1229)
    reps=gen.integers(0,n,size=(10000,n),dtype=np.int32)
    mult=np.stack([np.bincount(v,minlength=n) for v in reps]).astype('float64')
    for name,mask in groups.items():
        index=at[mask];size=area[mask]
        terms={k:vector(rows,k)[mask] for k in values}
        def pooled(a):return np.bincount(index,weights=a,minlength=n)
        ps={k:pooled(v) for k,v in terms.items()}
        totals={k:mult@v for k,v in ps.items()}
        for tag,x in [('E01','L'),('O01','P09'),('O03','O02'),('O05','O10')]:
            a=terms[x];b=terms[tag];valid=(totals[x]>0)&(totals[tag]>0)
            ss=ratio(totals[x][valid],totals[tag][valid])
            count=np.sum(terms['L']>b);loss=np.sum(terms['L']<b)
            lo,hi=np.quantile(ss,[.025,.975]);d=ratio(a.sum(),b.sum())
            out=dict(arm=tag,source='new' if tag=='E01' else 'archive',ref=x,group=name,
                 images=len(set(index)),objects=len(a),pixels=size.sum(),gain=ratio(terms['L'].sum(),b.sum()),
                 vs_L_better=count,vs_L_worse=loss,
                 instance_gain=ratio((terms['L']/size).sum(),(b/size).sum()),
                 delta=d,lo=lo,hi=hi,better=int((a>b).sum()),same=int((a==b).sum()),worse=int((a<b).sum()),
                 sse_base=a.sum(),sse_end=b.sum(),saved=(a-b).sum(),valid_reps=valid.sum())
            if name=='all' and tag=='E01':
                m=read(ROOT/'runs/E01/test/verified.json')
                assert abs(out['instance_gain']-m['metrics']['instance'])<1.e-9 and abs(out['gain']-m['metrics']['gain'])<1.e-9
            if name=='<=16' and tag=='E01':assert abs(out['instance_gain']-m['metrics']['small'])<1.e-9
            if tag in ('E01','O01'):
                print('{group:9} {arm} {objects} {better}/{same}/{worse} {delta:+.3f} [{lo:+.3f},{hi:+.3f}] Inst {instance_gain:+.3f} saved {saved:.1f}'.format(**out))
            tabs.append(out)
    print('frames:',{key:int(sum(u[key] for u in frames)) for key in ('any_one_dB_loss','mixed','win_but_loss')})
    save_csv(ROOT/'risk/objects_664.csv',rows);save_csv(ROOT/'risk/instances_664.csv',tabs)
    save_csv(ROOT/'risk/multi_object_frames.csv',frames)
if __name__=='__main__':run()
