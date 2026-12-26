"""Paired tails and leave-one-image-out influence. Never imported by encoders."""
from analyze import *
from extra import read

def inspect(table):
    p=root/'tables'/table
    summary=json.loads((p/'stats.json').read_text())
    names=summary['names'];first=summary['rows'][0]['label']
    assert len(names)>1
    mapping={s:i for i,s in enumerate(names)}
    obs={}
    def gather(file,kind,out):
        items={(mapping[r['name']],int(r['obj'])):(int(r['area']),int(r['hit']),float(r['mse']))
                       for r in read(file) if r['kind']==kind and r['name'] in mapping}
        assert len(items)==summary['rows'][0]['objects'] and all(q[2]>0 for q in items.values())
        obs[out]=items
    for row in summary['rows']:
        label=row['label']
        if label==first:tag,kind=next(iter(summary['notes'])),'base'
        else:tag,kind=label.rsplit('_',1)
        gather(p/'evaluated'/tag/'objects.csv',kind,label)
    if (p/'versus_A.json').exists():
        gather(run/'originalA/objects.csv','base','A')
    base=obs[first];keys=sorted(base)
    areas=np.array([base[k][0]for k in keys])
    image_id=np.array([k[0]for k in keys])
    reads={t:np.array([b[k][2]for k in keys])for t,b in obs.items()}
    for t,b in obs.items():
        assert b.keys()==base.keys() and all(base[k][:2]==b[k][:2]for k in keys)
    rows=[];outliers=[]
    for ref in [k for k in ('A',first,'Zlocal_raw','TLongZ_raw')if k in obs]:
        for tag,inp in reads.items():
            if tag==ref:continue
            ctrl=reads[ref]
            u,w=[np.bincount(image_id,weights=x*areas)for x in (ctrl,inp)]
            assert len(u)==len(names)
            gain=10*math.log10(u.sum()/w.sum())
            leave=10*np.log10((u.sum()-u)/(w.sum()-w))
            imdelta=10*np.log10(u/w)
            delta=10*np.log10(ctrl/inp)
            low,median,hi=np.percentile(delta,[10,50,90])
            impact=abs(leave-gain);pos=int(impact.argmax())
            summary1=dict(control=ref,label=tag,images=len(names),objects=len(keys),gain=gain,
                          min_omit=float(leave.min()),max_omit=float(leave.max()),largest_shift=float(impact[pos]),
                          influential=names[pos],median_image=float(np.median(imdelta)),
                          p10=float(low),p50=float(median),p90=float(hi),
                          improved=int((delta>=1.).sum()),worse=int((delta<=-1.).sum()),
                          improved_3=int((delta>=3.).sum()),worse_3=int((delta<=-3.).sum()),
                          improved_6=int((delta>=6.).sum()),worse_6=int((delta<=-6.).sum()),
                          improved_any=int((delta>1.e-6).sum()),worse_any=int((delta< -1.e-6).sum()),
                          tail_psnr=float(np.percentile(10*np.log10(65025/inp),5)))
            rows.append(summary1)
            for kind,indices in [('loss',np.argsort(delta,kind='stable')[:5]),('win',np.argsort(-delta,kind='stable')[:5])]:
                for i in indices:
                    if (kind=='win'and delta[i]<=1e-6)or(kind=='loss'and delta[i]>=-1e-6):continue
                    k=keys[i]
                    outliers.append(dict(control=ref,label=tag,relation=kind,name=names[k[0]],obj=k[1],
                           area=base[k][0],hit=base[k][1],before=ctrl[i],after=inp[i],delta=delta[i]))
    output(p/'robustness.csv',rows)
    if outliers:output(p/'tails.csv',outliers)
    (p/'robustness.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
    print(p.name,len(names),'images',len(keys),'objects',len(rows),'paired comparisons')
if __name__=='__main__':
    for t in sys.argv[1:]:inspect(t)
