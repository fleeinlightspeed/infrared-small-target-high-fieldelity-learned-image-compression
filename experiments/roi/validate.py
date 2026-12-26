from summarize import *
import hashlib
from PIL import Image
import random
root=Path('server96')
out=Path('experiment')
out.mkdir(exist_ok=True)
summaryrows=[]
pairs=[]
chosen={}
for folder in sys.argv[1:]:
    folder=Path(folder)
    for k in ['song','kao','jin']:
        tables=table(folder,k)
        for d,modes in tables.items():
            if folder.name=='main' and (Path('uniform')/f'{k}.csv').exists():
                extra=table(Path('uniform'),k)[d]
                modes.update(extra)
            ix=set(modes['full'])
            assert chosen.setdefault(d,ix)==ix
            assert ix==set(random.Random(202603).sample(range(len(data[d])),len(ix)))
            stat=list(summary(k,d,modes))
            summaryrows.extend(stat)
            def vals(t):return np.array([modes[t][i] for i in sorted(ix)]).T
            A=vals('roi')
            for m in modes:
                if m=='roi':continue
                B=vals(m)
                boot=np.random.default_rng(420).integers(len(ix),size=(5000,len(ix)))
                ci=np.percentile(10*np.log10(B[-1][boot].sum(1)/A[-1][boot].sum(1)),[2.5,97.5])
                def ps(v):return 10*np.log10(65025*np.array([v[1].sum(),(v[0]-v[1]).sum(),v[0].sum()])/np.array([v[-1].sum(),(v[-2]-v[-1]).sum(),v[-2].sum()]))
                dt,db,da=ps(A)-ps(B)
                pairs.append(dict(model=k,dataset=d,against=m,count=len(ix),
                                  delta_bpp_pct=100*(A[2].sum()/B[2].sum()-1),target_db=dt,lo=ci[0],hi=ci[1],
                                  bg_db=db,all_db=da,target_mse_pct=100*(A[-1].sum()/B[-1].sum()-1),
                                  wins=int((A[-1]<B[-1]).sum()),ties=int((A[-1]==B[-1]).sum())))
                print(k,d,m,*(round(float(x),4) for x in list(pairs[-1].values())[4:]))
manifest={}
for d,ids in chosen.items():
    manifest[d]={}
    for i in sorted(ids):
        r=data[d][i].copy()
        for part in ('src','mask'):
            f=root/r[part]
            x=np.array(Image.open(f).convert('RGB' if part=='src' else 'L'))
            r[part+'_sha256']=hashlib.sha256(x.tobytes()).hexdigest()
            if d=="NUDT" and Path("matched").is_dir():assert np.array_equal(x,np.asarray(Image.open(Path('matched')/r[part]).convert('RGB' if part=='src' else 'L')))
        manifest[d][i]=r
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
for name,rows in [('results',summaryrows),('paired',pairs)]:
    with (out/(name+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print('verified',sum(r['images'] for r in summaryrows),'packets')
