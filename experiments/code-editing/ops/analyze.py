"""Offline paired rate/target comparison. Nested resampling unit = image, all pixels retained."""
import math,csv,sys,json,hashlib
import numpy as np
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parents[1];run=root/'runs'
def load(tag):
 p=run/tag
 d={}
 with open(p/'results.csv',encoding='utf-8-sig')as f:
  for a in csv.DictReader(f):
   for k in ['target_sse','target_px','bg_sse','instance_mse_sum','object_count','small_count','small_mse_sum','miss_count','miss_mse_sum','seconds','dy','dz','bytes','step','baseline','delta_bytes']:a[k]=float(a[k])
   kind=a['kind'];name=a['name'];assert name not in d.setdefault(kind,{})
   d[kind][name]=a
 return d
def v(a,k):return np.array([x[k] for x in a],dtype=np.float64)
def ps(s,n):return 10*math.log10(65025*n/s)if s>0 and n>0 else None
def ci(delta):
 if len(delta)==0:return [None,None]
 return [float(i) for i in np.percentile(delta,[2.5,97.5])]
def summarize(rows,base,idx,label):
 n=len(rows)
 base_bits=sum(v(base,'bytes'))
 r=v(rows,'bytes');s=v(rows,'target_sse');b=v(rows,'bg_sse');p=v(rows,'target_px')
 assert all(r0['name']==r1['name'] and r0['target_px']==r1['target_px']for r0,r1 in zip(rows,base))
 s0=v(base,'target_sse');b0=v(base,'bg_sse');r0=v(base,'bytes')
 gain=10*np.log10(s0.sum()/s.sum())
 bits=(r.sum()/base_bits-1)*100.
 ci_gain=ci(10*np.log10(s0[idx].sum(1)/s[idx].sum(1))) if n>1 else [None,None]
 ci_bg=ci(10*np.log10(b0[idx].sum(1)/b[idx].sum(1))) if n>1 else [None,None]
 ci_bytes=ci(100*(r[idx].sum(1)/r0[idx].sum(1)-1)) if n>1 else [None,None]
 winner=np.array([a['sha']==b['sha'] for a,b in zip(rows,base)])
 return dict(label=label,n=n,objects=int(v(rows,'object_count').sum()),target_px=int(p.sum()),bytes=int(r.sum()),bpp=r.sum()*8/(65536*n),
             rate_pct=bits,rate_lo=ci_bytes[0],rate_hi=ci_bytes[1],
             target=ps(s.sum(),p.sum()),target_gain=gain,target_lo=ci_gain[0],target_hi=ci_gain[1],
             instance=ps(v(rows,'instance_mse_sum').sum(),v(rows,'object_count').sum()),
             bg=ps(b.sum(),65536*n-p.sum()),bg_gain=10*np.log10(b0.sum()/b.sum()),bg_lo=ci_bg[0],bg_hi=ci_bg[1],
             full=ps(b.sum()+s.sum(),65536*n),small_n=int(v(rows,'small_count').sum()),small_psnr=ps(v(rows,'small_mse_sum').sum(),v(rows,'small_count').sum()),
             miss_n=int(v(rows,'miss_count').sum()),miss_psnr=ps(v(rows,'miss_mse_sum').sum(),v(rows,'miss_count').sum()),
             shorter=int((r<r0).sum()),same=int((r==r0).sum()),longer=int((r>r0).sum()),base_stream=int(winner.sum()),
             improved=int((s<s0-1.e-6).sum()),worse=int((s>s0+1.e-6).sum()),median_gain=float(np.median(10*np.log10(s0/s))),
             median_dy=float(np.median(v(rows,'dy'))),max_extra=int((r-r0).max()),min_extra=int((r-r0).min()))
def output(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def aggregate(pth,tags):
 d={tag:load(tag)for tag in tags}
 common=set.intersection(*(set(a['base'])for a in d.values()))
 names=[n for n in (root/'inputs/test.txt').read_text().splitlines()if n in common]
 assert names and len(common)==len(names)
 idx=np.random.default_rng(20261226).integers(0,len(names),size=(5000,len(names)))
 f=next(iter(d.values()))['base'];base=[f[n]for n in names];arch=base[0]['arch']
 assert all(x['base'][n]['sha']==f[n]['sha'] and x['base'][n]['arch']==arch for x in d.values() for n in names)
 out={arch:base}; t={}
 for tag,a in d.items():
  for kind,b in a.items():
   if kind=='base' or ('Zlocal' in tag and kind=='cap'):continue
   lab=tag+'_'+kind
   out[lab]=[b[n]for n in names]
   if kind=='cap':assert all(x['delta_bytes']<=0 for x in out[lab])
  t[tag]=dict(n=len(names),mean_opt=float(np.mean([a['raw'][n]['seconds'] for n in names])),selected_steps=dict(sorted(Counter(int(a['cap'][n]['step'])for n in names).items())))
 rows=[summarize(seq,base,idx,k)for k,seq in out.items()]
 pairs=[]
 for left,A in out.items():
  for right,B in out.items():
   if right==left:continue
   aa=v(A,'target_sse');bb=v(B,'target_sse')
   ints=ci(10*np.log10(aa[idx].sum(1)/bb[idx].sum(1))) if len(names)>1 else [None,None]
   pairs.append(dict(before=left,after=right,gain_db=10*np.log10(aa.sum()/bb.sum()),lo=ints[0],hi=ints[1],
                    bytes_pct=100*(v(B,'bytes').sum()/v(A,'bytes').sum()-1)))
 detail=[]
 for n in names:
  tmp={'name':n,'n_target_px':f[n]['target_px']}
  for tag,a in out.items():
   r=a[names.index(n)];tmp.update({tag+'_bytes':int(r['bytes']),tag+'_psnr':ps(r['target_sse'],r['target_px']),tag+'_step':int(r['step'])})
  detail.append(tmp)
 pth.mkdir(parents=True,exist_ok=True)
 output(pth/'summary.csv',rows);output(pth/'paired.csv',pairs);output(pth/'by_image.csv',detail)
 (pth/'stats.json').write_text(json.dumps(dict(rows=rows,pairs=pairs,notes=t,names=names),indent=1,allow_nan=False))
 for r in rows:
  print(r['label'],r['n'],'target %.3f (%+.3f) bg %.3f bpp %.6f (%+.2f%%)'%(r['target'],r['target_gain'],r['bg'],r['bpp'],r['rate_pct']), 'over',r['longer'],'base',r['base_stream'])
 return rows
if __name__=='__main__':aggregate(root/'tables'/sys.argv[1],sys.argv[2:])
