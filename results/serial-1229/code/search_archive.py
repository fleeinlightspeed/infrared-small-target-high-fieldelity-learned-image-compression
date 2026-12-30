"""Audit pre-policy search tables using each image's own source, pixels, SSE and size budget.

This is archival re-scoring. Byte-only fallback is applied after the original
choice. It does not reconstruct candidates rejected by the original source.
"""
from pathlib import Path
from collections import defaultdict
import csv,json,math,hashlib
import numpy as np
from report import ROOT,read,ratio,save_csv
from check_legacy import hashfile
def read_rows(f):
    with open(f,encoding='utf-8-sig') as fp:return list(csv.DictReader(fp))
def load_archive(d):
    name=d.name
    if name in ('poolLocal','poolB'):
        base='L' if name=='poolLocal' else 'B'
        pool=read_rows(d/'decoded.csv')
        decoded={(z['name'],z['sha']):z for z in pool}
        summary=read_rows(d/'budget.csv')
        ds=defaultdict(list)
        for z in read_rows(d/'decisions.csv'):
            r=decoded[(z['name'],z['sha'])]
            assert int(z['bytes'])==int(r['bytes'])
            ds[z['group']].append(r)
        return base,'base',ds,{r['method']:r for r in summary}
    summary=read_rows(d/'summary.csv')
    rows=read_rows(d/'by_image.csv')
    ds=defaultdict(list)
    if name=='combine32':
        for r in rows:ds[r['label']].append(r)
        base='L'
    else:
        for r in rows:
            for z in summary:
                key=z['label']
                n=float(r['n_target_px'])
                psnr=float(r[key+'_psnr'])
                sse=n*255**2*10**(-psnr/10.)
                ds[key].append(dict(name=r['name'],target_px=n,target_sse=sse,bytes=r[key+'_bytes']))
        base=summary[0]['label']
    return base,base,ds,{r['label']:r for r in summary}
def arrays(rs):
    return tuple(np.array([float(r[f]) for r in rs]) for f in ('target_sse','target_px','bytes'))
def process():
    records=[];counts=[];seen={}
    for d in sorted((ROOT.parent/'codec').iterdir()):
        if not d.is_dir():continue
        origin,label,groups,refs=load_archive(d)
        assert origin in {'A','B','L'}
        b=groups[label]
        assert len(b)==32 and len({r['name'] for r in b})==32
        a,n,t=arrays(b)
        if origin in seen:
            u,v,w=seen[origin]
            assert np.array_equal(t,w) and np.array_equal(n,v) and np.allclose(a,u,atol=1e-7)
        else:seen[origin]=(a,n,t)
        assert set(refs)==set(groups)
        for k,items in groups.items():
            assert [r['name'] for r in items]==[r['name'] for r in b]
            x,m,z=arrays(items)
            match=refs[k]
            assert int(match['n'])==len(items) and np.array_equal(m,n)
            assert np.isfinite(x).all() and (x>=0).all() and int(z.sum())==int(match['bytes'])
            p=10*math.log10(255**2*n.sum()/x.sum())
            assert abs(p-float(match['target']))<1e-6,(d,k,p,match['target'])
            accept=z<=t
            q=np.where(accept,x,a)
            r=np.where(accept,z,t)
            records.append(dict(archive=d.name,reference=origin,method=k,n=len(items),target=p,old_gain=ratio(a.sum(),x.sum()),
                    old_bytes=int(z.sum()),base_bytes=int(t.sum()),over=int(sum(~accept)),after_bytes=int(r.sum()),after_gain=ratio(a.sum(),q.sum()),
                    win=int(sum(a-q>1e-7)),tie=int(sum(abs(q-a)<=1e-7)),loss=int(sum(q-a>1e-7))))
        counts.append(dict(name=d.name,reference=origin,methods=len(groups),records=32*len(groups),
                           files={f.name:hashfile(f) for f in sorted(d.glob('*.csv'))}))
    save_csv(ROOT/'search_32.csv',records)
    (ROOT/'search_32_hashes.json').write_text(json.dumps(counts,indent=1))
    print('archival',len(counts),'tables',len(records),'rows',sum(c['records'] for c in counts),'image entries')
    for r in records:
        if r['archive'] in ('factor32','local32') and r['method'].endswith('_raw'):print(r['method'],r['over'],round(r['after_gain'],3))
def night():
    root=ROOT.parent/'night'
    summary=read_rows(root/'summary.csv')
    stats={r['group']:r for r in read_rows(root/'groups.csv') if r['subset']=='all'}
    raw={r['group']:r for r in summary}
    out=[]
    for r in summary:
        k=r['group']
        x=stats[k]
        n=int(x['n_images']);assert n==664 and int(x['pixels'])==28315
        assert abs(float(x['target'])-float(r['target']))<1e-8
        assert int(r['bytes'])==sum(int(r[j]) for j in ('header','y','z'))
        assert abs(8*int(r['bytes'])/(n*256**2)-float(r['bpp']))<1e-10
        for z in ['A','Q']:assert abs(float(r['target'])-float(raw[z]['target'])-float(r['target_vs_'+z]))<1e-8
        out.append(dict(method=k,n=n,bytes=r['bytes'],target=r['target'],vs_L=float(x['target'])-float(raw['L']['target']),vs_A=r['target_vs_A']))
    save_csv(ROOT/'night_checked.csv',out)
    print('night',len(out),'summaries checked, no raw streams used')
if __name__=='__main__':
    process()
    night()
