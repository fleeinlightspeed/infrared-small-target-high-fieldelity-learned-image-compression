from pathlib import Path
import json,hashlib,csv,math
import numpy as np
base=Path(__file__).resolve().parent

def save(name,rows):
    with (base/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)

def read(p):
    with p.open() as f: return list(csv.DictReader(f))

def psnr(mse): return 10*np.log10(255.**2/mse)

def paired(ref,vals):
    indexes=np.random.default_rng(42).integers(0,len(vals),size=(5000,len(vals)))
    delta=10*np.log10(ref[indexes].sum(1)/vals[indexes].sum(1))
    return np.percentile(delta,[2.5,97.5])

history=[]
summary=[]
comparisons=[]
records={}
sizes=[]
images=[]
objects=[]
miss=json.loads((base/'misses.json').read_text())
coverage=[]
for g in 'ADIJKLMNOPQ':
    root=base.parent/'sft_acdef' if g in 'AD' else (base.parent/'prompt_ijk' if g in 'IJK' else (base.parent/'drop_lm' if g in 'LM' else (base.parent/'guard_no' if g in 'NO' else base)))
    logs=[dict(group=g,**json.loads(s[2:])) for s in (root/f'{g}.log').read_text().splitlines() if s.startswith(g+' {')]
    final={r['epoch']:r for r in logs}
    assert set(final)==set(range(1,101))
    history.extend(final[i] for i in range(1,101))
    assert len(list((root/g).glob('epoch_???.pt')))==10
    folder=root/g/'eval_100'
    im=read(folder/'images.csv')
    obj=read(folder/'objects.csv')
    assert len(im)==664 and len(obj)==945
    names=[r['name'] for r in im]
    ids=[(r['name'],int(r['object']),int(r['pixels'])) for r in obj]
    if g=='A': base_names,base_ids=names,ids
    assert names==base_names and ids==base_ids and len(set(names))==len(im)
    for row in im:
        stream=(folder/(Path(row['name']).stem+'.flx')).read_bytes()
        assert len(stream)==int(row['bytes'])==sum(int(row[k]) for k in ['y','z','header'])
        assert hashlib.sha256(stream).hexdigest()==row['sha']
    images.extend(im)
    objects.extend(obj)
    columns=lambda rows,key:np.array([float(r[key]) for r in rows])
    sse=columns(im,'target_sse')
    background=columns(im,'bg_sse')
    nt=columns(im,'target_px').sum()
    nb=len(im)*65536-nt
    size=int(columns(im,'bytes').sum())
    error=columns(obj,'mse')
    area=columns(obj,'pixels')
    assert np.isclose(error@area,sse.sum()) and area.sum()==nt
    per_image=np.zeros(len(im))
    np.add.at(per_image,[names.index(o['name']) for o in obj],error)
    rec=dict(group=g,bytes=size,bpp=size*8/(nt+nb),instance_psnr=psnr(error.mean()),
             target_psnr=psnr(sse.sum()/nt),bg_psnr=psnr(background.sum()/nb),
             full_psnr=psnr((sse.sum()+background.sum())/(nt+nb)))
    summary.append(rec)
    missed=np.array([name in miss['images'] for name in names])
    missed_obj=np.array([[name,j] in miss['objects'] for name,j,_ in ids])
    for subset,sel in [('miss',missed),('covered',~missed)]:
        subset_nt=columns(im,'target_px')[sel].sum()
        pick=missed_obj if subset=='miss' else ~missed_obj
        coverage.append(dict(group=g,subset=subset,images=int(sel.sum()),pixels=int(subset_nt),
            target_psnr=psnr(sse[sel].sum()/subset_nt),objects=int(pick.sum()),
            object_only_psnr=psnr(error[pick].mean())))
    print(rec,flush=True)
    records[g]=rec,per_image,sse,error
    for lo,hi in [(1,9),(1,16),(17,64),(65,65536)]:
        select=(area>=lo)&(area<=hi)
        sizes.append(dict(group=g,low=lo,high=hi,n=int(select.sum()),instance_psnr=psnr(error[select].mean()),
                          delta=10*np.log10(records['A'][3][select].mean()/error[select].mean())))
for g,ref in [(g,r) for g in 'PQ' for r in 'ADLNO']+[('Q','P')]:
    rec,inst,sse,err=records[g]
    prev,old_inst,old_sse,old_err=records[ref]
    lo,hi=paired(old_inst,inst)
    plo,phi=paired(old_sse,sse)
    comparisons.append(dict(group=g,reference=ref,rate_pct=(rec['bytes']/prev['bytes']-1)*100,
            instance_db=rec['instance_psnr']-prev['instance_psnr'],lo=lo,hi=hi,
            pixel_db=rec['target_psnr']-prev['target_psnr'],pixel_lo=plo,pixel_hi=phi,
            bg_db=rec['bg_psnr']-prev['bg_psnr'],full_db=rec['full_psnr']-prev['full_psnr'],
            better_objects=int((err<old_err).sum()),better_images=int((sse<old_sse).sum())))
for name,rows in [('coverage_groups',coverage),('history',history),('summary',summary),('paired',comparisons),('sizes',sizes),
                  ('all_images',images),('all_objects',objects)]:
    save(name+'.csv',rows)
