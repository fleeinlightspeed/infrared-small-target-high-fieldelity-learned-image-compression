"""Verify segmentation counts on original public annotations; supplementary component matching."""
from analyze import *
from extra import read
import io,zipfile,zlib,argparse

def groups(mask):
    from scipy.ndimage import label
    parts,n=label(mask,np.ones((3,3)))
    area=np.bincount(parts.ravel(),minlength=n+1)[1:]
    if n:
        ys,xs=np.nonzero(mask)
        yy=np.bincount(parts[ys,xs],weights=ys,minlength=n+1)[1:]/area
        xx=np.bincount(parts[ys,xs],weights=xs,minlength=n+1)[1:]/area
        centers=np.stack((yy,xx),axis=1)
    else:centers=np.empty((0,2))
    return parts,area,centers

def location_match(ref,pred,area):
    from scipy.optimize import linear_sum_assignment
    assert len(area)==len(pred)
    dist=np.linalg.norm(ref[:,None]-pred[None,:],axis=-1)
    valid=dist<3.
    cost=np.where(valid,dist,(min(dist.shape)+1)*3.)
    rows,cols=linear_sum_assignment(cost)
    matched=cols[valid[rows,cols]]
    return len(matched),int(area.sum()-area[matched].sum()),len(pred)-len(matched)

def validate(where='gpu/validated',table='main664',job='detections'):
    from PIL import Image
    top=root/where
    lab='dna'if job.startswith('dna_')else 'detector'
    folder=top/'tables'/table
    cfg=json.loads((folder/'stats.json').read_text())
    summary=json.loads((folder/(lab+'.json')).read_text())
    data={r['label']:[]for r in summary}
    names=cfg['names']
    hints=json.loads(zlib.decompress((root/'inputs/prediction.z').read_bytes()))
    cpu_file=next((f for f in [root/'checks/dna_raw_cpu_664.csv',root/'checks/CPU/dna_raw_cpu_664.csv'] if f.exists()),None)
    if lab=='dna'and cpu_file:reference={r['name']:r for r in read(cpu_file)}
    diff=[]
    with zipfile.ZipFile(root/'inputs/gt.zip') as z:
        for name in names:
            with Image.open(io.BytesIO(z.read(name))) as file:gt=np.array(file.convert('L'))>0
            y,areas,centers=groups(gt)
            encoded_hint=np.zeros_like(gt);encoded_hint.flat[hints[name]]=1
            prior=np.bincount(y[encoded_hint],minlength=len(areas)+1)[1:]>0
            record=json.loads((top/'runs'/job/(name[:-4]+'.json')).read_text())
            assert record['name']==name and list(record['outcomes'])==list(data)
            for k,raw in record['outcomes'].items():
                pixels=raw['prediction'];mask=np.zeros_like(gt);mask.flat[pixels]=1
                assert np.array_equal(np.flatnonzero(mask),pixels)
                x,ms,est_centers=groups(mask)
                covered=np.bincount(y[mask],minlength=len(areas)+1)[1:]>0
                stats=dict(tp=int((mask & gt).sum()),fp=int((mask & ~gt).sum()),fn=int((gt & ~mask).sum()),
                   hit=int(covered.sum()),small=int((areas<=16).sum()),small_hit=int(covered[areas<=16].sum()),
                   prior=int(prior.sum()),saved=int((prior&covered).sum()),recovered=int((~prior&covered).sum()),
                   count=len(areas),cache_diff=int((mask!=encoded_hint).sum()))
                for t,value in stats.items():assert raw[t]==value,(k,name,t,value,raw[t])
                if lab=='dna' and cpu_file and k=='input':
                    digest=hashlib.sha256(np.array(pixels,dtype='<i4').tobytes()).hexdigest()
                    if reference[name]['sha']!=digest:diff.append(name)
                matched,fa,fp=location_match(centers,est_centers,ms)
                data[k].append(dict(name=name,label=k,tp=stats['tp'],fp=stats['fp'],fn=stats['fn'],
                   gt=len(areas),pred=len(ms),dist3=matched,region_pixels=fa,unmatched=fp))
    print(table,job,len(names),len(data),'verified pixel and instance counts')
    if lab=='dna'and cpu_file:print('DNANet CPU vs GPU input masks',len(diff),'differences',diff[:7])
    output(folder/(lab+'_centers_by_image.csv'),[x for rows in data.values()for x in rows])
    summarize(folder,lab,data)

def summarize(folder,lab,data=None,origin=None):
    if data is None:
        data={}
        for row in read(origin/(lab+'_centers_by_image.csv')):data.setdefault(row['label'],[]).append(row)
    source=origin or folder
    ref=json.loads((source/(lab+'.json')).read_text())
    methods={s['label']:s for s in ref}
    assert list(methods)==list(data)
    n=len(data['L'])
    idx=np.random.default_rng(20261226).integers(n,size=(5000,n))
    findings=[]
    def calc(tag):
        rows=data[tag]
        assert [r['name']for r in rows]==[r['name']for r in data['L']]
        for col in ['tp','fp','fn']:assert v(rows,col).sum()==methods[tag][col]
        m=v(rows,'dist3');a=v(rows,'gt');f=v(rows,'region_pixels')
        assert (m<=a).all() and np.array_equal(v(rows,'pred'),m+v(rows,'unmatched'))
        return 100.*m.sum()/a.sum(),f.mean()*1.e6/65536,100.*m[idx].sum(1)/a[idx].sum(1),f[idx].mean(1)*1.e6/65536
    base=calc('L')
    for tag in data:
        pd,fa,d,e=calc(tag)
        row=dict(label=tag,images=n,objects=int(v(data[tag],'gt').sum()),match=int(v(data[tag],'dist3').sum()),
             extra=int(v(data[tag],'unmatched').sum()),pixels=int(v(data[tag],'region_pixels').sum()),
             pd3=pd,fa3=fa,delta_pd=pd-base[0],delta_fa=fa-base[1])
        row['pd_lo'],row['pd_hi']=ci(d-base[2])
        row['fa_lo'],row['fa_hi']=ci(e-base[3])
        findings.append(row)
    output(folder/(lab+'_centers.csv'),findings)
    (folder/(lab+'_centers.json')).write_text(json.dumps(findings,allow_nan=False,indent=1))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('table');p.add_argument('--where',default='gpu/validated');p.add_argument('--job',default='detections')
    validate(**vars(p.parse_args()))
