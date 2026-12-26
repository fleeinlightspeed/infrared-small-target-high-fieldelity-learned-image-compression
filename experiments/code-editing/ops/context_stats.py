"""Frozen raw-image strata, derived entirely outside of optimization and stream choice."""
from analyze import *
from extra import read
import argparse

def build(dest):
    import io,zipfile,zlib
    from PIL import Image
    from scipy.ndimage import label,maximum_filter,find_objects
    from coverage import span
    source=root/'inputs'
    names=(source/'test.txt').read_text().splitlines()
    masks=json.loads(zlib.decompress((source/'prediction.z').read_bytes()))
    data=[]
    assert len(names)==len(set(names))==664
    with zipfile.ZipFile(source/'raw.zip')as x,zipfile.ZipFile(source/'gt.zip')as y:
        for name in names:
            with Image.open(io.BytesIO(x.read(name)))as im:
                c=np.array(im.convert('RGB'),dtype=np.float64)
                gray=.299*c[:,:,0]+.587*c[:,:,1]+.114*c[:,:,2]
            with Image.open(io.BytesIO(y.read(name)))as im:
                gt=np.array(im.convert('L'))>0
            assert gray.shape==gt.shape==(256,256)
            pred=np.zeros_like(gt);pred.flat[masks[name]]=True
            box=np.zeros_like(gt)
            for r,s in find_objects(label(pred,np.ones((3,3)))[0]):box[span(r),span(s)]=True
            assert box[pred].all()
            lab,n=label(gt,np.ones((3,3)))
            for j in range(1,n+1):
                target=lab==j
                ring=maximum_filter(target,size=7,mode='constant',cval=False)&~gt
                assert ring.any()
                a=gray[target];b=gray[ring]
                row=dict(name=name,obj=j,area=int(target.sum()),ring=int(ring.sum()),
                         target_mean=float(a.mean()),background_mean=float(b.mean()),std=float(b.std()),
                         difference=float(a.mean()-b.mean()),absolute=float(abs(a.mean()-b.mean())),
                         covered=int(pred[target].sum()),inside_box=int(box[target].sum()))
                data.append(row)
    percentiles=np.percentile(v(data,'absolute'),[0,25,50,75,100],method='linear')
    limit=float(percentiles[1])
    for row in data:row['low']=int(row['absolute']<=limit)
    d=root/dest/'tables'
    output(d/'object_context.csv',data)
    print('N',len(data),'absolute contrast',percentiles,'low count',sum(q['low']for q in data))
    for k,f in groups().items():
        seq=[a for a in data if f(a)]
        print(k,len(seq),len(set(a['name']for a in seq)))

def groups():
    return {'全部目标':lambda r:True,
            '低对比度':lambda r:r['low'],
            '其余对比度':lambda r:not r['low'],
            '低对比度且小':lambda r:r['low']and r['area']<=16,
            '低对比度命中':lambda r:r['low']and r['covered']>0,
            '低对比度漏检':lambda r:r['low']and r['covered']==0,
            '漏检且框内':lambda r:r['covered']==0 and r['inside_box']>0,
            '漏检且框外':lambda r:r['covered']==0 and r['inside_box']==0}
def key(q):return q['name'],int(q['obj'])
def run_stats(table):
    folder=root/'tables'/table
    stats=json.loads((folder/'stats.json').read_text())
    context=read(root/'tables/object_context.csv')
    assert len(context)==len(set(map(key,context)))
    limit=float(np.percentile(v(context,'absolute'),25,method='linear'))
    selected=set(stats['names'])
    objects={}
    for a in context:
        if a['name'] not in selected:continue
        row={k:(int(t)if k in ['obj','low','area','covered','inside_box']else t)for k,t in a.items()}
        assert row['low']==int(float(row['absolute'])<=limit)
        objects[key(row)]=row
    assert set(k[0]for k in objects)==selected
    def values(path,kind):
        vals={}
        for s in read(path/'objects.csv'):
            if s['kind']!=kind or s['name']not in selected:continue
            k=key(s);ref=objects[k]
            assert int(s['area'])==ref['area'] and bool(int(s['hit']))==bool(ref['covered'])
            assert k not in vals
            vals[k]=float(s['mse'])
        assert set(vals)==set(objects)
        return vals
    assert stats['rows'][0]['label']=='L'
    methods={'A':values(run/'originalA','base')}
    for r in stats['rows']:
        title=r['label']
        if title=='L':t,kind=stats['rows'][1]['label'].rsplit('_',1)[0],'base'
        else:t,kind=title.rsplit('_',1)
        stream=values(folder/'evaluated'/t,kind)
        methods[title]=stream
        assert abs(ps(sum(stream.values()),len(stream))-r['instance'])<1e-8
    assert 'Zlocal_raw'in methods
    results=[]
    for group,check in groups().items():
        keys=[k for k,r in objects.items()if check(r)]
        if not keys:continue
        images,im_id=np.unique([k[0]for k in keys],return_inverse=True)
        n=len(images)
        idx=np.random.default_rng(20261226).integers(n,size=(5000,n))if n>=5 else None
        a=np.array([objects[k]['area'] for k in keys])
        hit=sum(objects[k]['covered']>0 for k in keys)
        compare={}
        for metric,weights in [('instance',np.ones_like(a)),('target',a)]:
            error={}
            for tag,items in methods.items():
                x=np.array([items[k]for k in keys])
                assert np.isfinite(x).all() and x.sum()>0
                E=np.bincount(im_id,weights=x*weights,minlength=n)
                error[tag]=(E.sum(),E[idx].sum(1)if idx is not None else None)
            for tag,(sum0,b)in error.items():
                r=compare.setdefault(tag,dict(subset=group,label=tag,images=n,objects=len(a),pixels=int(a.sum()),
                   hit=int(hit),cutoff=limit))
                r[metric]=ps(sum0,weights.sum())
                for title,ref in [('L','L'),('A','A'),('Z','Zlocal_raw')]:
                    den,ref_error=error[ref]
                    name=metric+'_vs_'+title
                    r[name]=10*math.log10(den/sum0)
                    bounds=ci(10*np.log10(ref_error/b))if idx is not None else [None,None]
                    r[name+'_lo'],r[name+'_hi']=bounds
        results.extend(compare.values())
    output(folder/'context.csv',results)
    (folder/'context.json').write_text(json.dumps(results,ensure_ascii=False,allow_nan=False,indent=1))
    for r in results:
        if r['label']=='Zlocal_raw':print(r['subset'],r['objects'],'objects Δ vs L %.3f'%r['instance_vs_L'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prepare')
    p.add_argument('tables',nargs='*')
    opts=p.parse_args()
    if opts.prepare:build(opts.prepare)
    for tbl in opts.tables:run_stats(tbl)
