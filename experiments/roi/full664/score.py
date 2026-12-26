"""Check every bitstream and reconstruction before computing paired statistics."""
from pathlib import Path
import csv,json,struct,hashlib,sys
import numpy as np
from PIL import Image
from scipy.ndimage import label
from detection import D,read,write
HDR=struct.Struct('>3sBHHHI')
def digest(x):return hashlib.sha256(x).hexdigest()
def rows(p):return list(csv.DictReader(Path(p).open()))
modes=('q0.4671','box','rot','gtbox','gt7')
def collect(limit=664):
    manifest=json.load(open(D/'manifest.json'))
    flags=rows(D/'detection.csv')
    assert len(manifest)==len(flags)==664
    old={}
    for m,d in dict(box='pred',rot='rot',gtbox='gt',**{'q0.4671':'q0.4671'}).items():
        for r in rows('boxes/'+d+'/packets.csv'):
            if r['ds']=='NUDT':old[int(r['i']),m]=r
    data=[];obj=[];verified=compared=shared=0
    for i,(sample,det) in enumerate(zip(manifest[:limit],flags)):
        key=sample['name']
        assert i==int(det['i'])==sample['index'] and key==det['name']
        folder=D/'streams'/Path(key).stem
        x=read(D/'image'/key)
        raw_gt=read(D/'mask'/key)
        assert digest(x.tobytes())==sample['gray_sha'] and digest(raw_gt.tobytes())==sample['mask_sha']
        gt=raw_gt>0
        assert 0<gt.sum()==sample['pixels']==int(det['t'])
        ids,n=label(gt,np.ones((3,3)))
        area=np.bincount(ids.ravel())[1:]
        per_object=[dict(i=i,name=key,object_no=j+1,area=a) for j,a in enumerate(area)]
        for m in modes:
            info=json.load(open(folder/(m+'.json')))
            b=(folder/(m+'.bin')).read_bytes()
            sig,k,h,w,q,nz=HDR.unpack_from(b)
            assert (sig,k,h,w,q,nz)==(b'RC1',0,256,256,0,info['z'])
            assert len(b)==HDR.size+info['y']+nz==info['total'] and info['header']==HDR.size
            assert digest(b)==info['sha'] and info['mode']==m and info['index']==i
            rec=read(folder/(m+'.png'))
            assert rec.shape==x.shape and digest(rec.tobytes())==info['recon']
            if info['source']!=m:
                src=json.load(open(folder/(info['source']+'.json')))
                assert all(info[t]==src[t] for t in ['qsha','sha','recon'])
                shared+=1
            if (i,m) in old:
                compared+=1
                if old[i,m]['sha256']==info['sha'] and old[i,m]['recon_sha256']==info['recon']:verified+=1
            err=(x.astype('float64')-rec)**2
            oe=np.bincount(ids.ravel(),weights=err.ravel())[1:]
            assert oe.sum()==err[gt].sum()
            for item,s in zip(per_object,oe):item[m]=int(s)
            data.append(dict(i=i,name=key,pilot=det['pilot'],mode=m,source=info['source'],pixels=x.size,target_px=gt.sum(),bytes=len(b),
                  header=HDR.size,z=nz,y=info['y'],bpp=8*len(b)/x.size,sse=int(err.sum()),target_sse=int(oe.sum()),
                  target_mse=oe.sum()/gt.sum(),sha=info['sha'],gray_sha=info['recon']))
        obj.extend(per_object)
    print('verified entries',len(data),'identical instructions reused',shared,'pilot hash matches',verified,'/',compared,flush=True)
    return data,obj
def ps(n,e):return 10*np.log10(65025*n/e)
def analyze(data,obj,out=True):
    S=[];P=[];O=[]
    def vec(m,col):return np.array([float(r[col]) for r in data if r['mode']==m])
    is_old=vec(modes[0],'pilot')>0
    incomplete={int(r['i']) for r in rows(D/'detection.csv') if r['objects']!=r['box_hits']}
    miss=np.array([int(i) in incomplete for i in vec('box','i')])
    for name,keep in [('all',np.ones_like(is_old)),('new',~is_old),('pilot',is_old),('miss',miss),('covered',~miss)]:
        if not keep.any():continue
        count=int(keep.sum())
        rng=np.random.default_rng(202603)
        boot=rng.integers(count,size=(5000,count),dtype=np.int32)
        stats={}; errors={}
        for m in modes:
            def s(col):return vec(m,col)[keep].sum()
            n,t,b,e,a=s('pixels'),s('target_px'),s('bytes'),s('target_sse'),s('sse')
            stat=dict(group=name,mode=m,images=count,bytes=int(b),header=int(s('header')),y=int(s('y')),z=int(s('z')),
                      bpp=8*b/n,target_mse=e/t,target=ps(t,e),bg=ps(n-t,a-e),full=ps(n,a))
            stats[m]=stat; errors[m]=vec(m,'target_sse')[keep];S.append(stat)
            if name=='all':print(m,'bytes',int(b),'bpp %.7f target %.4f bg %.4f full %.4f'%(stat['bpp'],stat['target'],stat['bg'],stat['full']))
        for m,ref in [('box',modes[0]),('rot',modes[0]),('gtbox',modes[0]),('gt7',modes[0]),('box','gtbox'),('box','gt7'),('rot','box')]:
            e,r=errors[m],errors[ref]
            ci=np.percentile(10*np.log10(r[boot].sum(1)/e[boot].sum(1)),[2.5,97.5])
            A,B=stats[m],stats[ref]
            delta=dict(group=name,mode=m,reference=ref,images=count,rate_pct=100*(A['bytes']/B['bytes']-1),
               mse_pct=100*(e.sum()/r.sum()-1),target=A['target']-B['target'],lo=ci[0],hi=ci[1],
               bg=A['bg']-B['bg'],full=A['full']-B['full'],wins=int((e<r).sum()),ties=int((e==r).sum()),losses=int((e>r).sum()))
            P.append(delta)
            if name in ('all','new') and m=='box' and ref==modes[0]:print(delta)
    for low,high in [(1,16),(17,64),(65,65536)]:
        g=[r for r in obj if low<=r['area']<=high]
        if not g:continue
        for m in modes:
            e=np.array([r[m] for r in g]); ref=np.array([r[modes[0]] for r in g])
            O.append(dict(low=low,high=high,mode=m,objects=len(g),pixels=sum(r['area'] for r in g),
                          delta=10*np.log10(ref.sum()/e.sum()),wins=int((e<ref).sum()),ties=int((e==ref).sum())))
    if out:
        for file,items in [('results',S),('paired',P),('size',O),('per_image',data),('object_sse',obj)]:
            write(file+'.csv',items)
if __name__=='__main__':
    limit=int(sys.argv[1]) if len(sys.argv)>1 else 664
    data,obj=collect(limit)
    if limit==664:assert len(obj)==945 and len(data)==3320
    analyze(data,obj,limit==664)
