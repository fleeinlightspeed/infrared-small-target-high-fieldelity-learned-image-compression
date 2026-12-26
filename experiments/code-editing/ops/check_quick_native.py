"""Verify native 512 frame identity and recompute costs, corrected SSE and component metrics."""
import sys,math,zipfile,io,argparse,struct,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from residual_stats import ps,ci,f32,count,groups,output,root,loadj,sha,compare,read
from anchor_stream import dimensions,unwrap
from block_stream import separate
from fold_stream import PROFILE,encode_fold,parts_fold,restore

DIMS=(512,512)
PIXELS=512*512
MODES=(('A','Three','Block','Fold'),('Slim','Aligned','BudgetBlock','BudgetFold'))
ORDER=[k for m in MODES for k in m]
TOP=root/'tables/fastNative201'
BASE=root/'runs/fastNative'

def bitmap(indices):
    m=np.zeros(DIMS,bool)
    m.flat[indices]=True
    assert np.flatnonzero(m).tolist()==indices
    return m

def raw_img(archive,name,digest,mode):
    packet=archive.read(name)
    assert sha(packet)==digest
    with Image.open(io.BytesIO(packet))as im:
        return np.array(im.convert(mode))

def check_image(name,hint,manifest,source):
    folder=BASE/Path(name).stem
    info=loadj(folder/'frames.json')
    record=loadj(TOP/'measures'/(Path(name).stem+'.json'))
    assert info['name']==record['name']==name
    assert info['profile']==PROFILE and info['width']==.008
    assert list(record['outputs'])==ORDER
    gt=bitmap(record['gt']);pred=bitmap(hint['indices'])
    parts,area,center=groups(gt);lab,components,_=groups(pred)
    assert len(components)==hint['objects']
    miss=~np.isin(np.arange(1,len(area)+1),np.unique(parts[gt&pred]))
    small=area<=16
    x=f32(record['x'])
    assert int(gt.sum())==len(x)==int(area.sum())
    image=None
    if source:
        images,annotations=source
        rgb=raw_img(images,name,manifest['raw'],'RGB').astype('f')/255.
        image=(rgb[:,:,0]*.299+rgb[:,:,1]*.587+rgb[:,:,2]*.114)*255.
        assert np.array_equal(gt,raw_img(annotations,name,manifest['gt'],'L')>0)
        assert np.array_equal(x,image[gt])
    all_frames={k:(folder/(k+'.bin')).read_bytes() for k in ORDER}
    assert {k:sha(buf)for k,buf in all_frames.items()}==info['sha']
    same_side=None
    for anchor,tri,block,fold in MODES:
        base=all_frames[anchor]
        assert base[:4]==b'FLX1'and dimensions(base)==DIMS
        h,w,a,b,head,z=struct.unpack_from('>6I',base,4)
        assert a==b==8 and head>0 and z>0 and len(base)>28+head+z
        side=record['before'][anchor]
        positions=bitmap(side['where'])
        y=np.zeros(DIMS,'f')
        if positions.any():y[positions]=f32(side['before'])
        before=record['outputs'][anchor]
        ref=f32(before['target'])
        assert np.array_equal(y[positions & gt],ref[positions[gt]])
        p,d1,m1=unwrap(all_frames[tri]);q,d2,m2=separate(all_frames[block])
        r,stream=parts_fold(all_frames[fold])
        assert p==q==r==base
        if same_side is None:same_side=stream
        else:assert same_side==stream
        if image is not None:assert stream==encode_fold(image,pred,PROFILE)
        d3,m3=restore(stream,y,PROFILE)
        assert np.array_equal(positions,(m1|m2|m3).astype(bool))
        for k,delta in [(anchor,np.zeros(DIMS,'f')),(tri,d1),(block,d2),(fold,d3)]:
            view=record['outputs'][k]
            frame=all_frames[k]
            size=len(frame)
            assert view['sha']==sha(frame) and size==view['size']
            if k!=anchor:
                assert size==len(base)+1+6*len(components) and frame[-1]==len(components)
                for j in range(len(components)):
                    loc=int.from_bytes(frame[len(base)+6*j:len(base)+6*j+3],'big')
                    row,col=divmod(loc,4096)
                    assert lab[row,col]==j+1
            yhat=f32(view['target'])
            assert np.array_equal(yhat,np.clip(ref+delta[gt],0.,255.))
            e=(yhat.astype(float)-x.astype(float))**2
            assert math.isclose(e.sum(),view['target_sse'],rel_tol=1.e-12,abs_tol=1.e-8)
            if image is not None:
                bg=positions&~gt;v=image[bg].astype(float)
                restored=np.clip(y[bg]+delta[bg],0.,255.).astype(float)
                change=np.sum((restored-v)**2-(y[bg].astype(float)-v)**2)
                assert math.isclose(before['bg_sse']+change,view['bg_sse'],rel_tol=1e-11,abs_tol=1.e-7)
            mse=np.bincount(parts[gt],weights=e,minlength=len(area)+1)[1:]/area
            detection=count(bitmap(view['dna']),gt,center,parts)
            base_row=dict(name=name,label=k,sha=view['sha'],luma_sha=view['brightness'],bytes=size,
                 extra=size-len(base),components=len(components),target_px=len(x),target_sse=float(e.sum()),bg_sse=view['bg_sse'],
                 object_count=len(area),instance_mse_sum=float(mse.sum()),small_count=int(small.sum()),small_mse_sum=float(mse[small].sum()),
                 miss_count=int(miss.sum()),miss_mse_sum=float(mse[miss].sum()),**detection)
            entries=[dict(name=name,label=k,obj=j+1,area=int(area[j]),hit=int(not miss[j]),mse=float(m))for j,m in enumerate(mse)]
            yield base_row,entries

def summarize(key,base,rows,ref,draw):
    def val(k,values=rows):return np.array([q[k]for q in values],dtype=float)
    def total(k):return sum(q[k]for q in rows)
    size=total('bytes');cost=val('bytes',base)
    diff=val('bytes')-cost
    meta=dict(label=key,reference=ref,n=len(rows),objects=total('object_count'),target_px=total('target_px'),bytes=size,
              extra=total('extra'),bpp=size*8/(len(rows)*PIXELS),rate_pct=float(100*(size/cost.sum()-1)),
              smaller=int((diff<0).sum()),same=int((diff==0).sum()),larger=int((diff>0).sum()))
    meta['rate_lo'],meta['rate_hi']=ci(100*(val('bytes')[draw].sum(1)/cost[draw].sum(1)-1))
    for field,k,n in [('target','target_sse',meta['target_px']),('bg','bg_sse',len(rows)*PIXELS-meta['target_px']),
                      ('instance','instance_mse_sum',meta['objects']),('small','small_mse_sum',total('small_count')),
                      ('miss','miss_mse_sum',total('miss_count'))]:
        a=val(k,base);b=val(k)
        sel_a=a[draw].sum(1);sel_b=b[draw].sum(1);valid=(sel_a>0)&(sel_b>0)
        meta[field]=ps(b.sum(),n)
        meta[field+'_gain']=float(10*np.log10(a.sum()/b.sum())) if a.sum()and b.sum()else None
        meta[field+'_lo'],meta[field+'_hi']=ci(10*np.log10(sel_a[valid]/sel_b[valid]))
    meta.update(small_n=total('small_count'),miss_n=total('miss_count'),improved=int((val('target_sse')<val('target_sse',base)).sum()),
                worse=int((val('target_sse')>val('target_sse',base)).sum()),tp=total('tp'),fp=total('fp'),fn=total('fn'),
                iou=100*total('tp')/(total('tp')+total('fp')+total('fn')),pd3=100*total('matched')/meta['objects'],
                fa3=1e6*total('false_px')/(PIXELS*len(rows)))
    return meta

def main(verify=False):
    from contextlib import ExitStack
    inputs=root/'inputs/native'
    manifest=loadj(inputs/'integrity.json');hints=loadj(inputs/'hints.json')
    names=(inputs/'test.txt').read_text().splitlines()
    assert sha((inputs/'test.txt').read_bytes())==manifest['packs']['test.txt']and len(names)==len(set(names))==201
    assert not set(names).intersection((inputs/'train.txt').read_text().splitlines())
    source=next((p for p in (inputs,root.parent.parent/'inputs/native') if (p/'raw.zip').is_file() and (p/'gt.zip').is_file()),None)
    data=[];instances=[]
    with ExitStack()as stack:
        files=[stack.enter_context(zipfile.ZipFile(source/p))for p in ('raw.zip','gt.zip')]if source else None
        for name in names:
            for q,objects in check_image(name,hints[name],manifest['files'][name],files):
                data.append(q);instances.extend(objects)
    by={k:[r for r in data if r['label']==k]for k in ORDER}
    assert all(len(v)==201 for v in by.values())and sum(r['target_px']for r in by['A'])==14547
    draw=np.random.default_rng(20261226).integers(0,201,(5000,201))
    pairs=[(k,'A')for k in ORDER]+[('Block','Three'),('Fold','Block'),('BudgetBlock','Aligned'),
            ('BudgetFold','BudgetBlock'),('BudgetBlock','Block'),('BudgetFold','Fold')]
    summary=[summarize(k,by[ref],by[k],ref,draw)for k,ref in pairs]
    doc=dict(n=len(names),rows=summary)
    if not verify:
        (TOP/'native_fast.json').write_text(json.dumps(doc,allow_nan=False,indent=1))
    else:compare(loadj(TOP/'native_fast.json'),doc,[])
    for key,values in [('fast_summary',summary),('details',data),('instances',instances)]:
        dest=TOP/(key+'.csv')
        if not verify:output(dest,values)
        else:
            current=read(dest)
            assert len(current)==len(values)
            for a,b in zip(current,values):
                assert a.keys()==b.keys()
                for k in a:
                    if isinstance(b[k],str):assert a[k]==b[k]
                    elif b[k] is None:assert not a[k]
                    else:assert math.isclose(float(a[k]),b[k],rel_tol=1.e-12,abs_tol=1.e-8)
    print('Verified native 512 outcomes',len(data),'object measures',len(instances),'input archives available',bool(source))
    for q in summary[:8]:print(q['label'],'%.6f %+.3f%% %.3f %+.3f %+.3f'%(q['bpp'],q['rate_pct'],q['target'],q['target_gain'],q['bg_gain']))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    main(**vars(parser.parse_args()))
