"""Verify FM24 at bit level and recompute target, background, crops and detection from records."""
from residual_stats import *
from fold_stream import PROFILE,parts_fold,wrap_fold,encode_fold,restore,GRID
import io,zipfile
from PIL import Image

def profile_check():
    data=loadj(OUT/'fold_fit/fit.json')
    assert (data['fit'],data['valid'],data['final'])==(500,163,663)
    assert data['profile']==PROFILE
    rows=data['rows']
    assert len(rows)==60
    best=rows[data['selection']]
    assert min(rows,key=lambda x:(x['model'],x['texture'],x['bits'],x['step']))==best
    for k in ('bits','texture','step'):assert PROFILE[k]==best[k]
    print('train holdout prediction only',10*math.log10(best['base']/best['model']),'dB')

def validate_side(side,core,area,orig,sites):
    # Independent unpack using big-endian bits. Check coordinates, edge padding, all codes.
    assert side[-1]==len(area) and len(side)==1+5*len(area)
    seen=np.zeros_like(core,bool)
    for i in range(side[-1]):
        y,x=side[5*i:5*i+2]
        assert core[y,x]==i+1
        b=np.unpackbits(np.frombuffer(side[5*i+2:5*i+5],np.uint8)).reshape(12,2)
        for (dy,dx),val in zip(GRID[2],2*b[:,0]+b[:,1]):
            j,k=y+dy,x+dx
            if 0<=j<256 and 0<=k<256:
                assert ((round(float(orig[j,k]))//4)%4)==val
                seen[j,k]=True
            else:assert val==0
    assert np.array_equal(seen,sites)

def add(n,results,objects,det,sizes):
    profile_check()
    cues=json.loads(zlib.decompress(raw(root/'inputs/prediction.z')))
    names=(root/'inputs/test.txt').read_text().splitlines()[:n]
    folder=root/'tables/residual664'
    archive=next((p/'raw.zip'for p in (root/'inputs',root.parent.parent/'inputs')if (p/'raw.zip').is_file()),None)
    if archive:src=zipfile.ZipFile(archive)
    try:
        for name in names:
            stem=name[:-4];s=stem+'.json';c=bitmap(sorted(cues[name]))
            ref=loadj(folder/'ordinary'/s);gt=bitmap(ref['gt'])
            lab,area,center=groups(gt);core,ca,_=groups(c)
            x=f32(ref['ref']);miss=~np.isin(np.arange(1,len(area)+1),np.unique(lab[c & gt]))
            sides=[]
            for phase,mode,key,naive in [('ordinary','test','Fold','Center'),('matched','matched','BudgetFold','BudgetCenter')]:
                p=OUT/('fold_'+mode)
                row=loadj(folder/('fold_'+phase)/s)
                packet=raw(p/(stem+'.bin'));meta=loadj(p/s)
                assert row['profile']==meta['profile']==PROFILE and row['name']==meta['name']==name
                assert row['mode']==mode
                anchor=raw(OUT/mode/(stem+'_3.bin'))
                base,side=parts_fold(packet)
                assert base==unwrap(anchor)[0] and wrap_fold(base,side)==packet
                assert len(packet)==len(anchor) and len(packet)-len(base)==1+len(ca)*5
                assert sha(base)==meta['reference'] and sha(packet)==meta['sha']
                assert sha(side)==meta['side'] and side[-1]==meta['num']
                sides.append(side)
                initial=ref if mode=='test'else loadj(folder/'matched'/s)
                source=initial['outputs']['A'if mode=='test'else 'Slim']
                baseline=f32(source['target'])
                y=np.zeros(gt.shape,'f');u=np.zeros_like(y)
                _,mask=restore(side,y,PROFILE)
                at=mask.astype(bool)
                assert int(mask.sum())==row['count']
                if at.any():
                    y[at]=f32(row['before']);u[at]=f32(row['original'])
                    assert np.array_equal(y[at & gt],baseline[at[gt]]) and np.array_equal(u[at & gt],x[at[gt]])
                validate_side(side,core,ca,u,at)
                if archive and mode=='test':
                    # 256 inputs were divided on CUDA, which multiplies by the float32 reciprocal.
                    # CPU input preparation in the separate native 512 study uses division instead.
                    with Image.open(io.BytesIO(src.read(name)))as im:rgb=np.asarray(im.convert('RGB'),'f')*np.float32(1./255.)
                    plane=((rgb[:,:,0]*.299+rgb[:,:,1]*.587)+rgb[:,:,2]*.114)*255.
                    assert np.array_equal(plane[at],u[at]) and side==encode_fold(plane,c,PROFILE)
                sizes.append(dict(name=name,mode='fold_'+phase,profile=3,components=len(ca),anchors=int(at.sum()),
                            targets=int((gt&at).sum()),bytes=len(packet),base=len(base),extra=len(side)))
                for field,tag in [('output',key),('center',naive)]:
                    decoded=row[field]
                    d,idx=restore(side,y,PROFILE,plain=field=='center')
                    assert np.array_equal(idx,mask) and not d[~at].any()
                    updated=f32(decoded['target'])
                    assert np.array_equal(updated,np.clip(baseline+d[gt],0.,255.))
                    err=np.square(updated.astype('f8')-x.astype('f8'))
                    assert math.isclose(decoded['target_sse'],err.sum(),rel_tol=1.e-12,abs_tol=1.e-8)
                    assert decoded['bytes']==len(packet) and decoded['sha']==sha(packet)
                    bg=~gt&at
                    after=np.clip(y[bg]+d[bg],0.,255.).astype(float)
                    change=np.sum((after-u[bg])**2-(y[bg].astype(float)-u[bg])**2)
                    assert math.isclose(source['bg_sse']+change,decoded['bg_sse'],rel_tol=1.e-11,abs_tol=1.e-7)
                    assert len(decoded['cuts'])==len(ref['tiles'])==len(source['cuts'])
                    for tile,before,after in zip(ref['tiles'],source['cuts'],decoded['cuts']):
                        a,b=tile['top'],tile['left']
                        assert np.array_equal(f32(after),np.clip(f32(before)+d[a:a+32,b:b+32].ravel(),0.,255.))
                    e=np.bincount(lab[gt],weights=err,minlength=len(area)+1)[1:]/area
                    for i,vv in enumerate(e):
                        objects.append(dict(name=name,label=tag,obj=i+1,area=int(area[i]),hit=int(not miss[i]),mse=float(vv)))
                    for label,ids in decoded['pred'].items():
                        det.append(dict(name=name,label=tag,detector=label,nobj=len(area),**count(bitmap(ids),gt,center,lab)))
                    results.append(dict(name=name,label=tag,sha=decoded['sha'],luma_sha=decoded['pixels'],bytes=len(packet),dy=1.,target_px=len(x),
                        target_sse=decoded['target_sse'],bg_sse=decoded['bg_sse'],object_count=len(area),instance_mse_sum=float(e.sum()),
                        small_count=int((area<=16).sum()),small_mse_sum=float(e[area<=16].sum()),
                        miss_count=int(miss.sum()),miss_mse_sum=float(e[miss].sum())))
            assert sides[0]==sides[1]
    finally:
        if archive:src.close()
    print('FM24',n,'pairs checked, including image-based re-encoding' if archive else 'pairs checked against transmitted sample luminance')
