"""Check every local block against the corresponding same-size three-point packet."""
from residual_stats import *
from block_stream import separate,attach,decode_values,SUPPORT,MAGIC,layout
def verify_training():
    fit=loadj(OUT/'block_fit/fit.json')
    names=(root/'inputs/train.txt').read_text().splitlines()
    assert fit['n']==len(fit['rows'])==len(names)==663 and [r['name']for r in fit['rows']]==names
    scores=np.array([r['block']for r in fit['rows']]).sum(0)
    assert np.allclose(scores,fit['scores'],atol=1.e-8,rtol=1.e-12)
    assert fit['limit']==20==fit['limits'][int(scores.argmin())]
    for key,sub in [('three','three'),('base','baseline')]:
        assert math.isclose(fit[key],sum(r[sub]for r in fit['rows']))
    print('block threshold checked',fit['limit'],'on',fit['n'],'train images')
    return fit['limit']

def add(n,matched,results,objects,det,sizes):
    threshold=verify_training()
    cues=json.loads(zlib.decompress(raw(root/'inputs/prediction.z')))
    names=(root/'inputs/test.txt').read_text().splitlines()[:n]
    folder=root/'tables/residual664'
    for name in names:
        stem=name[:-4];s=stem+'.json';c=bitmap(sorted(cues[name]))
        ref=loadj(folder/'ordinary'/s)
        gt=bitmap(ref['gt']);lab,area,center=groups(gt)
        core,ca,_=groups(c)
        x=f32(ref['ref'])
        ids=np.unique(lab[c & gt])
        miss=~np.isin(np.arange(1,len(area)+1),ids)
        for phase in ['ordinary','matched']if matched else ['ordinary']:
            orig=phase=='ordinary'
            key='Block'if orig else 'BudgetBlock'
            mode='test'if orig else 'matched'
            p=OUT/('block_'+mode)
            record=loadj(folder/('block_'+phase)/s)
            packet=raw(p/(stem+'.bin'));before=loadj(p/s)
            assert before['limit']==record['limit']==threshold and record['name']==before['name']==name
            assert record['mode']==mode
            anchor=raw(OUT/mode/(stem+'_3.bin'))
            raw_base,delta,at=separate(packet);at=at.astype(bool)
            assert len(anchor)==len(packet) and len(packet)-len(raw_base)==1+len(ca)*5
            assert packet[:4]==MAGIC and raw_base==unwrap(anchor)[0]
            assert sha(raw_base)==before['reference'] and sha(packet)==before['sha']
            assert packet[-1]==len(ca)==before['num'] and at.sum()==before['count']
            side=packet[len(raw_base):]
            assert attach(raw_base,side)==packet
            for j,count_px in enumerate(ca):
                off=j*5
                i1,i2=side[off:off+2];assert core[i1,i2]==j+1
                small,levels=decode_values(int.from_bytes(side[off+2:off+5],'big'))
                assert small==(count_px<=threshold)
                assert len(levels)==(9 if small else 21)
            source=ref if orig else loadj(folder/'matched'/s)
            base=source['outputs']['A'if orig else 'Slim']
            initial=f32(base['target']);decoded=record['output']
            updated=f32(decoded['target'])
            assert np.array_equal(updated,np.clip(initial+delta[gt],0.,255.))
            errors=(updated.astype(float)-x.astype(float))**2
            assert math.isclose(decoded['target_sse'],errors.sum(),abs_tol=1.e-8)
            assert decoded['bytes']==len(packet)and decoded['sha']==sha(packet)
            y0=np.zeros(gt.shape,'f');x0=np.zeros(gt.shape,'f')
            if at.any():y0[at]=f32(record['before']);x0[at]=f32(record['original'])
            assert np.array_equal(y0[at & gt],initial[at[gt]])and np.array_equal(x0[at & gt],x[at[gt]])
            bg=~gt&at
            after=np.clip(y0[bg]+delta[bg],0.,255.).astype(float)
            change=np.sum((after-x0[bg])**2-(y0[bg].astype(float)-x0[bg])**2)
            assert math.isclose(base['bg_sse']+change,decoded['bg_sse'],rel_tol=1.e-11,abs_tol=1.e-7)
            assert len(decoded['cuts'])==len(ref['tiles'])
            for tile,src,dst in zip(ref['tiles'],base['cuts'],decoded['cuts']):
                a,b=tile['top'],tile['left']
                offset=delta[a:a+32,b:b+32].reshape(-1)
                assert np.array_equal(f32(dst),np.clip(f32(src)+offset,0.,255.))
            e=np.bincount(lab[gt],weights=errors,minlength=len(area)+1)[1:]/area
            for idx,val in enumerate(e):
                objects.append(dict(name=name,label=key,obj=idx+1,area=int(area[idx]),hit=int(not miss[idx]),mse=float(val)))
            for detname,indexlist in decoded['pred'].items():
                det.append(dict(name=name,label=key,detector=detname,nobj=len(area),**count(bitmap(indexlist),gt,center,lab)))
            results.append(dict(name=name,label=key,sha=decoded['sha'],luma_sha=decoded['pixels'],bytes=len(packet),dy=1.,target_px=len(x),
                    target_sse=decoded['target_sse'],bg_sse=decoded['bg_sse'],object_count=len(area),instance_mse_sum=float(e.sum()),
                    small_count=int((area<=16).sum()),small_mse_sum=float(e[area<=16].sum()),
                    miss_count=int(miss.sum()),miss_mse_sum=float(e[miss].sum())))
            sizes.append(dict(name=name,mode='block_'+phase,profile=3,components=len(ca),anchors=int(at.sum()),
                    targets=int((gt&at).sum()),bytes=len(packet),base=len(raw_base),extra=len(side)))
