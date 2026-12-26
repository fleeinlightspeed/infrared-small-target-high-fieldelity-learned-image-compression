"""Offline decoder audit. Public target errors, stored points and both detector outputs."""
from analyze import *
from extra import read
from confirm_values import compare
from verify_predictions import groups,location_match
from pathlib import Path
import base64,zlib,argparse
from scipy.ndimage import label
sys.path.insert(0,str(root/'src'))
from anchor_stream import unwrap,unpack_side,wrap
from collections import defaultdict
OUT=run/'extraA'
ORDER=['A','Blind','One','Three','Guided','Slim','Aligned','AlignedNet']
def loadj(path):return json.loads(path.read_text())
def sha(blob):return hashlib.sha256(blob).hexdigest()
def raw(path):return path.read_bytes()
def f32(s):
    a=np.frombuffer(base64.b64decode(s,validate=True),'<f4')
    assert len(a)>0 and np.isfinite(a).all()and a.min()>=0 and a.max()<=255.001
    return a
def bitmap(ids):
    a=np.zeros((256,256),bool);a.flat[ids]=True
    assert np.flatnonzero(a).tolist()==ids
    return a
def check_train():
    train=(root/'inputs/train.txt').read_text().splitlines()
    test=(root/'inputs/test.txt').read_text().splitlines()
    assert len(set(train))==len(train)==663 and len(test)==664 and not set(train)&set(test)
    f=root/'inputs/correction/train_predictions.z'
    assert sha(raw(f))==loadj(f.parent/'inputs.json')['cues']
    cues=json.loads(zlib.decompress(raw(f)));audit=0
    for i,name in enumerate(train):
        stem=name[:-4];d=loadj(OUT/'train'/(stem+'.json'))
        c=bitmap(sorted(cues[name]));n=label(c,np.ones((3,3),bool))[1]
        assert d['name']==name and d['split']=='train' and d['pred']==c.sum()
        assert d['audited']==(i<16 or i%32==0)
        audit+=d['audited']
        for k in (1,3):
            b=raw(OUT/'train'/(stem+f'_{k}.bin'))
            r,m=unpack_side(b,c.shape,k)
            a=d[str(k)]
            assert len(b)==1+n*(2+k)==a['side_bytes']==a['bytes']
            assert sha(b)==a['sha_side']==a['sha'] and a['anchors']==m.sum()
            assert a['components']==n and (c[m.astype(bool)]).all()
    print('train records checked',len(train),'actual train encode checks',audit)
def check_model():
    data=OUT/'filter'
    stored=loadj(data/'model.json')
    assert stored['train']==663 and stored['parameters']==36460
    assert sha(raw(data/'epoch_100.pt'))==stored['sha']
    settings=loadj(data/'settings.json');curves=loadj(data/'history.json')
    assert [k['epoch']for k in curves]==list(range(1,101))
    assert settings['parameters']==36460 and settings['core']==32 and settings['train']==663
    entries=loadj(data/'inputs.json')
    assert [i['name']for i in entries]==(root/'inputs/train.txt').read_text().splitlines()
    for r in entries:
        meta=loadj(OUT/'train'/(r['name'][:-4]+'.json'))
        assert r['reconstruction']==meta['recon']and r['profile']==meta['3']['sha']
    print('filter parameters',stored['parameters'],'training and frozen epoch verified')
    return stored
def price():
    notes=loadj(OUT/'calibration/fit.json')
    widths=[0.,.001,.002,.004,.006,.008,.012,.016,.024,.032,.048]
    assert notes['widths']==widths and notes['n']==96
    train=(root/'inputs/train.txt').read_text().splitlines()[:96]
    assert [r['name']for r in notes['rows']]==train
    for r in notes['rows']:
        ref=loadj(OUT/'train'/(r['name'][:-4]+'.json'))
        assert ref['3']['side_bytes']==r['extras'] and r['changed'][0]==0
        if ref['audited']:assert r['hashes'][0]==ref['reference']
        assert r['changed']==sorted(r['changed'])
    amounts=np.array([x['sizes']for x in notes['rows']]).sum(0)
    extra=sum(x['extras']for x in notes['rows'])
    assert amounts.tolist()==notes['sizes'] and extra==notes['extras']
    step=int(np.argmin(np.abs(amounts+extra-amounts[0])))
    assert notes['width']==widths[step] and notes['delta']==amounts[step]+extra-amounts[0]
    print('trained dead zone',notes['width'],'offset',notes['delta'],'bytes')
    return widths[step]

def count(mask,gt,ctr,lab):
    _,area,pred=groups(mask)
    hit,false_area,false_count=location_match(ctr,pred,area)
    ids=np.unique(lab[mask & gt])
    return dict(tp=int((mask & gt).sum()),fp=int((mask&~gt).sum()),fn=int((gt&~mask).sum()),covered=len(ids),
                matched=hit,false_px=false_area,false_count=false_count)
def checked(d,note,gt,original,field,signal,raw,core):
    a=d['outputs'][field]
    assert a['sha']==sha(raw) and a['bytes']==len(raw) and a['target_px']==gt.sum()
    rec=f32(a['target'])
    assert len(rec)==len(original)
    diff=(rec.astype(float)-original.astype(float))**2
    assert math.isclose(diff.sum(),a['target_sse'],abs_tol=1e-8)
    assert np.isfinite(a['bg_sse']) and a['bg_sse']>=0
    if field in ('A','Slim'):assert note['recon']==a['pixels']
    if signal is not None:
        old=raw
        stripped,r,m=unwrap(old)
        m=m.astype(bool)
        cfg=note if field.startswith('Aligned')else note['1'if field=='One'else '3']
        assert np.all(core[m])and m.sum()==cfg['anchors']
        assert sha(old)==cfg['sha'] and len(old)==cfg['bytes']
        side=len(raw)-len(stripped)
        assert side==cfg['side_bytes']and sha(old[-side:])==cfg['sha_side']
        start='Slim' if field.startswith('Aligned')else 'A'
        q=d['outputs'][start]
        initial=f32(q['target'])
        wanted=np.clip(initial+r[gt],0.,255.)
        if field in ('Guided','AlignedNet'):
            assert np.array_equal(rec[m[gt]],wanted[m[gt]])
        else:
            assert np.array_equal(rec,wanted)
            all_m=bitmap(d['points'])
            assert all_m[m].all()
            before=f32(d['before']);target=f32(d['original'])
            y0=np.zeros_like(r);x0=np.zeros_like(r)
            y0[all_m]=before;x0[all_m]=target
            assert np.array_equal(y0[gt&m],initial[m[gt]])
            bg=~gt & m
            new=np.clip(y0[bg]+r[bg],0.,255.).astype(float)
            changed=np.sum((new-x0[bg])**2-(y0[bg].astype(float)-x0[bg])**2)
            assert math.isclose(a['bg_sse'],q['bg_sse']+changed,rel_tol=1.e-11,abs_tol=1e-7)
    return diff
def read_metrics(n,matched,stored):
    cfg=price()if matched else None
    cohort=(root/'inputs/test.txt').read_text().splitlines()[:n]
    db=load('originalA')['base']
    cues=json.loads(zlib.decompress(raw(root/'inputs/prediction.z')))
    result=[];objects=[];det=[];sizes=[]
    folder=root/'tables/residual664'
    for i,name in enumerate(cohort):
        stem=name[:-4];s=stem+'.json';c=bitmap(sorted(cues[name]))
        packet=raw(run/'originalA/packets'/(stem+'.bin'))
        assert sha(packet)==db[name]['sha']and len(packet)==int(db[name]['bytes'])
        ref=loadj(folder/'ordinary'/s)
        gt=bitmap(ref['gt']);lab,area,center=groups(gt)
        x=f32(ref['ref'])
        assert len(x)==gt.sum() and db[name]['target_px']==gt.sum() and len(area)==len(ref['tiles'])
        hit=np.unique(lab[c & gt])
        truth=lab[gt]
        for phase in (['ordinary','matched']if matched else ['ordinary']):
            orig=phase=='ordinary'
            d=ref if orig else loadj(folder/phase/s)
            assert d['gt']==ref['gt'] and d['ref']==ref['ref']and d['tiles']==ref['tiles']
            assert d['mode']==phase and d['model']==stored['sha'] and d['name']==name
            p=OUT/('test'if orig else 'matched')
            note=loadj(p/s)
            assert note['reference']==sha(packet) and note['name']==name
            assert note['fast_delta']<.051
            if not orig:assert cfg==note['width']
            blobs={}
            for k in ((1,3)if orig else (3,)):
                blob=raw(p/(stem+f'_{k}.bin'))
                stripped,r,m=unwrap(blob)
                nc=label(c,np.ones((3,3),bool))[1]
                assert len(blob)-len(stripped)==1+(2+k)*nc
                assert wrap(stripped,blob[-1-(2+k)*nc:],k)==blob
                if orig:assert stripped==packet
                else:assert sha(stripped)==note['base']and len(stripped)==note['base_bytes']
                blobs[k]=blob
                sizes.append(dict(name=name,mode=phase,profile=k,components=nc,anchors=int(m.sum()),
                                  targets=int((gt&m.astype(bool)).sum()),bytes=len(blob),base=len(stripped),extra=len(blob)-len(stripped)))
            if orig:
                modes={'A':None,'Blind':None,'One':1,'Three':3,'Guided':3}
            else:modes={'Slim':None,'Aligned':3,'AlignedNet':3}
            assert list(d['outputs'])==list(modes)
            for key,k in modes.items():
                data=blobs[k]if k else stripped
                errors=checked(d,note,gt,x,key,k,data,c)
                a=d['outputs'][key]
                if key=='A':
                    assert a['target_sse']==db[name]['target_sse'] and a['bg_sse']==db[name]['bg_sse']
                e=np.bincount(truth,weights=errors,minlength=len(area)+1)[1:]/area
                is_miss=~np.isin(np.arange(1,len(area)+1),hit)
                if key=='A':assert math.isclose(e.sum(),db[name]['instance_mse_sum'])
                for idx,vv in enumerate(e):
                    objects.append(dict(name=name,label=key,obj=idx+1,area=int(area[idx]),hit=int(not is_miss[idx]),mse=float(vv)))
                for detname,indexlist in a['pred'].items():
                    det.append(dict(name=name,label=key,detector=detname,nobj=len(area),**count(bitmap(indexlist),gt,center,lab)))
                result.append(dict(name=name,label=key,sha=a['sha'],luma_sha=a['pixels'],bytes=len(data),dy=1.,target_px=len(x),
                     target_sse=a['target_sse'],bg_sse=a['bg_sse'],object_count=len(area),instance_mse_sum=float(e.sum()),
                     small_count=int((area<=16).sum()),small_mse_sum=float(e[area<=16].sum()),
                     miss_count=int(is_miss.sum()),miss_mse_sum=float(e[is_miss].sum())))
    return result,objects,det,sizes

def intervals(items,base,ix,label,scope,ref):
    summary=summarize(items,base,ix,label)
    answer=dict(scope=scope,reference=ref,**summary)
    for group in ('instance','small','miss'):
        a,b=[v(u,group+'_mse_sum')for u in (base,items)]
        if a.sum()>0 and b.sum()>0:
            p,q=a[ix].sum(1),b[ix].sum(1)
            keep=(p>0)&(q>0)
            lower,upper=ci(10*np.log10(p[keep]/q[keep]))
            gain=10*math.log10(a.sum()/b.sum())
        else:gain=lower=upper=None
        answer.update({group+'_gain':gain,group+'_lo':lower,group+'_hi':upper})
    answer['unchanged_luminance']=sum(x['luma_sha']==y['luma_sha']for x,y in zip(items,base))
    return answer

def detection(rows,tag,name,detector):
    s=lambda key:int(sum(r[key]for r in rows))
    tp=s('tp');fp=s('fp');fn=s('fn');n=len(rows);obj=s('nobj')
    return dict(scope=name,label=tag,detector=detector,n=n,objects=obj,tp=tp,fp=fp,fn=fn,
                iou=100*tp/(tp+fp+fn),covered=s('covered'),pd3=100*s('matched')/obj,matched=s('matched'),
                false_count=s('false_count'),fa3=s('false_px')*1.e6/(65536*n))
def run_check(n,matched,verify,block=False,fold=False):
    if fold:matched=block=True
    check_train()
    model=check_model()
    results,objects,predicted,overhead=read_metrics(n,matched,model)
    others=ORDER if matched else ORDER[:5]
    if block:
        import block_stats
        block_stats.add(n,matched,results,objects,predicted,overhead)
        others=others+(['Block','BudgetBlock']if matched else ['Block'])
    if fold:
        import fold_stats
        fold_stats.add(n,results,objects,predicted,overhead)
        others=others+['Fold','Center','BudgetFold','BudgetCenter']
    sets={'first32':slice(0,32)}
    if n==664:sets.update(remaining=slice(32,None),all=slice(None))
    by={k:[r for r in results if r['label']==k]for k in others}
    assert all(len(rows)==n for rows in by.values()) and len(predicted)==2*len(results)
    comparisons=[(k,'A')for k in others]+[('Guided','Three')]
    if matched:comparisons.extend([('AlignedNet','Aligned'),('Aligned','Slim'),('AlignedNet','Slim')])
    if block:
        comparisons.append(('Block','Three'))
        if matched:comparisons.extend([('BudgetBlock','Aligned'),('BudgetBlock','Slim'),('BudgetBlock','Block')])
    if fold:
        comparisons.extend([('Fold','Block'),('Fold','Three'),('Fold','Center'),('BudgetFold','BudgetCenter'),
                            ('BudgetFold','Slim'),('BudgetFold','Fold'),('BudgetFold','Aligned'),('BudgetFold','BudgetBlock')])
    rows=[];tasks=[]
    for name,sl in sets.items():
        count=len(by['A'][sl]);ix=np.random.default_rng(20261226).integers(0,count,(5000,count))
        for tag,ref in comparisons:
            item=intervals(by[tag][sl],by[ref][sl],ix,tag,name,ref)
            rows.append(item)
            if ref=='A':
                for detector in ('msh','dna'):
                    subs=[r for r in predicted if r['label']==tag and r['detector']==detector][sl]
                    assert len(subs)==count
                    tasks.append(detection(subs,tag,name,detector))
    costs=[]
    for phase,k in [('ordinary',1),('ordinary',3),('matched',3),('block_ordinary',3),('block_matched',3),('fold_ordinary',3),('fold_matched',3)]:
        entries=[r for r in overhead if r['mode']==phase and r['profile']==k]
        if not entries:continue
        assert len(entries)==n
        total={key:sum(r[key]for r in entries)for key in ('components','anchors','targets','bytes','base','extra')}
        assert total['extra']==n+(2+k)*total['components']
        costs.append(dict(mode=phase,profile=k,**total))
    phase=('aligned' if matched else 'residual')+str(n)
    if block:phase=('budget'if matched else 'block')+str(n)
    if fold:phase='phase'+str(n)
    dest=root/'tables'/phase
    doc=dict(images=n,model=model,matched=matched,comparisons=rows,detection=tasks,overhead=costs)
    if block:doc['block']=True
    if fold:doc['fold']=True
    if not verify:
        dest.mkdir(exist_ok=True)
        (dest/'filtered.json').write_text(json.dumps(doc,allow_nan=False,indent=1))
    else:compare(doc,loadj(dest/'filtered.json'),[])
    for title,lines in [('comparisons',rows),('detection',tasks),('details',results),('instances',objects),('detectors_by_image',predicted),('side',overhead)]:
        p=dest/(title+'.csv')
        if not verify:output(p,lines)
        else:
            raw_rows=read(p)
            assert len(raw_rows)==len(lines)
            for u,r in zip(lines,raw_rows):
                assert u.keys()==r.keys()
                for key,val in u.items():
                    if val is None:assert not r[key]
                    elif isinstance(val,str):assert val==r[key]
                    else:assert math.isclose(val,float(r[key]),rel_tol=1.e-13,abs_tol=1.e-10)
    print('checked',n,'images',len(results),'decoded images',len(objects),'individual target measurements')
    if not verify:
        for r in rows:
            if r['n']==n:print(r['label'],r['reference'],'dB %.4f (%+.4f) bpp %.6f (%+.3f%%)'%(r['target'],r['target_gain'],r['bpp'],r['rate_pct']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,choices=(32,664),default=664)
    p.add_argument('--matched',action='store_true')
    p.add_argument('--block',action='store_true')
    p.add_argument('--fold',action='store_true')
    p.add_argument('--verify',action='store_true')
    run_check(**vars(p.parse_args()))
