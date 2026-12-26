"""Audit the 512px experiment and calculate paired changes without a GPU or input images."""
from analyze import *
import argparse,struct,zipfile
from confirm_values import compare
def readj(path):return json.loads(path.read_text())
def directory(phase,kind):return run/('Native_'+phase+'_'+kind)
def names(phase):return (root/'inputs/native'/(phase+'.txt')).read_text().splitlines()
def packet(location,entry,kind):
    filename=entry['stream'];data=(location/filename).read_bytes()
    assert Path(filename).name==filename and len(data)==entry['size']
    assert hashlib.sha256(data).hexdigest()==entry['sha']
    marker=data[:4]
    assert marker==(b'FLX1'if kind=='integer'else b'CEL1')
    off=4
    if marker==b'CEL1':
        dy,idx=struct.unpack_from('>fb',data,4)
        assert 0.04<=dy<=8 and dy==entry['dy'] and idx==entry['zidx']==0
        off+=5
    h,w,a,b,head,z=struct.unpack_from('>6I',data,off)
    assert (h,w,a,b)==(512,512,8,8) and head>0 and z>0 and len(data)>head+z+off+24

def check(phase,name,with_papers):
    src=directory(phase,'search');stem=name[:-4]
    meta=readj(src/(stem+'.json'))
    assert meta['split']==phase and meta['name']==name and meta['device']=='cuda' and meta['deterministic']
    opt=meta['choices'];base=opt['L']
    index=src/(stem+'.npz')
    assert hashlib.sha256(index.read_bytes()).hexdigest()==meta['file_sha']
    with np.load(index,allow_pickle=False)as z:
        assert set(z.files)=={'L','hyper','Z16','Pair16','Z32','Pair32'}
        for k in z.files:
            expected=8 if k=='hyper'else 32
            assert z[k].dtype==np.int16 and z[k].shape[-2:]==(expected,expected)
    for k,q in opt.items():
        packet(src,q,'integer')
        if k not in ('A','L'):
            assert q['size']<=base['size']and q['all_sse']<=base['all_sse']*1.01 and q['score']<=base['score']
            tr=q['trace']
            assert tr['tries']<=12 and len(tr['trajectory'])<=int(k[-2:])
            assert tr['measured']==1+len(tr['trajectory'])*25
            assert all(t['searched']==24 for t in tr['trajectory'])
    for k in ['Z','Pair']:
        assert opt[k+'16']['trace']['trajectory']==opt[k+'32']['trace']['trajectory'][:16]
    if with_papers:
        for method in ('gao','li02'):
            path=directory(phase,method)
            note=readj(path/'packets'/(stem+'_z+0.json'))
            assert note['config']['steps']==100 and note['config']['split']==phase and note['name']==name
            assert note['base']['sha']==base['sha']
            trials=note['trial']
            assert [r['step'] for r in trials]==[1,5,10,25,50,75,100]
            for item in trials:
                packet(path/'packets',item,'paper')
                with zipfile.ZipFile(path/(item['stream'][:-4]+'.npz'))as z:
                    assert z.testzip()is None and set(z.namelist())=={'q.npy','r.npy','dy.npy','idx.npy'}
            stored=readj(path/(stem+'_selection.json'))
            safe=min([base]+[u for u in trials if u['size']<=base['size'] and u['all_sse']<=1.01*base['all_sse']],key=lambda q:(q['score'],q['size']))
            assert stored['raw']['sha']==trials[-1]['sha'] and stored['cap']['sha']==safe['sha']
            opt[method+'_raw']=trials[-1]
            opt[method+'_cap']=safe
    return meta

def verify(first,n,phase='test',both=32):
    for i,name in enumerate(names(phase)[first:first+n],first):check(phase,name,i<both)
    print(phase,first,n,'verified integer and paper files')

def check_counts(raw,area,nobj):
    assert raw['tp']+raw['fn']==area and len(raw['indices'])==raw['fp']+raw['tp']
    assert sorted(set(raw['indices']))==raw['indices']
    assert 0<=raw['hit']<=nobj
    if raw['indices']:assert 0<=raw['indices'][0]<=raw['indices'][-1]<512**2

def analyze(table,n,verify_only=False):
    assert n in (32,201)
    src=root/'tables'/'external'/'metrics'
    target=root/'tables'/table
    hints=readj(root/'inputs/native/hints.json')
    order=names('test')[:n]
    records=[];per={};samples=[]
    for j,name in enumerate(order):
        note=check('test',name,j<32)
        raw=readj(src/(name[:-4]+'.json'))
        assert list(raw['outputs'])==list(note['choices'])
        labels=raw['outputs']['L']['objects'];cnt=len(labels)
        area=sum(o['area']for o in labels)
        assert raw['name']==name and raw['hint']['indices']==hints[name]['indices']
        for det in (raw['original'],raw['hint']):check_counts(det,area,cnt)
        assert len(set(raw['original']['indices'])^set(raw['hint']['indices']))==raw['core_diff']
        samples.append(dict(name=name,area=area,objects=cnt,core_diff=raw['core_diff'],**{k:raw['original'][k]for k in ('tp','fp','fn','hit')}))
        for tag,values in raw['outputs'].items():
            r=note['choices'][tag]
            assert r['sha']==values['sha'] and r['size']==values['bytes']
            errors=values['metrics'];objects=values['objects'];det=values['detection']
            assert errors['object_count']==cnt and errors['target_px']==area
            assert [(p['area'],p['obj'],p['hit'])for p in objects]==[(p['area'],p['obj'],p['hit'])for p in labels]
            assert math.isclose(sum(q['mse']*q['area']for q in objects),errors['target_sse'])
            assert math.isclose(sum(q['mse']for q in objects),errors['instance_mse_sum'])
            for name_group,filter_fn in [('small',lambda a:a['area']<=16),('miss',lambda a:not a['hit'])]:
                part=[q for q in objects if filter_fn(q)]
                assert len(part)==errors[name_group+'_count']
                assert math.isclose(sum(q['mse']for q in part),errors[name_group+'_mse_sum'])
            check_counts(det,area,cnt)
            row=dict(name=name,label=tag,sha=values['sha'],bytes=r['size'],**errors,
                **{k:det[k]for k in ('tp','fp','fn','hit')})
            records.append(row)
            per.setdefault(tag,[]).append(row)
    summary=[];paired=[]
    def iou(data,ids=None):
        part=[v(data,k) for k in ('tp','fp','fn')]
        tot=[a.sum()if ids is None else a[ids].sum(1)for a in part]
        return 100*tot[0]/sum(tot)
    for start,stop in [(0,32)]+([(32,201),(0,201)] if n==201 else []):
        scope='first32' if stop==32 else ('remaining'if start else 'all')
        ix=np.random.default_rng(20261226).integers(0,stop-start,size=(5000,stop-start))
        ref=per['L'][start:stop];tot=len(ref)
        for tag,col in per.items():
            if len(col)<stop:continue
            a=col[start:stop]
            assert len(a)==tot and [q['name']for q in a]==order[start:stop]
            ratios=v(a,'bytes')/v(ref,'bytes')
            sse=v(a,'target_sse')
            targets=v(a,'target_px').sum()
            objects=v(a,'object_count').sum()
            miss=int(v(a,'miss_count').sum())
            small=int(v(a,'small_count').sum())
            stats=dict(scope=scope,label=tag,images=tot,bytes=int(v(a,'bytes').sum()),bpp=8*v(a,'bytes').mean()/(512**2),
                objects=int(objects),pixels=int(targets),target=ps(sse.sum(),targets),
                instance=ps(v(a,'instance_mse_sum').sum(),objects),
                bg=ps(v(a,'bg_sse').sum(),tot*512**2-targets),
                small=small,small_psnr=ps(v(a,'small_mse_sum').sum(),small),
                covered_psnr=ps(v(a,'instance_mse_sum').sum()-v(a,'miss_mse_sum').sum(),objects-miss),
                miss=miss,miss_psnr=ps(v(a,'miss_mse_sum').sum(),miss),detected=int(v(a,'hit').sum()),
                iou=float(iou(a)),original_iou=float(iou(samples[start:stop])),longer=int(np.sum(ratios>1)),
                reuse=sum(x['sha']==y['sha'] for x,y in zip(a,ref)),
                core_diff=int(v(samples[start:stop],'core_diff').sum()))
            summary.append(stats)
            for ctrl in ('L','A','Z16','Z32','Pair16'):
                c=per[ctrl][start:stop]
                result=dict(scope=scope,ref=ctrl,label=tag,images=tot,
                     wins=int(np.sum(v(c,'target_sse')>sse+1e-6)),loss=int(np.sum(v(c,'target_sse')<sse-1e-6)))
                def compute(x,y,rate=False):
                    f=(lambda x,y:100*(y/x-1))if rate else (lambda x,y:10*np.log10(x/y))
                    if x.sum()<=0 or y.sum()<=0:return None,None,None
                    a0,b0=x[ix].sum(1),y[ix].sum(1)
                    valid=(a0>0)&(b0>0)
                    return float(f(x.sum(),y.sum())),*ci(f(a0[valid],b0[valid]))
                for key,field in [('target','target_sse'),('instance','instance_mse_sum'),('bg','bg_sse'),('rate','bytes'),('small','small_mse_sum'),('miss','miss_mse_sum')]:
                    result[key],result[key+'_lo'],result[key+'_hi']=compute(v(c,field),v(a,field),key=='rate')
                result['covered'],result['covered_lo'],result['covered_hi']=compute(
                     v(c,'instance_mse_sum')-v(c,'miss_mse_sum'),v(a,'instance_mse_sum')-v(a,'miss_mse_sum'))
                result['iou']=float(iou(a)-iou(c))
                result['iou_lo'],result['iou_hi']=ci(iou(a,ix)-iou(c,ix))
                paired.append(result)
    data=dict(n=n,summary=summary,comparisons=paired)
    if verify_only:
        compare(data,readj(target/'external.json'),[])
    else:
        target.mkdir(exist_ok=True)
        (target/'external.json').write_text(json.dumps(data,indent=1,allow_nan=False))
        output(target/'summary.csv',summary);output(target/'paired.csv',paired);output(target/'by_image.csv',records)
        output(target/'original.csv',samples)
    print('Native 512 px',n,'verified',len(records),'outcomes,',len(paired),'paired estimates')
    if not verify_only:
        for r in paired:
            if r['ref']=='L':print(r['scope'],r['label'],'%+.3f [%+.3f,%+.3f]dB, %+.2f%%'%(r['target'],r['target_lo'],r['target_hi'],r['rate']))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('table')
    parser.add_argument('n',type=int)
    parser.add_argument('--verify-only',action='store_true')
    analyze(**vars(parser.parse_args()))
