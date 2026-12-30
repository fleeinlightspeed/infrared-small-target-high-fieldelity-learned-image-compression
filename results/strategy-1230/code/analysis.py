"""Validate artifacts offline, compare predictions image by image and make run tables."""
from pathlib import Path
import argparse,hashlib,json,math,sys,csv,struct
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
S=ROOT.parent/'serial-1229'
sys.path.insert(0,str(S/'code'))
from report import read,load,aligned,compare,save_csv,vector
from training_audit import digest
N={'hold':64,'test':664,'ir_test':201,'si_val':34}
def table(d,method):
    data=read(d/'rows.json')
    return [v for v in data if v['method']==method]
def check_files(d):
    cfg=read(d/'config.json')
    split=d.name
    asserts=cfg['names']
    inventory=read(ROOT/'splits.json')['files']
    lookup={'hold':'n_hold','test':'n_test','ir_test':'ir_test','si_val':'si_val'}[split]
    assert len(asserts)==N[split]==len(set(asserts)) and all(lookup+'/'+k in inventory for k in asserts)
    assert cfg['freeze']==digest(d.parent/'freeze.json')
    records=read(d/'rows.json')
    arms=['L']+cfg['arms']
    assert len(records)==len(arms)*len(asserts)
    counts=0
    for i,name in enumerate(asserts):
        chunk=records[i*len(arms):(i+1)*len(arms)]
        base=chunk[0]
        assert [v['method'] for v in chunk]==arms
        assert read(d/'frames'/f'{i:04d}.json')==chunk
        for v in chunk:
            assert v['name']==name and v['target']==base['target']
            assert sum(obj['area'] for obj in v['objects'])==v['target']
            assert abs(sum(obj['sse'] for obj in v['objects'])-v['sse'])<1.e-6
            assert v['reconstructions']==0 and v['size']<=base['size'] and 0<=v['edits']<=32
            b=(d/'frames'/f"{i:04d}_{v['method']}.flx").read_bytes()
            assert b.startswith(b'FLX1') and hashlib.sha256(b).hexdigest()==v['sha'] and len(b)==v['size']
            side=256 if split in ('hold','test') else 512
            assert struct.unpack_from('>4I',b,4)==(side,side,side//64,side//64)
            assert math.isfinite(v['sse']) and math.isfinite(v['bg']) and v['bg']>=0
            counts+=1
            if v['method']=='L':continue
            assert v['observation']=='zero' and not v['measured_guard']
            assert v['policy_forwards']==(8 if v['method']=='E2' else 1)*v['passes']
            if v['reason']=='accepted':
                assert v['trial_bytes']==len(b)
            else:
                assert v['sha']==base['sha']
                if v['reason']=='bytes':assert v['trial_bytes']>base['size']
    return counts

def reference(split):
    if split in ('test','hold'):return load('CM07' if split=='test' else 'M07',split)
    folder=ROOT/'runs/E3W_eval'/split
    return table(folder,'L'),table(folder,'M07')

def logratio(a,b):return float(10*np.log10(np.sum(a)/np.sum(b)))
def small(rows):return np.array([sum(o['sse']/o['area'] for o in r['objects'] if o['area']<=16) for r in rows])
def size(rows):
    return sum(o['area']<=16 for r in rows for o in r['objects'])
def paired(arrays,operation,seed=1229):
    rng=np.random.default_rng(seed)
    a=np.stack(arrays)
    s=a.sum(1)
    val=operation(s)
    trials=[]
    for _ in range(20):
        ix=rng.integers(0,a.shape[1],(500,a.shape[1]))
        with np.errstate(invalid='ignore',divide='ignore'):
            trials.extend(operation(a[:,ix].sum(2)))
    lo,hi=np.nanquantile(np.where(np.isfinite(trials),trials,np.nan),[.025,.975])
    return dict(delta=float(val),lo=float(lo),hi=float(hi))
def one_stat(l,r,arm,which):
    aligned(l,r)
    total=lambda rows,k:sum(v[k] for v in rows)
    mean=lambda k:float(vector(r,k).mean())
    contrast=compare(l,r)
    size0=size(l)
    reference=vector(l)
    bg0=vector(l,'bg')
    put=vector(r)
    return dict(arm=arm,split=which,images=len(l),pixels=total(l,'target'),
       target_psnr=10*math.log10(255**2*total(l,'target')/sum(put)),gain=contrast['delta'],
       bg=logratio(bg0,vector(r,'bg')),full=logratio(reference+bg0,put+vector(r,'bg')),
       small_n=size0,small=logratio(small(l),small(r)) if size0 else None,
       bytes=total(r,'size'),L_bytes=total(l,'size'),byte_returns=sum(v['reason']=='bytes' for v in r),
       worse=contrast['loss'],ties=contrast['tie'],better=contrast['win'],accepted=sum(v['reason']=='accepted' for v in r),
       edits=mean('edits'),synthesis=max(vector(r,'reconstructions')),oversize=int(sum(vector(r,'size')>vector(l,'size'))),
       blocks=mean('passes'),decisions=mean('decisions'),scheduled=mean('passes')*(8 if arm=='E2' else 1),
       ms=1000*mean('seconds'),median_ms=1000*np.median(vector(r,'seconds')))
def matched(l,m,a,split):
    t=compare(m,a)
    small_images=sum(any(o['area']<=16 for o in row['objects']) for row in m)
    estimate=None
    if small_images>1:
        estimate=paired([small(m),small(a)],lambda x:10*np.log10(x[0]/x[1]))
    elif small_images==1:
        # A singleton cluster cannot identify uncertainty across images.
        estimate=dict(delta=logratio(small(m),small(a)),lo=None,hi=None)
    t.update(small=estimate,small_images=small_images,
             bg=paired([vector(m,'bg'),vector(a,'bg')],lambda x:10*np.log10(x[0]/x[1])))
    t['sse_saved']=float(sum(vector(m))-sum(vector(a)))
    t['top_differences']=[dict(name=m[j]['name'],sse_M07=m[j]['sse'],sse_arm=a[j]['sse'],
                           baseline=l[j]['sse'],file_M07=m[j]['size'],file_arm=a[j]['size'])
                           for j in np.argsort(-np.abs(vector(m)-vector(a)))[:5]]
    return t
def verify_train(arm):
    d=ROOT/'runs'/arm
    assert (d/'status').read_text().strip()=='0'
    cfg=read(d/'fit/config.json')
    sha=digest(d/'fit/final.pt')
    assert sha==digest(d/'fit/epoch_046.pt')
    assert cfg['updates']==3374 and cfg['seed']==1729
    if arm=='E1':
        batches=read(ROOT/'real_training.json')
        assert batches['steps']==3374 and cfg['fit']==583
    else:
        rows=[json.loads(v) for v in (d/'fit/batches.jsonl').read_text().splitlines()]
        ref=[v for e in read(S/'runs/M07/fit/orders.json') for v in e]
        assert len(rows)==len(ref)==1687
        assert rows[-1]['sha']==sha
        for i,(a,(b,c,t)) in enumerate(zip(rows,ref)):
            assert a['batch']==i+1 and a['updates']==2*(i+1)
            assert a['steps']==t and a['direct']==c and len(a['images'])==len(b)==len(set(a['images']))
            if arm in ('E2','E3W'):assert b==a['images']
            if 'sha' in a:assert a['sha']==digest(d/'fit'/f'epoch_{i//37+1:03d}.pt')
        counts=np.bincount([i for v in rows for i in v['images']],minlength=cfg['fit'])
        assert counts.tolist()==read(d/'fit/counts.json')
        assert counts.sum()==26587 and int(np.ptp(counts))==1
        if arm=='E3DW':
            paired_rows=[json.loads(v) for v in (ROOT/'runs/E3D/fit/batches.jsonl').read_text().splitlines()]
            assert [a['images'] for a in rows]==[a['images'] for a in paired_rows]
    return sha,cfg

def analyze(arm):
    d=ROOT/'runs'/(arm+'_eval')
    assert (d/'status').read_text().strip()=='0'
    sha,cfg=verify_train(arm)
    meta=read(d/'freeze.json')
    assert meta['arms'][1]['arm']==arm and meta['arms'][1]['sha256']==sha
    record=dict(arm=arm,params=cfg['parameters'],width=cfg['width'],weight=sha,train_images=cfg['fit'],splits={})
    for split in meta['sets']:
        folder=d/split
        num=check_files(folder)
        l,ref=reference(split)
        actual=table(folder,'L')
        aligned(l,actual,True)
        a=table(folder,arm)
        ref_copy=table(folder,'M07')
        own=one_stat(actual,a,arm,split)
        compare_main=matched(actual,ref,a,split)
        res=dict(metrics=own,files=num,ref_metrics=one_stat(l,ref,'M07',split),vs_M07=compare_main)
        if ref_copy:
            aligned(ref,ref_copy,True)
            res['matched_time_ms']=paired([vector(ref_copy,'seconds'),vector(a,'seconds')],
                                          lambda x:(x[1]-x[0])*1000/len(a))
            res['ref_ms_now']=1000*float(np.mean(vector(ref_copy,'seconds')))
        res['vs_L']=compare(actual,a)
        record['splits'][split]=res
        print(arm,split,'gain %.5f vs M07 %+.5f [%.5f, %.5f] W/T/L %d/%d/%d' % (own['gain'],
            *[compare_main[k] for k in ('delta','lo','hi','win','tie','loss')]),flush=True)
    (ROOT/(arm+'.json')).write_text(json.dumps(record,indent=1,allow_nan=False))
    return record

def factorial():
    all_rows=[]
    for split in N:
        l,m=reference(split)
        rows=[m]+[table(ROOT/('runs/'+arm+'_eval')/split,arm) for arm in ['E3W','E3D','E3DW']]
        for arm,v in zip(['M07','E3W','E3D','E3DW'],rows):
            aligned(l,v)
        def effect(total):
            a,b,c,d=-10*np.log10(total)
            return [b-a,c-a,d-b,d-c,d-a,(c-a+d-b)*.5,(b-a+d-c)*.5,d-c-b+a]
        for i,key in enumerate(['wide_single','data_48','data_96','wide_mixed','combined','avg_data','avg_width','interaction']):
            entry=paired([vector(v) for v in rows],lambda x:effect(x)[i])
            all_rows.append(dict(split=split,contrast=key,**entry))
    save_csv(ROOT/'factorial.csv',all_rows)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arms',nargs='+')
    args=parser.parse_args()
    for arm in args.arms:analyze(arm)
    results=[read(ROOT/f'{a}.json') for a in ['E1','E2','E3W','E3D','E3DW'] if (ROOT/f'{a}.json').exists()]
    save_csv(ROOT/'results.csv',[dict(r['metrics'],delta=r['vs_M07']['delta'],lo=r['vs_M07']['lo'],hi=r['vs_M07']['hi'])
                               for d in results for r in d['splits'].values()])
    if len(results)==5:factorial()
