"""Verify predictions against the archived reconstructions. Resample paired images."""
from analyze import *
from extra import read
import argparse

def evaluate(table,job):
    pt=root/'tables'/table
    detector='dna'if job.startswith('dna_')else 'detector'
    meta=json.loads((pt/'stats.json').read_text())
    names=meta['names'];n=len(names)
    directory=run/job
    keys=['input','input_gray','A']+[x['label']for x in meta['rows']]
    checks={'A':load('originalA')['base']}
    assert keys[3]=='L'
    for k in keys[3:]:
        if k=='L':t=keys[4].rsplit('_',1)[0];which='base'
        else:t,which=k.rsplit('_',1)
        snap=pt/'evaluated'/t
        checks[k]={r['name']:r for r in read(snap/'results.csv')if r['kind']==which}
    by_label={k:[] for k in keys}
    for name in names:
        data=json.loads((directory/(name[:-4]+'.json')).read_text())
        assert data['name']==name and list(data['outcomes'])==keys
        full=data['outcomes']['input']
        for k,rec in data['outcomes'].items():
            pred=rec.pop('prediction')
            assert pred==sorted(set(pred)) and len(pred)==rec['tp']+rec['fp']
            assert not pred or (pred[0]>=0 and pred[-1]<65536)
            assert rec['saved']<=rec['prior']<=rec['count'] and rec['hit']==rec['saved']+rec['recovered']
            assert rec['count']==full['count'] and rec['rings']>0 and rec['rings']<=rec['count']
            if k not in ('input','input_gray'):
                a=checks[k][name]
                assert a['sha']==rec['sha'] and float(a['target_px'])==rec['tp']+rec['fn']
                assert float(a['object_count'])==rec['count'] and float(a['small_count'])==rec['small']
                assert float(a['miss_count'])==rec['count']-rec['prior']
                for loss in ('target_sse','bg_sse'):
                    assert math.isclose(float(a[loss]),rec[loss],rel_tol=1e-10,abs_tol=1.e-6),(k,name,loss,a[loss],rec[loss])
            by_label[k].append(dict(key=k,name=name,**rec))
    output(pt/(detector+'_by_image.csv'),[r for block in by_label.values()for r in block])
    idx=np.random.default_rng(20261226).integers(0,n,size=(5000,n))
    def metrics(rows):
        slots={key:v(rows,key)for key in ['tp','fp','fn','hit','count','small','small_hit','contrast','rings']}
        def ratio(a,b,factor=100.):
            den=b[idx].sum(1);res=np.full(len(idx),np.nan)
            np.divide(a[idx].sum(1)*factor,den,out=res,where=den>0)
            return (a.sum()*factor/b.sum() if b.sum()>0 else None,res)
        t=slots['tp']
        return dict(iou=ratio(t,t+slots['fp']+slots['fn']),precision=ratio(t,t+slots['fp']),
                    recall=ratio(t,t+slots['fn']),hit_pct=ratio(slots['hit'],slots['count']),
                    small_hit_pct=ratio(slots['small_hit'],slots['small']),
                    contrast_mae=ratio(slots['contrast'],slots['rings'],1.))
    numbers={k:metrics(r)for k,r in by_label.items()}
    result=[]
    for k,rows in by_label.items():
        row=dict(label=k,n=n)
        for h in ('count','hit','prior','saved','recovered','small','small_hit','fp','tp','fn','rings','cache_diff'):
            row[h]=int(v(rows,h).sum())
        for met,(value,rep) in numbers[k].items():
            row[met]=value
            for ref in ['A','L','Zlocal_raw']:
                if ref not in numbers:continue
                a,b=numbers[ref][met];d=rep-b
                good=d[np.isfinite(d)]
                key=met+'_vs_'+ref
                row[key]=float(value-a) if value is not None and a is not None else None
                row[key+'_lo'],row[key+'_hi']=ci(good)if n>1 else (None,None)
        result.append(row)
        print(k,'IoU %.3f hits %d/%d ring error %.4f'%(row['iou'],row['hit'],row['count'],row['contrast_mae']))
    print('raw/cache threshold mask divergent pixels',result[0]['cache_diff'])
    output(pt/(detector+'.csv'),result)
    (pt/(detector+'.json')).write_text(json.dumps(result,indent=1,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('table')
    p.add_argument('--job',default='detections')
    evaluate(**vars(p.parse_args()))
