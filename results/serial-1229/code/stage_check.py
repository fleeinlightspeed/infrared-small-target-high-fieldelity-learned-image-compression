"""Offline duration accounting for the fixed encoder, without double-counting nested times."""
from report import ROOT,read,save_csv,load
from check_legacy import hashfile
from collections import Counter
import numpy as np,sys
def run(k):
    x=read(ROOT/'runs'/k/'stage.json')
    assert x['source']==hashfile(ROOT/'code/stage_time.py')
    _,r=load('E00','hold')
    a=[u for u in x['rows'] if u['sync']]
    b=[u for u in x['rows'] if not u['sync']]
    assert len(a)==len(b)==len(r)==64 and all(x['sha']==y['sha']==z['sha'] and x['name']==y['name']==z['name'] for x,y,z in zip(a,b,r))
    keys=['L_analysis','L_hyper','L_context','L_packet','edit_gain','edit_proposal','edit_one_block','edit_context','edit_delta','edit_packet']
    rows=[]
    for u,v in zip(a,b):
        assert set(u['stages'])<=set(keys)
        d={tag:sum(u['stages'].get(tag,[])) for tag in keys}
        d['L_other']=u['L']-sum(d[t] for t in keys if t.startswith('L_'))
        d['edit_other']=u['total']-u['L']-sum(d[t] for t in keys if t.startswith('edit_'))
        assert np.isclose(sum(d.values()),u['total']) and min(d.values())>=0
        rows.append(dict(name=u['name'],sync_ms=u['total'],original_ms=v['total'],base_ms=u['L'],**d))
    def vec(t):return np.array([y[t] for y in rows])
    summary=[]
    for key in keys+['L_other','edit_other']:
        count=sum(len(v['stages'].get(key,[])) for v in a)
        w=vec(key)
        s=dict(stage=key,mean=w.mean(),p50=np.median(w),p90=np.quantile(w,.9),per_call=w.sum()/count if count else None,
               calls_per_image=count/len(a) if count else None,percent=100*w.sum()/vec('sync_ms').sum())
        summary.append(s)
        print('{stage} {mean:.3f} ms ({percent:.1f}%)'.format(**s))
    save_csv(ROOT/'timing_stages.csv',summary)
    save_csv(ROOT/'timing_images.csv',rows)
    diff=vec('sync_ms')-vec('original_ms')
    draws=np.random.default_rng(1229).integers(0,64,(10000,64))
    print(x['gpu'],'L %.2f sync %.2f original %.2f, diff %.2f [%.2f,%.2f]'%(vec('base_ms').mean(),vec('sync_ms').mean(),
        vec('original_ms').mean(),diff.mean(),*np.quantile(diff[draws].mean(1),[.025,.975])))
if __name__=='__main__':run(sys.argv[1])
