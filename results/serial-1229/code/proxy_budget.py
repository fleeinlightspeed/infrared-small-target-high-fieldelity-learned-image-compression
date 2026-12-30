"""Distinguish consumed pretraining from the lineage selected for inference."""
from report import ROOT, read, load, ratio, save_csv
from necessity import rows, cfg, verified, fits, working, proxy
from check_legacy import hashfile
import sys
def calculate(through=8):
    def log(k):return rows(fits(k)/'learning.jsonl')
    def vals(t):return {f:t[f] for f in ('core','box','all','score')}
    old=read(fits('J03')/'best.json')
    assert old==min(log('J03'),key=lambda t:t['score'])
    assert old['step']==4800 and log('J03')[-1]['step']==8000
    assert cfg('G01')['initial']==hashfile(fits('J03')/'proxy.pt')
    assert vals(log('G01')[0])==vals(old)
    base=cfg('G05')
    for i in [0,1]:
        x,y=log('X06')[i],log('G05')[i]
        assert vals(x)==vals(y) and x['loss']==y['loss']
    arms=['G01','G05','G06']+[f'X{i:02d}' for i in range(6,through+1)]
    res=[]
    for name in arms:
        if name.startswith('X'):proxy(name)
        m=cfg(name)
        for f in ['fit','hold','templates','data_sha','dev_sha','loss','sample_seed','lr','eta_min']:
            assert m[f]==base[f]
        assert len(m['fit'])==583 and len(m['hold'])==64
        for f in ['batch','views','seed','aux','unfreeze']:assert m['args'][f]==base['args'][f]
        a,j=working(name);r,ref=working('E00')
        ref.update(predictor=j['predictor'],sha256=hashfile(fits(name)/'final.pt'))
        assert a==r and j==ref
        prev=dict(G01='J03',X07='G05',X08='G06').get(name)
        first=log(prev)[-1] if prev else None
        init=(old if prev=='J03' else first)
        sk=log(name);end=sk[-1]
        assert end['step']==m['args']['steps']
        if init:
            for f in ['score','core','box','all']:
                import numpy as np
                assert np.allclose(init[f],sk[0][f],rtol=0,atol=1e-6),(name,f,init[f],sk[0][f])
        else:assert m['initial'] is None
        met=verified(name)['metrics']
        def small(x):
            return sum(o['sse'] for v in x for o in v['objects'] if o['area']<=16)
        pooled=float(ratio(*[small(x) for x in load(name,'hold')]))
        total=(first['step'] if first else 0)+end['step']
        res.append(dict(arm=name,network=m['args']['model'],parameters=m['weights'],pretrain=prev or '',
                   initial_from_step=init['step'] if init else 0,pretrain_updates=first['step'] if first else 0,
                   updates=end['step'],consumed=total,inherited_plus_current=(init['step'] if init else 0)+end['step'],
                   start_core=sk[0]['core'][0],end_core=end['core'][0],end_score=end['score'],
                   fit_seconds=(first['seconds'] if first else 0)+end['seconds'],db=met['gain'],small=pooled,small_per_instance=met['small'],
                   file_sha=j['sha256']))
        print(name,total,'terminal core %.4f gain %+.4f fit s %.1f'%(end['core'][0],met['gain'],res[-1]['fit_seconds']))
    if through==8:save_csv(ROOT/'necessary_budget.csv',res)
if __name__=='__main__':calculate(int(sys.argv[1]) if len(sys.argv)>1 else 8)
