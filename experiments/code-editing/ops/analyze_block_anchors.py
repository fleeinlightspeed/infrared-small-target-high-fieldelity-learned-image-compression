"""Recheck fixed-trajectory measurements independently of Torch and data."""
import argparse
from pathlib import Path

import numpy as np

from audit_block_grpo import close,digest,load,write


def ratio(num,base,weights):
    v=(weights@num)/(weights@base)
    lo,hi=np.percentile(v,[2.5,97.5])
    return float(num.sum()/base.sum()),lo,hi


def study(folder,replay,out):
    out.mkdir(parents=True,exist_ok=True)
    info=load(replay/'measurements.json')
    assert info['source']==digest(Path(__file__).with_name('replay_block_anchors.py'))
    assert info['frozen_rows']==digest(folder/'rows.json')
    meta=load(folder/'config.json')
    assert meta['split']=='dev' and meta['names']==info['dev_names']
    names=meta['names']
    assert len(names)==(8 if info['pilot'] else 80)
    table={(r['name'],r['method']):r for r in load(folder/'rows.json')}
    branches=['A0'] if info['pilot'] else ['A0','B3']
    raw=info['observations']
    by={}
    for r in raw:
        key=r['name'],r['branch'],r['block'],r['origin'],r['refiner']
        assert key not in by
        by[key]=r
    npoints=0
    for n in names:
        for k in branches:
            for block in table[n,k]['blocks']:
                if 'end_target' not in block:
                    continue
                npoints+=1
                for obs in ['estimated','observed']:
                    for ref in branches:
                        item=by[n,k,block['block'],obs,ref]
                        assert block['kept_at_endpoint']==item['edits']
                        for suffix,L_key in [('_gt','sse'),('_roi','roi_sse')]:
                            close(item['L'+suffix],table[n,'L'][L_key],.0003)
                            original=item['initial'+suffix]
                            if obs=='observed':
                                assert original==0
                            else:
                                close(original,block['initial_error'+suffix],.003)
                            if obs=='estimated' and ref==k:
                                close(item['total'+suffix],block['drift'+suffix],.003)
                                close(item['change'+suffix],block['change_error'+suffix],.003)
                            a,b,c=[item[x+suffix] for x in ['initial','change','cross']]
                            close(a+b+c,item['total'+suffix])
                            assert abs(c)<=2*np.sqrt(a*b)+1e-4+2.e-5*(a+b)
    assert npoints*2*len(branches)==len(by)
    output=[]
    effects=[]
    rng=np.random.default_rng(122866)
    for k in branches:
        for j in range(1,5):
            for sample in ['reached','all_four']:
                use=4 if sample=='all_four' else j
                keep=[n for n in names if (n,k,use,'estimated','A0') in by]
                count=len(keep)
                if not count:
                    continue
                weights=rng.multinomial(count,np.ones(count)/count,5000)
                for region in ['gt','roi']:
                    common=dict(branch=k,block=j,sample=sample,images=count,region=region)
                    data={}
                    for ori in ['estimated','observed']:
                        for ref in branches:
                            seq=[by[n,k,j,ori,ref] for n in keep]
                            values={key:np.array([x[key+'_'+region] for x in seq]) for key in
                                    ('L','initial','change','cross','total')}
                            data[ori,ref]=values
                            base=values['L'].sum()
                            assert base>0
                            output.append(dict(**common,origin=ori,refiner=ref,
                                mean_edits=np.mean([x['edits'] for x in seq]),
                                L_sse=base,**{key:values[key].sum()/base for key in
                                                ('initial','change','cross','total')}))
                    for (a,b),(u,v) in [(('estimated',ref),('observed',ref)) for ref in branches]+(
                       [((ori,'A0'),(ori,'B3')) for ori in ['estimated','observed']] if 'B3' in branches else []):
                        values,after=data[a,b],data[u,v]
                        cur=dict(**common,before=a+'_'+b,after=u+'_'+v)
                        for metric in ['total','change']:
                            delta=after[metric]-values[metric]
                            val,lo,hi=ratio(delta,values['L'],weights)
                            cur[metric+'_delta']=val
                            cur[metric+'_lo']=lo
                            cur[metric+'_hi']=hi
                        effects.append(cur)
    write(out/'anchors.csv',output)
    write(out/'anchor-pairs.csv',effects)
    print('Matched',len(by),'measurements at',npoints,'fixed endpoints on',len(names),'images')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('replay',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    study(a.folder,a.replay,a.out)
