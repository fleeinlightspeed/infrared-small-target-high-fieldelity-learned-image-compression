"""Audit matched, accelerated deployment timings without changing policy scores."""
import argparse
from pathlib import Path

import numpy as np

from dynamic_controls import read, group
from dynamic_timing import PACKAGE, describe, relative
from verify_overnight import RESULTS, check_sources, load, write_table


def audit(data,root,out):
    test = root/'test'
    a = load(test/'audit.json')
    rows = group(read(test/'details.csv'))
    control = {k:{r['name']:r for r in t} for k,t in rows.items()}
    val = group(read(root/'preformal/details.csv'))
    native = group(read(root/'smoke512/details.csv'))
    val_names,large_names = [[v['name'] for v in q['L']] for q in (val,native)]
    smoke = [val_names[0],large_names[0],val_names[1],large_names[1],val_names[2],val_names[0]]
    names = a['splits']['test']['names']
    assert len(names)==664
    stats = []
    timings = []
    graphs = []
    scripts = None
    for source,formal in [(data/'transformsmoke',False),(data/'transform',True)]:
        meta = load(source/'source.json')
        assert meta['release']==PACKAGE and meta['reference']==a['sha256']
        assert meta['split']==('test' if formal else 'val')
        assert set(meta['source'])=={'bench_transform.py','dynamic_backbone.py',
                                     'check_dynamic_release.py','stepcheck_dynamic.py'}
        check_sources(meta['source'])
        scripts = scripts or meta['source']
        assert scripts==meta['source']
        for method in ('L','S24','R2','R4'):
            result = load(source/(method+'.json'))
            assert result['method']==method
            points = result['records']
            expected = ([names[1]] + names[::1 if method=='S24' else 8]) if formal else smoke
            assert expected==[r['name'] for r in points]
            layers = {r['name']:r for r in result['graphs']}
            assert set(layers)=={'analysis','synthesis','context','hyper_mean','hyper_scale','actor'}
            for k,v in layers.items():
                used = method!='L' or k not in ('actor','synthesis')
                assert (v['graphs']>0)==(v['calls']>0)==(v['setup_s']>0)==used
                if k in ('analysis','hyper_scale','hyper_mean'):
                    assert v['calls']==len(points)
                graphs.append(dict(source=source.name,method=method,**v))
            for i,r in enumerate(points):
                name = r['name']
                assert r['warm']==(i==0 and formal)
                assert r['first']==('actor' if i%2==0 else 'transforms')
                info = r['info']
                assert info['side']==r['side']==(256 if formal or name in val_names else 512)
                assert info['bytes']<=info['baseline_bytes']
                if formal:
                    ref = control[method][name]
                    base = control['L'][name]
                else:
                    records = val if name in val_names else native
                    ref = next((v for v in records.get(method,[]) if v['name']==name),None)
                    base = next(v for v in records['L'] if v['name']==name)
                assert info['baseline_bytes']==int(base['size'])
                if ref is not None:
                    assert info['sha256']==ref['sha'] and info['luma_sha256']==ref['luma_sha']
                    assert info['bytes']==int(ref['size']) and info['integer_edits']==int(ref['edits'])
                assert info['steps']==(0 if method=='L' else 24 if method=='S24' else 32)
                assert info['actor_calls']<={'L':0,'S24':1,'R2':2,'R4':4}[method]
                for path in ['actor','transforms']:
                    event = r[path]
                    assert 0<event['encode_ms']<=event['total_ms'] and event['verify_ms']>0
                    assert 0<event['allocated']<=event['reserved']
                    timings.append(dict(source=source.name,method=method,path=path,
                                        image=name,first=path==r['first'],warm=r['warm'],side=r['side'],
                                        sha=info['sha256'],bytes=info['bytes'],
                                        total_ms=event['total_ms'],encode_ms=event['encode_ms'],
                                        verify_ms=event['verify_ms']))
            if not formal:
                assert points[0]['info']==points[-1]['info']
                continue
            for metric in ('total_ms','encode_ms','verify_ms'):
                x,y = [np.array([r[path][metric] for r in points[1:]]) for path in ('actor','transforms')]
                row = dict(method=method,scope=metric,images=len(x),
                           warm_actor_ms=points[0]['actor'][metric],warm_transforms_ms=points[0]['transforms'][metric],
                           base=x.mean(),**describe(y),**relative(x,y))
                stats.append(row)
                if metric=='total_ms':
                    print(method,len(x),'pairs',round(x.mean(),2),'to',round(y.mean(),2),'ms',
                          round(row['speedup'],3),'x')
    out.mkdir(exist_ok=True,parents=True)
    write_table(out/'transforms.csv',stats)
    write_table(out/'transform_timings.csv',timings)
    write_table(out/'transform_graphs.csv',graphs)
    # Report the user-visible, verified return path as well as time to file.
    # The four-method comparison uses the same every-eighth inputs for S24.
    costs = []
    for scope,samples in [('aligned83',names[::8]),('all664',names)]:
        for key in (('L','S24','R2','R4') if scope=='aligned83' else ('S24',)):
            sets = {}
            for path in ('actor','transforms'):
                subset = {r['image']:r for r in timings if r['source']=='transform'
                          and r['method']==key and r['path']==path and not r['warm']}
                rows = [subset[n] for n in samples]
                build,encode,verify = [np.asarray([r[column] for r in rows])
                                      for column in ('total_ms','encode_ms','verify_ms')]
                sets[path] = dict(prepare=build-encode,encode=encode,build=build,
                                  verify=verify,verified=build+verify)
            for stage,after in sets['transforms'].items():
                before = sets['actor'][stage]
                costs.append(dict(scope=scope,method=key,stage=stage,images=len(samples),
                                  before=before.mean(),**describe(after),**relative(before,after)))
    write_table(out/'transform_cost.csv',costs)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    audit(a.data,a.root,a.out or a.root/'timing')
