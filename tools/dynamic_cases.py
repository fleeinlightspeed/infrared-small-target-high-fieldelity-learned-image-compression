"""Verify predetermined case sampling, displayed pixel arrays and CLI checks."""
import argparse
import base64
import math
from pathlib import Path

import numpy as np

from dynamic_controls import read
from dynamic_timing import OPS, PACKAGE
from verify_overnight import RESULTS, load, sha, write_table, check_sources


def pixels(raw,n):
    x = np.frombuffer(base64.b64decode(raw,validate=True),dtype='<f4').astype(float)
    assert x.shape==(n*n,) and 0<=x.min()<=x.max()<=255.001 and np.isfinite(x).all()
    return x


def check(samples, table, out):
    payload = load(samples)
    audit = load(table/'audit.json')
    test = audit['splits']['test']
    assert payload['script']==sha((OPS/'inspect_dynamic_cases.py').read_bytes())
    assert payload['rows']==test['files']['rows.json'] and payload['lock']==audit['sha256']
    assert payload['primary']=='S24' and payload['size']==48
    assert payload['methods']==['L','S24','C16','R2','R4']
    rows = {(r['name'],r['method']):r for r in read(table/'details.csv')}
    def gain(n):
        return 10*math.log10(float(rows[n,'L']['sse'])/float(rows[n,'S24']['sse']))
    ordered = sorted(test['names'],key=lambda n:(gain(n),n))
    expected = [('p'+str(p),ordered[round(p/100*(len(ordered)-1))]) for p in (0,10,25,50,75,90,100)]
    missed = sorted(r['name'] for r in read(table/'instances.csv') if r['method']=='L' and r['missed']=='True')
    expected.append(('miss',missed[0]))
    assert [(c['kind'],c['name']) for c in payload['cases']]==expected
    n = payload['size']
    report = []
    for item in payload['cases']:
        name = item['name']
        assert 0<=min(item['x'],item['y']) and max(item['x'],item['y'])<=256-n
        for f in ('reference','box','prediction'):
            assert item[f]==sorted(set(item[f])) and all(0<=i<n*n for i in item[f])
        assert item['reference'] and set(item['prediction'])<=set(item['box'])
        source = pixels(item['source'],n)
        inside = item['reference']
        assert list(item['data'])==payload['methods']
        for key,r in item['data'].items():
            data = rows[name,key]
            assert str(r['pixels'])==data['target']
            assert r['sha']==data['sha'] and r['reason']==data['reason']
            assert r['size']==int(data['size']) and r['edits']==int(data['edits'])
            assert r['sse']==float(data['sse']) and len(inside)<=r['pixels']
            x = pixels(r['lum'],n)
            crop = float(np.square(x[inside]-source[inside]).sum())
            assert crop<=r['sse']+1.e-7
            if len(inside)==r['pixels']:
                assert math.isclose(crop,r['sse'],abs_tol=1.e-7)
            report.append(dict(case=item['kind'], name=name, method=key, x=item['x'], y=item['y'],
                               bytes=r['size'], edits=r['edits'], target=r['pixels'], inside=len(inside),
                               full_gain=10*math.log10(item['data']['L']['sse']/r['sse']),
                               window_sse=crop, full_sse=r['sse'], sha=r['sha']))
    out.mkdir(parents=True, exist_ok=True)
    write_table(out/'case_windows.csv',report)
    print('Checked', len(report),'decoded image windows and all quantile ranks')


def missed(samples,table,out):
    data = load(samples)
    audit = load(table/'audit.json')
    check_sources(data['files'])
    assert data['files']['dynamic_missed.py']==sha((OPS/'dynamic_missed.py').read_bytes())
    assert data['lock']==audit['sha256'] and data['rows']==audit['splits']['test']['files']['rows.json']
    methods = ['L','S24','C16','R2','R4']
    assert data['methods']==methods and data['size']==48
    rows = {(v['name'],v['method']):v for v in read(table/'details.csv')}
    objects = {(v['name'],int(v['id']),v['method']):v for v in read(table/'instances.csv') if v['missed']=='True'}
    keys = sorted((name,j) for name,j,k in objects if k=='L')
    assert [(c['name'],c['id']) for c in data['cases']]==keys and len(keys)==18
    records = []
    for i,c in enumerate(data['cases'],1):
        name,j = c['name'],c['id']
        assert c['kind']=='miss'+str(i) and list(c['data'])==methods
        assert 0<=min(c['x'],c['y']) and max(c['x'],c['y'])<=208
        for field in ('reference','prediction','box','focus'):
            assert c[field]==sorted(set(c[field])) and all(0<=v<48**2 for v in c[field])
        ids = c['focus']
        assert ids and set(ids)<=set(c['reference']) and not set(ids)&set(c['prediction'])
        assert set(c['prediction'])<=set(c['box'])
        x = pixels(c['source'],48)
        for k in methods:
            item = c['data'][k]
            g,t = rows[name,k],objects[name,j,k]
            assert g['sha']==item['sha'] and int(g['size'])==item['size'] and int(g['edits'])==item['edits']
            assert g['reason']==item['reason'] and int(g['target'])==item['pixels'] and float(g['sse'])==item['sse']
            assert float(t['sse'])==item['object_sse'] and len(ids)==int(t['area'])
            y = pixels(item['lum'],48)
            sse = float(np.square(x[ids]-y[ids]).sum())
            assert math.isclose(sse,item['object_sse'],abs_tol=1.e-8)
            records.append(dict(case=c['kind'],name=name,object=j,method=k,x=c['x'],y=c['y'],
                         pixels=len(ids),sse=sse,gain=10*math.log10(c['data']['L']['object_sse']/sse),
                         image_gain=10*math.log10(c['data']['L']['sse']/item['sse']),sha=item['sha']))
    out.mkdir(parents=True,exist_ok=True)
    write_table(out/'missed_windows.csv',records)
    print('Checked',len(records),'decoded crops centered on',len(keys),'missed instances')


def cli(result, table):
    record = load(result)
    assert record['release']==PACKAGE and record['script']==sha((OPS/'cli_dynamic.py').read_bytes())
    ref = {r['method']:r for r in read(table/'details.csv') if r['name']==record['name']}
    assert record['model']=='S24' and record['decoded']['integer_roundtrip']
    def same(r,k):
        assert r['sha256']==ref[k]['sha'] and r['luma_sha256']==ref[k]['luma_sha']
        assert r['bytes']==int(ref[k]['size'])
    for key in ('detected','cached','decoded'):
        same(record[key], 'S24')
    assert [r['steps'] for r in record['session']]==[0,1,7,24,32]
    for r in record['session']:
        assert 0<=r['integer_edits']<=r['steps'] and r['bytes']<=int(ref['L']['size'])
        assert r['actor_calls']==int(r['steps']>0)
        if r['steps'] in (0,24,32):
            same(r,'L' if not r['steps'] else 'S'+str(r['steps']))
    print('Checked CLI source, budgets, frame digests and independent decoder')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence',type=Path)
    p.add_argument('--root',type=Path,default=RESULTS/'dynamic-1227')
    p.add_argument('--out',type=Path)
    p.add_argument('--cli-only',action='store_true')
    a=p.parse_args()
    cli(a.evidence/'cli25/result.json',a.root/'preformal')
    if not a.cli_only:
        check(a.evidence/'cases/cases.json',a.root/'test',a.out or a.root/'test')
        missed(a.evidence/'missed/instances.json',a.root/'test',a.out or a.root/'test')
