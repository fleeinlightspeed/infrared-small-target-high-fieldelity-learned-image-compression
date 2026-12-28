"""Offline check of the legacy block support, matched boundary metrics and 8-bit outputs."""
import argparse
import csv
import math
from pathlib import Path
import shutil

import numpy as np

from verify_overnight import ROOT, check_sources, load, psnr, sha, write_table

RUN = ROOT/'results/overnight-1227'
KEYS = ['A','Slim','BudgetBlock','L','C16','C32','G32','Z16']


def read(file):
    with file.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def base_and_geometry(block):
    # Read only the two coordinate bytes and the one-bit choice of footprint.
    # No decoder, original image, ground truth, Torch or SciPy is required.
    assert block[:4]==b'FB21'
    count = block[-1]
    tail = block[-1-5*count:]
    mask = np.zeros((256,256),np.uint8)
    for k in range(count):
        y,x,p = tail[5*k:5*k+3]
        narrow = p<128
        for dy in range(-2,3):
            for dx in range(-2,3):
                present = max(abs(dy),abs(dx))<=1 if narrow else abs(dy)+abs(dx)<=3
                if present and 0<=y+dy<256 and 0<=x+dx<256:
                    mask[y+dy,x+dx] = 1
    edges = sum(np.count_nonzero(np.diff(mask,axis=d)) for d in (0,1))
    return b'FLX1'+block[4:-len(tail)],sha(mask.tobytes()),int(mask.sum()),edges


def validate(root):
    directory = root/'edges'
    assert (root/'edges.exit').read_text().strip()=='0'
    meta = load(directory/'info.json')
    names = (ROOT/'experiments/code-editing/inputs/test.txt').read_text().splitlines()
    assert len(names)==664 and meta['names']==names and not meta['smoke'] and meta['methods']==KEYS
    check_sources(meta['source'])
    old = {(r['name'],r['label']):r for r in read(ROOT/'results/budget664/details.csv')
           if r['label'] in KEYS[:3]}
    new = {(r['name'],r['method']):r for r in read(RUN/'test/details.csv') if r['method'] in KEYS[3:]}
    rows = read(directory/'metrics.csv')
    assert len(rows)==len(names)*len(KEYS)
    for n,name in enumerate(names):
        stem = Path(name).stem
        legacy = {key:(directory/'history'/(stem+'_'+key+'.bin')).read_bytes()
                  for key in ['A','BudgetBlock']}
        slim,mask,area,count = base_and_geometry(legacy['BudgetBlock'])
        legacy['Slim'] = slim
        group = rows[n*len(KEYS):(n+1)*len(KEYS)]
        digests = {}
        for key,r in zip(KEYS,group,strict=True):
            assert r['name']==name and r['method']==key and r['support']==mask
            assert int(r['sites'])==area and int(r['count'])==count
            assert 0<=int(r['outside_count'])<=count
            assert r['outside_count']==group[0]['outside_count']
            assert 0<=int(r['outside_large'])<=int(r['large'])<=count
            assert 0<=float(r['outside_absolute'])<=float(r['absolute'])+1e-8
            assert 0<=float(r['outside_squared'])<=float(r['squared'])+1e-8
            if key in legacy:
                assert sha(legacy[key])==r['sha'] and int(r['size'])==len(legacy[key])
                ref = old[name,key]
                ref = dict(ref,size=ref['bytes'],target=ref['target_px'],
                           sse=ref['target_sse'],bg=ref['bg_sse'])
            else:
                ref = new[name,key]
            for field in ('sha','luma_sha','size','target'):
                assert r[field]==ref[field],(name,key,field)
            for field in ('sse','bg'):
                assert math.isclose(float(r[field]),float(ref[field]),rel_tol=5e-9,
                                    abs_tol=1.e-6),(name,key,field,r[field],ref[field])
            assert int(r['uint_sse'])>=0 and int(r['uint_bg'])>=0
            table = {k:v for k,v in r.items() if k!='method'}
            assert digests.setdefault(r['sha'],table)==table
    return {k:rows[i::len(KEYS)] for i,k in enumerate(KEYS)}


def metrics(rows,indices):
    def total(key):
        x = np.array([float(r[key]) for r in rows])
        return np.r_[x.sum(),x[indices].sum(axis=1)]
    result = {}
    for region in ('','outside_'):
        n = total(region+'count')
        assert (n>0).all()
        result[region+'mae'] = total(region+'absolute')/n
        result[region+'rms'] = np.sqrt(total(region+'squared')/n)
        result[region+'large_pct'] = 100*total(region+'large')/n
    result['uint_target'] = 10*np.log10(255**2*total('target')/total('uint_sse'))
    result['uint_bg'] = 10*np.log10(255**2*(len(rows)*65536-total('target'))/total('uint_bg'))
    return result


def check(root,out):
    data = validate(root)
    out.mkdir(exist_ok=True,parents=True)
    for file in ('metrics.csv','info.json'):
        shutil.copyfile(root/'edges'/file,out/file)
    summary,pairs = [],[]
    for scope,sl in [('all664',slice(None)),('first32',slice(32)),('rest632',slice(32,None))]:
        n = len(data['L'][sl])
        sample = np.random.default_rng(1729).integers(n,size=(5000,n),dtype=np.int32)
        methods = {k:metrics(group[sl],sample) for k,group in data.items()}
        for k,m in methods.items():
            rows = data[k][sl]
            totals = {field:sum(int(r[field]) for r in rows) for field in
                      ('size','target','sites','count','outside_count','large','outside_large')}
            q = psnr(sum(float(r['sse']) for r in rows),totals['target'])
            summary.append(dict(scope=scope,method=k,images=n,**totals,float_target=q,
                                **{field:x[0] for field,x in m.items()}))
            if scope=='all664':
                print(k,'8-bit PSNR %.3f  edge %.4f  outside %.4f' %
                      (m['uint_target'][0],m['mae'][0],m['outside_mae'][0]))
            for ref in ('L','Slim','BudgetBlock','A'):
                if ref==k:
                    continue
                entry = dict(scope=scope,reference=ref,method=k,images=n)
                for field,x in m.items():
                    d = x-methods[ref][field]
                    entry[field] = d[0]
                    entry[field+'_lo'],entry[field+'_hi'] = np.percentile(d[1:],[2.5,97.5])
                pairs.append(entry)
    write_table(out/'summary.csv',summary)
    write_table(out/'paired.csv',pairs)
    print('Checked 1,328 legacy packets, Slim base, actual support and 5,312 aligned records.')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    check(a.root,a.out)
