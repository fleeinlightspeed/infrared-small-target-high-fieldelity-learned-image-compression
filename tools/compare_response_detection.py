"""Read the separate policy-free decoder audit and compute paired detector changes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from verify_overnight import PIXELS, RESULTS, write_table


def read(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def scores(rows, sample):
    def values(key):
        x = np.array([float(r[key]) for r in rows])
        return np.r_[x.sum(),x[sample].sum(1)]
    tp,fp,fn = (values(k) for k in ('tp','fp','fn'))
    count = values('nobj')
    result = dict(iou=100*tp/(tp+fp+fn),precision=100*tp/(tp+fp), recall=100*tp/(tp+fn),
                  pd3=100*values('matched')/count,fa3=1.e6*values('false_px')/(len(rows)*PIXELS),
                  covered=100*values('covered')/count)
    if 'ring_px' in rows[0]:
        result.update(ring_psnr=10*np.log10(255**2*values('ring_px')/values('ring_sse')),
                      contrast_error=values('contrast_error')/count)
    for region in ('gt','box'):
        edge = region+'_edges'
        if edge in rows[0]:
            denominator = values(edge)
            assert np.all(denominator>0)
            result[region+'_edge_mae'] = values(region+'_edge_error')/denominator
    return result


def compare(a):
    meta = json.loads((a.audit/'info.json').read_text())
    entries = read(a.audit/'metrics.csv')
    names = meta['names']
    methods = meta['methods']
    assert len(entries)==len(names)*len(methods)
    assert len(set(methods))==len(methods) and len(set(names))==len(names)
    if 'gt_edges' in entries[0]:
        import hashlib
        code = RESULTS.parent/'experiments/code-editing/ops/recheck_response.py'
        assert hashlib.sha256(code.read_bytes()).hexdigest()==meta['script']
        for name in names:
            path = a.audit/(Path(name).stem+'.json')
            saved = json.loads(path.read_text())
            assert [r['method'] for r in saved]==methods
            assert all(r['name']==name for r in saved)
            assert [{k:str(v) for k,v in r.items()} for r in saved]==[r for r in entries if r['name']==name]
    data = {key:[r for r in entries if r['method']==key] for key in methods}
    ranges = {meta['split']:slice(None)}
    if meta['split']=='test':
        assert len(names)==664
        ranges = dict(all664=slice(None),first32=slice(32),rest632=slice(32,None))
        rows = read(RESULTS/'budget664/detectors_by_image.csv')
        data['A'] = [r for r in rows if r['label']=='A' and r['detector']=='dna']
    if a.table:
        records = read(a.table/'details.csv')
        digests = {(r['name'],r['method']):r['sha'] for r in records}
        assert all(digests[(r['name'],r['method'])]==r['sha'] for r in entries)
    for key,rows in data.items():
        assert [r['name'] for r in rows]==names
        for r,z in zip(rows,data['L']):
            assert int(r['nobj'])==int(z['nobj'])
            assert int(r['tp'])+int(r['fn'])==int(z['tp'])+int(z['fn'])
            assert 0<=int(r['covered'])<=int(r['nobj']) and 0<=int(r['matched'])<=int(r['nobj'])
            for k in ('gt_edges','box_edges','ring_px','missed','small'):
                if k in r:
                    assert r[k]==z[k]
    totals = []
    for scope,sl in ranges.items():
        n = len(names[sl])
        sample = np.random.default_rng(1729).integers(n,size=(5000,n),dtype=np.int32)
        stats = {key:scores(rows[sl],sample) for key,rows in data.items()}
        for key,metrics in stats.items():
            rows = data[key][sl]
            out = dict(scope=scope,method=key,images=n)
            for k in ('nobj','tp','fp','fn','matched','false_px','false_count',
                      'small','small_hit','missed','recovered','gt_edges','box_edges','ring_px'):
                if k in rows[0]:
                    out[k] = sum(int(r[k]) for r in rows)
            for name,est in metrics.items():
                out[name] = est[0]
                delta = est-stats['L'][name]
                out[name+'_vs_L'] = delta[0]
                out[name+'_lo'],out[name+'_hi'] = np.percentile(delta[1:],[2.5,97.5])
            totals.append(out)
            print(f"{scope} {key}: IoU {out['iou']:.3f}% ({out['iou_vs_L']:+.3f} pp), "
                  f"Pd3 {out['matched']}/{out['nobj']}, Fa3 {out['fa3']:.3f}")
    a.out.mkdir(exist_ok=True,parents=True)
    write_table(a.out/'detection.csv',totals)
    write_table(a.out/'detection_by_image.csv',entries)
    (a.out/'detector.json').write_text(json.dumps(meta,indent=1))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audit',type=Path)
    p.add_argument('--table',type=Path)
    p.add_argument('--out',type=Path,required=True)
    compare(p.parse_args())
