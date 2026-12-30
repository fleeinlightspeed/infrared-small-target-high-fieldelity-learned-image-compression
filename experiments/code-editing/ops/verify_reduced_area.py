"""Check detector-area decisions against the directly encoded standalone branches."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from analyze_reduced import analyze, gain, write
from analyze_reduced_coverage import target_coverage
from report_reduced import combine
from verify_reduced_followup import same


def verify(folder,original,out):
    cfg = json.loads((folder/'config.json').read_text())
    assert cfg['split']=='test' and len(cfg['names'])==664 and cfg['fast']
    table = combine([folder])
    baseline = combine([original])
    assert list(table['L'])==list(baseline['L'])
    analyze(folder,out)
    write(out/'coverage.csv',list(target_coverage(table)))
    checks = []
    choices = []
    rng = np.random.default_rng(228)
    n = len(table['L'])
    boot = rng.multinomial(n,np.ones(n)/n,size=5000)
    for name,r in table['L'].items():
        same(r,baseline['L'][name])
    def vector(rows,small=False):
        if small:
            return np.array([sum(o['sse']/o['area'] for o in r['objects'] if o['area']<=16)
                             for r in rows.values()])
        return np.array([r['sse'] for r in rows.values()])
    for job in cfg['jobs']:
        k = job['name']
        ref = k.replace('Area','Route')
        count = Counter()
        assert job['mode']=='route'
        for name,r in table[k].items():
            b = table['L'][name]
            raw = baseline[ref][name]['difficulty']
            expected = raw/max(1,b['predicted'])**job['area_power']
            ratio = abs(r['difficulty']-expected)/max(1e-6,abs(expected))
            assert ratio<1e-4,(name,k,ratio)
            route = job['branches'][sum(expected>=t for t in job['thresholds'])]
            assert r['route']==route
            source = route if route=='L' else route+'_prune'
            same(r,baseline[source][name])
            assert r['sse']+r['bg'] <= 1.01*(b['sse']+b['bg'])
            assert r['edits']==0 or r['measured_guard']
            count[route]+=1
            choices.append(dict(method=k,name=name,raw=raw,predicted_pixels=b['predicted'],
                                score=r['difficulty'],relative_error=ratio,route=route,
                                calls=r['reconstructions'],sha256=r['sha']))
        row = dict(method=k,reference=ref,**{branch:count[branch] for branch in ('L','S24','R2','R4')})
        for label,small in [('target',False),('small',True)]:
            before,after = vector(baseline[ref],small),vector(table[k],small)
            lo,hi = np.percentile(10*np.log10((boot@before)/(boot@after)),[2.5,97.5])
            row.update({label+'_delta_dB':gain(before.sum(),after.sum()),label+'_lo95':lo,label+'_hi95':hi})
        checks.append(row)
    write(out/'comparisons.csv',checks)
    write(out/'choices.csv',choices)
    print('Matched',len(choices),'routes, complete packet hashes, calls and metrics')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('folder','original','output'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    verify(a.folder,a.original,a.output)
