"""Fit area-aware cutoffs to 80 development scores and report the exploratory grid."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_reduced import write
from report_reduced import combine

# The chosen powers were set after inspecting the development-only grid.
POWER = {'Route25':1.,'Route50':1.,'Route75':.5,'RouteAll':.5}


def err(rows):
    items = [o for r in rows for o in r['objects']]
    return np.array([sum(r['sse'] for r in rows),sum(o['sse']/o['area'] for o in items),
                     sum(o['sse']/o['area'] for o in items if o['area']<=16)])


def fit(results,out):
    dev = [results/'reduced-1228'/k for k in ('hold3','val3')]
    for folder,split in zip(dev,('hold','val')):
        assert json.loads((folder/'config.json').read_text())['split']==split
    table = combine(dev)
    root = results/'reduced-followup/gates'
    scores = json.loads((root/'scores.json').read_text())
    routes = json.loads((root/'route.json').read_text())
    names = list(scores)
    assert set(table['L'])==set(names) and len(names)==80
    base = err([table['L'][name] for name in names])
    old = sorted(set(t for j in routes for t in j['thresholds']))
    assert len(old)==3
    jobs,summary = [],[]
    for job in routes:
        label = job['name']
        for power in [0.,.25,.5,.75,1.,1.25,1.5,2.]:
            v = [scores[n]/max(1,table['L'][n]['predicted'])**power for n in names]
            cuts = np.quantile(v,[.25,.5,.75]).tolist()
            if power==0.:
                assert cuts==old
            thresholds = [cuts[old.index(t)] for t in job['thresholds']]
            methods = [job['branches'][sum(s>=t for t in thresholds)] for s in v]
            selected = [table[m][n] for m,n in zip(methods,names)]
            pooled,each,small = 10*np.log10(base/err(selected))
            bypass = sum(o['area']<=16 for r in selected if r['method']=='L' for o in r['objects'])
            choose = power==POWER[label]
            summary.append(dict(route=label,power=power,gain_dB=pooled,each_dB=each,small_dB=small,
                                small_bypassed=bypass,chosen=int(choose)))
            if choose:
                jobs.append(dict(job,name=label.replace('Route','Area'),
                                 area_power=power,thresholds=thresholds))
    assert len(jobs)==4
    out.mkdir(exist_ok=True,parents=True)
    write(out/'development.csv',summary)
    suite = out/'area_reduced.json'
    suite.write_text(json.dumps(jobs,indent=2)+'\n')
    print(hashlib.sha256(suite.read_bytes()).hexdigest(),suite)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    fit(args.results,args.output)
