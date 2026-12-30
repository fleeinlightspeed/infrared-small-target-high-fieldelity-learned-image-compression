"""Select fixed two- and three-block programs. Calibrate measured-error quartiles."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analyze_reduced import write
from fit_reduced_area import err
from report_reduced import combine


def choose(hold,val,out):
    out.mkdir(parents=True,exist_ok=True)
    configs = [json.loads((d/'config.json').read_text()) for d in (hold,val)]
    assert [c['split'] for c in configs]==['hold','val']
    assert [len(c['names']) for c in configs]==[64,16] and configs[0]['jobs']==configs[1]['jobs']
    table = combine([hold,val])
    names = list(table['L'])
    assert len(names)==80
    base = err(table['L'].values())
    entries = {j['name']:j for j in configs[0]['jobs']}
    assert len(entries)==13
    metrics = []
    scores = []
    for n in names:
        rows = [table[k][n] for k in entries]
        assert len({r['energy'] for r in rows})==1
        assert all(r['predicted']==r['core_area'] for r in rows)
        r = rows[0]
        scores.append(r['energy']/max(1,r['core_area'])**.5)
    cuts = np.quantile(scores,[.25,.50,.75]).tolist()
    for k,j in entries.items():
        periods, = j['programs']
        rows = table[k].values()
        assert all(r['schedule']==periods and r['reconstructions']<=1+len(periods) for r in rows)
        assert all(r['edits']==0 or r['measured_guard'] for r in rows)
        pooled,each,small = 10*np.log10(base/err(rows))
        metrics.append(dict(method=k,blocks=len(periods),calls=np.mean([r['reconstructions'] for r in rows]),
                            gain_dB=pooled,each_dB=each,small_dB=small,score=(pooled+each)/2))
    write(out/'development.csv',metrics)
    selected = [max((r for r in metrics if r['blocks']==i),key=lambda r:r['score'])['method']
                for i in range(1,5)]
    p1,p2,p3,p4 = [entries[k]['programs'][0] for k in selected]
    jobs = [dict(name=k,mode='original',policy=k) for k in ('R2','R4')]
    jobs.extend(entries[k] for k in selected[1:3] if k!='B2_16_16')
    for name,programs in [('Measured3',[p1,p2,p2,p3]),('Measured4',[p2,p3,p3,p4])]:
        jobs.append(dict(name=name,mode='blocks',policy='R4',programs=programs,thresholds=cuts,area_power=.5))
    target = out/'block664_reduced.json'
    target.write_text(json.dumps(jobs,indent=2)+'\n')
    record = dict(development=80,selected=selected,cuts=cuts,manifest_sha256=sha256(target.read_bytes()).hexdigest())
    (out/'selection.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('hold','val','out'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    choose(a.hold,a.val,a.out)
