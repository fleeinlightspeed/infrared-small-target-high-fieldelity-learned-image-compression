"""Recalculate floating-point comparisons from the GPU replay and its original files."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from analyze_reduced import write
from report_reduced import combine


def verify(root,out,*,final=True):
    out.mkdir(parents=True,exist_ok=True)
    folder=root/'roundoff'
    meta=json.loads((folder/'run.json').read_text())
    script=Path(__file__).with_name('replay_reduced_roundoff.py')
    assert sha256(script.read_bytes()).hexdigest()==meta['source']
    original=combine([root/'roi664'])
    flagged=set(json.loads((root/'roi-analysis/verification.json').read_text())['differing_images'])
    if final:
        flagged.update(json.loads((root/'sparse-analysis/verification.json').read_text())['differing_images'])
        fixed=json.loads((root/'stable-analysis/verification.json').read_text())
        assert not fixed['differing_images'] and fixed['adaptive_selections']==fixed['adaptive_matches']==1992
    assert flagged and flagged<=set(meta['names'])
    results=[]
    details=[]
    for i,n in zip(meta['indices'],meta['names'],strict=True):
        assert list(original['L'])[i]==n
        rows=json.loads((folder/f'{i:04d}.json').read_text())
        tags=[j['name'] for j in meta['jobs']]
        keys={(r['cudnn_deterministic'],r['trial'],r['method']) for r in rows}
        assert len(rows)==len(keys)==2*meta['rounds']*len(tags)
        expected={(d,t,k) for d in [False,True] for t in range(meta['rounds']) for k in tags}
        assert keys==expected
        archived={r['archived_q']:r['archived_count'] for r in rows}
        assert len(archived)>=2
        reproduced=set()
        for r in rows:
            orig=original[r['method'].removesuffix('_stable')][n]
            assert r['calls']==0 and r['name']==n and r['index']==i
            assert r['archived']==orig['sha'] and r['archived_L']==original['L'][n]['sha']
            assert r['archived_count']==orig['edits']
            assert r['stable']==r['method'].endswith('_stable')
            allowed=[t for t,v in enumerate(r['scores']) if v<r['base'] and math.isfinite(v)]
            safe=[t for t in allowed if r['bits'][t]<=-3]
            assert r['allowed']==(safe or allowed)
            best=min(r['scores'][j] for j in r['allowed'])
            eps=16*float(np.finfo(np.float32).eps)*max(1.,abs(best))
            assert math.isclose(eps,r['tied_epsilon'],rel_tol=1.e-7)
            cost=float(np.float32(best+eps)) if r['stable'] else best
            selected=next(j for j in r['allowed'] if r['scores'][j]<=cost)
            assert r['chosen']==selected and r['steps'][selected]==r['attempted']
            assert math.isclose(float(np.float32(r['scores'][selected]-r['base'])),r['predicted_delta'],
                                rel_tol=1.e-6,abs_tol=1.e-6)
            reproduced.update(archived.keys() & set(r['paths']))
            penalties={count:r['scores'][r['paths'].index(h)]-best for h,count in archived.items()
                       if h in r['paths'] and r['paths'].index(h) in r['allowed']}
            details.append(dict(name=n,method=r['method'],trial=r['trial'],
                      deterministic_cudnn=int(r['cudnn_deterministic']),stable=int(r['stable']),
                      candidate_counts=','.join(str(v) for v in sorted(penalties)),
                      worst_gap=max(penalties.values(),default=None),epsilon=eps,
                      edits=r['attempted'],archived_edits=r['archived_count'],sha256=r['packet']))
        assert reproduced==set(archived)
        for flag in (False,True):
            for stable in (False,True):
                subset=[r for r in rows if r['stable']==stable and r['cudnn_deterministic']==flag]
                subset_rows=[r for r in details if r['name']==n and r['stable']==stable and r['deterministic_cudnn']==flag]
                hits=[r for r in subset_rows if len(r['candidate_counts'].split(','))==len(archived)]
                assert hits and all(r['worst_gap']<=1.1*r['epsilon'] for r in hits)
                distribution=Counter(r['attempted'] for r in subset)
                results.append(dict(name=n,deterministic_cudnn=int(flag),stable=int(stable),
                          replays=len(subset),unique_trajectories=len({tuple(r['paths']) for r in subset}),
                          unique_files=len({r['packet'] for r in subset}),
                          both_archived_stops=len(hits),max_gap=max(r['worst_gap'] for r in hits),
                          min_epsilon=min(r['epsilon'] for r in hits),
                          selected_counts=json.dumps(dict(sorted(distribution.items())))))
    write(out/'summary.csv',results)
    write(out/'details.csv',details)
    print('Checked',len(details),'replayed decisions and',len(flagged),'affected images')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--replay-only',action='store_true')
    a=p.parse_args()
    verify(a.root,a.out,final=not a.replay_only)
