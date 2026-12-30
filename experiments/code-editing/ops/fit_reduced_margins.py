"""Choose one pooled conservative safety factor on 80 development images."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from analyze_reduced import write
from report_reduced import combine


def fit(hold,val,prior,out):
    out.mkdir(exist_ok=True,parents=True)
    configs=[json.loads((d/'config.json').read_text()) for d in (hold,val)]
    assert [c['split'] for c in configs]==['hold','val']
    assert [len(c['names']) for c in configs]==[64,16] and configs[0]['jobs']==configs[1]['jobs']
    table=combine([hold,val])
    ref=combine([prior/'hold3',prior/'val3'])
    assert len(table['L'])==80 and set(table['L'])==set(ref['L'])
    jobs=configs[0]['jobs']
    assert len(jobs)==3
    observations=[]
    matched=0
    for job in jobs:
        assert job['mode']=='margin' and 'minimum' not in job
        k=job['name']
        for name,r in table[k].items():
            base=ref[job['policy']][name]
            assert r['sha']==base['sha'] and r['luma_sha']==base['luma_sha'],(name,k)
            matched+=1
            assert r['shortcut']!='margin'
            if 'roi_margin' not in r:
                continue
            assert r['measured_guard']
            score=min(r['roi_margin'],r['full_margin'])
            assert math.isfinite(score)
            observations.append(dict(method=k,name=name,roi=r['roi_margin'],full=r['full_margin'],
                            margin=score,wins=int(r['terminal_would_win']),final_sha256=r['sha']))
    worst=max((r['margin'] for r in observations if not r['wins']),default=0.)
    threshold=max(1.25,(math.floor(worst*4)+2)/4.)
    for r in observations:
        r['would_skip']=int(r['margin']>threshold)
        assert not r['would_skip'] or r['wins']
    write(out/'calibration.csv',observations)
    data=[dict(name=j['policy'],mode='original',policy=j['policy']) for j in jobs]
    data.extend(dict(j,minimum=threshold) for j in jobs)
    path=out/'margin664_reduced.json'
    path.write_text(json.dumps(data,indent=2)+'\n')
    record=dict(development=80,reference_matches=matched,measured=len(observations),
                minimum=threshold,worst_incorrect=worst,manifest_sha256=sha256(path.read_bytes()).hexdigest(),
                would_skip={j['name']:sum(r['would_skip'] for r in observations if r['method']==j['name'])
                            for j in jobs})
    (out/'selection.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('hold','val','prior','out'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    fit(a.hold,a.val,a.prior,a.out)
