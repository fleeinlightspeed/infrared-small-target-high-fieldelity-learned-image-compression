"""Recheck per-method GPU intervals, counts and independent image hashes from the archive."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean


def verify(results,*,roi=False):
    prior=results/'reduced-1228'
    current=results/'reduced-followup'
    folder=current/('roiprofile' if roi else 'profile')
    settings=json.loads((folder/'settings.json').read_text())
    assert settings['split']=='val' and len(set(settings['names']))==16
    if roi:
        code=Path(__file__).resolve().parents[1]
        refs=[current/'roival',current/'matchval']
        for name,digest in settings['sources'].items():
            file=code/('src' if name.startswith('reduced_') else 'ops')/name
            assert sha256(file.read_bytes()).hexdigest()==digest,(name,digest)
        selected=json.loads((current/'roichoice/selection.json').read_text())['selected']
        selected.update(json.loads((current/'sparsechoice/selection.json').read_text())['selected'])
        jobs=[]
        for path in [code/'ops/roi664_reduced.json',code/'ops/match_dev_reduced.json',code/'ops/sparse664_reduced.json']:
            jobs.extend(json.loads(path.read_text()))
        assert jobs==settings['methods']
    else:
        assert settings['source']==sha256(Path(__file__).with_name('profile_reduced.py').read_bytes()).hexdigest()
        refs=[prior/'fastval',current/'pruneval',current/'routeval',current/'gainval']
    reference={}
    scores={}
    for d in refs:
        cfg=json.loads((d/'config.json').read_text())
        assert cfg['split']=='val' and cfg['names']==settings['names']
        for r in json.loads((d/'rows.json').read_text()):
            key=r['method'],r['name']
            record=r['sha'],r['reconstructions']
            assert reference.setdefault(key,record)==record
            if 'difficulty' in r:
                scores[key]=r['difficulty']
    with (folder/'intervals.csv').open() as f:
        data=list(csv.DictReader(f))
    with (folder/'summary.csv').open() as f:
        summary=list(csv.DictReader(f))
    methods=[j['name'] for j in settings['methods']]
    assert methods==[j['method'] for j in summary] and len(set(methods))==(32 if roi else 13)
    groups=defaultdict(list)
    for r in data:
        method=r['method']
        groups[method].append(r)
        key=method
        if roi:
            if method in selected and isinstance(selected[method],dict):
                route=selected[method]
                score=scores[route['zero'],r['name']]
                key=route['initial' if score>=route['cut'] else 'zero']
            assert key==r['reference']
            assert float(r['wall_ms'])>=float(r['ms'])
        else:
            assert int(r['reference_match'])==1
        assert reference[key,r['name']]==(r['sha'],int(r['gs_calls']))
        parts=sum(float(r[k]) for k in r if k.endswith('_ms') and k!='wall_ms')
        assert math.isclose(parts,float(r['ms']))
        for k in ('gs','proxy','delta','tca'):
            duration,calls=float(r[k+'_ms']),int(r[k+'_calls'])
            assert min(duration,calls)>=0 and (duration==0)==(calls==0)
    assert set(groups)==set(methods)
    for r in summary:
        g=groups[r['method']]
        assert [item['name'] for item in g]==settings['names']
        assert int(r['images'])==len(g)
        if not roi:
            assert int(r['missing'])==0 and int(r['matching'])==len(g)
        for k in r:
            if k=='ms' or k.endswith(('_ms','_calls')):
                assert math.isclose(float(r[k]),mean(float(x[k]) for x in g))
        if not roi:
            assert math.isclose(float(r['gs_share']),float(r['gs_ms'])/float(r['ms']))
    if roi:
        assert settings['verified']==len(data)==len(groups)*16
    print('Verified GPU intervals, counts and hashes for',len(data),'encodings')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('--roi',action='store_true',help='Use the independent ROI-only timing study')
    a=p.parse_args()
    verify(a.results,roi=a.roi)
