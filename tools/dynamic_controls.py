"""Audit exact prior-control parity, three training seeds, and declared budget groups."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from verify_overnight import RESULTS,check_sources,load,sha,write_table


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def group(rows):
    by_name = {}
    for row in rows:
        by_name.setdefault(row['method'],[]).append(row)
    return by_name


def run(path,history,manifest,sources):
    old = group(read(history/'details.csv'))
    current = group(read(path/'details.csv'))
    audit = load(path/'audit.json')
    assert audit['config']==load(manifest) and audit['sha256']==sha(manifest.read_bytes())
    assert audit['source']==load(sources)
    check_sources(audit['source'])
    methods = {r['name']:r for r in audit['config']}
    assert len(methods)==len(current)-2 and set(methods)==set(current)-{'L','A'}
    names = [r['name'] for r in current['L']]
    assert names==audit['splits']['test']['names'] and len(names)==664
    stats = []
    for key in ('L','C16','C32'):
        a,b = old[key],current[key]
        assert names==[x['name'] for x in a]==[x['name'] for x in b]
        def count(k):
            return sum(r[k]==s[k] for r,s in zip(a,b))
        def max_diff(k):
            return max(abs(float(r[k])-float(s[k])) for r,s in zip(a,b))
        fields = ('sha','luma_sha','size','target','predicted','edits','reason')
        record = dict(method=key,files=len(a),**{col:count(col) for col in fields},
                      max_sse_error=max_diff('sse'),max_bg_error=max_diff('bg'))
        stats.append(record)
    write_table(path/'controls.csv',stats)
    print('Controls',[(r['method'],r['sha'],r['luma_sha']) for r in stats])
    # Only file and decoding equivalence licenses an exact control match.
    assert all(r['sha']==r['luma_sha']==r['size']==664 and r['max_sse_error']<1.e-7 and
               r['max_bg_error']<1.e-6 for r in stats)
    keys = ['S24','Seed2718','Seed3141']
    primary = methods['S24']
    tag = primary['config']
    assert tag['steps']==24 and tag['mode']=='dynamic' and tag.get('rounds',1)==1
    assert not tag.get('feedback') and tag.get('derivative','none')=='none'
    for key in keys:
        assert methods[key]['config']==tag
    for k in ['S8','S16','S24','S32','R2','R4']:
        assert methods[k]['weights_sha256']==primary['weights_sha256']
        assert all(methods[k][x]==primary[x] for x in ('templates_sha256','world_weights_sha256'))
    assert len({methods[k]['weights_sha256'] for k in keys})==3
    for k in ['Rule24','Teacher24','Init24','Distill24','Static24','Log24','S24']:
        assert methods[k]['config']['steps']==24
        assert methods[k]['world_weights_sha256']==primary['world_weights_sha256']
    for k,v in current.items():
        assert names==[x['name'] for x in v]
        if k not in ('A','L'):
            assert all(int(x['size'])<=int(y['size']) for x,y in zip(v,current['L']))
    sample = np.random.default_rng(20261227).integers(0,len(names),(5000,len(names)))
    errors = {k:np.array([float(r['sse']) for r in rows]) for k,rows in current.items()}
    per_seed = np.stack([errors[k] for k in keys])
    intervals = []
    for ref in ('L','C16','C32','A'):
        gain = 10*np.log10(errors[ref].sum()/per_seed.sum(1))
        draws = (10*np.log10(errors[ref][sample].sum(1)[None]/per_seed[:,sample].sum(-1))).mean(0)
        lo,hi = np.percentile(draws,[2.5,97.5])
        intervals.append(dict(reference=ref,seed1729=gain[0],seed2718=gain[1],seed3141=gain[2],
                              mean=gain.mean(),sd=gain.std(ddof=1),image_lo=lo,image_hi=hi))
    write_table(path/'seeds.csv',intervals)
    # Eager policy only. The separate CPU hook test checks the linear dimensions.
    ops = []
    for name in ('C16','C32','Teacher24','Teacher4','Plain16','Plain24','S8','S16','S24','S32','R2','R4'):
        spec = methods[name]['config']
        assert spec['mode'] in ('teacher','dynamic') and spec.get('extension','none')=='none'
        candidates = spec.get('direct',128)+spec.get('saving',16)
        assert candidates==144
        teacher = spec['mode']=='teacher'
        mlp = 536880 if teacher else 823056
        affine = 0 if teacher else 2309
        calls = np.array([int(r['actor_calls']) for r in current[name]])
        steps = np.array([int(r['decisions']) for r in current[name]])
        cost = calls*mlp+steps*affine
        ops.append(dict(method=name, images=len(cost), candidates=candidates, dense_per_call=mlp,
                        readout_per_decision=affine, mean_calls=calls.mean(), mean_decisions=steps.mean(),
                        mean_policy_macs=cost.mean(), max_policy_macs=cost.max()))
    write_table(path/'policy_macs.csv',ops)
    print('Average gain over fixed training seeds',intervals[0]['mean'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table',type=Path,default=RESULTS/'dynamic-1227/test')
    p.add_argument('--history',type=Path,default=RESULTS/'overnight-1227/test')
    p.add_argument('--manifest',type=Path,default=RESULTS/'dynamic-1227/frozen.json')
    p.add_argument('--sources',type=Path,default=RESULTS/'dynamic-1227/sources.json')
    a = p.parse_args()
    run(a.table,a.history,a.manifest,a.sources)
