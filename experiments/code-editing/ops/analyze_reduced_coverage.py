"""Report image and target coverage of each predeclared encoder, including unchanged images."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

from report_reduced import combine


def gain(a,b):
    return 10*np.log10(a/b) if min(a,b)>0 else None


def write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as stream:
        w = csv.DictWriter(stream,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def target_coverage(table):
    rules = [('all',lambda o:True),('area_1_16',lambda o:o['area']<=16),
             ('area_17_64',lambda o:16<o['area']<=64),('area_65_plus',lambda o:o['area']>64),
             ('missed',lambda o:o['missed']),('detected',lambda o:not o['missed'])]
    for k,group in table.items():
        for label,include in rules:
            v = Counter()
            for name,r in group.items():
                b = table['L'][name]
                for before,after in zip(b['objects'],r['objects'],strict=True):
                    assert before['area']==after['area'] and before['id']==after['id']
                    if not include(before):
                        continue
                    v['n']+=1
                    v['area']+=before['area']
                    for w,src in (('base',before),('sent',after)):
                        v[w]+=src['sse']
                        v[w+'_mse']+=src['sse']/src['area']
                    if r.get('route')=='L':
                        v['bypass']+=1
                        v['bypassed_sse']+=before['sse']
                    v['edited_file']+=r['edits']>0
                    v['better']+=after['sse']<before['sse']
                    v['worse']+=after['sse']>before['sse']
            assert v['n']>=v['edited_file']>=v['better']+v['worse']
            yield dict(method=k,group=label,objects=v['n'],pixels=v['area'],
                       edited_file=v['edited_file'],bypassed=v['bypass'],
                       bypass_L_sse_fraction=v['bypassed_sse']/v['base'] if v['base'] else None,
                       improved=v['better'],worse=v['worse'],equal=v['n']-v['better']-v['worse'],
                       pixel_gain_dB=gain(v['base'],v['sent']),
                       object_gain_dB=gain(v['base_mse'],v['sent_mse']))


def score_groups(table,cuts):
    # Bucket boundaries are fitted to 80 unlabeled development inputs. Each
    # branch comparison uses exactly the same images, including byte fallback.
    for i in range(len(cuts)+1):
        group = [name for name,r in table['RouteAll'].items()
                 if sum(r['difficulty']>=t for t in cuts)==i]
        if not group:
            continue
        base = sum(table['L'][name]['sse'] for name in group)
        total = sum(b['sse'] for b in table['L'].values())
        for method in ('S24_prune','R2_prune','R4_prune','Route25','Route50','Route75','RouteAll'):
            rows = [table[method][n] for n in group]
            yield dict(difficulty_group=i+1,method=method,images=len(group),L_sse_share=base/total,
                       target_pixels=sum(r['target'] for r in rows),
                       objects=sum(len(r['objects']) for r in rows),
                       improvements=sum(r['sse']<table['L'][r['name']]['sse'] for r in rows),
                       unmodified=sum(r['edits']==0 for r in rows),
                       gain_dB=gain(base,sum(r['sse'] for r in rows)),
                       calls=sum(r['reconstructions'] for r in rows),
                       mean_ms=1000*np.mean([r['seconds'] for r in rows]))


def analyze(folder,output):
    jobs = json.loads((folder/'config.json').read_text())['jobs']
    cuts = sorted({t for j in jobs if j['mode']=='route' for t in j['thresholds']})
    assert len(cuts)==3
    table = combine([folder])
    write(output/'coverage.csv',list(target_coverage(table)))
    write(output/'difficulty.csv',list(score_groups(table,cuts)))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    analyze(a.folder,a.output)
