"""Compare repeated development encodes, reporting every byte-level disagreement."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from audit_block_grpo import load,write


def index(rows):
    values={(r['method'],r['name']):r for r in rows}
    assert len(values)==len(rows)
    return values


def compare(data,out):
    out.mkdir(parents=True,exist_ok=True)
    dev=index(load(data/'devAB/rows.json'))
    selection=load(data/'chooseAB/selection.json')
    extra=[]
    summary=[]
    def group(label,key,first):
        n=0
        totals=Counter()
        for r in first:
            n+=1
            t=dev[key,r['name']]
            match=r['sha']==t['sha']
            if 'L_sha' in r:
                baseline=dev['L',r['name']]
                assert r['L_sha']==baseline['sha'] and r['L_size']==baseline['size']
                assert r['L_sse']==baseline['sse']
            if match:
                assert r['luma_sha']==t['luma_sha'] and r['size']==t['size'] and r['sse']==t['sse']
                totals['matched']+=1
            else:
                extra.append(dict(source=label,method=key,name=r['name'],sha=r['sha'],dev_sha=t['sha'],
                    original_edits=r['edits'],dev_edits=t['edits'],sse=r['sse'],dev_sse=t['sse'],
                    original_bytes=r['size'],dev_bytes=t['size']))
            totals['sse']+=r['sse']
            totals['sse_dev']+=t['sse']
            totals['byte_change']+=t['size']-r['size']
        assert n>0
        summary.append(dict(source=label,method=key,images=n,matched=totals['matched'],
            sse=totals['sse'],sse_dev=totals['sse_dev'],delta_bytes=totals['byte_change']))
    for tag in ('gatecheck','valA'):
        meta=load(data/tag/'config.json')
        outputs=load(data/tag/'rows.json')
        for name in ['L']+[j['name'] for j in meta['jobs']]:
            group(tag,name,[r for r in outputs if r['method']==name])
    with (data/'chooseAB/selection.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            name=row['name']
            baseline='B0' if name=='B1' else 'A0'
            group(name+'-00',baseline,load(data/name/'hold-00.json'))
            epoch=int(row['chosen'])
            group(f'{name}-{epoch:02d}',name,load(data/name/f'hold-{epoch:02d}.json'))
    assert len(dev)==80*(len(selection['run_names'])+1)
    write(out/'repeat-summary.csv',summary)
    (out/'repeat-differences.json').write_text(json.dumps(extra,indent=2))
    print('Repeated development packets:',sum(r['images'] for r in summary),
          'differences:',len(extra))
    return summary,extra


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    compare(a.data,a.out)
