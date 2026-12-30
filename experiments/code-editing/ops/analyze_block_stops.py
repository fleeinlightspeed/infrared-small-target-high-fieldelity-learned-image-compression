"""Aggregate offline feasible endpoint measurements conditional on the actual path."""
import argparse
from pathlib import Path

import numpy as np

from audit_block_grpo import close,load,digest,write
from report_block_grpo import interval,gain


def run(data,out):
    out.mkdir(exist_ok=True,parents=True)
    checked=load(data/'stops/stops.json')
    assert checked['source']==digest(Path(__file__).with_name('audit_block_stops.py'))
    assert checked['frozen']==digest(data/'devAB/rows.json')
    table={(r['name'],r['method']):r for r in load(data/'devAB/rows.json')}
    records=checked['records']
    assert checked['names']==load(data/'A4/config.json')['hold']
    assert checked['methods']==load(data/'chooseAB/selection.json')['run_names']
    assert [(r['name'],r['method']) for r in records]==[(n,k) for n in checked['names'] for k in checked['methods']]
    items=[]
    seen=set()
    cnt=0
    for r in records:
        n,k=r['name'],r['method']
        base=table[n,'L']
        current=table[n,k]
        stops=r['stops']
        truth=[b for b in current['blocks'] if 'end_target' in b]
        assert len(truth)==len(stops)-1
        assert stops[0]['sha']==base['sha'] and stops[0]['size']==base['size']
        close(stops[0]['sse'],base['sse'])
        close(stops[0]['roi'],base['roi_sse'])
        for s,b in zip(stops[1:],truth,strict=True):
            assert s['verified'] and s['block']==b['block'] and s['edits']==b['kept_at_endpoint']
            assert len(s['sha'])==64 and s['size']>0
            close([s['sse'],s['roi']],[b['end_target'],b['end_roi']],.003)
            seen.add((n,s['sha']))
            cnt+=1
        eligible=[s for s in stops if s['size']<=base['size']]
        sent,=[s for s in eligible if s['block']==r['sent']]
        assert sent['sha']==current['sha'] and sent['size']==current['size']
        close(sent['sse'],current['sse'],.003)
        if current['trial_bytes']:
            trial,=[s for s in stops if s['edits']==current['attempted']]
            assert trial['size']==current['trial_bytes']
        roi=min(eligible,key=lambda b:b['roi'])
        target=min(eligible,key=lambda b:b['sse'])
        row=dict(method=k,name=n,stops=len(truth),eligible=len(eligible)-1,
             L_sse=base['sse'],sent=sent['sse'],sent_block=sent['block'],
             roi=roi['sse'],roi_block=roi['block'],gt=target['sse'],gt_block=target['block'])
        items.append(row)
    assert cnt==checked['checked'] and len(seen)==checked['distinct']
    write(out/'stops-by-image.csv',items)
    n=len(checked['names'])
    w=np.random.default_rng(122874).multinomial(n,np.ones(n)/n,size=5000)
    rows=[]
    for k in checked['methods']:
        get=lambda label:np.asarray([r[label] for r in items if r['method']==k])
        L=get('L_sse')
        row=dict(method=k,images=n,visited=get('stops').sum(),eligible=get('eligible').sum(),
              sent_dB=gain(L.sum(),get('sent').sum()))
        for key in ['roi','gt']:
            row[key+'_dB']=gain(L.sum(),get(key).sum())
            row[key+'_changes']=int((get(key+'_block')!=get('sent_block')).sum())
            row[key+'_L']=int((get(key+'_block')==0).sum())
            interval(row,key+'_delta_dB',get('sent'),get(key),w)
        rows.append(row)
        print(k,round(row['sent_dB'],4),round(row['roi_dB'],4),round(row['gt_dB'],4))
    write(out/'stops.csv',rows)
    return rows


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.root,a.out)
