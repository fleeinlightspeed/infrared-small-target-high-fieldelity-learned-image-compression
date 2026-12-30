"""Paired development comparisons for the full frozen decision and two greedy rules."""
import argparse
from pathlib import Path

import numpy as np

from audit_block_grpo import close,digest,load,write
from analyze_block_selection import quality
from report_block_grpo import interval,micro


def run(data,out):
    out.mkdir(exist_ok=True,parents=True)
    folder=data/'controls'
    audit=load(folder/'audit.json')
    assert audit['source']==digest(Path(__file__).with_name('audit_block_controls.py'))
    assert audit['rows']==digest(folder/'rows.json')
    before=load(data/'A4/config.json')
    names=audit['names']
    assert names==before['hold'] and audit['config']==before['frozen']
    rows=load(folder/'rows.json')
    methods=audit['methods']
    assert len(rows)==audit['files']==448
    assert [(r['name'],r['method']) for r in rows]==[(n,k) for n in names for k in methods]
    table={(r['name'],r['method']):r for r in rows}
    ref={r['name']:r['methods'] for r in load(data/'pipeline/rows.json')}
    matched={k:0 for k in ['L','Z_actor','O_actor']}
    for n in names:
        base=table[n,'L']
        for k in methods:
            r=table[n,k]
            assert (0<=r['edits']<=r['attempted']<=r['planned']<=32)
            assert r['size']<=base['size'] and r['reconstructions']==int(k[0]=='O')
            assert (r['sha']==base['sha'])==(r['edits']==0)==(r['reason']!='accepted')
            assert (r['trial_bytes']>base['size'])==(r['reason']=='bytes')
            close(r['sse'],sum(o['sse'] for o in r['objects']))
            if k in matched:
                old=ref[n]['L' if k=='L' else k[0]*2]
                if r['sha']==old['sha']:
                    matched[k]+=1
                    assert old['sse']==r['sse'] and old['size']==r['size']
    print('Repeated baselines',matched)
    assert matched['L']==64
    def get(k,field):
        a=[table[n,k] for n in names]
        if field=='small':
            return np.array([micro(r) for r in a])
        if field=='Q':
            return np.array([quality(table[n,'L'],r)[0] for n,r in zip(names,a)])
        return np.array([r[field] for r in a])
    summaries=[]
    contrasts=[]
    w=np.random.default_rng(122893).multinomial(64,np.ones(64)/64,5000)
    for k in methods[1:]:
        row=dict(method=k,n=len(names),calls=int(get(k,'reconstructions').sum()),
             bytes=int(get(k,'size').sum()),planned=get(k,'planned').mean(),edits=get(k,'edits').mean(),
             worse=int((get(k,'sse')>get('L','sse')).sum()),fallbacks=int((get(k,'reason')=='bytes').sum()),
             L_return=int((get(k,'edits')==0).sum()),quality=get(k,'Q').mean(),repeat_match=matched.get(k))
        interval(row,'gain_dB',get('L','sse'),get(k,'sse'),w)
        interval(row,'small_dB',get('L','small'),get(k,'small'),w)
        interval(row,'roi_dB',get('L','roi_sse'),get(k,'roi_sse'),w)
        summaries.append(row)
        print(k,round(row['gain_dB'],4),round(row['small_dB'],4),'reverted',row['fallbacks'],'edits',row['edits'])
        normal=k[0]+'_actor'
        if k==normal:
            continue
        comp=dict(method=normal,reference=k,better=int((get(normal,'sse')<get(k,'sse')).sum()),
                  worse=int((get(normal,'sse')>get(k,'sse')).sum()))
        interval(comp,'delta_dB',get(k,'sse'),get(normal,'sse'),w)
        interval(comp,'small_delta_dB',get(k,'small'),get(normal,'small'),w)
        interval(comp,'Q_delta',get(k,'Q')/64,get(normal,'Q')/64,w,log=False)
        contrasts.append(comp)
    write(out/'summary.csv',summaries)
    write(out/'contrasts.csv',contrasts)
    return summaries,contrasts


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    run(a.root,a.out)
