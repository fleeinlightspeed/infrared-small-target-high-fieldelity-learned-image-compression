"""Select ROI-only estimators on 80 development images and freeze a suite."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analyze_reduced import write
from fit_reduced_area import err
from report_reduced import combine


def select(hold,val,out):
    out.mkdir(exist_ok=True,parents=True)
    configs=[json.loads((d/'config.json').read_text()) for d in (hold,val)]
    assert [c['split'] for c in configs]==['hold','val']
    assert [len(c['names']) for c in configs]==[64,16] and configs[0]['jobs']==configs[1]['jobs']
    table=combine([hold,val])
    assert len(table['L'])==80
    jobs={j['name']:j for j in configs[0]['jobs']}
    assert all(j['mode']=='roi' for j in jobs.values())
    base=err(table['L'].values())
    def metrics(k,group):
        rows=list(group.values())
        target,each,small=10*np.log10(base/err(rows))
        return dict(method=k,gain_dB=target,instance_gain_dB=each,small_gain_dB=small,
                    mean_gs=np.mean([r['reconstructions'] for r in rows]),
                    max_gs=max(r['reconstructions'] for r in rows),
                    zero_calls=sum(r['reconstructions']==0 for r in rows),
                    gt_worse=sum(r['sse']>table['L'][n]['sse'] for n,r in group.items()),
                    byte_fallbacks=sum(r['reason']=='bytes' for r in rows))
    development=[]
    gains={}
    for k,group in table.items():
        assert k=='L' or all(r['criterion']=='roi' for r in group.values())
        row=metrics(k,group)
        gains[k]=row['gain_dB']
        development.append(row)
    selected=[]
    choices={}
    for policy in ('S24','R2','R4'):
        stem=policy+'_roi_'
        zeros=[k for k in jobs if k.startswith(stem+'zero_')]
        assert len(zeros)==4 and all(jobs[k]['observation']=='zero' for k in zeros)
        winner=max(zeros,key=gains.get)
        choices[policy]=winner
        selected.extend(jobs[k] for k in (stem+'ref',stem+'one',winner))
        if policy=='R2':
            selected.append(jobs[stem+'two'])
        if policy=='R4':
            selected.extend(jobs[stem+k] for k in ('two','three','three_blocks','four'))
            best=max([stem+k for k in ('two','two_at1','two_at3')],key=gains.get)
            choices['two']=best
            if best!=stem+'two':
                selected.append(jobs[best])
            if gains[stem+'one_joint']>gains[stem+'one']:
                selected.append(jobs[stem+'one_joint'])
        for percent in {'S24':[50],'R2':[],'R4':[25,50]}[policy]:
            group=table[winner]
            key=f'{stem}adapt{percent}'
            cut=float(np.quantile([r['difficulty'] for r in group.values()],1-percent/100))
            selected.append(dict(jobs[winner],name=key,observation='adaptive',area_power=.5,threshold=cut))
            estimate={n:table[stem+'one'][n] if r['difficulty']>=cut else r for n,r in group.items()}
            development.append(metrics(key,estimate))
            choices[key]=dict(cut=cut,zero=winner,initial=stem+'one')
    assert len({j['name'] for j in selected})==len(selected)
    for row in development:
        row['selected']=int(row['method']=='L' or any(j['name']==row['method'] for j in selected))
    write(out/'development.csv',development)
    path=out/'roi664_reduced.json'
    path.write_text(json.dumps(selected,indent=2)+'\n')
    record=dict(development=80,methods=len(selected),selected=choices,
                manifest_sha256=sha256(path.read_bytes()).hexdigest())
    (out/'selection.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('hold','val','out'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    select(a.hold,a.val,a.out)
