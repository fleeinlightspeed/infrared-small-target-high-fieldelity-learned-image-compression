"""Choose within each fixed family and measurement budget on the 80 development images."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analyze_reduced import write
from fit_reduced_area import err
from prepare_reduced_match import build
from report_reduced import combine
from verify_reduced_followup import same


def select(root,out):
    out.mkdir(parents=True,exist_ok=True)
    jobs,controls,main=build(root/'match/proxy.pt')
    experiments={j['name']:j for j in jobs}
    for stem,size in [('hold',64),('val',16)]:
        a=json.loads((root/('roi'+stem)/'config.json').read_text())
        b=json.loads((root/('match'+stem)/'config.json').read_text())
        assert a['split']==b['split']==stem and len(b['names'])==size
        assert a['names']==b['names'] and b['jobs']==jobs
    basis=combine([root/'roihold',root/'roival'])
    new=combine([root/'matchhold',root/'matchval'])
    assert len(new['L'])==80 and list(new['L'])==list(basis['L'])
    for n,r in new['L'].items():
        same(r,basis['L'][n])
    base=err(basis['L'].values())
    table={**basis,**new}
    def summarize(k):
        group=list(table[k].values())
        calls=[r['reconstructions'] for r in group]
        target,each,small=10*np.log10(base/err(group))
        return dict(method=k,gain_dB=target,instance_dB=each,small_dB=small,
                    mean_gs=np.mean(calls),max_gs=max(calls),gt_worse=sum(
                        r['sse']>basis['L'][r['name']]['sse'] for r in group))
    selected=[]
    details=[]
    pairs=[]
    for ref in dict.fromkeys(controls.values()):
        candidates=[k for k,v in controls.items() if v==ref]
        records=[summarize(k) for k in [ref,*candidates]]
        base_score=records[0]['gain_dB']
        best=max(records,key=lambda x:x['gain_dB'])['method']
        if best!=ref:
            selected.extend([main[ref],experiments[best]])
            pairs.append(dict(reference=ref,candidate=best))
        for r in records:
            k=r['method']
            assert all(z['criterion']=='roi' for z in table[k].values())
            assert r['max_gs']<=1+len(main[ref].get('refresh',[]))
            if main[ref]['observation']=='zero':
                assert r['max_gs']==0
            details.append(dict(**r,reference=ref,delta_dB=r['gain_dB']-base_score,
                                selected=int(best==k),test=int(k in (ref,best) and best!=ref)))
    write(out/'development.csv',details)
    assert len(selected)==len(set(j['name'] for j in selected))
    manifest=out/'match664_reduced.json'
    manifest.write_text(json.dumps(selected,indent=2)+'\n')
    report=dict(development=80,run_test=bool(selected),pairs=pairs,
                methods=len(selected),manifest_sha256=sha256(manifest.read_bytes()).hexdigest())
    (out/'selection.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='Folder containing match, matchhold, matchval, roihold, roival')
    p.add_argument('out',type=Path)
    a=p.parse_args()
    select(a.root,a.out)
