"""Find a low mean call rate on the 80 development frames without changing zero/one branches."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from analyze_reduced import write
from fit_reduced_area import err
from report_reduced import combine


def fit(root,out):
    out.mkdir(parents=True,exist_ok=True)
    choice=root/'roichoice'
    selected=json.loads((choice/'selection.json').read_text())
    manifest=choice/'roi664_reduced.json'
    assert sha256(manifest.read_bytes()).hexdigest()==selected['manifest_sha256']
    previous={j['name']:j for j in json.loads(manifest.read_text())}
    folders=[root/'roihold',root/'roival']
    assert [json.loads((p/'config.json').read_text())['split'] for p in folders]==['hold','val']
    table=combine(folders)
    assert len(table['L'])==80
    base=err(table['L'].values())
    records=[]
    routes={}
    jobs=[]
    for policy in ('S24','R2','R4'):
        zero,initial=selected['selected'][policy],policy+'_roi_one'
        assert previous[zero]['observation']=='zero' and previous[initial]['observation']=='initial'
        old=table[zero]
        name=policy+'_roi_sparse'
        for count in [*range(0,21,2),40,80]:
            cut=None if count==0 else float(np.quantile([r['difficulty'] for r in old.values()],1-count/80))
            paired=[table[initial][n] if count and r['difficulty']>=cut else r for n,r in old.items()]
            gain,each,small=10*np.log10(base/err(paired))
            calls=sum(r['reconstructions'] for r in paired)
            assert calls<=count
            winner=False
            if gain>=2 and name not in routes:
                assert count>0
                winner=True
                routes[name]=dict(zero=zero,initial=initial,cut=cut,planned=count)
                jobs.append(dict(previous[zero],name=name,observation='adaptive',area_power=.5,threshold=cut))
            records.append(dict(policy=policy,quantile=1-count/80,threshold=cut,nominal=count,calls=calls,
                                mean_gs=calls/80,gain_dB=gain,instance_dB=each,small_dB=small,
                                selected=int(winner)))
    assert len(jobs)==3
    write(out/'development.csv',records)
    locked=out/'sparse664_reduced.json'
    locked.write_text(json.dumps(jobs,indent=2)+'\n')
    report=dict(design='sparse',development=80,methods=len(jobs),selected=routes,
                target_dB=2,manifest_sha256=sha256(locked.read_bytes()).hexdigest())
    (out/'selection.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    fit(a.root,a.out)
