"""Replicate zero-call R4 choices with an explicit numerical tie rule."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def prepare(root,out):
    out.mkdir(parents=True,exist_ok=True)
    variants={}
    routes={}
    for tag in ('roi','sparse'):
        folder=root/(tag+'choice')
        selection=json.loads((folder/'selection.json').read_text())
        manifest=folder/(tag+'664_reduced.json')
        assert selection['manifest_sha256']==sha256(manifest.read_bytes()).hexdigest()
        variants.update({j['name']:j for j in json.loads(manifest.read_text())})
        routes.update(selection['selected'])
    labels={'R4_roi_zero_scaled':'R4_stable_zero','R4_roi_adapt25':'R4_stable_adapt25',
            'R4_roi_adapt50':'R4_stable_adapt50','R4_roi_sparse':'R4_stable_sparse'}
    jobs=[]
    new_routes={}
    for key,name in labels.items():
        original=variants[key]
        assert original['policy']=='R4' and original['observation'] in ('zero','adaptive')
        jobs.append(dict(original,name=name,stable_ties=True))
        if original['observation']=='adaptive':
            assert routes[key]['zero']=='R4_roi_zero_scaled' and routes[key]['initial']=='R4_roi_one'
            new_routes[name]=dict(routes[key],zero=labels[routes[key]['zero']])
    manifest=out/'stable664_reduced.json'
    manifest.write_text(json.dumps(jobs,indent=2)+'\n')
    record=dict(design='stable',development=80,selected=new_routes,methods=4,
                original={v:k for k,v in labels.items()},epsilon_units=16,
                manifest_sha256=sha256(manifest.read_bytes()).hexdigest())
    (out/'selection.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    prepare(a.root,a.out)
