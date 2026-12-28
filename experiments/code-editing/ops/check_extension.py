"""Signed coverage of earlier multi-round actions by wider proposal sets, development only."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import Model, sha
from dynamic_codec import load_manifest, make_scene, make_table
from pack import Coder
from policy_data import partitions, train_images


@torch.no_grad()
def run(a):
    split = partitions()
    names = split['val']+split['train'][583:]
    reference = json.loads(a.reference.read_text())
    experiments = {k['name']:k for k in reference if k['method']=='R4l'}
    assert list(experiments)==names
    methods = load_manifest(a.config,Path('.'),validation=True)
    specs = {}
    for key,(_,opt,tmpl) in methods.items():
        assert opt.direct==128 and opt.saving==16 and opt.proposal=='raw' and opt.rounds==1
        specs.setdefault((opt.extension,opt.ridge,opt.extra),(key,opt,tmpl))
    assert {k[0] for k in specs}=={'none','tail','project','detail'}
    model = Model('L')
    coder,db = Coder(model),train_images()
    rows = []
    for i,name in enumerate(names):
        scene = make_scene(model,coder,*db.read([name]))
        actions = [r for r in experiments[name]['log'] if r['transmitted'] and r['segment']>1]
        initial = None
        for (kind,ridge,n),(key,opt,tmpl) in specs.items():
            obs = make_table(model.net,scene,opt,tmpl)
            chosen = {k:d for k,d,v in zip(obs.ids[0].tolist(),obs.delta[0].tolist(),
                                           obs.valid[0].tolist()) if v}
            assert len(chosen)==int(obs.valid.sum())
            if kind=='none':
                initial = chosen
                assert all(r['same_sign']==(chosen.get(r['position'])==r['delta']) for r in actions)
            assert initial.items() <= chosen.items()
            rows.append(dict(name=name,key=key,extension=kind,extra=n if kind!='none' else 0,
                             ridge=ridge if kind=='project' else 0,total=len(actions),
                             hits=sum(chosen.get(r['position'])==r['delta'] for r in actions)))
        if i%16==0:
            print(i+1,name,flush=True)
    counts = {}
    for row in rows:
        v = counts.setdefault(row['key'],[0,0])
        v[0] += row['hits']
        v[1] += row['total']
    a.out.mkdir(exist_ok=False)
    data = dict(sha256_reference=sha(a.reference.read_bytes()),sha256_config=sha(a.config.read_bytes()),
                counts=counts,rows=rows)
    (a.out/'summary.json').write_text(json.dumps(data,indent=1))
    print(counts)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',type=Path,default=Path('dynamic-1227/diagnose/overlap.json'))
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
