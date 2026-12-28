"""Development diagnostics using privileged single-edit tables, never as a codec."""
import argparse
import csv
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dynamic_policy import load_actor
from dynamic_train import assess
from edit_world import stack_data
from policy_data import partitions
from train_dynamic import assemble
from train_response import digest


def variants(obs,real):
    e,m = obs.distortion,real.distortion
    yield 'baseline',obs
    yield 'rate',obs._replace(rate=real.rate)
    yield 'first',obs._replace(distortion=e._replace(first=m.first))
    yield 'pair',obs._replace(distortion=e._replace(cross=m.cross))
    for k in (1,2,3):
        first = e.first.clone()
        first[:,:k] = m.first[:,:k]
        cross = e.cross.clone()
        cross[:,:,:k] = m.cross[:,:,:k]
        yield 'top'+str(k),obs._replace(distortion=e._replace(first=first,cross=cross))
    yield 'allD',obs._replace(distortion=m)
    yield 'full',real


@torch.no_grad()
def run(a):
    split = partitions()
    names = split['train'][583:]
    meta = json.loads((a.bank/'config.json').read_text())
    assert meta['hold']==names and not set(names)&set(split['test']+split['val'])
    data = stack_data(a.bank/'train',names,a.device)
    obs,gt,real = assemble(data,128,16,'estimated')
    rows = []
    arms = list(variants(obs,real))
    for path in a.calibration:
        pred = torch.load(path/'estimates.pt',map_location=a.device,weights_only=True)
        assert pred['names'][-len(names):]==names
        assert all(data[k].equal(pred[k][-len(names):]) for k in ('ids','delta'))
        values = dict(data,**{'est_'+k:pred[k][-len(names):] for k in ('linear','gram','rate')})
        other = assemble(values,128,16,'estimated')[0]
        arms.append((path.name,other))
    for folder in a.weights:
        checkpoint = folder/'grpo_best.pt'
        net = load_actor(checkpoint,a.device)
        for kind,t in arms:
            q = assess(net,t,gt,a.steps,3.,real)
            print(folder.name,kind,*[round(q[k],3) for k in ('gain','risk_adjusted','edits')],q['worse'])
            rows.append(dict(policy=folder.name,source=kind,steps=a.steps,sha=digest(checkpoint),**q))
    a.out.mkdir(exist_ok=False)
    with (a.out/'estimates.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (a.out/'options.json').write_text(json.dumps(dict(names=names,args=vars(a),sha=digest(Path(__file__))),
                                                indent=1,default=str))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=Path('dynamic-1227/wide'))
    p.add_argument('--weights',type=Path,nargs='+',default=[Path('dynamic-1227')/k for k in ('linear','terminal','align')])
    p.add_argument('--calibration',type=Path,nargs='*',default=[Path('dynamic-1227/world')])
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--device',default='cuda')
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
