"""Inspect new candidates in refreshed plans and per-image surrogate error on development data."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, Model, sha
from dynamic_codec import Options, correct, load_manifest, make_scene, make_table
from edit_world import stack_data, subset
from pack import Coder
from policy_data import partitions, train_images
from response_train import Reward
from terminal_policy import sample
from train_dynamic import assemble
from train_terminal import endpoints


@torch.no_grad()
def discrepancy(a,methods,model,coder):
    names = partitions()['train'][583:]
    assert names==json.loads((a.bank/'config.json').read_text())['hold']
    tables = stack_data(a.bank/'train',names,DEVICE)
    states = stack_data(a.state/'state',names,DEVICE)
    rows = []
    for i,name in enumerate(names):
        ix = slice(i,i+1)
        obs,gt,actual = assemble(subset(tables,ix),128,16,'estimated')
        state = subset(states,ix)
        for key,(actor,opts,_) in methods.items():
            if opts.rounds!=1 or opts.mode!='dynamic':
                continue
            assert opts.direct==128 and opts.saving==16 and opts.proposal=='raw'
            trial = sample(actor,obs,gt,actual,Reward(),opts.steps,1,opts.reserve,greedy=True)
            error,truth,spent,sizes = endpoints(model,coder,obs,state,trial.selected,1,True)
            rows.append(dict(name=name,method=key,count=int(trial.selected.sum()),base=float(gt.initial),
                             approx=float(trial.proxy_gt),true=float(truth),bits=float(spent),
                             proxy_bits=float(trial.proxy_bits),size=int(sizes),original=int(state['size'][0])))
    return rows


@torch.no_grad()
def overlap(a,methods,model,coder):
    split = partitions()
    names = split['val']+split['train'][583:]
    db = train_images()
    rows = []
    start = time.monotonic()
    for i,name in enumerate(names):
        scene = make_scene(model,coder,*db.read([name]))
        table = {}
        for key,(actor,opts,templates) in methods.items():
            assert opts.proposal=='raw' and not opts.feedback
            spec = opts.direct,opts.saving
            if spec not in table:
                table[spec] = make_table(model.net,scene,opts,templates)
            obs = table[spec]
            initial = {int(k):int(d) for k,d,v in zip(obs.ids[0].tolist(),obs.delta[0].tolist(),
                                                      obs.valid[0].tolist()) if v}
            log = []
            packet,q,info = correct(model.net,coder,scene,actor,opts,templates,obs=obs,log=log)
            for row in log:
                position = row['position']
                row.update(segment=row.get('segment',1),initial=position in initial,
                           same_sign=initial.get(position)==row['delta'],
                           transmitted=row['selected'] and info['reason']=='accepted')
                if row['segment']==1:
                    assert row['same_sign']
            assert sum(r['transmitted'] for r in log)==int((q!=scene.state.q).sum())
            rows.append(dict(name=name,method=key,sha=sha(packet),log=log,reason=info['reason']))
        if i%16==0:
            print(i+1,name,round(time.monotonic()-start,2),flush=True)
    return rows


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--bank',type=Path,default=Path('dynamic-1227/wide'))
    p.add_argument('--state',type=Path,default=Path('dynamic-1227/terminaldata'))
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    current = json.loads(args.config.read_text())
    assert len({(r['templates'],r['world_weights']) for r in current})==1
    policies = load_manifest(args.config,Path('.'),validation=True)
    net = Model('L')
    stream = Coder(net)
    for job in (discrepancy,overlap):
        records = job(args,policies,net,stream)
        (args.out/(job.__name__+'.json')).write_text(json.dumps(records,allow_nan=False))
        print(job.__name__,len(records),flush=True)
