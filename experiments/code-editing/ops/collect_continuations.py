"""Measure the local edit world again after one to three real policy passes on fit images."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from action_bank import apply_moves, probes, quadratic, regions
from base import DEVICE, Model, sha
from edit_world import observe
from policy_data import label, partitions, train_images, train_labels
from response_codec import load_actor, Options
from response_policy import plan,indicators
from search import luma
from seq_reinforce import prepare,estimated_bits
from template_world import load_templates,template_state


@torch.no_grad()
def continued(net,s,h,actor,world,model,passes,period):
    used = torch.zeros_like(s.q,dtype=torch.bool)
    start = estimated_bits(net,s)
    cfg = Options(direct=64,saving=8,world=world,steps=32)
    for _ in range(passes):
        table = template_state(net,s,h,used,cfg,model)
        obs = observe(table,torch.arange(72,device=s.q.device))
        trace = plan(obs,actor,period,start_bits=obs.base_rate-start)
        selected = indicators(trace,72)[-1,:,0]
        if not selected.any():
            break
        q = apply_moves(s.q,table,selected)
        assert not (used & q.ne(s.q)).any()
        used |= q.ne(s.q)
        mu,sd,_ = net.tca(h,q)
        s = s._replace(q=q,mu=mu,sigma=sd)
    assert int(used.sum())<=24
    table = template_state(net,s,h,used,Options(direct=64,saving=16,world=world),model)
    assert not used.flatten()[table['ids'][table['valid']]].any()
    return s,{k:v[0] for k,v in table.items()},(estimated_bits(net,s)-start),used.sum()


@torch.no_grad()
def collect(args):
    if DEVICE=='cuda':
        torch.cuda.set_per_process_memory_fraction(.30)
    names = partitions()['train'][:583]
    model,db = Model('L'), train_images()
    labels = train_labels(args.masks)
    actors = [load_actor(p,DEVICE) for p in args.actors]
    templates = load_templates(args.impulses,args.calibration,DEVICE)
    net = model.net
    start = time.monotonic()
    args.out.mkdir(exist_ok=True)
    files = [args.impulses,args.calibration,*args.actors,Path(__file__)]
    meta = dict(world=args.world,names=names,actors=[str(a) for a in args.actors],chunk=args.chunk,
                files={str(p):sha(p.read_bytes()) for p in files})
    config = args.out/'config.json'
    if config.exists():
        assert json.loads(config.read_text())==meta
    else:
        config.write_text(json.dumps(meta,indent=1))
    folder = args.out/'train'
    folder.mkdir(exist_ok=True)
    for i,name in enumerate(names[:args.count]):
        path = folder/(Path(name).stem+'.pt')
        if path.exists():
            continue
        s0,z,h = prepare(model,db,name)
        # Cycle over short and medium refresh periods, and diverse potential incumbents.
        actor = actors[(i//6)%len(actors)]
        period = 4 if i%6 in (0,1,2) else 8
        steps = 1+i%3
        s,table,offset,moves = continued(net,s0,h,actor,args.world,templates,steps,period)
        corr = net.tca(h,s.q)[2]
        rec = net.g_s(s.q+.5*corr.tanh()).clamp(0.,1.)
        err = luma(rec)-luma(s.image)
        d,rate = probes(net,s,h,table,err,args.chunk)
        values = quadratic(err,d,regions(s))
        for k in ('rate','linear','gram'):
            table['est_'+k] = table[k]
        table.update(values,rate=rate,offset=offset,previous_moves=moves)
        # Only the training objective can consume these privileged measurements.
        gt = label(labels,name)
        table.update({'gt_'+k:v for k,v in quadratic(err,d,gt).items()})
        table['gt_area'] = gt.sum().view(1)
        assert all(v.isfinite().all() for v in table.values())
        assert int(moves)==int((s.q-s0.q).abs().sum())
        tmp = path.with_suffix('.tmp')
        torch.save({k:v.detach().cpu() for k,v in table.items()},tmp)
        tmp.replace(path)
        if i%32==0 or i+1==args.count:
            print(i+1,args.count,name,int(moves),round(float(offset),3),round(time.monotonic()-start,2),
                  flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--masks',type=Path,required=True)
    p.add_argument('--impulses',type=Path,required=True)
    p.add_argument('--actors',nargs='+',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--world',choices=('conv','gradient'),required=True)
    p.add_argument('--chunk',type=int,default=12)
    p.add_argument('--count',type=int,default=583)
    collect(p.parse_args())
