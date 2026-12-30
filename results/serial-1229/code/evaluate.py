"""Execute ONE arm against L. Reuse original encoder, file writer, decoder and masks.

On the rule/ResponseActor branches only the block scorer changes. Graph padding
is equivalent to response_policy.plan, verified on the warm-up image. The
dynamic and teacher/rule scorers all use graph replay at fixed block size.
"""
import argparse, hashlib, json, os, sys
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace

import torch
from torch import nn
import dynamic_graph as graph
import eval_reduced_dynamic as evaluator
from edit_world import begin,advance
from response_policy import Trace,valid_moves,proxy_score,current_features,static_features,plan
from template_world import TemplateWorld,fixed

D=Path(os.environ['N'])
C=Path(os.environ['C'])
OUT=Path(os.environ['O'])
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,item):
    path.write_text(json.dumps(item,sort_keys=True,ensure_ascii=False,indent=2)+'\n')
class Step(nn.Module):
    rate_head=None
    def __init__(self,actor):
        super().__init__()
        self.teacher=actor
original_padded=graph.padded
def padded(actor,obs,period,offset):
    if not isinstance(actor,Step):
        return original_padded(actor,obs,period,offset)
    s=begin(obs)
    s=s._replace(spent=s.spent+offset)
    history=[]
    static=static_features(obs) if actor.teacher is not None else None
    for k in range(period,0,-1):
        ok=valid_moves(obs,s,k)
        if actor.teacher is None:
            scores=proxy_score(obs,s)
            scores[...,1:].masked_fill_(~ok,-torch.inf)
        else:
            scores=actor.teacher(current_features(obs,s,static,k),ok)
        choice=scores.argmax(-1)
        s=advance(obs,s,choice)
        history.append(Trace(choice,s.error,s.spent))
    return tuple(torch.stack(v) for v in zip(*history))
class CheckedGraph(graph.GraphActor):
    @torch.no_grad()
    def block(self,obs,period,offset):
        check=(obs.rate.shape,period) not in self.graphs
        result=super().block(obs,period,offset)
        if check and isinstance(self.actor,Step):
            ref=plan(obs,self.actor.teacher,period,start_bits=offset)
            assert len(ref)==len(result)
            for r,y in zip(ref,result):
                assert all(torch.equal(x,z) for x,z in zip(r,y))
            print('checked padded vs original plan',len(ref),flush=True)
        return result
def setfile(row,key,path):
    row[key]=str(path)
    row[key+'_sha256']=digest(path)
def prepare(a):
    docs=json.loads((C/'compact.json').read_text())
    pick=next(e for e in docs if e['name']==a.policy)
    job=json.loads((D/'assets/E00.json').read_text())[0]
    job.update(name=OUT.name,policy=a.policy,observation=a.observation)
    if a.actor=='rule':
        assert a.weights is None
        pick['config']['mode']='rule'
        for k in ['weights','weights_sha256']:
            pick.pop(k)
    elif a.actor=='teacher':
        assert a.weights
        pick['config']['mode']='teacher'
    if a.weights:
        setfile(pick,'weights',a.weights)
    if a.world_file:
        setfile(pick,'world_weights',a.world_file)
    if a.world=='channel':
        assert a.world_file
        pick['config']['spatial']=False
    if a.observation!='zero':
        job.pop('stable_ties')
    if a.observation not in ('zero','delayed'):
        job.pop('predictor');job.pop('sha256')
    if a.predictor:
        job['predictor']=a.predictor
        job['sha256']=digest(a.predictor)
    if a.delta:
        setfile(job,'refiner',a.delta)
    if a.no_delta or a.observation=='measured':
        job.pop('refiner');job.pop('refiner_sha256')
    if a.periods: job['periods']=a.periods
    if a.refresh: job['refresh']=a.refresh
    if a.unstable: job.pop('stable_ties',None)
    config=OUT/'manifest.json'
    suite=OUT/'suite.json'
    dump(config,docs);dump(suite,[job])
    args=vars(a).copy()
    codes=[Path(__file__),C/'src/response_policy.py',C/'src/template_world.py',C/'src/dynamic_graph.py']
    args.update(manifest=digest(config),suite=digest(suite),code={p.name:digest(p) for p in codes})
    # Test arms must match the externally pre-registered manifest and suite.
    if a.split=='test':
        assert a.lock==args['manifest']+':'+args['suite']
    dump(OUT/'condition.json',args)
    return config,suite
def hook(a):
    original=evaluator.load_manifest
    def load(path,root):
        policies=original(path,root,method=a.policy)
        actor,opts,tpl=policies[a.policy]
        if a.actor in ('rule','teacher'):
            actor=Step(actor).eval()
            opts=replace(opts,mode='dynamic')
        if a.actor=='static':
            with torch.no_grad():
                for h in [actor.slope,actor.stop_slope]:
                    h.weight.zero_();h.bias.zero_()
        maps,std,world=tpl
        if a.world=='no_point':
            # Keep the base heads of the same spatial checkpoint.
            world2=lambda s,f,e,img,patch: TemplateWorld.forward(world,s,f,e)
        elif a.world=='channel':
            world2=lambda s,f,e,img,patch: world(s,f,e)
            opts=replace(opts,spatial=True)
        elif a.world=='fixed':
            world2=lambda s,f,e,img,patch: fixed(s,f,e)
        else:
            world2=world
        policy=(actor,opts,(maps,std,world2))
        # The inherited harness asserts these inventory keys. Only job.policy
        # is queried. No unused actors or checkpoints loaded for this suite.
        return {k:policy for k in ('S24','R2','R4')}
    evaluator.load_manifest=load
    graph.padded=padded
    graph.enable=lambda policy:(CheckedGraph(policy[0]),*policy[1:])
def run():
    p=argparse.ArgumentParser()
    p.add_argument('--split',default='hold',choices=['hold','val','test'])
    p.add_argument('--lock')
    p.add_argument('--policy',default='R4',choices=['S24','R2','R4'])
    p.add_argument('--actor',choices=['dynamic','static','teacher','rule'],default='dynamic')
    p.add_argument('--weights')
    p.add_argument('--predictor')
    p.add_argument('--delta')
    p.add_argument('--no-delta',action='store_true')
    p.add_argument('--observation',default='zero',choices=['zero','initial','measured','endpoints','delayed'])
    p.add_argument('--periods',type=int,nargs='+')
    p.add_argument('--refresh',type=int,nargs='+')
    p.add_argument('--world',choices=['spatial','no_point','channel','fixed'],default='spatial')
    p.add_argument('--world-file')
    p.add_argument('--unstable',action='store_true')
    a=p.parse_args()
    cfg,suite=prepare(a)
    hook(a)
    evaluator.run(SimpleNamespace(config=cfg,out=OUT/a.split,split=a.split,fast=True,suite=str(suite),
                                  lock=digest(suite),resume=False))
if __name__=='__main__':
    run()

