"""Supplementary validation control. Keep the actor's original 32-step context."""
from argparse import ArgumentParser
import torch
from design import Path,WORK,ACTORS,name,spec,EXPROOT,read,digest,bind
from shared28 import fix_precision,stamp,write,from_checkpoint
from dev28 import Validator,Model,DEVICE

D=EXPROOT/'fixed10'

class StopAtTen:
    def __init__(self,actor):
        self.actor=actor.eval().requires_grad_(False)
    def eval(self):
        return self
    @torch.no_grad()
    def rollout(self,inp,cap):
        # In particular, passing cap=10 to the actor would change action logits.
        assert cap==32
        scene=self.actor.prepare(inp)
        active=scene.local.any(1)
        q=scene.q0
        result=[]
        for _ in range(10):
            q,a,active=self.actor.step(scene,q,active,32)
            result.append(a)
            if not active.any(): break
        return q,result

def run(index):
    assert __debug__
    fix_precision()
    assert spec(WORK)==read(EXPROOT/'plan.json')
    frozen=read(D/'protocol.json')
    assert frozen['source']==digest(Path(__file__)) and frozen['original']==digest(EXPROOT/'plan.json')
    assert frozen['validation_only'] and frozen['cut']==10 and frozen['budget']==32
    validator=Validator(Model('L'))
    for j,row in enumerate(ACTORS):
        if j%2!=index: continue
        t,rule,e=row
        ckpt=WORK/t/'action'/f'epoch_{e:03d}.pt'
        h=digest(ckpt)
        assert h==frozen['actors'][name(row)]
        model=StopAtTen(from_checkpoint(ckpt,DEVICE))
        d=D/name(row)
        f=d.with_suffix('.json')
        if not f.exists():
            result=validator.evaluate(model,cap=32,check=True,out=d,tag=name(row)+'Fix10')
            assert len(result['rows'])==80 and max(v['attempted'] for v in result['rows'])<=10
            write(f,dict(result,action_sha=h,lock=digest(D/'protocol.json')))
        out=read(f)
        assert out['roundtrip'] and out['action_sha']==h
        s=out['stats']
        stamp('FIXED',name(row),s['mean_attempted'],s['gain'],s['fallback'])
    bind(D/f'completed{index}.json',{name(row):digest(D/(name(row)+'.json')) for row in ACTORS[index::2]})
    stamp('FINISHED',index)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('index',type=int,choices=(0,1))
    run(p.parse_args().index)
