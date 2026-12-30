"""Frozen actor vs two predefined scoring rules, full trajectories on the 64 hold images."""
import argparse
from copy import copy
import json
from pathlib import Path

import torch

from action_bank import regions
from audit_block_grpo import load,digest
from base import Model,sha
from block_data import init_jobs,split
from dynamic_codec import load_manifest,make_scene
from dynamic_graph import GraphActor
from edit_world import begin,advance,weighted
from eval_block_grpo import load_checked,values
from pack import Coder
from policy_data import train_images,train_labels,label
from policy_metrics import check_frame,score
from reduced_delta import load_delta
from reduced_proxy import load_proxy
from reduced_roi import encode_roi
from response_policy import Trace,valid_moves
from search import luma


class Rule:
    def __init__(self,rate):
        self.rate=rate

    def block(self,obs,period,offset):
        s=begin(obs)
        s=s._replace(spent=s.spent+offset)
        result=[]
        def price(x):
            return .05*x+.5*(x+2).relu()+2*(x-5).relu()
        for left in range(period,0,-1):
            eligible=valid_moves(obs,s,left)
            score=-weighted(s.change.transpose(-1,-2))
            spent=s.spent[...,None]
            if self.rate:
                score=score-price(spent+obs.rate[:,None])+price(spent)
            stop=torch.full_like(spent,.1 if self.rate else 0.)
            assert torch.isfinite(score[eligible]).all()
            chosen=torch.cat((stop,score.masked_fill(~eligible,-torch.inf)),-1).argmax(-1)
            s=advance(obs,s,chosen)
            result.append(Trace(chosen,s.error,s.spent))
            if not s.alive.any():
                break
        return result


@torch.no_grad()
def run(a):
    jobs=init_jobs()
    raw,opts,templates=load_manifest(a.config,Path.cwd(),'R4')['R4']
    choices={'actor':GraphActor(raw),'roi':Rule(False),'rate':Rule(True)}
    proxy=load_checked(jobs[False],'predictor',load_proxy,{})
    delta=load_checked(jobs[False],'refiner',load_delta,{})
    model=Model('L')
    coder=Coder(model)
    db=train_images()
    labels=train_labels('overnight-1227/masks')
    names=split()['hold']
    frames=a.out/'frames'
    frames.mkdir(exist_ok=False,parents=True)
    rows=[]
    for i,n in enumerate(names):
        scene=make_scene(model,coder,*db.read([n]),reuse=True)
        s=scene.state
        result={'L':(scene.packet,s.q,dict(reason='original',reconstructions=0,attempted=0,trial_bytes=0,planned=0))}
        for one in [False,True]:
            for name,actor in choices.items():
                method=('O' if one else 'Z')+'_'+name
                cache=copy(scene.cache)
                cache.params=cache.params.copy()
                calls=[]
                hook=model.net.g_s.register_forward_hook(lambda *_:calls.append(1))
                try:
                    packet,q,info=encode_roi(model.net,coder,scene._replace(cache=cache),actor,opts,templates,
                                  job=jobs[one],predictor=None if one else proxy,refiner=delta)
                finally:
                    hook.remove()
                assert len(calls)==info['reconstructions']==int(one)
                assert len(packet)<=len(scene.packet) and cache.calls==1+int(info['trial_bytes']>0)
                assert q.ne(s.q).sum()<=32 and (q-s.q).abs().max()<=1
                result[method]=(packet,q,info)
        gt=label(labels,n)
        masks=regions(s)
        for k,(packet,q,info) in result.items():
            rec=check_frame(coder,packet,q,scene.r)
            r=score(n,k,s.image,s.core,gt,packet,rec,int(q.ne(s.q).sum()))
            r.update(info)
            r['roi_sse']=values(luma(rec)-luma(s.image),gt,masks)[1]
            rows.append(r)
            (frames/f'{i:03d}_{k}.flx').write_bytes(packet)
        if (i+1)%8==0:
            print(i+1,'/',len(names),'frames',len(rows),flush=True)
    for i,n in enumerate(names):
        for r in rows[7*i:7*(i+1)]:
            assert r['name']==n
            buf=(frames/f"{i:03d}_{r['method']}.flx").read_bytes()
            assert buf[:4]==b'FLX1' and sha(buf)==r['sha'] and len(buf)==r['size']<=rows[7*i]['size']
    out=a.out/'rows.json'
    out.write_text(json.dumps(rows,separators=(',',':'),allow_nan=False))
    info=dict(names=names,files=len(rows),config=load(a.config),source=digest(Path(__file__)),
              rows=digest(out),methods=list(result))
    (a.out/'audit.json').write_text(json.dumps(info,indent=2))
    print('Verified',len(rows),'complete files',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('out',type=Path)
    run(p.parse_args())
