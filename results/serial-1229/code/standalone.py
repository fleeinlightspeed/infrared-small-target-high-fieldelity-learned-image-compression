"""Allow historical non-R4 proposals to use the same FLX1/GT scoring code.

Decoder verification remains in eval_reduced_dynamic.run. The hook counts both
synthesis invocations and images passed through g_s, including batched searches.
"""
import argparse,json,os,sys
from types import SimpleNamespace
from pathlib import Path
import torch
from base import DEVICE,now,sha
import eval_reduced_dynamic as ev
from dynamic_codec import make_scene

out=Path(os.environ['O'])
def load_state(path,network):
    state=torch.load(path,map_location=DEVICE,weights_only=True)
    network.load_state_dict(state)
    return network.to(DEVICE).eval().requires_grad_(False)

def one_packet(scene,q,stats):
    assert q.shape==scene.state.q.shape and q.equal(q.round())
    n=int((q!=scene.state.q).sum())
    stats.update(attempted=n)
    if n:
        scene.cache.context(q)
        packet=scene.cache.encode(q)
        stats.update(trial_bytes=len(packet))
        if len(packet)<=len(scene.packet):
            stats.update(reason='accepted')
            return packet,q,stats
        stats.update(reason='bytes')
    else:
        stats.update(reason='unchanged')
    return scene.packet,scene.state.q,stats

def run_external(algorithm,settings,split,files=None,lock=None):
    settings=dict(settings)
    settings.update(files={str(p):sha(Path(p).read_bytes()) for p in [__file__,*(files or [])]})
    cfg=out/'external.json'
    cfg.write_text(json.dumps(settings,indent=2,default=str,sort_keys=True)+'\n')
    name=out.name
    suite=out/'suite.json'
    suite.write_text(json.dumps([dict(mode='independent',name=name,params=sha(cfg.read_bytes()))],indent=2)+'\n')
    def encode(model,coder,policies,x,core,box,index,jobs,predictors,reuse):
        calls=[]
        hook=model.net.g_s.register_forward_hook(lambda _,ins,outs:calls.append(len(ins[0])))
        try:
            start=now()
            scene=make_scene(model,coder,x,core,box,reuse=True)
            method_start=now()
            assert not calls
            packet,q,info=algorithm(model,coder,scene)
            end=now()
            assert len(packet)<=len(scene.packet)
            info.update(seconds=info.get('standalone_seconds',end-start),total_observed=end-start,edit_seconds=info.get('search_seconds',end-method_start),synth_calls=len(calls),
                        reconstructions=sum(calls),batch_sizes=calls)
            original=(scene.packet,scene.state.q,dict(seconds=scene.baseline_time,
                                                       reconstructions=0,reason='original'))
            return {'L':original,name:(packet,q,info)},scene.r
        finally: hook.remove()
    ev.encode=encode
    # This independent encoder receives no R4 weights or R4 observations.
    ev.load_manifest=lambda *args,**kwargs:dict.fromkeys(['R4','R2','S24'])
    ev.run(SimpleNamespace(config=cfg,out=out/split,split=split,fast=False,suite=str(suite),
                           lock=lock,resume=False))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=['val','hold'],default='hold')
    p.add_argument('--kind',required=True,choices=['parallel','seq','static','z','z_old'])
    p.add_argument('--weights',type=Path)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--fixed',action='store_true')
    a=p.parse_args()
    import search_student,seq_reinforce
    files=[search_student.__file__,seq_reinforce.__file__]
    if a.kind.startswith('z'):
        if a.kind=='z':
            import balance_roi as bal
        else:
            import balance as bal
        files.append(bal.__file__)
        def algorithm(model,coder,scene):
            s=scene.state
            t0=now()
            task=bal.Balance(model.net,s.image,s.box,s.core.bool(),coder.tmp)
            t1=now()
            assert task.frame==scene.packet and task.q.equal(s.q)
            packet,q,info=task.run(steps=a.steps)
            t2=now()
            info.pop('edits')
            info.update(reason='accepted' if not q.equal(s.q) else 'unchanged',
                        original_setup=t1-t0,search_seconds=t2-t1,standalone_seconds=t2-t0)
            return packet,q,info
    else:
        assert a.weights
        files.append(a.weights)
        student=load_state(a.weights,search_student.SearchStudent())
        def algorithm(model,coder,scene):
            s=scene.state
            calls=[]
            hook=student.register_forward_hook(lambda *_:calls.append(1))
            try:
                if a.kind=='parallel':
                    q=search_student.select_symbols(s,student(s),k=a.steps)
                else:
                    q=seq_reinforce.rollout(student,model.net,scene.h,s,static=a.kind=='static',
                                             steps=a.steps,fixed_steps=a.fixed)[-1]
            finally:hook.remove()
            return one_packet(scene,q,dict(passes=len(calls),planned=int(q.ne(s.q).sum()),decisions=a.steps))
    run_external(algorithm,vars(a),a.split,files=files)

if __name__=='__main__':main()

