"""Controlled, zero-synthesis, R4 refresh variants. No change to the released encoder."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import torch
import reduced_roi
import reduced_dynamic
import evaluate as ev

def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--method',required=True,choices=['full','delta','mean','sparse'])
    p.add_argument('--horizon',type=int,default=0,choices=[0,8])
    p.add_argument('--rounds',type=int,default=4,choices=[1,2,4,8,16,32])
    a,rest=p.parse_known_args()
    assert '--split' not in rest and '--no-delta' not in rest
    sys.argv=[sys.argv[0],*rest]
    if a.method in ('full','sparse'):
        sys.argv.append('--no-delta')
    ev.dump(ev.OUT/'refresh.json',dict(method=a.method,rounds=a.rounds,horizon=a.horizon,sha=ev.digest(__file__),
        reduced=ev.digest(reduced_dynamic.__file__),roi=ev.digest(reduced_roi.__file__)))
    if a.horizon:
        assert a.rounds==32 and a.method in ('delta','full')
        from dynamic_policy import readout,signals
        from response_policy import valid_moves,static_features,Trace
        import dynamic_graph as graph
        from edit_world import begin,advance
        def first_only(actor,obs,period,offset):
            state=begin(obs)
            state=state._replace(spent=state.spent+offset)
            x=torch.cat((static_features(obs),signals(obs,state,period)[:,0]),-1)
            ok=valid_moves(obs,state,period)
            form=actor(x,ok[:,0])
            choice=readout(form,signals(obs,state,period),ok).argmax(-1)
            state=advance(obs,state,choice)
            return tuple(v.unsqueeze(0) for v in Trace(choice,state.error,state.spent))
        ev.padded=first_only
    @torch.no_grad()
    def run(net,coder,scene,actor,opts,templates,*,job,predictor=None,refiner=None):
        assert opts.steps==32 and job['observation']=='zero' and job['stable_ties']
        assert not job.get('periods') and predictor
        # Production Options deliberately caps proposal rounds at eight.
        # Construct a local experimental schedule after validating the normal base.
        from types import SimpleNamespace
        assert opts.rounds==4 and a.rounds==opts.steps==32
        assert opts.selection=='last' and not opts.feedback and opts.mode=='dynamic'
        opts=SimpleNamespace(**dict(vars(opts),rounds=a.rounds))
        calls=dict(full_calls=0,delta_calls=0)
        if a.horizon:
            t=0
            def first_block(obs,actor,mode,period,offset):
                nonlocal t
                assert mode=='dynamic' and period==1 and t<32
                ahead=min(a.horizon,32-t)
                tr=actor.block(obs,ahead,offset)
                assert len(tr)==1
                t+=1
                return tr,1
            reduced_dynamic.one_block=first_block
        def full(sc,maps):
            calls['full_calls']+=1
            return predictor(sc,maps)
        def update(anchor,sc,x,q,corr,tpl):
            if a.method=='full':
                previous,mu,sd=sc.cache.params[-1]
                assert previous is q and sc.state.q is anchor[0]
                curr=sc.state._replace(q=q,mu=mu,sigma=sd)
                err=full(sc._replace(state=curr,corr=corr),tpl[0])
                return err,torch.zeros_like(err)
            assert a.method in ('delta','mean')
            calls['delta_calls']+=1
            err,var=refiner(anchor,sc,x,q,corr,tpl)
            return err,(var if a.method=='delta' else torch.zeros_like(err))
        packet,q,stats=reduced_dynamic.correct_reduced(net,coder,scene,actor,opts,templates,
             mode='zero',predictor=full,refiner=None if a.method=='sparse' else update,
             stable_ties=True,roi_only=True)
        if a.horizon:
            assert t==stats['passes']==stats['decisions']
            stats['horizon']=a.horizon
        assert stats['reconstructions']==0
        assert calls['full_calls']+calls['delta_calls']==stats.get('joint_calls',0)+int(calls['full_calls']>0)
        assert sum(calls.values())<=a.rounds+1 and scene.cache.calls in (1,2)
        stats.update(criterion='roi',observation='zero',**calls)
        return packet,q,stats
    reduced_roi.encode_roi=run
    ev.run()

if __name__=='__main__':
    main()
