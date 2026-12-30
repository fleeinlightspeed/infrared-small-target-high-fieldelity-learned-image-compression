"""Regression tests for ROI-only prefix, terminal, byte-cap and adaptive decisions."""
from types import SimpleNamespace as Record

import torch

from dynamic_policy import DynamicActor
from dynamic_spatial import SpatialWorld
from reduced_roi import branch,checkpoint,encode_roi,prefix,stable_checkpoint
from response_codec import choose_checkpoint,select_prefix
from test_reduced_dynamic import CountNet,Coder,Options,Scene,State


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.manual_seed(1301)
    base=torch.tensor([10.,10.,10.,100.])
    short=torch.tensor([9.,9.,9.,100.])
    better=torch.tensor([5.,5.,5.,170.])
    worse=torch.tensor([11.,11.,11.,70.])
    options=Options(steps=24,spatial=True)
    def record(e,rate):
        return Record(error=e[None,None],spent=torch.tensor([[rate]]))
    history=[record(short,-4.),record(better,-3.),record(worse,-5.)]
    assert select_prefix(history,base,options)==1 and prefix(history,base,options)==2
    points=[(i,r.error[0,0],r.spent,i) for i,r in enumerate(history,1)]
    assert choose_checkpoint(points,base,3.)[0]==1 and checkpoint(points,base,3.)[0]==2
    near=[(0,better,torch.tensor(-4.),8),(1,better-.000002,torch.tensor(-5.),9)]
    assert checkpoint(near,base,3.)[0]==1 and stable_checkpoint(near,base,3.)[0]==0
    near[1]=(1,better-.01,torch.tensor(-5.),9)
    assert stable_checkpoint(near,base,3.)[0]==1
    near[1]=(1,better-.01,torch.tensor(-2.99),9)
    assert stable_checkpoint(near,base,3.)[0]==0
    history[1]=record(better,-2.99)
    assert prefix(history,base,options)==1
    assert prefix([record(worse,-7.)],base,options)==0

    q=torch.ones(1,4,16,16)
    c=torch.zeros(1,1,256,256)
    c[:,:,42:68,42:68]=1
    img=torch.ones(1,3,256,256)
    state=State(q+.4,q,q*0,q,img,c,c)
    scene=Scene(b'FLX1'+bytes(8),state,q,q,q*0,1.,0.)
    actor=DynamicActor()
    for param in actor.parameters():
        param.zero_()
    actor.move.bias.fill_(2.)
    maps=torch.full((4,64,64),.1)
    template=maps,torch.zeros_like(maps),SpatialWorld().eval()
    def proxy(*_):
        predictions.append(1)
        return -img[:,0]*10
    estimates=-img[:,0]*10
    left,bound=branch(estimates,scene,.5,1.)
    assert left=='initial' and branch(estimates,scene,.5,bound)[0]=='initial'
    tests=[('measured',[],None),('initial',[],None),('zero',[],None),
           ('adaptive',[],bound),('adaptive',[],bound+.5)]
    for pol,n in [('S24',1),('R2',2),('R4',4)]:
        opts=Options(steps=24 if n==1 else 32,rounds=n,spatial=True)
        extra=[('initial',[1],None),('endpoints',[1],None)] if n>1 else []
        for obs,refresh,gate in tests+extra:
            job=dict(mode='roi',policy=pol,observation=obs,refresh=refresh)
            if gate:
                job.update(area_power=.5,threshold=gate)
            for excess in [0,1]:
                net,coder=CountNet(),Coder(excess)
                estimates_proxy=proxy if obs in ('adaptive','zero') else None
                predictions=[]
                packet,after,stats=encode_roi(net,coder,scene,actor,opts,template,job=job,predictor=estimates_proxy)
                assert net.calls==stats['reconstructions'] and stats['criterion']=='roi'
                assert len(packet)<=len(scene.packet) and coder.count<=1
                if excess:
                    assert after.equal(q) and packet==scene.packet
                if obs=='adaptive':
                    assert net.calls==int(gate==bound) and len(predictions)==1
                if obs=='initial':
                    assert 1<=net.calls<=1+len(refresh)
                if obs=='zero':
                    assert net.calls==0 and len(predictions)==1
                if obs=='measured':
                    assert net.calls==n+1 and stats['measured_guard']
    for lengths,tick in [([8,24],1),([16,16],1),([4,8,8,12],1),([8]*4,1),
                         ([12,8,8,4],1),([8]*4,2)]:
        for excess in [0,1]:
            refs=[]
            predictions=[]
            def refine(anchor,scene,x,changed,corr,templates):
                refs.append(anchor[0])
                return .95*anchor[2],torch.zeros_like(x)
            key='R2' if len(lengths)==2 else 'R4'
            opts=Options(steps=32,rounds=len(lengths),spatial=True)
            job=dict(mode='roi',policy=key,observation='delayed',periods=lengths,refresh=[tick])
            net,coder=CountNet(),Coder(excess)
            packet,after,stats=encode_roi(net,coder,scene,actor,opts,template,job=job,
                                          predictor=proxy,refiner=refine)
            assert net.calls==stats['reconstructions']==1
            assert len(predictions)==1 and not stats['measured_guard']
            assert 0<stats['rebased_after']<=sum(lengths[:tick])
            assert stats['joint_calls']==len(refs)==len(lengths)
            assert all(ref is q for ref in refs[:tick])
            assert all(int(ref.ne(q).sum())==stats['rebased_after'] for ref in refs[tick:])
            assert len(packet)<=len(scene.packet) and coder.count<=1
            if excess:
                assert after.equal(q) and packet==scene.packet
    for invalid in [[],[0],[1,2],[4]]:
        try:
            encode_roi(CountNet(),Coder(0),scene,actor,opts,template,
                       job=dict(job,refresh=invalid),predictor=proxy,refiner=refine)
        except ValueError:
            continue
        raise AssertionError('Invalid delayed observation schedule')
    print('ROI-only selections, no full-error cap, delayed observations, byte fallback and switching OK')


if __name__=='__main__':
    run()
