"""Check terminal shortcuts and compare exact output on controlled subjects."""
import torch

from test_reduced_dynamic import CountNet, Coder, Options, Scene, State
from dynamic_codec import correct
from dynamic_policy import DynamicActor
from dynamic_spatial import SpatialWorld
from reduced_prune import allocate, correct_pruned, shortcut


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.manual_seed(131)
    basis = torch.ones(4)*10
    def evaluate(energy,spent,new):
        return shortcut([(None,energy,torch.tensor([spent]),5)],basis,3.,torch.tensor([new]))
    assert evaluate(basis*.9,-3.,-2.999)=='reserve'
    assert evaluate(basis*.9,-3.,-3.)=='measure'
    assert evaluate(basis*.9,-2.,-1.)=='measure'
    assert evaluate(basis,-10.,5.)=='size_first'
    assert evaluate(torch.tensor([1.,1.,1.,10.11]),-10.,5.)=='size_first'
    assert evaluate(torch.tensor([1.,1.,1.,10.1]),-10.,5.)=='reserve'
    q = torch.ones(1,4,16,16)
    core = torch.zeros(1,1,256,256)
    core[:,:,42:68,42:68] = 1
    state = State(q+.4,q,q*0,q,torch.ones(1,3,256,256),core,core)
    scene = Scene(b'FLX1'+bytes(8),state,q,q,q*0,1.,0.)
    actor = DynamicActor()
    for p in actor.parameters():
        p.zero_()
    maps = torch.full((4,64,64),.1)
    templates = maps,torch.zeros_like(maps),SpatialWorld().eval()
    for bias in (2.,-2.):
        actor.move.bias.fill_(bias)
        for rounds in (1,2,4):
            for excess in (0,1):
                opts = Options(rounds=rounds,steps=24 if rounds==1 else 32,spatial=True)
                ref = correct(CountNet(),Coder(excess),scene,actor,opts,templates)
                net,coder = CountNet(),Coder(excess)
                packet,after,info = correct_pruned(net,coder,scene,actor,opts,templates)
                assert ref[0]==packet and ref[1].equal(after) and coder.count<=1
                assert net.calls==info['reconstructions']<=ref[2]['reconstructions']
                if rounds==1 and excess and bias>0:
                    assert net.calls==1 and info['shortcut']=='bytes'
                if info['reason']=='accepted':
                    assert info['measured_guard']
    choice = dict(mode='blocks',programs=[[24],[8,12,12]],area_power=.5,thresholds=[2.])
    assert allocate(choice,3.99,4)[0]==[24]
    assert allocate(choice,4,4)[0]==[8,12,12]
    for v in ([8,25],[16,0],[True,1],[],[1]*5):
        try:
            allocate(dict(choice,programs=[[24],v]),2,1)
        except ValueError:
            continue
        raise AssertionError(v)
    actor.move.bias.fill_(2.)
    config = Options(rounds=4,steps=32,spatial=True)
    for plan in [[24],[16,16],[8,8,8,8],[11,11,10],[8,24]]:
        job = dict(choice,programs=[plan],thresholds=[])
        net,coder = CountNet(),Coder(0)
        data,after,stats = correct_pruned(net,coder,scene,actor,config,templates,job=job)
        assert stats['schedule']==plan and stats['core_area']==int(core.sum())
        assert net.calls==stats['reconstructions']<=1+len(plan) and coder.count<=1
        if len(set(plan))==1:
            opts=Options(rounds=len(plan),steps=sum(plan),spatial=True)
            reference = correct(CountNet(),Coder(0),scene,actor,opts,templates)
            assert reference[0]==data and reference[1].equal(after)
    from reduced_margin import decide,goal
    assert not decide(1.25,1.5,1.25) and not decide(1.5,1.25,1.25)
    assert decide(1.26,1.26,1.25) and not decide(2.,2.,None)
    assert not decide(float('inf'),5.,1.25)
    prior = [(q,basis*.4,torch.tensor([1.]),5),(q,basis*.6,torch.tensor([-3.]),7)]
    torch.testing.assert_close(goal(prior,basis,3.,torch.tensor([-3.])),torch.tensor(6.))
    torch.testing.assert_close(goal(prior[:1],basis,3.,torch.tensor([-3.])),torch.tensor(10.))

    class Record(torch.nn.Module):
        def __init__(self,fn):
            super().__init__()
            self.fn=fn
        def forward(self,q):
            return self.fn(q)
    def confident(anchor,scene,x,latest,corr,templates):
        return anchor[2]*.1,torch.zeros_like(x)
    def uncertain(anchor,scene,x,latest,corr,templates):
        return anchor[2],torch.full_like(x,100.)
    for rounds in (1,2,4):
        opts=Options(rounds=rounds,steps=24 if rounds==1 else 32,spatial=True)
        original=correct(CountNet(),Coder(0),scene,actor,opts,templates)
        for refine,threshold in [(confident,None),(uncertain,1.25),(confident,1.25)]:
            net,coder=CountNet(),Coder(0)
            net.g_s=Record(net.g_s)
            data,after,stats=correct_pruned(net,coder,scene,actor,opts,templates,
                                            refiner=refine,minimum=threshold)
            assert net.calls==stats['reconstructions']<=rounds+1 and coder.count<=1
            assert not net.g_s._forward_hooks
            if threshold is None or refine==uncertain:
                assert original[0]==data and original[1].equal(after)
            elif rounds==1:
                assert net.calls==1 and stats['shortcut']=='margin' and not stats['measured_guard']
    print('Reserve, early stop, size, schedules, dual margins, reuse and equality OK')


if __name__=='__main__':
    run()
