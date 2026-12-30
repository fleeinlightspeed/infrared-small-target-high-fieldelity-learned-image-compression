"""CPU checks of the optional change estimator, conditional guard, and packet reuse."""
import torch
from test_reduced_dynamic import CountNet, Coder, Options, Scene, State
from dynamic_policy import DynamicActor
from dynamic_spatial import SpatialWorld
from reduced_dynamic import correct_reduced
from reduced_delta import Delta


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    torch.manual_seed(3001)
    q = torch.ones(1,4,16,16)
    core = torch.zeros(1,1,256,256)
    core[:,:,42:68,42:68] = 1
    img = torch.ones(1,3,256,256)
    state = State(q+.4,q,q*0,q,img,core,core)
    scene = Scene(b'FLX1'+bytes(8),state,q,q,q*0,1.,0.)
    actor = DynamicActor()
    for p in actor.parameters():
        p.zero_()
    actor.move.bias.fill_(2)
    maps = torch.full((4,64,64),.1)
    templates = maps,torch.zeros_like(maps),SpatialWorld().eval()
    change = Delta().eval().estimate
    x = 255*img[:,0]
    err = -x*.5
    v,u = change((q,q*0,err),scene,x,q+1,q*0,templates)
    assert v.shape==u.shape==x.shape and torch.isfinite(v).all() and (u>=0).all()

    def mock(anchor,scene,x,latest,corr,templates):
        references.append(anchor[0])
        return anchor[2]*.98,torch.zeros_like(x)

    for refresh in ((),(2,),(1,3)):
        opts = Options(steps=32,rounds=4,spatial=True)
        for mode in ('initial','endpoints'):
            for extra,threshold in [(0,None),(1,None),(0,.003)]:
                if mode=='initial' and threshold is not None:
                    continue
                net,coder = CountNet(),Coder(extra)
                references = []
                pkt,updated,stats = correct_reduced(net,coder,scene,actor,opts,templates,
                    mode=mode,refresh=refresh,refiner=mock,skip_below=threshold)
                assert stats['reconstructions']==net.calls<=1+len(refresh)+(mode=='endpoints')
                assert stats['joint_calls']==len(references)==4-len(refresh)
                if not refresh:
                    assert all(t is q for t in references)
                    assert net.calls==1+int(not extra and mode=='endpoints' and threshold is None)
                if extra:
                    assert updated.equal(q) and pkt==scene.packet
                if mode=='endpoints' and threshold is None and stats['reason']=='accepted':
                    assert stats['measured_guard']
                assert coder.count==1
    net,coder = CountNet(),Coder(0)
    references = []
    _,_,stats = correct_reduced(net,coder,scene,actor,opts,templates,mode='zero',
                                predictor=lambda scene,maps: err,refiner=mock)
    assert stats['reconstructions']==net.calls==0
    assert len(references)==4 and all(t is q for t in references)
    invalid = [dict(mode='zero',refiner=mock),dict(mode='initial',skip_below=.004),
               dict(mode='endpoints',refiner=mock,skip_below=.015)]
    for bad in invalid:
        try:
            correct_reduced(CountNet(),Coder(0),scene,actor,opts,templates,**bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print('Joint estimates, check schedules, single trial and packet reuse OK')


if __name__=='__main__':
    run()
