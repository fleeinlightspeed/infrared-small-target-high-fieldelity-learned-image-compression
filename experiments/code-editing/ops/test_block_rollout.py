"""Small deterministic CPU tests for same-state sampling, terminal STOP and rollout equality."""
from types import SimpleNamespace
import torch

from block_rollout import Sampler, root, choose
from dynamic_policy import DynamicActor
from dynamic_spatial import SpatialWorld
from reduced_roi import encode_roi
from test_reduced_dynamic import CountNet,Coder,Options,Scene,State
from smoke_block_grpo import compare


class Change:
    def estimate(self,anchor,scene,x,q,corr,templates):
        e=anchor[2]+(q!=anchor[0]).sum((1,2,3))[:,None,None]*.2
        return e,torch.zeros_like(e)


@torch.no_grad()
def run():
    torch.manual_seed(441)
    torch.set_num_threads(2)
    q=torch.ones(1,16,16,16)
    area=torch.zeros(1,1,256,256)
    area[:,:,48:65,33:45]=1
    s=State(q+torch.rand_like(q)*.45,q,q*0,q,torch.ones(1,3,256,256),area,area)
    scene=Scene(b'FLX1'+bytes(8),s,q,q,q*0,1.,0.)
    net=CountNet()
    maps=torch.rand(16,64,64)*.1
    templates=maps,torch.zeros_like(maps),SpatialWorld().eval()
    initial=root(net,scene,-torch.ones(1,256,256)*10.)
    opts=Options(steps=32,rounds=4,spatial=True)
    sampler=Sampler(net,templates,Change(),graph=False)
    actor=DynamicActor()
    for p in actor.parameters():
        p.zero_()
    actor.move.bias.fill_(2.)
    bank=SimpleNamespace(sampler=sampler,net=net,options=opts,templates=templates)
    job=dict(policy='R4',mode='roi',observation='zero',stable_ties=True)
    v=encode_roi(net,Coder(0),scene,actor,opts,templates,job=job,
                 predictor=lambda *_:initial.initial.error,refiner=sampler.refiner.estimate)
    path=sampler.rollout(actor,initial,0,1,None,greedy=True)
    selected=int(path.selected[0])
    assert selected>=0 and path.points[selected].q.equal(v[1])
    assert not net.calls
    print('Greedy original encoder equivalence: OK')
    for depth in range(4):
        out=sampler.rollout(actor,initial,depth,4,torch.Generator().manual_seed(9))
        assert out.depth==depth and out.reached.shape==(4-depth,4)
        assert [len(p.q) for p in out.points]==[1]*depth+[4]*(4-depth)
        assert out.sample.active.shape==(8,1,4)
        assert out.sample.signals[0,0].equal(out.sample.signals[0,0,:1].expand_as(out.sample.signals[0,0]))
        assert out.sample.mask[0,0].equal(out.sample.mask[0,0,:1].expand_as(out.sample.mask[0,0]))
        compare(bank,initial,out.points[depth])
        for t,p in enumerate(out.points):
            assert (p.q-q).abs().max()<=1
            assert (p.q-q).abs().sum((1,2,3)).max()<=8*(t+1)
        print('Depth',depth,'shared initial inputs and batched proposals: OK')
    actor.stop[-1].bias.fill_(1000.)
    out=sampler.rollout(actor,initial,3,4,torch.Generator().manual_seed(2))
    assert out.depth==0 and out.reached.shape==(1,4)
    assert (out.selected==-1).all() and out.sample.active.sum()==4
    assert not net.calls
    print('Early STOP, fallback and zero reconstruction: OK')


if __name__=='__main__':
    assert __debug__
    run()
