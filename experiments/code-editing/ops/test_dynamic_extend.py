"""Check one actor forward, unique positions, and primary-prefix agreement."""
import torch

from test_dynamic_codec import Coder,Frozen,Options,Scene,State,correct,make_table
from dynamic_policy import DynamicActor
from dynamic_codec import make_plan


def run():
    torch.manual_seed(246)
    torch.set_num_threads(2)
    q = torch.randint(-2,3,(1,4,16,16)).float()
    c = torch.zeros(1,1,256,256)
    c[:,:,62:88,104:140] = 1
    x = torch.rand(1,3,256,256)
    s = State(q+torch.rand_like(q)-.5,q,q,q.abs()+1,x,c,c)
    scene = Scene(b'FLX1'+bytes(8),s,q,q,torch.zeros_like(q),1.,0.)
    net = Frozen()
    maps = torch.randn(4,64,64)*.01
    templates = maps,maps.abs(),None
    actor = DynamicActor()
    with torch.no_grad():
        actor.move.bias.fill_(4.)
    calls = []
    actor.register_forward_hook(lambda self,x,y:calls.append(1))
    base = Options(steps=24,direct=32,saving=4)
    obs = make_table(net,scene,base,templates)
    first,_,_ = make_plan(obs,actor,base)
    for rule in ('tail','project','detail'):
        opts = Options(steps=24,direct=32,saving=4,extension=rule,reveal=4,extra=32)
        big = make_table(net,scene,opts,templates)
        assert big.ids.shape==(1,68)
        kept = big.ids[big.valid]
        assert len(kept)==len(kept.unique())
        assert big.ids[:,:36].equal(obs.ids)
        torch.testing.assert_close(big.distortion.first[:,:,:36],obs.distortion.first)
        trial,_,_ = make_plan(big,actor,opts)
        for a,b in zip(first[:4],trial[:4]):
            assert a.choice.equal(b.choice)
        calls.clear()
        coder = Coder(0)
        out,edited,info = correct(net,coder,scene,actor,opts,templates,obs=big)
        assert len(calls)==info['actor_calls']==1 and info['calibrator_calls']==1
        assert coder.count<=1 and len(out)<=len(scene.packet)
        assert (edited-q).abs().max()<=1 and (edited-q).ne(0).sum()<=24
    print('Three extensions preserve early decisions, uniqueness and a single policy call.')


if __name__=='__main__':
    run()
