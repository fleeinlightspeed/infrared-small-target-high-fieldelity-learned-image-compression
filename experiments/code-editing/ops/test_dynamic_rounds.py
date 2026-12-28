"""Check original C32 equivalence and blockwise budget accounting."""
from types import SimpleNamespace

import torch

from test_dynamic_codec import Coder, Frozen, Options, Scene, State, correct
from dynamic_policy import DynamicActor
from response_codec import Options as Previous, encode_policy
from response_policy import ResponseActor


class Net(Frozen):
    def _likelihood(self,q,sigma,mu):
        return torch.where(q>1,.9999,.01)+0.*mu


def run():
    torch.set_num_threads(2)
    torch.manual_seed(443)
    q = torch.ones(1,4,16,16)
    c = torch.zeros(1,1,256,256)
    c[:,:,24:110,32:130] = 1
    x = torch.ones(1,3,256,256)
    s = State(q+.4*torch.rand_like(q),q,q,q+1,x,c,c)
    net = Net()
    scene = Scene(b'FLX1'+bytes(8),s,q,q,q*0,1.,0.)
    maps = torch.full((4,64,64),.01)
    maps[3] = 0
    templates = (maps,torch.zeros_like(maps),None)
    for policy,mode in [(ResponseActor(),'teacher'),(DynamicActor(),'dynamic')]:
        with torch.no_grad():
            for p in policy.parameters():
                p.zero_()
            policy.move.bias.fill_(2)
        calls = []
        policy.register_forward_hook(lambda m,i,o:calls.append(1))
        for budget in [0,1,3,10,16,31,32]:
            for extra in (0,1):
                opts = Options(steps=budget,direct=48,mode=mode,rounds=4)
                coder = Coder(extra)
                log = []
                calls.clear()
                data,edited,stats = correct(net,coder,scene,policy,opts,templates,log=log)
                assert len(calls)==stats['actor_calls']
                if mode=='dynamic':
                    assert len(calls)==stats['passes']<=4
                assert stats['planned']<=stats['decisions']<=budget and len(log)<=budget
                assert coder.count<=1 and len(data)<=len(scene.packet)
                assert int(edited.ne(q).sum())<=len(log)==len({r['position'] for r in log})
                if budget==32 and mode=='teacher':
                    prior = Previous(48,16,32,refresh=8,world='conv',max_passes=4,keep_best=True,reserve=3.)
                    old = encode_policy(SimpleNamespace(net=net),Coder(extra),s,q,q,scene.packet,
                                        policy,prior,templates=templates)
                    assert data==old[0] and edited.equal(old[1])
                    for k in ('attempted','trial_bytes','planned','passes','reason'):
                        assert stats[k]==old[2][k]
    print('C32 compatibility, actor counts and odd/even edit budgets checked.')


if __name__=='__main__':
    run()
