"""Test the residual-reanchoring identities and count actual forwards."""
from dataclasses import replace

import torch

from test_dynamic_codec import Coder, Frozen, Options, Scene, State, correct, make_table
from dynamic_feedback import measure, reanchor
from dynamic_policy import DynamicActor
from edit_world import begin


class Renderer(Frozen):
    count = 0
    def _likelihood(self,q,sigma,mu):
        # Synthetic edits to q=2 always save enough to fit the last-step budget.
        return torch.where(q>1,.9999,.01)+0.*mu

    def g_s(self,q):
        self.count += 1
        return super().g_s(q)


def run():
    torch.manual_seed(12)
    torch.set_num_threads(2)
    net = Renderer()
    q = torch.ones(1,4,16,16)
    mask = torch.zeros(1,1,256,256)
    mask[:,:,68:156,64:142] = 1
    src = torch.ones(1,3,256,256)
    s = State(q+.4*torch.rand_like(q),q,q,q+1,src,mask,mask)
    scene = Scene(b'FLX1'+bytes(8),s,q,q,torch.zeros_like(q),1.,0.)
    maps = torch.full((4,64,64),.05)
    maps[3] = 0
    tmpl = (maps,torch.zeros_like(maps),None)
    opts = Options(direct=48,saving=0,feedback=4,max_feedback=3)
    obs,dic = make_table(net,scene,opts,tmpl)
    normal = make_table(net,scene,replace(opts,feedback=0),tmpl)
    for a,b in zip(obs.distortion,normal.distortion):
        assert a.equal(b)
    init = begin(obs)
    s0 = reanchor(obs,dic,init,measure(net,scene,obs,q))
    torch.testing.assert_close(s0.error,init.error,rtol=2.e-6,atol=.1)
    torch.testing.assert_close(s0.change,init.change,rtol=5.e-5,atol=.1)
    assert torch.all(s0.spent==0)
    policy = DynamicActor()
    calls = []
    policy.register_forward_hook(lambda self,args,out:calls.append(1))
    with torch.no_grad():
        for p in policy.parameters():
            p.zero_()
        policy.move.bias.fill_(1)
    for steps in [0,1,4,5,9,16,32]:
        for extra in [0,1]:
            calls.clear()
            net.count = 0
            coder = Coder(extra)
            new,edited,stats = correct(net,coder,scene,policy,replace(opts,steps=steps),tmpl)
            assert len(calls)==stats['actor_calls']==int(steps>0)
            assert stats['reconstructions']==net.count
            assert stats['feedback_calls']==min(3,max(steps-1,0)//4)
            assert coder.count<=1 and len(new)<=len(scene.packet)
            assert stats['planned']<=steps
            assert (edited-q).abs().max()<=1
            if steps:
                assert stats['reason']==('bytes' if extra else 'accepted'),stats
                assert int((edited!=q).sum())==(0 if extra else stats['attempted'])
    print('Reanchoring, STOP budgets, forward counts and byte guards checked.')


if __name__=='__main__':
    run()
