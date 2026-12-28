"""Validate the optional one-backward and two-backward controls."""
import torch

from test_dynamic_codec import Scene, State
from action_bank import regions, sensitivity as legacy
from dynamic_sensitivity import sensitivity
from impulse import context_rate


class Codec:
    def tca(self,h,q):
        return .1*q.roll(1,1),q.abs()*.02+1,q.tanh()

    def g_s(self,y):
        return (.4+.001*y[:,:3]).repeat_interleave(16,2).repeat_interleave(16,3)

    def _likelihood(self,q,sd,mu):
        return (-((q-mu)/sd).square()*.5).exp()


def run():
    torch.manual_seed(12)
    torch.set_num_threads(2)
    q = torch.randn(1,4,16,16).round()
    x = torch.rand(1,3,256,256)
    core = x[:,:1]>.9
    s = State(q,q,q,q*0+1,x,core,core)
    net = Codec()
    scene = Scene(b'',s,q,q,q*0,1.,0.)
    err,grad = legacy(net,s,q)
    for flag in (False,True):
        e,g,c = sensitivity(net,scene,regions(s),flag)
        assert e.equal(err) and g.equal(grad)
        if flag:
            ids = torch.arange(q.numel())
            h,_ = context_rate(net,s,q,dict(ids=ids,delta=torch.ones(len(ids))))
            torch.testing.assert_close(c.flatten(),h)
        else:
            assert c is None
    print('Both optional derivatives agree with established 256-pixel controls.')


if __name__=='__main__':
    run()
