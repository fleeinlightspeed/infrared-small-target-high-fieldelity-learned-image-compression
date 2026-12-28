"""Exercise horizon, STOP, action exhaustion and policy gradients on CPU."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import torch
from seq_infer import infer
from seq_reinforce import rollout
from search_student import State, Values


class Codec:
    def tca(self,h,q):
        return q*0,q*0+1,q*0

    def g_s(self,q):
        return q[:,:3].repeat_interleave(16,2).repeat_interleave(16,3)*.01

    def _likelihood(self,q,sigma,mu):
        return torch.full_like(q,.8)


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(55.))
        self.cost = 0.

    def forward(self,s):
        gain = torch.stack((-s.q.abs()-1,s.q*0+self.bias),1)
        return Values(gain,torch.full_like(gain,self.cost))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(23)
    q = torch.zeros(1,4,16,16)
    m = torch.ones(1,1,256,256)
    s = State(q,q,q,q+1,m.expand(1,3,-1,-1),m,m)
    net,policy = Codec(),Policy()
    path = rollout(policy,net,q,s)
    assert len(path)==32
    for i in (0,1,4,7,16,31,32):
        out = infer(policy,net,q,s,i)
        assert out.count_nonzero()==i and torch.equal(out,path[i-1] if i else q)
    for i in (-1,33,1.5):
        try:
            infer(policy,net,q,s,i)
        except ValueError:
            continue
        raise AssertionError(i)
    loss,_,_ = rollout(policy,net,q,s,samples=4)
    loss.backward()
    assert policy.bias.grad.isfinite()
    with torch.no_grad():
        policy.bias.fill_(-1.)
    assert infer(policy,net,q,s,32).count_nonzero()==0
    assert infer(policy,net,q,s,32,True).count_nonzero()==32
    assert infer(policy,net,q,s._replace(core=m*0),32,True).count_nonzero()==0
    policy.cost=1.
    assert infer(policy,net,q,s,32,True).count_nonzero()==0
    print('Variable horizon checks passed')
