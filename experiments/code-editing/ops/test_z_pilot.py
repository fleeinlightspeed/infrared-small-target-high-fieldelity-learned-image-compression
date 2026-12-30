"""CPU invariants, synthetic probes only. Does not read data or fit policies."""
import torch
from types import SimpleNamespace
from z_pilot_collect import inputs, probe, actions_of, deliver, price, measure
from z_pilot_eval import mapped, teacher, evaluate, report, ranks
from search_student import State
from dynamic_spatial import SpatialWorld
from reduced_dynamic import proposal
from dynamic_geometry import bit_count
from action_bank import regions
from response_policy import current_features,static_features
from edit_world import begin

class Fake:
    def tca(self,h,q):
        return torch.zeros_like(q), torch.ones_like(q), torch.zeros_like(q)
    def _likelihood(self,q,sigma,mu):
        return torch.exp(-(q-mu).abs())*.2
    def measure(self,q):
        x = q.flatten(1).sum(1)
        return x,x*2,x*3,x
    def pack(self,q):
        return b'123' if q==1 else b'1'
    frame = b'12'
    q = 0


@torch.no_grad()
def main():
    torch.manual_seed(777)
    fake = Fake()
    y = torch.randn(1,320,16,16)
    q = y.round()
    mu,sd,c = fake.tca(None,q)
    pix = torch.rand(1,3,256,256)
    m = torch.zeros(1,1,256,256)
    m[:,:,30:33,120:123] = 1
    s = State(y,q,mu,sd,pix,m,m.clone())
    scene = SimpleNamespace(state=s,h=None,corr=c)
    err = torch.randn(1,256,256)
    anchor = q,c,err
    tm = (torch.randn(320,64,64)*.1, torch.rand(320,64,64)*.01, SpatialWorld().eval())
    omit = torch.zeros_like(q,dtype=torch.bool)
    bits = bit_count(fake,s)
    keys,v,x,rule = inputs(fake,scene,q,anchor,None,tm,omit,16,bits)
    obs = proposal(fake,s,regions(s),err,None,omit,tm,SimpleNamespace(direct=128,saving=16))[0]
    assert torch.equal(obs.ids[0],keys[:,0]) and torch.equal(obs.delta[0],keys[:,1])
    assert torch.equal(v,obs.valid[0])
    orig = current_features(obs,begin(obs),static_features(obs),16)[0,0]
    torch.testing.assert_close(x,orig)
    omit.flatten()[keys[:128,0]]=True
    alt,va,_,_ = inputs(fake,scene,q,anchor,None,tm,omit,15,bits)
    assert not set(alt[:128,0].tolist()).intersection(keys[:128,0].tolist())
    def refiner(*args):
        return err,err*0
    modified=q.clone()
    modified.flatten()[keys[0,0]]+=keys[0,1]
    inputs(fake,scene,modified,anchor,refiner,tm,torch.zeros_like(omit),14,bits)
    assert price(torch.tensor(0.)).item()>0
    # Pool can return a non-trajectory alternative after an overlength first choice.
    assert deliver(fake,[(-3,1,-3.08,1,2,4),(-2,0,-2,2,1,3)])==(b'1',2,1,3,2)
    assert deliver(fake,[])==(b'12',0,-1,-1,0)
    t = torch.zeros((1,1,1,3))
    a = torch.tensor([[[[-1.,0.,0.]]],[[[0.,1.,0.]]]])
    target = actions_of(t,a)
    zval = measure(fake,a,[0.,0.,0.])
    extra = torch.tensor([[2,-1]])
    student = torch.cat((target,extra))
    mask = torch.tensor([True,True,True])
    tv,n = probe(fake,t,[0.,0.,0.],student,mask,target,zval)
    assert n==1 and torch.equal(tv[:2],zval)
    r = dict(choice=int(zval[:,0].argmin()),zkeys=target,zval=zval,keys=student,valid=mask,
             truth=tv,step=0,stall=0,last=0.,x=torch.zeros(3,28),rule=torch.tensor([-1.,.5,1.]))
    assert mapped(r)==1 and mapped(dict(r,choice=-1))==0
    assert mapped(dict(r,valid=torch.tensor([False,True,True])))==-1
    im = dict(name='test',fold='hold',rows=[r])
    def dummy(x,m):
        return torch.tensor([[0.,3.,2.,1.]])
    rows = evaluate([im],dummy)
    metrics,items = report(rows)
    assert metrics['hold']['student_regret']==0 and metrics['hold']['student_all_top1']==1
    assert items[0]['oracle']>0
    print('OK: original A0 feature parity, retry exclusion, edit refresh, byte fallback, labels, extra probes and regret')


if __name__=='__main__':
    main()
