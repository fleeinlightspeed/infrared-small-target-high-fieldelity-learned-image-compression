"""CPU invariants for training-only feedback and clipped block policy gradients."""
from copy import deepcopy
import torch

from block_credit import Sample, credit, distribution, optimize, payments, potential, standardize
from dynamic_policy import DynamicActor
from edit_world import take


def check():
    torch.manual_seed(1007)
    start=torch.tensor(.15,dtype=torch.double)
    quality=torch.tensor([[.4,.31,.3,.15],[.46,.76,.4,-20.],[.3,.81,-21.,-30.]],dtype=torch.double)
    valid=torch.tensor([[1,1,1,1],[1,1,1,0],[1,1,0,0]],dtype=torch.bool)
    # The first suffix overflows. Third and fourth return a prior endpoint.
    sent=torch.tensor([0.,.81,.3,.15],dtype=torch.double)
    r=payments(start,quality,valid,sent)
    assert torch.allclose(r.sum(0),sent-start)
    assert r[~valid].eq(0).all() and r[2,0]<0
    std=lambda x:(x-x.mean())/x.std(unbiased=False).clamp_min(1.e-6)
    a1=credit(r,valid,'A1')[0]
    a2=credit(r,valid,'A2')[0]
    a3=credit(r,valid,'A3')[0]
    a4=credit(r,valid,'A4')[0]
    assert torch.allclose(a1,std(r[0]))
    ref=a1.clone()
    ref[:3]+=.9*std(r[1,:3])
    ref[:2]+=.81*std(r[2,:2])
    assert torch.allclose(a2,ref)
    assert torch.allclose(a3,std(r[0]+.9*r[1]+.81*r[2]))
    assert torch.allclose(a4,std(sent))
    assert a1.argmax()==0 and a4.argmax()==1
    assert not torch.allclose(a2,a3)
    assert not standardize(torch.ones_like(r),valid).any()
    assert torch.allclose(potential(torch.tensor([9.,19.]),torch.tensor([4.,9.])),torch.tensor(.5))
    for arm in ['A1','A2','A3','A4']:
        assert torch.allclose(credit(r[:1],valid[:1],arm)[0],a1)
    for t in range(1,5):
        valid=torch.arange(t)[:,None]<torch.randint(1,t+1,(1,8))
        q=torch.randn(t,8,dtype=torch.double)
        final=torch.randn(8,dtype=torch.double)
        rr=payments(start,q,valid,final)
        assert torch.allclose(rr.sum(0),final-start)
        assert torch.allclose(credit(rr,valid,'A4')[0],std(final))
    print('A1/A2/A3/A4, STOP, earlier selection, byte fallback, constant groups: OK')
    actor=DynamicActor()
    frozen=deepcopy(actor).requires_grad_(False)
    opt=torch.optim.AdamW(actor.parameters(),lr=1.e-5,weight_decay=0.)
    signal=torch.randn(8,1,4,144,16)
    mask=torch.rand(8,1,4,144)>.2
    active=torch.ones(8,1,4,dtype=torch.bool)
    active[2:,0,0]=False
    mask[2:,0,0]=False
    s=Sample(torch.randn(1,144,28),torch.ones(1,144,dtype=torch.bool),signal,mask,active,None,None)
    with torch.no_grad():
        old=distribution(actor,s)
        action=old.argmax(-1)
        s=s._replace(action=action,old_logp=take(old,action))
    info=optimize(actor,frozen,opt,[s,s],[a1,a1])
    assert info['grad_norm']>0 and info['tokens']==52 and info['kl_to_frozen']<1e-5
    assert any(not a.equal(b) for a,b in zip(actor.parameters(),frozen.parameters()))
    assert all(p.grad is None for p in frozen.parameters())
    print('First block conditional likelihoods and gradients: OK',info)


if __name__=='__main__':
    assert __debug__
    torch.set_num_threads(2)
    check()
