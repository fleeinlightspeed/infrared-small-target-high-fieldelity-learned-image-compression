"""CPU-only policy tests with synthetic compression responses."""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from edit_world import observe, begin, columns
from response_policy import (ResponseActor, current_features, static_features,
                             indicators, plan, shortlist)


def fake(batch=3, n=12):
    # Construct real Gram matrices. All data below are synthetic.
    basis = torch.randn(batch,4,n,20)
    return dict(feature=torch.randn(batch,n,11),ids=torch.arange(n).expand(batch,n),
                delta=torch.ones(batch,n), base_rate=torch.full((batch,1),1000.),
                area=torch.full((batch,4),30.), valid=torch.ones(batch,n,dtype=torch.bool),
                rate=-torch.ones(batch,n), initial=torch.full((batch,4),500.),
                gram=basis@basis.transpose(-2,-1),linear=torch.randn(batch,4,n)*20)


def main():
    torch.manual_seed(1729)
    torch.set_num_threads(1)
    bank = fake()
    bank['valid'][0].zero_()
    bank['valid'][1,7:]=False
    actor = ResponseActor()
    ix = columns(bank,10,2,start=10)
    obs = observe(bank,ix)
    s = begin(obs,4)
    f = current_features(obs,s,static_features(obs),32)
    assert f.isfinite().all()
    mask = ~s.used
    logits=actor(f,mask)
    probs=logits.softmax(-1)
    assert (probs[0,:,0]==1).all() and (probs[...,1:][~mask]==0).all()
    p=torch.randperm(len(ix))
    permuted=observe(bank,ix[p])
    z=current_features(permuted,begin(permuted,4),static_features(permuted),32)
    lp=actor(z,mask[...,p])
    torch.testing.assert_close(lp[...,1:],logits[...,1:][...,p])
    torch.testing.assert_close(lp[...,0],logits[...,0])
    logits.log_softmax(-1)[...,0].sum().backward()
    assert all(t.grad.isfinite().all() for t in actor.parameters())
    for policy in [None,actor]:
        trace=plan(obs,policy,32,fixed_steps=True)
        u=indicators(trace,12)
        assert u.max()<=1 and u.min()>=0
        assert u[-1,:,0].sum(-1).tolist()==[0,7,12]
        assert len(trace)==12
    for kind in ['first','score','trajectory']:
        for policy in [actor,None]:
            pick,n = shortlist(obs,policy,12,10,4,1,strategy=kind)
            assert pick.shape==(3,5) and pick[:,:4].max()<10 and pick[:,4:].min()>=10
            assert all(row.unique().numel()==5 for row in pick)
            if kind=='first':
                assert pick[0].tolist()==[0,1,2,3,10] and n==0
            if kind=='trajectory':
                trace = plan(obs,policy,12)
                for i in (1,2):
                    direct=[int(step.choice[i])-1 for step in trace if 0<int(step.choice[i])<=10]
                    assert pick[i,:len(direct[:4])].tolist()==direct[:4]
    print('Actor permutation, masking, gradients, action exhaustion and STOP passed')


if __name__=='__main__':
    main()
