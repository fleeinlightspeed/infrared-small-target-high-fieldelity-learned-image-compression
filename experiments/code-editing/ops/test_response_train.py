"""CPU-only test of terminal correction, group credit, masking and a synthetic update."""
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from edit_world import advance, advance_error, begin, field, observe, take
from response_policy import ResponseActor
from response_train import (Origin, Reward, advantages, collect, evaluate_world, imitate,
                            normalize, terminal_cost, update)
from test_response_policy import fake


def main():
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    bank = fake()
    bank['valid'][0] = False
    bank['initial'][:, 3] *= 100
    for key in ('initial','linear','gram'):
        bank['gt_'+key] = bank[key][:, :1].clone()*.9
    ix = torch.arange(12)
    obs, gt = observe(bank,ix), field(bank,ix,'gt_')
    actor = ResponseActor()
    reward = Reward()
    batch = collect(actor,obs,gt,reward,steps=16,group=8)
    assert not batch.valid[:,0].any() and batch.rewards[:,0].eq(0).all()
    assert torch.isfinite(batch.features).all() and torch.isfinite(batch.old_logp).all()
    assert batch.rewards[batch.choice==0].eq(0.).all()
    logits = actor(batch.features,batch.allowed)
    lp = take(logits.log_softmax(-1),batch.choice)
    torch.testing.assert_close(lp,batch.old_logp)
    # Summed rewards must telescope to the terminal potential less risk.
    s = begin(obs,8)
    e, c = gt.initial[:,None].expand(-1,8,-1), gt.first[:,None].expand(-1,8,-1,-1)
    for choice in batch.choice:
        e,c=advance_error(gt,e,c,choice.ne(0),(choice-1).clamp_min(0))
        s=advance(obs,s,choice)
    score,fail=reward.potential(obs,s,gt,e,batch.choice.ne(0).sum(0))
    torch.testing.assert_close(batch.rewards.sum(0),score-fail,atol=3e-5,rtol=1e-5)
    assert torch.equal((s.used & obs.valid[:,None]).sum(-1),batch.choice.ne(0).sum(0))
    v = batch.valid
    norm = normalize(batch.rewards,v)
    assert torch.allclose(norm,advantages(batch,0.))
    assert norm[~v].eq(0).all()
    for j in range(3):
        # Changing another image must not change the centering or normalization.
        torch.testing.assert_close(advantages(batch)[:,j],
             norm[:,j].flip(0).cumsum(0).flip(0).masked_fill(~v[:,j],0.))
    steps = torch.tensor([[[1,0,2]],[[0,0,3]]])
    cost = torch.full((1,3),5.)
    assert torch.equal(terminal_cost(steps.float()*0, steps, cost),
                       torch.tensor([[[-5.,0.,0.]],[[0.,0.,-5.]]]))
    opt = torch.optim.AdamW(actor.parameters(),lr=1e-3)
    prev = actor.move.weight.detach().clone()
    result = update(actor,opt,batch)
    assert torch.isfinite(result).all() and not torch.equal(actor.move.weight,prev)
    assert torch.isfinite(imitate(actor,opt,obs,16)).all()
    for method in [actor,None]:
        row = evaluate_world(method,obs,gt,16)
        assert row['unchanged']>=1
    # The loss can use labels. Neither features nor samples may depend on labels.
    torch.manual_seed(777)
    x = collect(actor,obs,gt,reward,group=3)
    torch.manual_seed(777)
    y = collect(actor,obs,gt._replace(first=gt.first*.5),reward,group=3)
    for a,b in zip(x[:-1],y[:-1]):
        assert torch.equal(a,b)
    assert not torch.equal(x.rewards,y.rewards)
    torch.manual_seed(777)
    z = collect(actor,obs,gt,reward,group=3,measured=obs._replace(rate=obs.rate+5.))
    assert not torch.equal(z.rewards,x.rewards)
    for a,b in zip(x[:-1],z[:-1]):
        assert torch.equal(a,b)
    assert evaluate_world(actor,obs,gt,12)==evaluate_world(actor,obs,gt,12,measured=obs)
    initial = Origin(obs.distortion.initial*1.03,gt.initial*1.2,
                     torch.tensor([[-6.],[3.],[1.]]))
    objective = Reward(linear_mix=.5)
    torch.manual_seed(41)
    follow = collect(actor,obs,gt,objective,steps=8,group=6,measured=obs,origin=initial)
    torch.manual_seed(41)
    different = collect(actor,obs,gt,objective,steps=8,group=6,measured=obs,
                        origin=initial._replace(target=initial.target*2))
    assert follow.choice.equal(different.choice) and follow.features.equal(different.features)
    assert not torch.equal(follow.rewards,different.rewards)
    s = begin(obs,6)
    s = s._replace(spent=s.spent+initial.offset)
    e,c=gt.initial[:,None].expand(-1,6,-1),gt.first[:,None].expand(-1,6,-1,-1)
    before,risk = objective.potential(obs,s,gt,e,torch.zeros_like(s.spent),initial)
    for choice in follow.choice:
        e,c=advance_error(gt,e,c,choice.ne(0),(choice-1).clamp_min(0))
        s=advance(obs,s,choice)
    after,terminal = objective.potential(obs,s,gt,e,follow.choice.ne(0).sum(0),initial)
    torch.testing.assert_close(follow.rewards.sum(0),after-before-terminal+risk,
                               atol=3e-5,rtol=1e-5)
    print('Reward telescoping, STOP, normalization, sampled support, label isolation and updates passed')


if __name__=='__main__':
    main()
