"""The measured end reward cannot alter the policy inputs or selected prefix."""
import torch

from train_terminal import Options, select
from dynamic_policy import DynamicActor
from dynamic_train import collect
from edit_world import advance, begin, field, observe
from response_policy import Trace
from response_train import Reward
from terminal_policy import credit, improve, sample, terminal_utility
from test_response_policy import fake


def run():
    torch.manual_seed(21)
    torch.set_num_threads(2)
    data = fake(3,36)
    data['valid'][1,12:] = False
    data['valid'][2] = False
    data['rate'] = torch.randn_like(data['rate'])*3
    data['initial'][:,3] = 80000.
    for k in ('initial','linear','gram'):
        data['gt_'+k] = data[k][:,:1]*.6
    obs = observe(data,torch.arange(36))
    gt = field(data,torch.arange(36),'gt_')
    actor = DynamicActor()
    optimizer = torch.optim.Adam(actor.parameters(),lr=.001)
    reward = Reward(linear_mix=1.)
    for steps in [1,8,16,24,32]:
        def rollout(g):
            torch.manual_seed(170+steps)
            return sample(actor,obs,g,obs,reward,steps,8)
        traj = rollout(gt)
        poisoned = gt._replace(initial=gt.initial*torch.nan)
        other = rollout(poisoned)
        for a,b in zip(traj.batch[:-1],other.batch[:-1]):
            assert a.equal(b)
        assert traj.selected.equal(other.selected)
        torch.manual_seed(170+steps)
        base = collect(actor,obs,gt,reward,steps,8,obs)
        for a,b in zip(traj.batch,base):
            assert a.equal(b)
        history = []
        state = begin(obs,8)
        for choice in base.choice:
            state = advance(obs,state,choice)
            history.append(Trace(choice,state.error,state.spent))
        for i in range(3):
            for j in range(8):
                trace = [Trace(*[x[i:i+1,j:j+1] for x in row]) for row in history]
                chosen = torch.nn.functional.one_hot(base.choice[:,i,j],37)[:,1:].cumsum(0)
                k,_ = select(trace,chosen,None,obs.distortion.initial[i],Options(steps=steps))
                expect = chosen[k-1].bool() if k else torch.zeros_like(chosen[0],dtype=torch.bool)
                assert expect.equal(traj.selected[i,j])
        utility = torch.randn(3,8)
        centered = credit(base,utility,.6,.95)
        torch.testing.assert_close(credit(base,utility+3,.6,.95),centered)
        assert centered.isfinite().all() and centered[~base.valid].eq(0).all()
        result = improve(actor,optimizer,obs,base,utility,torch.ones(3))
        assert result.isfinite().all()
    error = obs.distortion.initial[:,None].expand(-1,8,-1)*.75
    overflow = torch.arange(8)[None].expand(3,-1)>3
    utility = terminal_utility(reward,obs.distortion.initial,gt.initial,error,
                               gt.initial*.5,torch.zeros(3,8),torch.ones(3,8),overflow)
    assert (utility[~overflow]>0).all() and (utility[overflow]==-reward.step_cost).all()
    print('Prefix replay, unchanged process rewards, no label leakage and terminal credit checked.')


if __name__=='__main__':
    run()
