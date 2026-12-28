"""CPU regressions: dynamic actor calls, STOP, masking, credit and label isolation."""
import sys
from pathlib import Path

import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dynamic_policy import DynamicActor, initial_input, signals, trajectory, readout
from dynamic_train import collect, initialise, imitate, update
from edit_world import begin, field, observe, take, advance, advance_error
from response_policy import ResponseActor, current_features, static_features, valid_moves, indicators
from response_train import Reward
from test_response_policy import fake


def run():
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    data = fake(4,36)
    data['valid'][0] = False
    data['valid'][1,9:] = False
    data['rate'] = torch.randn(4,36)*2
    data['initial'][:,3] = 50000.
    for k in ('initial','linear','gram'):
        data['gt_'+k] = data[k][:,:1]*.7
    ix = torch.arange(36)
    obs = observe(data,ix)
    gt = field(data,ix,'gt_')
    teacher = ResponseActor().eval().requires_grad_(False)
    actor = DynamicActor()
    assert initialise(actor,teacher,[(obs,16)])==int(obs.valid.sum())
    x,mask = initial_input(obs,16)
    form = actor(x,mask)
    pred = readout(form,signals(obs,begin(obs),16),mask[:,None])
    torch.testing.assert_close(pred,teacher(x,mask)[:,None])
    assert torch.isneginf(pred[0,...,1:]).all()
    p = torch.randperm(36)
    state = begin(obs,6)
    state = advance(obs,state,torch.zeros(4,6,dtype=torch.long).masked_fill(mask[:,0,None].expand(4,6),1))
    f = current_features(obs,state,static_features(obs),15)
    sig = signals(obs,state,15)
    torch.testing.assert_close(sig,f[...,12:])
    m = valid_moves(obs,state,15)
    a = readout(form,sig,m)
    b = readout(actor(x[:,p],mask[:,p]),sig[:,:,p],m[:,:,p])
    torch.testing.assert_close(a[...,1:][...,p],b[...,1:])
    torch.testing.assert_close(a[...,0],b[...,0])
    calls = []
    handle = actor.register_forward_hook(lambda mod,inp,out: calls.append(len(inp[0])))
    for n in range(33):
        calls.clear()
        history,_ = trajectory(obs,actor,n)
        assert calls==([4] if n else []) and len(history)<=n
        if n:
            selected = indicators(history,36)[-1][:,0]
            assert selected.max()<=1 and not selected[0].any() and not selected[~obs.valid].any()
    for n in (33,-1,False,2.5):
        try:
            trajectory(obs,actor,n)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid budget')
    calls.clear()
    torch.manual_seed(12)
    reward = Reward()
    batch = collect(actor,obs,gt,reward,16,8,obs)
    assert calls==[4]
    handle.remove()
    replay = readout(form,batch.x,batch.mask).log_softmax(-1)
    torch.testing.assert_close(take(replay,batch.choice),batch.old_logp)
    assert batch.rewards[batch.choice==0].eq(0).all()
    assert batch.valid[:,0].sum()==0
    # The measured target can affect rewards but not the chosen action or legal mask.
    torch.manual_seed(12)
    other = collect(actor,obs,gt._replace(initial=gt.initial+12),reward,16,8,obs)
    for key in ('x','valid','mask','choice','old_logp'):
        assert torch.equal(getattr(batch,key),getattr(other,key))
    s = begin(obs,8)
    e = gt.initial[:,None].expand(-1,8,-1)
    c = gt.first[:,None].expand(-1,8,-1,-1)
    for cmd in batch.choice:
        e,c = advance_error(gt,e,c,cmd.ne(0),(cmd-1).clamp_min(0))
        s = advance(obs,s,cmd)
    value,risk = reward.potential(obs,s,gt,e,batch.choice.ne(0).float().sum(0))
    torch.testing.assert_close(value-risk,batch.rewards.sum(0),atol=2e-5,rtol=1e-4)
    opt = torch.optim.AdamW(actor.parameters(),lr=1e-4)
    assert update(actor,opt,obs,batch).isfinite().all()
    assert imitate(actor,opt,teacher,obs,16).isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in actor.parameters())
    print('All 33 budgets, single forward, STOP, permutation, masks, credit, replay and isolation OK')


if __name__=='__main__':
    run()
