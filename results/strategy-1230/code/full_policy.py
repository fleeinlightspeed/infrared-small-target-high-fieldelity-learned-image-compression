"""E2. Refresh the same 10,983-parameter actor on each decision, including STOP.

A fresh forward supplies intercepts and slopes at x_t. The displacement has the
same block origin as M07, avoiding the degeneracy of always multiplying by zero.
Candidate generation, admission and state recursion are unchanged.
"""
import torch
from dynamic_policy import DynamicActor,signals,initial_input
from dynamic_train import Trajectories
from response_policy import valid_moves,static_features,Trace
from edit_world import begin,advance,advance_error,take
from response_train import draw,terminal_cost,advantages

class FullActor(DynamicActor):
    def forward(self,features,valid,origin):
        current=super().forward(features,valid)
        displacement=current.origin-origin
        move=current.intercept+(current.slope*displacement).sum(-1)
        stop=current.stop+(current.stop_slope*displacement[...,0,-5:]).sum(-1,keepdim=True)
        return torch.cat((stop,move.masked_fill(~valid,-torch.inf)),-1)

def combine(static,dynamic):
    return torch.cat([static.expand(*dynamic.shape[:-1],12),dynamic],-1)

@torch.no_grad()
def sample(actor,obs,gt,objective,steps,group,real):
    state=begin(obs,group)
    hidden=begin(real,group)
    static=static_features(obs)[:,None]
    origin=initial_input(obs,steps)[0][:,None,:,12:]
    err=gt.initial[:,None].expand(-1,group,-1)
    change=gt.first[:,None].expand(-1,group,-1,-1)
    count=torch.zeros_like(state.spent)
    prev=torch.zeros_like(count)
    path=[]
    for remaining in range(steps,0,-1):
        dyn=signals(obs,state,remaining)
        mask=valid_moves(obs,state,remaining)
        choice,old=draw(actor(combine(static,dyn),mask,origin))
        active=state.alive
        move=active & choice.ne(0)
        err,change=advance_error(gt,err,change,move,(choice-1).clamp_min(0))
        state=advance(obs,state,choice)
        hidden=advance(real,hidden,choice)
        count=count+move
        score,risk=objective.potential(real,hidden,gt,err,count)
        path.append((dyn,mask,active,choice,old,(score-prev)*move))
        prev=score
    batch=Trajectories(*(torch.stack(v) for v in zip(*path)))
    return batch._replace(rewards=terminal_cost(batch.rewards,batch.choice,risk))

def update_full(actor,opt,obs,batch,weights,chunk=4,verify=False):
    """Chunk only backprop memory. One optimizer step per complete pass."""
    adv=advantages(batch,.9)*weights[None,:,None]
    total=batch.valid.sum().clamp_min(1)
    static=static_features(obs)[None,:,None]
    origin=initial_input(obs,len(batch.x))[0][None,:,None,:,12:]
    for loop in range(2):
        opt.zero_grad(set_to_none=True)
        loss=adv.new_zeros(())
        clipped=adv.new_zeros(())
        for i in range(0,len(batch.x),chunk):
            j=slice(i,i+chunk)
            lp=take(actor(combine(static,batch.x[j]),batch.mask[j],origin).log_softmax(-1),batch.choice[j])
            if verify and loop==0:
                torch.testing.assert_close(lp,batch.old_logp[j],atol=2e-5,rtol=2e-5)
            ratio=(lp-batch.old_logp[j]).exp()
            value=-torch.minimum(ratio*adv[j],ratio.clamp(.8,1.2)*adv[j]).sum()/total
            value.backward()
            loss+=value.detach()
            clipped+=(((ratio.detach()-1).abs()>.2)&batch.valid[j]).sum()
        norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),5.,error_if_nonfinite=True)
        if verify:
            for mod in (actor.body,actor.move,actor.stop,actor.slope,actor.stop_slope):
                assert sum((p.grad.abs().sum() for p in mod.parameters()))>0
        opt.step()
    return torch.stack((loss,norm,batch.rewards.sum(0).mean(),batch.choice.ne(0).float().sum(0).mean(),
                        clipped/total))

def full_block(actor,obs,period,offset):
    """Fixed-length CUDA graph. Steps after STOP are masked padding, exactly as for M07."""
    state=begin(obs)
    state=state._replace(spent=state.spent+offset)
    static=static_features(obs)[:,None]
    origin=signals(obs,state,period)
    history=[]
    for remaining in range(period,0,-1):
        valid=valid_moves(obs,state,remaining)
        dyn=origin if remaining==period else signals(obs,state,remaining)
        choice=actor(combine(static,dyn),valid,origin).argmax(-1)
        state=advance(obs,state,choice)
        history.append(Trace(choice,state.error,state.spent))
    return tuple(torch.stack(seq) for seq in zip(*history))

def install_graph(graph):
    original=graph.padded
    def run(actor,obs,period,offset):
        if isinstance(actor,FullActor):return full_block(actor,obs,period,offset)
        return original(actor,obs,period,offset)
    graph.padded=run
    class Checked(graph.GraphActor):
        @torch.no_grad()
        def block(self,obs,period,offset):
            first=(obs.rate.shape,period) not in self.graphs
            actual=super().block(obs,period,offset)
            if first and isinstance(self.actor,FullActor):
                counter=[]
                hook=self.actor.register_forward_hook(lambda *_:counter.append(1))
                try:
                    ref=graph.unpack(full_block(self.actor,obs,period,offset))
                finally:
                    hook.remove()
                assert len(counter)==period and len(actual)==len(ref)
                for x,y in zip(actual,ref):
                    for a,b in zip(x,y): torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
                print('full-step graph checked for',period,'forwards',flush=True)
            return actual
    return Checked
