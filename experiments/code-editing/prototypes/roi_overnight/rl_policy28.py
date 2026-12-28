"""On-policy signed-grid rollouts and clipped GRPO updates.

This module is intentionally independent of the decoder, the G32 teacher and
the training annotations. Prefixes are stored sparsely solely for replay.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import math
import torch

from shared28 import CAP,scene_input,unpack
from process28 import decision_logprob,clipped_objective
from targets import prefix


@dataclass(frozen=True)
class Options:
    group:int=6
    images:int=4
    temperature:float=.15
    stop_temperature:float=.24
    end_temperature:float=0.
    anneal_steps:int=8
    cap:int=32
    passes:int=2
    clip:float=.20
    micro:int=40
    actor_lr:float=4.e-5
    head_lr:float=2.0e-4
    max_norm:float=1.
    tune:str='joint'

    def __post_init__(self):
        assert self.group>=2 and self.images>=1 and self.micro>=1
        assert 1<=self.cap<=CAP and self.passes>0 and 0<self.clip<1.
        assert min(self.temperature,self.stop_temperature,self.max_norm)>0
        assert self.tune in ('joint','actor','head')
        assert self.actor_lr>0 and self.head_lr>0
        assert self.end_temperature>=0 and self.anneal_steps>0

    def move_temperature(self,depth):
        if self.end_temperature==0.:
            return self.temperature
        if isinstance(depth,int):
            u=min(1.,depth/self.anneal_steps)
            return (1.-u)*self.temperature+u*self.end_temperature
        # For replay the microbatch can contain decisions of different depths.
        # Use the same scalar schedule, indexed by each transition's time.
        table=torch.tensor([self.move_temperature(i) for i in range(self.cap)],
                           device=depth.device,dtype=torch.float32)
        return table[depth][:,None]


def optimizer(policy,cfg):
    policy.requires_grad_(False)
    groups=[]
    if cfg.tune in ('joint','actor'):
        policy.base.requires_grad_(True)
        groups.append(dict(params=list(policy.base.parameters()),lr=cfg.actor_lr,tag='actor'))
    if cfg.tune in ('joint','head'):
        policy.head.requires_grad_(True)
        groups.append(dict(params=list(policy.head.parameters()),lr=cfg.head_lr,tag='head'))
    assert not policy.base.kernel.requires_grad
    return torch.optim.AdamW(groups,weight_decay=0.,eps=1.e-7)


@torch.no_grad()
def sample(policy,inp,cfg):
    """Each image starts G independent trajectories. Real integer Qt changes every step."""
    device=inp.q.device
    owner=torch.arange(len(inp.q),device=device).repeat_interleave(cfg.group)
    scene=policy.prepare(inp)
    assert scene.local.any(1).all()
    q=scene.q0[owner]
    active=torch.ones(len(owner),device=device,dtype=torch.bool)
    choices=[]; valid=[]; old=[]; moves=[]
    for t in range(cfg.cap):
        pred=policy.predict(scene,q,cfg.cap,owner=owner)
        temp=cfg.move_temperature(t)
        logit=pred.logits.flatten(1)/temp
        # Gumbel max over the complete unmasked grid, with no shortlist.
        noise=-torch.empty_like(logit).exponential_().log()
        action=(logit+noise).argmax(1)
        p_stop=(pred.stop/cfg.stop_temperature).sigmoid()
        move=active & (torch.rand_like(p_stop)>=p_stop)
        choice=action.masked_fill(~move,-1)
        lp=decision_logprob(pred.logits,pred.stop,choice,temp,cfg.stop_temperature)
        ix,d=unpack(action)
        ix=ix.masked_fill(~move,0)
        d=d.masked_fill(~move,0)
        moves.append(torch.stack((ix,d),1))
        choices.append(choice)
        valid.append(active)
        old.append(lp.masked_fill(~active,0))
        q=q.flatten(1).scatter_add(1,ix[:,None],d[:,None].to(q)).view_as(q)
        active=move
        if not bool(active.any()):
            break
    out=SimpleNamespace(owner=owner,choice=torch.stack(choices),valid=torch.stack(valid),
                        old=torch.stack(old),moves=torch.stack(moves,1),final=q)
    out.length=out.choice.ge(0).sum(0)
    assert out.old.isfinite().all()
    assert torch.equal(q.ne(scene.q0[owner]).sum((1,2,3)),out.length)
    assert torch.equal(prefix(scene.q0[owner],out.moves,out.length),q)
    assert torch.equal(out.valid.sum(0),(out.length+1).clamp_max(cfg.cap))
    return out


def replay_logp(policy,inp,record,t,j,cfg):
    scene=policy.prepare(inp)
    owner=record.owner[j]
    q=prefix(scene.q0[owner],record.moves[j],t)
    pred=policy.predict(scene,q,cfg.cap,owner=owner)
    return decision_logprob(pred.logits,pred.stop,record.choice[t,j],
                            cfg.move_temperature(t),cfg.stop_temperature)


def update(policy,opt,inp,record,advantages,cfg):
    """Clip new/rollout probabilities. No KL penalty, teacher or value function."""
    advantages=advantages.reshape_as(record.old).detach()
    ids=record.valid.nonzero()
    assert len(ids)>0 and advantages.isfinite().all()
    logs=[]
    for step in range(cfg.passes):
        opt.zero_grad(set_to_none=True)
        batches=[]
        for chunk in ids.split(cfg.micro):
            t,j=chunk.T
            current=replay_logp(policy,inp,record,t,j,cfg)
            diff=current-record.old[t,j]
            gain,ratio=clipped_objective(current,record.old[t,j],advantages[t,j],cfg.clip)
            # Scale by valid decision count across the complete training batch.
            (-gain.sum()/len(ids)).backward()
            batches.append(torch.stack((gain.detach(),ratio.detach(),diff.detach()),1))
        g,r,z=torch.cat(batches).T
        assert torch.isfinite(g).all() and torch.isfinite(r).all()
        err=float(z.abs().max())
        if step==0 and err>.02:
            raise AssertionError(('replay mismatch before optimization',err))
        norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),cfg.max_norm,error_if_nonfinite=True)
        if bool(advantages.abs().max()>0):
            opt.step()
        logs.append(dict(gain=float(g.mean()),ratio=float(r.mean()),
                         clipped=float((r.sub(1.).abs()>cfg.clip).float().mean()),
                         norm=float(norm),max_log_ratio=err,decisions=len(ids)))
    return logs
