"""Decoder-independent arithmetic for per-edit and terminal GRPO feedback.

Errors have three columns: training GT foreground, soft detector-weighted region,
and GT background, all in 8-bit luminance squared error sums. They are measured
on actual FTIC synthesis, not supplied to the actor or used for inference.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Terms:
    gt: float=.70
    quality: str='linear'
    background: float=12.
    allowance: float=.015
    rate: float=.025
    reserve: float=3.
    edit: float=.004
    oversize: float=.030
    process: float=.60
    discount: float=.95
    min_step_sd: float=.02
    min_terminal_sd: float=.05
    image_weight: float=.5

    def __post_init__(self):
        assert 0<=self.gt<=1 and 0<=self.process<=1 and self.quality in ('linear','log')
        assert 0<self.discount<=1 and self.min_step_sd>0 and self.min_terminal_sd>0
        assert min(self.rate,self.reserve,self.edit,self.oversize,self.background,self.allowance)>=0

    def quality_score(self,base,current):
        log=10*(torch.log10(base+1.)-torch.log10(current+1.))
        linear=(10/math.log(10))*(base-current)/(base+1.)
        g=linear if self.quality=='linear' else log
        return (self.gt*g[...,0]+(1-self.gt)*g[...,1]
                -self.background*(-log[...,2]-self.allowance).relu())

    def potential(self,q,extra_bits,n_edits):
        penalty=self.rate*((extra_bits+self.reserve).relu()-self.reserve)
        return q-penalty-self.edit*n_edits

    def terminal(self,q,extra_bytes,n_edits):
        # The transmitted image equals the baseline when the trial is too long.
        sent=q.masked_fill(extra_bytes>0,0.)
        return sent-self.oversize*extra_bytes.clamp(0,4)-self.edit*n_edits

    def scale(self,base):
        return (base[...,0]/150.).clamp(.1,6.).pow(self.image_weight)


def normalize(values,valid,floor):
    """Within one image (and depth for immediate rewards), population std."""
    n=valid.sum(-1,keepdim=True).clamp_min(1)
    mean=values.masked_fill(~valid,0).sum(-1,keepdim=True)/n
    x=(values-mean).masked_fill(~valid,0.)
    sd=(x.square().sum(-1,keepdim=True)/n).sqrt().clamp_min(floor)
    return x/sd


def relative(rewards,valid,terminal,scale,cfg):
    """[steps,images,group]. Sampling includes STOP, which has zero immediate gain.

    Retain the terminal advantage on the STOP token. If a single trajectory
    remains at a depth it has no immediate comparison there. No artificial
    control trajectory, value network, teacher or reference policy is used.
    """
    assert rewards.shape==valid.shape and terminal.shape==valid.shape[1:]
    assert scale.shape==(terminal.shape[0],) and terminal.shape[1]>=2
    local=normalize(rewards,valid,cfg.min_step_sd)
    future=torch.zeros_like(terminal)
    norm=torch.zeros_like(terminal)
    returns=[]
    for j in reversed(range(len(valid))):
        future=local[j]+cfg.discount*future
        norm=valid[j].to(local)+cfg.discount**2*norm
        returns.append(future/norm.clamp_min(1.).sqrt())
    process=torch.stack(list(reversed(returns)))
    ends=normalize(terminal,torch.ones_like(terminal,dtype=torch.bool),cfg.min_terminal_sd)
    adv=(cfg.process*process+(1.-cfg.process)*ends[None])*scale[None,:,None]
    return adv.masked_fill(~valid,0.)


def decision_logprob(scores,stopping,choice,temperature,stop_temperature):
    """Hierarchical STOP and signed move. Choice -1 is the STOP token."""
    if torch.is_tensor(temperature):
        assert temperature.shape==(len(scores),1)
    else:
        assert temperature>0
    assert stop_temperature>0
    raw=scores.flatten(1)/temperature
    stop=stopping/stop_temperature
    chosen=raw.gather(1,choice.clamp_min(0)[:,None]).squeeze(1)
    # Inactive/dummy indices on a STOP can be masked as -inf. Never multiply
    # that log probability by a numeric zero.
    move=(chosen-raw.logsumexp(1)).masked_fill(choice<0,0.)
    return F.logsigmoid(torch.where(choice<0,stop,-stop))+move


def clipped_objective(logp,old_logp,adv,clip=.20):
    assert .0<clip<1.
    ratio=(logp-old_logp).exp()
    gain=torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)
    return gain,ratio
