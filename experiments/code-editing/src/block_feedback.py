"""Offline environment. All quality labels are applied AFTER completing a rollout."""
from copy import copy
from typing import NamedTuple
from time import monotonic

import torch

from block_credit import credit, payments, potential
from dynamic_cache import finish
from edit_world import weighted
from policy_metrics import check_frame
from search import luma


class Truth(NamedTuple):
    gt: torch.Tensor
    error: torch.Tensor
    energies: torch.Tensor


def energy(error,masks,gt):
    # Single-image mask, one or more decoded error arrays.
    square=error.square()[:,None]
    return torch.stack([(gt*square).sum((1,2,3)),weighted((masks*square).sum((2,3)))],1)


def measure(net,q,corr,x):
    return luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))-x


class Delivery(NamedTuple):
    index: int
    accepted: bool
    trial: bytes
    sent: bytes
    chosen: torch.Tensor
    q: torch.Tensor
    reason: str


def deliver(coder,start,path,*,check=False):
    """A fresh trial budget for each suffix. Only one real FLX1 attempt is allowed."""
    scene=start.scene
    original=scene.packet
    initial=scene.state.q
    selected=path.selected.tolist()
    packets={}
    outcomes=[]
    for i,t in enumerate(selected):
        if t<0:
            outcomes.append(Delivery(t,False,b'',original,initial,initial,'selection'))
            continue
        p=path.points[t]
        j=i if t>=path.depth else 0
        q=p.q[j:j+1]
        # Identical integers on the same original hyper stream have identical TCA.
        # Reuse only within this one parent. This key compares every integer.
        key=(q-initial).to(torch.int8).cpu().numpy().tobytes()
        if key not in packets:
            cache=copy(scene.cache)
            cache.params=list(cache.params)
            assert cache.calls==1 and len(cache.params)==1
            cache.remember(q,p.mu[j:j+1],p.sigma[j:j+1])
            raw=finish(scene._replace(cache=cache),coder,q)
            assert cache.calls==2 and raw.startswith(b'FLX1')
            if check:
                check_frame(coder,raw,q,scene.r)
            packets[key]=raw
        chosen=p.q[j:j+1]
        raw=packets[key]
        kept=len(raw)<=len(original)
        outcomes.append(Delivery(t,kept,raw,raw if kept else original,chosen,
                                 chosen if kept else initial,'accepted' if kept else 'bytes'))
    assert all(len(o.sent)<=len(original) for o in outcomes)
    return outcomes


@torch.no_grad()
def feedback(net,coder,start,path,truth,arm,*,check=False,collect=None):
    """Score states and the delivered endpoint. Real measurements do not feed the actor."""
    group=path.reached.size(1)
    device=path.reached.device
    zero=torch.zeros(1,device=device,dtype=torch.float64)
    quality=[]
    actual=[]
    drift=[]
    delta_drift=[]
    # A common prefix is scored once. A non-editing STOP inherits the previous quality.
    previous=zero
    last_energy=truth.energies
    reached_rows=0
    for t,p in enumerate(path.points):
        eligible=p.eligible
        current=previous.expand(len(eligible)).clone()
        energies=last_energy.expand(len(eligible),-1).clone()
        idx=eligible.nonzero().flatten()
        drift_row=current.new_zeros(len(eligible))
        delta_row=drift_row.clone()
        if len(idx):
            error=measure(net,p.q[idx],p.corr[idx],start.x)
            reached_rows+=len(idx)
            measured=energy(error,start.masks,truth.gt)
            energies[idx]=measured
            current[idx]=potential(truth.energies.double(),measured.double())
            delta=error-p.error[idx]
            drift_row[idx]=energy(delta,start.masks,truth.gt)[:,1].double()
            # Isolate change-estimate error from any initial residual bias.
            delta_row[idx]=energy(delta-(truth.error-start.initial.error),start.masks,truth.gt)[:,1].double()
            if collect is not None and t>=path.depth:
                collect.observe(start,truth,p,idx,error)
        quality.append(current.expand(group))
        actual.append(energies.expand(group,-1))
        drift.append(drift_row.expand(group))
        delta_drift.append(delta_row.expand(group))
        previous=current
        last_energy=energies
    quality=torch.stack(quality)
    actual=torch.stack(actual)
    outcomes=deliver(coder,start,path,check=check)
    accepted=torch.tensor([o.accepted for o in outcomes],device=device)
    gi=torch.arange(group,device=device)
    before=quality[path.selected.clamp_min(0),gi].masked_fill(path.selected<0,0.)
    delivered=before.masked_fill(~accepted,0.)
    initial=zero if not path.depth else quality[path.depth-1,:1]
    rewards=payments(initial,quality[path.depth:],path.reached,delivered)
    advantages,raw=credit(rewards,path.reached,arm)
    residual=(rewards.sum(0)-(delivered-initial)).abs().max()
    if not torch.isfinite(advantages).all() or residual>1.e-9:
        raise ArithmeticError('Block rewards do not reconcile to the final file')
    if check:
        # Comparing batch and single synthesis detects any gross numerical discrepancy.
        for i,o in enumerate(outcomes):
            if o.index<0:
                continue
            p=path.points[o.index]
            j=i if o.index>=path.depth else 0
            m,s,c=net.tca(start.scene.h,o.chosen)
            assert m.equal(p.mu[j:j+1]) and s.equal(p.sigma[j:j+1]) and c.equal(p.corr[j:j+1])
            err=measure(net,o.chosen,c,start.x)
            single=potential(truth.energies,energy(err,start.masks,truth.gt))[0]
            assert torch.isclose(single.double(),before[i],rtol=.002,atol=.001),(single,before[i])
    return dict(advantages=advantages,rtg=raw,rewards=rewards,
                quality=quality,energy=actual,drift=torch.stack(drift),
                delta_drift=torch.stack(delta_drift),outcomes=outcomes,before=before,
                delivered=delivered,residual=residual,scored=reached_rows)
