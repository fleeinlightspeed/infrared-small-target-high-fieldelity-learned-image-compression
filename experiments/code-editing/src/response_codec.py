"""Encoder-only policy using a local model of FTIC-L symbol responses.

The encoder receives predictions only. Depending on the observation mode,
it uses shifted impulse maps or measures a batch of single-symbol responses.
The actor need not run the decoder at every decision.
"""
from dataclasses import dataclass
from pathlib import Path

import torch

from action_bank import (apply_moves, probes, propose, quadratic, regions, sensitivity)
from edit_world import columns, observe, to_batch, weighted
from response_policy import ResponseActor, indicators, plan, shortlist
from search import luma
from seq_reinforce import estimated_bits
from target_confidence import SpatialWeights


@dataclass(frozen=True)
class Options:
    direct: int = 32
    saving: int = 8
    steps: int = 16
    chunk: int = 16
    reserve: float = 2.
    refresh: int = 32
    fixed: bool = False
    world: str = "exact"
    noise: float = .25
    max_passes: int = 0
    keep_best: bool = False
    refine: int = 0
    refine_saving: int = 2
    strategy: str = "trajectory"
    spatial: str = "standard"

    def __post_init__(self):
        if self.spatial!='standard' and (self.world=='exact' or self.refine or
                                         self.spatial not in ('inner','posterior','blend')):
            raise ValueError('Spatial calibration needs a template-only policy')
        if self.refine and (self.world=="exact" or self.refresh<self.steps or
                            not 1<=self.refine<=self.direct or not 0<=self.refine_saving<=self.saving):
            raise ValueError("Shortlisting requires a single template pass and valid column counts")
        if not 0 <= self.max_passes <= 32 or self.reserve<0:
            raise ValueError('Invalid pass budget or bit reserve')
        if self.world not in ("exact","gradient","conv") or self.noise<0:
            raise ValueError("Invalid world model")
        max_target,max_saving = (64,16) if self.world=='exact' else (256,32)
        if not 1 <= self.direct <= max_target or not 0 <= self.saving <= max_saving:
            raise ValueError('Invalid numbers of target and rate-saving actions')
        if not 0 <= self.steps <= 32 or not 1 <= self.refresh <= 32 or self.chunk < 1:
            raise ValueError('Invalid step budget, refresh period or chunk size')


def load_actor(path, device):
    if path is None:
        return None
    state = torch.load(Path(path), map_location=device, weights_only=True)
    actor = ResponseActor().to(device)
    actor.load_state_dict(state)
    return actor.eval().requires_grad_(False)


@torch.no_grad()
def probe_state(net, s, h, used, config, selector=None):
    err, grad = sensitivity(net,s,h)
    candidates = propose(net,s,grad,64,16,used)
    if selector is None:
        order = torch.arange(config.direct, device=s.q.device)
    else:
        order = selector(s,err,candidates,config.direct)
    saving = torch.arange(64,64+config.saving,device=s.q.device)
    take = torch.cat((order,saving))
    actions = {k:v.index_select(0,take) for k,v in candidates.items()}
    effects, rate = probes(net,s,h,actions,err,config.chunk)
    masks = regions(s)
    result = quadratic(err,effects,masks)
    result.update(actions, rate=rate, area=masks.sum((0,2,3)),base_rate=estimated_bits(net,s))
    return to_batch(result)


def select_prefix(trace, base_error, config):
    """Return the last visited improving prefix with the requested bit reserve.

    If none meet the estimated reserve, let the real byte check decide the
    last improving prefix. No additional prefix is encoded after a failed trial.
    """
    error = torch.stack([d.error[0,0] for d in trace])
    spent = torch.stack([d.spent[0,0] for d in trace])
    good = (weighted(error)<weighted(base_error)) & (error[:,3]<=base_error[3]*1.01)
    ix = torch.arange(1,len(trace)+1,device=spent.device)
    safe = good & (spent <= -config.reserve)
    best = torch.where(safe,ix,0).max()
    fallback = torch.where(good,ix,0).max()
    return int(torch.where(best>0,best,fallback))


def choose_checkpoint(checkpoints, base_error, reserve):
    """Choose among states that were already reconstructed along this trajectory.

    Each entry is (q, region SSE, estimated bit delta, edit count). Prefer a
    state that clears the reserve. Only one chosen packet is actually coded.
    """
    energy = torch.stack([item[1] for item in checkpoints])
    spent = torch.stack([item[2].reshape(()) for item in checkpoints])
    score = weighted(energy)
    valid = (energy[:,3]<=base_error[3]*1.01) & (score<weighted(base_error))
    safe = valid & (spent <= -reserve)
    allowed = torch.where(safe.any(),safe,valid)
    if not allowed.any():
        return checkpoints[-1]
    best = int(score.masked_fill(~allowed,torch.inf).argmin())
    return checkpoints[best]


@torch.no_grad()
def encode_policy(model, coder, s, z, h, baseline, actor, config, *,
                  selector=None, initial_probes=None, templates=None, path_log=None):
    """Return (final FLX1, transmitted q, trace). Each changed symbol moves by one."""
    net = model.net
    original = s
    used = torch.zeros_like(s.q,dtype=torch.bool)
    consumed = 0
    checkpoints = []
    spatial = None if config.spatial=='standard' else SpatialWeights(config.spatial)
    stats = dict(passes=0,probes=0,planned=0,attempted=0,reason='stop',rate_estimate=0.,
                 trial_bytes=0,stopped=False,guard_delta=0.,path_edits=0,selected_earlier=False,
                 reconstructions=0,image_backward=0,rate_backward=0,preliminary_scores=0)
    unchanged = (baseline,original.q,stats)
    if (templates is None)!=(config.world=="exact"):
        raise ValueError("Specify an impulse dictionary only for an approximate world")
    if not config.steps or not s.core.any():
        return unchanged
    while consumed < config.steps:
        if templates is not None:
            if initial_probes is not None or selector is not None:
                raise ValueError('Approximate worlds cannot use exact probes or a probe selector')
            from template_world import template_state
            ix = torch.arange(config.direct+config.saving,device=s.q.device)
            if config.refine:
                initial,error = template_state(net,s,h,used,config,templates,with_error=True)
                picked,n = shortlist(observe(initial,ix),actor,config.steps,config.direct,
                                     config.refine,config.refine_saving,strategy=config.strategy)
                actions = {k:initial[k][0,picked[0]] for k in ('valid','delta','feature','ids')}
                effects,rate = probes(net,s,h,actions,error,config.chunk)
                table = to_batch(dict(**quadratic(error,effects,regions(s)),**actions,rate=rate))
                table.update(area=initial['area'],base_rate=initial['base_rate'])
                ix = torch.arange(picked.size(1),device=s.q.device)
                stats['preliminary_scores'] = n
                stats['probes'] = len(ix)
            else:
                table = template_state(net,s,h,used,config,templates,spatial=spatial)
        elif consumed == 0 and initial_probes is not None:
            if selector is not None:
                raise ValueError('Cannot mix precomputed probes and an external selector')
            table = initial_probes
            ix = columns(table, config.direct, config.saving)
        else:
            table = probe_state(net,s,h,used,config,selector)
            ix = torch.arange(config.direct+config.saving,device=s.q.device)
        obs = observe(table,ix)
        if not consumed:
            base_error = obs.distortion.initial[0]
            base_rate = obs.base_rate
        elif config.keep_best:
            checkpoints.append((s.q,obs.distortion.initial[0],obs.base_rate-base_rate,consumed))
        stats['passes'] += 1
        stats['reconstructions'] += 1
        stats['image_backward'] += int(config.world!='conv')
        stats['rate_backward'] += int(config.world=='gradient')
        stats['probes'] += len(ix) if templates is None else 0
        period = min(config.steps-consumed, config.refresh)
        trace = plan(obs,actor,period,start_bits=obs.base_rate-base_rate,
                     fixed_steps=config.fixed)
        paths = indicators(trace,len(ix))[:,0,0]
        proposed = int(paths[-1].sum())
        stats['planned'] += proposed
        stats['stopped'] = proposed<period
        if proposed==0:
            break
        # With a finite refresh budget, a STOP after some edits ends the local
        # plan. Recompute the observations before stopping the full trajectory.
        # A STOP from the first action of a fresh state always ends the trajectory.
        last = (consumed+proposed>=config.steps or
                (stats['passes']>=config.max_passes if config.max_passes else stats['stopped']))
        if last and not config.fixed:
            n = select_prefix(trace,base_error,config)
            if not n:
                break
            chosen = paths[n-1]
        else:
            chosen = paths[-1]
        q = apply_moves(s.q,dict(ids=obs.ids,delta=obs.delta),chosen[None])
        if path_log is not None:
            # Optional diagnostic only. No ground truth, alternative frames or
            # action history are needed for normal encoding or transmitted.
            for row in trace[:int(chosen.sum())]:
                j = int(row.choice[0,0])-1
                assert j>=0 and chosen[j]
                path_log.append(dict(segment=stats['passes'],column=j,
                                     position=int(obs.ids[0,j]),delta=int(obs.delta[0,j]),
                                     saving=bool(obs.features[0,j,10]),
                                     predicted_energy=float(weighted(row.error[0,0])),
                                     predicted_bits=float(row.spent[0,0])))
        used |= (q!=s.q)
        consumed += int(chosen.sum())
        if last:
            s = s._replace(q=q)
            break
        mu, sd, _ = net.tca(h,q)
        s = s._replace(q=q,mu=mu,sigma=sd)

    q = s.q
    if not consumed:
        return unchanged
    assert int(used.sum()) == int((q!=original.q).sum()) == consumed <= config.steps
    assert (q-original.q).abs().max()==1
    stats['path_edits'] = consumed
    # The final guard reuses an observed endpoint if the last plan made no move.
    if not checkpoints or checkpoints[-1][3]!=consumed:
        mu, sd, corr = net.tca(h,q)
        rec = net.g_s(q+.5*corr.tanh()).clamp(0,1)
        err = (luma(rec)-luma(s.image)).square()
        masks = regions(s) if spatial is None else spatial.value
        current = (masks*err[:,None]).sum((0,2,3))
        bits = estimated_bits(net,s._replace(mu=mu,sigma=sd))-base_rate
        checkpoints.append((q,current,bits,consumed))
        stats['reconstructions'] += 1
    chosen = (choose_checkpoint(checkpoints,base_error,config.reserve)
              if config.keep_best else checkpoints[-1])
    q,current,delta_bits,attempted = chosen
    stats['attempted'] = attempted
    stats['selected_earlier'] = attempted<consumed
    stats['rate_estimate'] = float(delta_bits)
    stats['guard_delta'] = float(weighted(current)-weighted(base_error))
    if current[3] > base_error[3]*1.01 or weighted(current) >= weighted(base_error):
        stats['reason'] = 'quality'
        return unchanged
    trial = coder.encode(q,z)
    stats['trial_bytes'] = len(trial)
    if len(trial)>len(baseline):
        stats['reason'] = 'bytes'
        return unchanged
    stats['reason'] = 'accepted'
    return trial, q, stats
