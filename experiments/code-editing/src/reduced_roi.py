"""ROI-only decisions. Retain real byte checks and the original detector weights."""
from dataclasses import replace
import math

import torch
from action_bank import regions
from edit_world import weighted


def prefix(history,base,opts):
    """Last improving prefix with rate reserve if one exists, no full-image cap."""
    scores=weighted(torch.stack([t.error[0,0] for t in history]))
    bits=torch.stack([t.spent[0,0] for t in history])
    valid=(scores<weighted(base))&torch.isfinite(scores)
    safe=valid&(bits<=-opts.reserve)
    allowed=torch.where(safe.any(),safe,valid)
    indices=torch.arange(1,len(history)+1,device=scores.device)
    return int(torch.where(allowed,indices,0).max())


def checkpoint(points,base,reserve,*,stable=False):
    """Prioritize adequate rate reserve, then the best weighted detector SSE."""
    scores=weighted(torch.stack([p[1] for p in points]))
    spent=torch.stack([p[2].reshape(()) for p in points])
    valid=(scores<weighted(base))&torch.isfinite(scores)
    safe=valid&(spent<=-reserve)
    allowed=torch.where(safe.any(),safe,valid)
    if not allowed.any():
        return points[-1]
    costs=scores.masked_fill(~allowed,torch.inf)
    if stable:
        # Keep the earliest eligible prefix for almost identical predicted
        # scores, consistent with argmin's tie rule for exactly equal costs.
        best=costs.min()
        eps=16*torch.finfo(costs.dtype).eps*best.abs().clamp_min(1.)
        return points[int((costs<=best+eps).to(torch.int64).argmax())]
    return points[int(costs.argmin())]


def stable_checkpoint(points,base,reserve):
    return checkpoint(points,base,reserve,stable=True)


def budget(job):
    stage=job['observation']
    rounds={'S24':1,'R2':2,'R4':4}[job['policy']]
    return {'measured':rounds+1,'initial':1+len(job.get('refresh',[])),
            'endpoints':2+len(job.get('refresh',[])),'zero':0,'adaptive':1,'delayed':1}[stage]


def difficulty(estimate,scene,power):
    if not 0<=power<=2:
        raise ValueError('Invalid area exponent')
    core=int(scene.state.core.count_nonzero())
    score=float(weighted((regions(scene.state)*estimate[:,None].square()).sum((0,2,3))))
    score/=max(core,1)**power
    if not math.isfinite(score):
        raise ValueError('Invalid predicted energy')
    return score


def branch(estimate,scene,power,cut):
    if not math.isfinite(cut) or cut<=0:
        raise ValueError('Invalid deployment threshold')
    score=difficulty(estimate,scene,power)
    return ('initial' if score>=cut else 'zero'),score


@torch.no_grad()
def encode_roi(net,coder,scene,actor,opts,templates,*,job,predictor=None,refiner=None):
    """No test labels, no 1% constraint. Use the same frozen decision policy."""
    from reduced_dynamic import correct_reduced
    from reduced_prune import correct_pruned
    if job.get('mode')!='roi' or 'skip_below' in job or 'minimum' in job:
        raise ValueError('ROI-only jobs cannot use a global error threshold')
    stage=job['observation']
    if job.get('stable_ties') and stage not in ('zero','adaptive'):
        raise ValueError('Only predicted branches can use the roundoff tie rule')
    refresh=job.get('refresh',[])
    periods=job.get('periods')
    if periods is not None:
        if not (1<=len(periods)<=4 and sum(periods)<=opts.steps and
                all(type(x) is int and 1<=x<=32 for x in periods)):
            raise ValueError('Invalid ROI block lengths')
        opts=replace(opts,rounds=len(periods),steps=sum(periods))
    route={}
    if stage=='measured':
        if refresh or predictor or refiner or periods:
            raise ValueError('Use the original full schedule for a measured reference')
        packet,q,stats=correct_pruned(net,coder,scene,actor,opts,templates,roi_only=True)
    else:
        if stage=='adaptive':
            if predictor is None or refresh or periods is not None:
                raise ValueError('Expected an estimator and no scheduled refresh')
            proxy=predictor(scene,templates[0])
            stage,score=branch(proxy,scene,job['area_power'],job['threshold'])
            route=dict(branch=stage,difficulty=score)
            if stage=='initial':
                predictor=None
                if not job.get('measured_refiner',False):
                    refiner=None
            else:
                predictor=lambda scene,maps:proxy
        elif stage=='zero':
            if predictor is None:
                raise ValueError('Expected a trained initial error estimator')
            proxy=predictor(scene,templates[0])
            route=dict(difficulty=difficulty(proxy,scene,.5))
            predictor=lambda scene,maps:proxy
        if stage not in ('initial','zero','endpoints','delayed'):
            raise ValueError('Unknown ROI observation option')
        packet,q,stats=correct_reduced(net,coder,scene,actor,opts,templates,mode=stage,
                                      refresh=refresh,predictor=predictor,refiner=refiner,
                                      roi_only=True,periods=periods,
                                      stable_ties=stage=='zero' and job.get('stable_ties',False))
    if stage=='delayed':
        # Even a measured checkpoint is compared to an estimated baseline.
        stats['observed_checkpoint']=stats['measured_guard']
        stats['measured_guard']=False
    if not 0<=stats['reconstructions']<=budget(job):
        raise RuntimeError('Unexpected synthesis count')
    stats.update(criterion='roi',observation=stage,**route)
    return packet,q,stats
