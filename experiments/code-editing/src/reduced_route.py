"""Choose a real S24, R2 or R4 budget using predictions available before synthesis."""
from dataclasses import replace
import math

import torch

from action_bank import regions
from edit_world import weighted
from reduced_prune import correct_pruned


def difficulty(scene,maps,predictor):
    estimate = predictor(scene,maps)
    return float(weighted((regions(scene.state)*estimate[:,None].square()).sum((0,2,3))))


def route(score,thresholds,branches):
    if (not math.isfinite(score) or score<0 or not branches or len(branches)!=1+len(thresholds)
            or any(k not in ('L','S24','R2','R4') for k in branches)
            or any(t<0 or not math.isfinite(t) for t in thresholds)
            or list(thresholds)!=sorted(set(thresholds))):
        raise ValueError('Invalid score or budget table')
    return branches[sum(score>=t for t in thresholds)]


@torch.no_grad()
def correct_routed(net,coder,scene,actor,opts,templates,*,job,predictor):
    if opts.rounds!=4 or opts.steps!=32 or predictor is None:
        raise ValueError('Expected the R4 policy with a pre-synthesis score model')
    score = difficulty(scene,templates[0],predictor)
    if 'area_power' in job:
        power = job['area_power']
        if type(power) not in (int,float) or not 0<=power<=2:
            raise ValueError('Invalid power for detector area')
        area = int(scene.state.core.count_nonzero())
        score /= max(1,area)**power
    selected = route(score,job['thresholds'],job['branches'])
    if selected=='L':
        packet,q = scene.packet,scene.state.q
        stats = dict(reconstructions=0,passes=0,planned=0,decisions=0,attempted=0,
                     trial_bytes=0,reason='bypass',measured_guard=False)
    else:
        rounds,steps = {'S24':(1,24),'R2':(2,32),'R4':(4,32)}[selected]
        config = replace(opts,steps=steps,rounds=rounds)
        packet,q,stats = correct_pruned(net,coder,scene,actor,config,templates)
    stats.update(mode='route',route=selected,difficulty=score)
    return packet,q,stats
