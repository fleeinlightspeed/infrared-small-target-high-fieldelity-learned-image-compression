"""Exact terminal shortcuts for the published default S24, R2 and R4 policies."""
from dataclasses import replace
import math

import torch

from action_bank import apply_moves, regions
from dynamic_cache import finish
from dynamic_codec import make_plan, make_table, select
from dynamic_geometry import bit_count
from dynamic_rounds import one_block
from edit_world import weighted
from response_codec import choose_checkpoint, select_prefix
from response_policy import indicators
from search import luma


def shortcut(points, base, reserve, bits):
    """Return a sufficient reason to skip a terminal measurement or check size first."""
    if not points:
        return 'size_first'
    energy = torch.stack([p[1] for p in points])
    spent = torch.stack([p[2].reshape(()) for p in points])
    valid = (energy[:,3] <= 1.01*base[3]) & (weighted(energy)<weighted(base))
    safe = valid & (spent <= -reserve)
    if not valid.any():
        return 'size_first'
    if safe.any() and bits > -reserve:
        return 'reserve'
    return 'measure'


def allocate(job,energy,area):
    """Choose only from precommitted schedules using an existing initial measurement."""
    cuts = job['thresholds']
    programs = job['programs']
    power = job['area_power']
    if (not 0<=power<=2 or not programs or len(programs)!=1+len(cuts)
            or any(not math.isfinite(t) or t<=0 for t in cuts)
            or cuts!=sorted(set(cuts)) or not math.isfinite(energy) or energy<0):
        raise ValueError('Invalid schedule or measurement')
    for periods in programs:
        if not (1<=len(periods)<=4 and all(type(v) is int and 1<=v<=32 for v in periods)
                and 1<=sum(periods)<=32):
            raise ValueError('Invalid block lengths')
    key = energy/max(int(area),1)**power
    return programs[sum(key>=t for t in cuts)],key


@torch.no_grad()
def correct_pruned(net,coder,scene,actor,opts,templates,*,job=None,refiner=None,minimum=None,roi_only=False):
    """Preserve each schedule's decision, trying at most one alternate FLX1 file.

    With job=None and refiner=None this is the published schedule. An optional table
    can use the already measured initial error to select a new block schedule.
    With a refiner, only the final measurement can be bypassed statistically.
    A minimum of None records margins for calibration but never skips this check.

    A sole possible winner that is too long cannot be sent. A new point
    outside the bit reserve cannot win if a measured valid point clears it.
    Neither case needs a synthesis of the new point. The stop and checkpoint
    rules, including the bit reserve tie, are those of the released encoder.
    """
    if (scene.dy!=1 or opts.mode!='dynamic' or not opts.spatial or opts.extension!='none'
            or opts.feedback or opts.selection!='last' or opts.proposal!='raw'
            or opts.dictionary!='shared' or opts.derivative!='none'):
        raise ValueError('Only default spatial dynamic policies are supported')
    if (refiner is not None and job is not None) or (minimum is not None and refiner is None):
        raise ValueError('Incompatible schedule and terminal margin')
    if roi_only:
        if job is not None or refiner is not None:
            raise ValueError('ROI reference has no schedule or margin shortcut')
        from reduced_roi import prefix as roi_prefix, checkpoint as roi_checkpoint
    s = scene.state
    stats = dict(mode='margin' if refiner is not None else 'prune',reconstructions=0,passes=0,decisions=0,planned=0,attempted=0,
                 trial_bytes=0,reason='stop',shortcut='none',measured_guard=False)
    unchanged = scene.packet,s.q,stats
    if not opts.steps or not s.core.any():
        return unchanged
    current = scene
    used = torch.zeros_like(s.q,dtype=torch.bool)
    points = []
    packet = None
    count = 0
    first = None
    if job is None:
        n = min(opts.steps,opts.rounds)
        periods = [opts.steps//n+int(i<opts.steps%n) for i in range(n)]
    else:
        if (opts.rounds,opts.steps)!=(4,32) or job.get('mode')!='blocks':
            raise ValueError('Use R4 parameters for variable block lengths')
        first = make_table(net,current,opts,templates)
        energy = float(weighted(first.distortion.initial[0]))
        area = int(first.area[0,0])
        periods,key = allocate(job,energy,area)
        n = len(periods)
        opts = replace(opts,rounds=n,steps=sum(periods))
        stats.update(mode='blocks',schedule=periods,difficulty=key,energy=energy,core_area=area)
    unmeasured = None
    for i,budget in enumerate(periods):
        terminal = refiner is not None and i+1==n
        if terminal:
            # Reuse the last genuine observation without recomputing g_s.
            captured = []
            handle = net.g_s.register_forward_hook(lambda module,args,out:captured.append(out))
            try:
                obs = make_table(net,current,opts,templates,used=used if i else None)
            finally:
                handle.remove()
            assert len(captured)==1
            source = luma(s.image)
            anchor = s.q,current.corr,luma(captured[0].clamp(0,1))-source
        else:
            obs = first if i==0 and first is not None else make_table(
                net,current,opts,templates,used=used if i else None)
        stats['passes'] += 1
        stats['reconstructions'] += 1
        if i==0:
            base,rate0 = obs.distortion.initial[0],obs.base_rate
        else:
            points.append((s.q,obs.distortion.initial[0],obs.base_rate-rate0,count))
        if opts.rounds==1:
            history,form,_ = make_plan(obs,actor,opts)
        else:
            history,_ = one_block(obs,actor,'dynamic',budget,obs.base_rate-rate0)
        paths = indicators(history,obs.valid.size(1))[:,0,0]
        proposed = int(paths[-1].sum())
        stats['planned'] += proposed
        stats['decisions'] += len(history)
        if not proposed:
            break
        if roi_only:
            length = roi_prefix(history,base,opts) if i+1==n else proposed
        elif opts.rounds==1:
            length,_ = select(history,paths,form,base,opts)
        else:
            length = select_prefix(history,base,opts) if i+1==n else proposed
        if not length:
            break
        chosen = paths[length-1]
        q = apply_moves(s.q,dict(ids=obs.ids,delta=obs.delta),chosen[None])
        changed = q.ne(s.q)
        assert not (changed & used).any()
        used |= changed
        count += int(chosen.sum())
        assert int(used.sum())==count
        mu,sd,corr = net.tca(scene.h,q)
        if scene.cache is not None:
            scene.cache.remember(q,mu,sd)
        s = s._replace(q=q,mu=mu,sigma=sd)
        current = current._replace(state=s,corr=corr)
        if i+1<n:
            continue
        bits = bit_count(net,s)-rate0[0]
        decision = 'measure' if roi_only else shortcut(points,base,opts.reserve,bits)
        if decision=='reserve':
            stats['shortcut'] = 'reserve'
            break
        if decision=='size_first':
            packet = finish(scene,coder,q)
            stats.update(attempted=count,trial_bytes=len(packet))
            if len(packet)>len(scene.packet):
                stats.update(reason='bytes',shortcut='bytes')
                return unchanged
        if terminal:
            from reduced_margin import decide,goal,margins
            target = goal(points,base,opts.reserve,bits)
            estimate,var = refiner(anchor,scene,source,q,corr,templates)
            pred,mr,mf = margins(estimate,var,regions(s),target,base)
            stats.update(roi_margin=mr,full_margin=mf,terminal_threshold=float(target),
                         terminal_predicted=float(weighted(pred)),terminal_ratio=float(pred[3]/base[3]))
            if decide(mr,mf,minimum):
                unmeasured = q
                stats['shortcut'] = 'margin'
                points.append((q,pred,bits,count))
                break
        err = luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))-luma(s.image)
        stats['reconstructions'] += 1
        energy = (regions(s)*err.square()[:,None]).sum((0,2,3))
        if terminal:
            stats.update(terminal_actual=float(weighted(energy)),terminal_actual_ratio=float(energy[3]/base[3]),
                         terminal_would_win=bool((weighted(energy)<target)&(energy[3]<=1.01*base[3])))
        points.append((q,energy,bits,count))
    if not points:
        return unchanged
    rule = roi_checkpoint if roi_only else choose_checkpoint
    final,energy,spent,attempted = rule(points,base,opts.reserve)
    if unmeasured is not None:
        assert final is unmeasured
    stats.update(attempted=attempted,rate_estimate=float(spent),measured_guard=final is not unmeasured)
    if ((not roi_only and energy[3]>1.01*base[3]) or weighted(energy)>=weighted(base)
            or not torch.isfinite(energy).all()):
        stats['reason'] = 'quality'
        return unchanged
    if packet is not None:
        assert final is s.q
    else:
        packet = finish(scene,coder,final)
        stats['trial_bytes'] = len(packet)
    if len(packet)>len(scene.packet):
        stats['reason'] = 'bytes'
        return unchanged
    stats['reason'] = 'accepted'
    return packet,final,stats
