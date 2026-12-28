"""Optional re-proposal between blocks of integer edits, no packet retries."""
import torch

from action_bank import apply_moves
from dynamic_cache import finish
from dynamic_feedback import measure
from dynamic_policy import readout, signals
from edit_world import advance, begin, weighted
from response_codec import choose_checkpoint, select_prefix
from response_policy import Trace, indicators, plan, static_features, valid_moves


def one_block(obs,actor,mode,period,offset):
    if mode!='dynamic':
        history = plan(obs,actor,period,start_bits=offset)
        return history,len(history) if actor is not None else 0
    if hasattr(actor,'block'):
        return actor.block(obs,period,offset),1
    state = begin(obs)
    state = state._replace(spent=state.spent+offset)
    x = torch.cat((static_features(obs),signals(obs,state,period)[:,0]),-1)
    form = actor(x,valid_moves(obs,state,period)[:,0])
    history = []
    for remaining in range(period,0,-1):
        mask = valid_moves(obs,state,remaining)
        logits = readout(form,signals(obs,state,remaining),mask)
        choice = logits.argmax(-1)
        state = advance(obs,state,choice)
        history.append(Trace(choice,state.error,state.spent))
        if not state.alive.any():
            break
    return history,1


@torch.no_grad()
def rounds(net,coder,scene,actor,opts,templates,obs,stats,log,make_table):
    initial = scene
    s = scene.state
    unchanged = (scene.packet,s.q,stats)
    used = torch.zeros_like(s.q,dtype=torch.bool)
    count = 0
    points = []
    base = obs.distortion.initial[0]
    rate0 = obs.base_rate
    n = min(opts.steps,opts.rounds)
    # Split the global budget exactly, including for a user-specified odd number of steps.
    for segment in range(n):
        period = opts.steps//n+int(segment<opts.steps%n)
        if segment:
            obs = make_table(net,scene,opts,templates,used=used)
            points.append((s.q,obs.distortion.initial[0],obs.base_rate-rate0,count))
        history,calls = one_block(obs,actor,opts.mode,period,obs.base_rate-rate0)
        paths = indicators(history,obs.valid.shape[-1])[:,0,0]
        proposed = int(paths[-1].sum())
        stats['decisions'] += len(history)
        stats['actor_calls'] += calls
        stats['passes'] += 1
        stats['calibrator_calls'] += 1
        stats['image_backward'] += int(opts.derivative!='none')
        stats['rate_backward'] += int(opts.derivative=='both')
        stats['reconstructions'] += 1
        stats['planned'] += proposed
        stats['stopped'] = proposed<period
        if proposed==0:
            break
        # A local STOP is followed by a refresh only after a nonempty segment.
        length = select_prefix(history,base,opts) if segment==n-1 else proposed
        if not length:
            break
        chosen = paths[length-1]
        q = apply_moves(s.q,dict(ids=obs.ids,delta=obs.delta),chosen[None])
        if log is not None:
            for t,item in enumerate(history[:int(chosen.sum())]):
                k = int(item.choice[0,0])-1
                assert k>=0 and chosen[k]
                log.append(dict(step=count+t+1,segment=segment+1,position=int(obs.ids[0,k]),
                                column=k,delta=int(obs.delta[0,k]),predicted_bits=float(item.spent[0,0]),
                                saving=bool(obs.features[0,k,10]),predicted_sse=float(weighted(item.error[0,0]))))
        changed = q.ne(s.q)
        assert not (changed&used).any()
        used |= changed
        count += int(chosen.sum())
        stats['predicted_bits'] = float(history[length-1].spent[0,0])
        if segment+1==n:
            s = s._replace(q=q)
            break
        mu,sd,corr = net.tca(scene.h,q*scene.dy)
        if scene.cache is not None:
            scene.cache.remember(q,mu,sd)
        s = s._replace(q=q,mu=mu/scene.dy,sigma=sd/scene.dy)
        scene = scene._replace(state=s,corr=corr)
    if not count:
        return unchanged
    assert int(used.sum())==count<=stats['planned']<=stats['decisions']<=opts.steps
    assert int((s.q-initial.state.q).abs().sum())==count
    if not points or points[-1][3]!=count:
        # Measure against the original estimated bit count, not the last block.
        current,bits,_ = measure(net,initial,obs._replace(base_rate=rate0),s.q)
        points.append((s.q,current,bits,count))
        stats['reconstructions'] += 1
    q,err,bits,attempted = choose_checkpoint(points,base,opts.reserve)
    assert (q-initial.state.q).abs().max()==1 and int(q.ne(initial.state.q).sum())==attempted
    stats.update(path_edits=count,attempted=attempted,selected_earlier=attempted<stats['planned'],
                 guard_delta=float(weighted(err)-weighted(base)),rate_estimate=float(bits))
    if log is not None:
        for i,row in enumerate(log):
            row['selected'] = i<attempted
    if err[3]>1.01*base[3] or weighted(err)>=weighted(base):
        stats['reason'] = 'quality'
        return unchanged
    packet = finish(initial,coder,q)
    stats['trial_bytes'] = len(packet)
    if len(packet)>len(initial.packet):
        stats['reason'] = 'bytes'
        return unchanged
    stats['reason'] = 'accepted'
    return packet,q,stats
