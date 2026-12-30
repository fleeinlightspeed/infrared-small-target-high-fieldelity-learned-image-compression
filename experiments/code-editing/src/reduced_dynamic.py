"""Experimental FTIC-L S24/R2/R4 inference. Original release stays hash-verifiable."""
import torch
import torch.nn.functional as F

from action_bank import apply_moves, propose, regions
from dynamic_cache import finish
from dynamic_geometry import bit_count, block_header, local_templates
from dynamic_rounds import one_block
from dynamic_spatial import image_features, patches
from edit_world import observe, weighted
from impulse import OFFSET, STRIDE, pack_support, pad_support
from response_codec import choose_checkpoint, select_prefix
from response_policy import indicators
from search import luma
from template_world import convolutional_gradient, distortion


def quantization_error(state, maps):
    """Linear proxy only. Omits the codec's unquantized reconstruction bias."""
    return F.conv_transpose2d(state.q-state.y, maps[:, None],
                              stride=STRIDE, padding=OFFSET)[:, 0]


def proposal(net, state, masks, err, full, used, templates, opts):
    maps, std, world = templates
    grad = convolutional_gradient(err, masks, maps)
    act = propose(net, state, grad, opts.direct, opts.saving, used)
    header = block_header(state.q, act['ids'], act['delta'])
    actions = {k: v[None] for k, v in act.items()}
    support = pad_support([pack_support(err, masks)])
    e, embedded = local_templates(support, actions, header[None], maps, std, 16)
    features = image_features((luma(state.image)+err).clamp(0, 255), support)
    parts = world(support, embedded, e, features, patches(support, actions, e, maps, 16))
    table = distortion(support, parts)
    initial = (masks*err[:, None].square()).sum((2, 3))
    if full is not None:
        # Sparse response updates cover only the ROI. Carry the full-image head separately.
        initial[:, 3] = full
    table.update(actions, initial=initial, area=masks.sum((2, 3)),
                 base_rate=bit_count(net, state)[:, None])
    ix = torch.arange(len(act['ids']), device=err.device)
    return observe(table, ix), support.pixel, parts[0]


@torch.no_grad()
def correct_reduced(net, coder, scene, actor, opts, templates, *, mode, log=None,
                    refresh=(), predictor=None, refiner=None, skip_below=None,
                    roi_only=False, periods=None, stable_ties=False):
    """Refresh after the specified 1-based rounds. The final check is optional.

    With no intermediate refresh, 'initial' and 'endpoints' make at most one
    and two syntheses respectively. 'zero' uses only an error proxy.
    In 'delayed', the only real observation comes after predicted edits.
    """
    prefix_rule, checkpoint_rule = select_prefix, choose_checkpoint
    if roi_only:
        if skip_below is not None:
            raise ValueError('Cannot apply full-error gating in ROI-only mode')
        from reduced_roi import prefix as prefix_rule, checkpoint as checkpoint_rule
    if stable_ties:
        if not roi_only or mode!='zero':
            raise ValueError('The roundoff tie rule is for predicted zero-call checkpoints only')
        from reduced_roi import stable_checkpoint as checkpoint_rule
    if periods is not None and (len(periods)!=opts.rounds or sum(periods)!=opts.steps
                                or any(type(n) is not int or n<1 for n in periods)):
        raise ValueError('Invalid explicit action periods')
    if mode not in ('endpoints', 'initial', 'zero','delayed'):
        raise ValueError('Unknown observation mode')
    delayed=mode=='delayed'
    if delayed and (not roi_only or len(refresh)!=1 or refiner is None or predictor is None):
        raise ValueError('Delayed measurement requires both estimators, ROI mode and one refresh')
    if refiner is not None and mode=='zero' and predictor is None:
        raise ValueError('A zero-call joint model requires an initial error predictor')
    if skip_below is not None and (mode!='endpoints' or refiner is None or
                                   not 0 <= skip_below <= .01):
        raise ValueError('Selective checks require an estimator and a margin in [0, .01]')
    if (tuple(sorted(set(refresh))) != tuple(refresh) or
            any(type(i) is not int or not 1 <= i < min(opts.rounds, opts.steps) for i in refresh)
            or (mode == 'zero' and refresh) or (mode not in ('zero','delayed') and predictor is not None)):
        raise ValueError('Invalid refresh schedule or initial error predictor')
    if (scene.dy != 1 or scene.state.q.shape[-2:] != (16, 16) or
            not opts.spatial or opts.mode != 'dynamic' or opts.selection != 'last' or
            opts.proposal != 'raw' or opts.dictionary != 'shared' or opts.extension != 'none'
            or (opts.direct, opts.saving) != (128, 16)):
        raise ValueError('Expected default FTIC-L 256 spatial dynamic policy with 128+16 proposals')
    s = scene.state
    stats = dict(mode=mode, reconstructions=0, passes=0, decisions=0, planned=0,
                 attempted=0, trial_bytes=0, reason='stop', measured_guard=False)
    unchanged = scene.packet, s.q, stats
    if not opts.steps or not s.core.any():
        return unchanged
    x = luma(s.image)
    if mode in ('zero','delayed'):
        err = (quantization_error(s, templates[0]) if predictor is None
               else predictor(scene, templates[0]))
        if err.shape != x.shape:
            raise ValueError('Expected a luminance error in image coordinates')
    else:
        err = luma(net.g_s(s.q+.5*scene.corr.tanh()).clamp(0, 1))-x
        stats['reconstructions'] += 1
    masks = regions(s)
    anchor = s.q, scene.corr, err
    used = torch.zeros_like(s.q, dtype=torch.bool)
    points = []
    measured = []
    estimates = {}
    full = None
    n = min(opts.steps, opts.rounds)
    for i in range(n):
        obs, pixels, response = proposal(net, s, masks, err, full, used, templates, opts)
        if i == 0:
            base, rate0 = obs.distortion.initial[0], obs.base_rate
        budget = (opts.steps//n + int(i < opts.steps%n)) if periods is None else periods[i]
        trace, _ = one_block(obs, actor, 'dynamic', budget, obs.base_rate-rate0)
        paths = indicators(trace, obs.valid.size(1))[:, 0, 0]
        planned = int(paths[-1].sum())
        stats['passes'] += 1
        stats['decisions'] += len(trace)
        stats['planned'] += planned
        if not planned:
            break
        length = prefix_rule(trace, base, opts) if i == n-1 else planned
        if not length:
            break
        chosen = paths[length-1]
        q = apply_moves(s.q, dict(ids=obs.ids, delta=obs.delta), chosen[None])
        changed = q.ne(s.q)
        # The last safe prefix may include a terminal STOP, which edits no index.
        assert not (used & changed).any() and int(changed.sum()) == int(chosen.sum())
        assert 0 < int(chosen.sum()) <= length
        used |= changed
        mu, sd, corr = net.tca(scene.h, q)
        if scene.cache is not None:
            scene.cache.remember(q, mu, sd)
        s = s._replace(q=q, mu=mu, sigma=sd)
        predicted = trace[length-1].error[0, 0].clamp_min(0)
        bits = bit_count(net, s)-rate0[0]
        count = int(used.sum())
        if i+1 in refresh:
            err = luma(net.g_s(q+.5*corr.tanh()).clamp(0, 1))-x
            if delayed:
                # The only measurement is post-edit. Transfer its innovation to
                # the L estimate using the predicted change in luma since q0.
                before=anchor[2]
                expected,_=refiner(anchor,scene,x,q,corr,templates)
                updated=(x+err-(expected-before)).clamp(0,255)-x
                base=(masks*updated[:,None].square()).sum((0,2,3))
                stats.update(rebased_after=count,rebased_energy=float(weighted(base)),
                             joint_calls=stats.get('joint_calls',0)+1)
            anchor = q, corr, err
            stats['reconstructions'] += 1
            energy = (masks*err[:, None].square()).sum((0, 2, 3))
            measured.append((q, energy, bits, count))
            # Older unmeasured estimates were anchored to a different error.
            # Keep measured checkpoints and restart the prediction horizon here.
            points = measured.copy()
            full = None
        elif refiner is not None:
            # Always propagate from the last measurement, or the initial proxy
            # in a zero-call trajectory. Never chain predicted changes.
            err, var = refiner(anchor, scene, x, q, corr, templates)
            if err.shape != x.shape or var.shape != x.shape:
                raise ValueError('Expected per-pixel change and uncertainty')
            predicted = (masks*(err.square()+var)[:,None]).sum((0,2,3))
            full = predicted[3]
            points.append((q, predicted, bits, count))
            estimates[id(q)] = var.sum()
            stats['joint_calls'] = stats.get('joint_calls',0)+1
        else:
            points.append((q, predicted, bits, count))
        if log is not None:
            log.append(dict(round=i+1, edits=count, bits=float(bits),
                            predicted_sse=float(weighted(predicted))))
        if i+1 < n and i+1 not in refresh and refiner is None:
            delta = chosen.to(response) @ response[0]
            err = err.flatten(1).scatter_add(1, pixels, delta[None]).reshape_as(x)
            err = (x+err).clamp(0, 255)-x
            full = predicted[3]
    if not points:
        return unchanged
    q, pred, bits, count = checkpoint_rule(points, base, opts.reserve)
    stats.update(attempted=count, rate_estimate=float(bits),
                 predicted_delta=float(weighted(pred)-weighted(base)))
    if not torch.isfinite(pred).all() or (not roi_only and pred[3] > 1.01*base[3]) or weighted(pred) >= weighted(base):
        stats['reason'] = 'predicted_quality'
        return unchanged
    stats['measured_guard'] = any(q is p[0] for p in measured)
    check = mode == 'endpoints' and not stats['measured_guard']
    packet = None
    if refiner is not None and not stats['measured_guard']:
        scale = base[3].clamp_min(1.e-8)
        predicted_change = float((pred[3]-base[3])/scale)
        uncertainty = float(estimates[id(q)]/scale)
        stats.update(estimated_change=predicted_change, estimated_variance=uncertainty)
        if skip_below is not None and predicted_change+uncertainty < skip_below:
            check = False
        if check and not measured:
            # If the only alternative is L, a long packet can be rejected first.
            packet = finish(scene, coder, q)
            stats['trial_bytes'] = len(packet)
            if len(packet)>len(scene.packet):
                stats['reason'] = 'bytes'
                return unchanged
    if check:
        if q is not s.q:
            _, _, corr = net.tca(scene.h, q)
        actual = luma(net.g_s(q+.5*corr.tanh()).clamp(0, 1))-x
        energy = (masks*actual[:, None].square()).sum((0, 2, 3))
        stats['reconstructions'] += 1
        if refiner is not None:
            stats['observed_change'] = float((energy[3]-base[3])/scale)
        if measured:
            # If the terminal proposal is worse, a measured state is still usable
            # without another synthesis or another packet attempt.
            q, energy, bits, count = checkpoint_rule(measured+[(q, energy, bits, count)], base, opts.reserve)
            stats.update(attempted=count, rate_estimate=float(bits))
        stats.update(measured_guard=True, guard_delta=float(weighted(energy)-weighted(base)))
        if not torch.isfinite(energy).all() or (not roi_only and energy[3] > 1.01*base[3]) or weighted(energy) >= weighted(base):
            stats['reason'] = 'quality'
            return unchanged
    if packet is None:
        packet = finish(scene, coder, q)
    stats['trial_bytes'] = len(packet)
    if len(packet) > len(scene.packet):
        stats['reason'] = 'bytes'
        return unchanged
    stats['reason'] = 'accepted'
    return packet, q, stats
