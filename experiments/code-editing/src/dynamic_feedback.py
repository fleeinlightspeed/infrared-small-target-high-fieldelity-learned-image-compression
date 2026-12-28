"""Optional residual feedback on a fixed action dictionary and fixed score functions."""
from typing import NamedTuple

import torch

from action_bank import apply_moves, regions
from dynamic_policy import initial_input, readout, signals
from edit_world import advance, begin
from response_policy import Trace, valid_moves
from search import luma
from dynamic_geometry import bit_count, local_templates
from template_world import distortion, estimates, fixed


class Dictionary(NamedTuple):
    pixels: torch.Tensor
    masks: torch.Tensor
    response: torch.Tensor
    diagonal: torch.Tensor


def project(support,actions,header,templates,side=16,correction=None):
    maps,std,model = templates
    correction = torch.zeros_like(header) if correction is None else correction
    if side==16:
        e = estimates(support,actions,correction,header,maps,std)
    else:
        e,actions = local_templates(support,actions,header,maps,std,side)
        e = e._replace(rate=e.rate+correction)
    components = (model(support,actions,e) if model is not None else
                  fixed(support,actions,e,context=False))
    table = distortion(support,components)
    diag = table['gram'][:,:3].diagonal(dim1=-2,dim2=-1)
    return table,Dictionary(support.pixel,support.mask,components[0],diag)


def measure(net,scene,obs,q):
    """Render the current latent once. There is never a batch of trial actions."""
    s = scene.state
    y = q*scene.dy
    mu,sd,corr = net.tca(scene.h,y)
    if scene.cache is not None:
        scene.cache.remember(q,mu,sd)
    rec = net.g_s(y+.5*corr.tanh()).clamp(0,1)
    err = luma(rec)-luma(s.image)
    current = (regions(s)*err.square()[:,None]).sum((0,2,3))
    bits = bit_count(net,s._replace(q=q,mu=mu/scene.dy,sigma=sd/scene.dy))-obs.base_rate[0]
    return current,bits,err


def reanchor(obs,dictionary,state,measured):
    """Keep the original Gram matrix, replace its linear term and entropy offset."""
    actual,bits,err = measured
    pixels,masks,response,diagonal = dictionary
    error = err.flatten(1).gather(1,pixels)
    term = 2*((masks*error[:,None]) @ response.transpose(1,2))
    change = torch.cat((term+diagonal,obs.distortion.first[:,3:]),1)
    return state._replace(error=actual.reshape(1,1,4),change=change[:,None],
                          spent=bits.reshape(1,1))


@torch.no_grad()
def feedback_plan(net,scene,obs,dictionary,actor,opts):
    state = begin(obs)
    form = actor(*initial_input(obs,opts.steps))
    trace,cache = [],{}
    for i in range(1,opts.steps+1):
        remaining = opts.steps+1-i
        valid = valid_moves(obs,state,remaining)
        choice = readout(form,signals(obs,state,remaining),valid).argmax(-1)
        state = advance(obs,state,choice)
        alive = bool(state.alive.any())
        if alive and i<opts.steps and i%opts.feedback==0 and len(cache)<opts.max_feedback:
            actions = dict(ids=obs.ids,delta=obs.delta)
            q = apply_moves(scene.state.q,actions,(state.used[:,0] & obs.valid))
            measured = measure(net,scene,obs,q)
            cache[i] = measured[:2]
            state = reanchor(obs,dictionary,state,measured)
        trace.append(Trace(choice,state.error,state.spent))
        if not alive:
            break
    return trace,form,cache
