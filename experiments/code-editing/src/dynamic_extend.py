"""Single-actor candidate extension using a projected source residual.

The projection never renders or codes a trial. It only proposes more positions.
The primary and extra candidates share a single calibration and actor call.
"""
import torch
from torch.nn import functional as F

from action_bank import propose
from dynamic_geometry import local_templates, propose_blocks
from dynamic_policy import initial_input, readout, signals
from edit_world import advance, begin
from impulse import pack_support, pad_support, translate
from response_policy import Trace, valid_moves
from template_world import convolutional_gradient


def projection(error,masks,actions,maps,n,regularization):
    """Project away directions already represented by the initial direct actions."""
    support = pad_support([pack_support(error,masks)])
    side = error.size(-1)//16
    if side==16:
        a = translate(maps,support,actions['ids'][:n][None],actions['delta'][:n][None])[0]
    else:
        raw = {k:v[:n][None] for k,v in actions.items()}
        # Only the signed template field is needed for this projection.
        e,_ = local_templates(support,raw,torch.zeros_like(raw['delta']),maps,maps,side)
        a = e.template[0]
    w = (support.mask[0]*a.new_tensor([.8,.18,.02])[:,None]).sum(0)
    aw = a*w[None]
    gram = aw@a.T
    prior = .5+regularization*gram.diagonal()
    # Positive diagonal handles repeated and zero-response directions.
    chol = torch.linalg.cholesky(gram+torch.diag(prior))
    coeff = torch.cholesky_solve(aw@support.error[0,:,None],chol)
    adjusted = error.clone(memory_format=torch.contiguous_format)
    adjusted.view(-1)[support.pixel[0]] -= (a.T@coeff).flatten()
    return adjusted


def extend(net,s,grad,masks,error,actions,maps,opts,used=None):
    if s.q.shape[-1] not in (16,32) or len(s.q)!=1:
        raise ValueError('Use one 256 or 512 input')
    excluded = (torch.zeros_like(s.q,dtype=torch.bool) if used is None else used.clone())
    excluded.flatten()[actions['ids'][actions['valid']]] = True
    if opts.extension=='project':
        residual = projection(error,masks,actions,maps,opts.direct,opts.ridge)
        second = convolutional_gradient(residual,masks,maps)
    elif opts.extension=='detail':
        weight = (masks[:,:3]*error.new_tensor([.8,.18,.02])[None,:,None,None]).sum(1)
        avg = F.avg_pool2d((weight*error)[:,None],5,1,2)
        total = F.avg_pool2d(weight[:,None],5,1,2)
        residual = error-(avg/total.clamp_min(1.e-6))[:,0]
        second = convolutional_gradient(residual,masks,maps)
    else:
        second = grad
    proposer = propose if s.q.shape[-1]==16 else propose_blocks
    extra = proposer(net,s,second,opts.extra,0,excluded)
    # A future direction may currently be unprofitable. The table must measure
    # it against the actual initial reconstruction and initial derivative.
    extra['feature'][:,0] = -grad.flatten()[extra['ids']]*extra['delta']
    return {k:torch.cat((v,extra[k])) for k,v in actions.items()}


def schedule(obs,actor,opts):
    """Reveal extra columns later, keep their score coefficients from the first pass."""
    x,valid = initial_input(obs,opts.steps)
    state = begin(obs)
    first = torch.arange(valid.size(-1),device=valid.device)<opts.direct+opts.saving
    form = actor(x,valid&first if opts.reveal else valid)
    history = []
    for i in range(opts.steps):
        remaining = opts.steps-i
        allowed = valid_moves(obs,state,remaining)
        if i<opts.reveal:
            allowed = allowed&first
        logits = readout(form,signals(obs,state,remaining),allowed)
        choice = logits.argmax(-1)
        state = advance(obs,state,choice)
        history.append(Trace(choice,state.error,state.spent))
        if not state.alive.any():
            break
    return history,form
