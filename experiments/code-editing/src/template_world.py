"""Amortize single-edit probes with channel impulses and a local rate model.

The convolutional approximation needs one reconstruction. The gradient version
also differentiates the weighted loss and the conditional rate. Neither runs
the decoder once per candidate. No annotation is read by these functions.
"""
from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from impulse import (OFFSET, STRIDE, SparseSupport, channel_header_bits,
                     context_rate, pack_support, pad_support, sparse_distortion,
                     translate)


class Estimates(NamedTuple):
    template: torch.Tensor       # [B, K, P] signed impulse sampled over active pixels
    variance: torch.Tensor       # [B, K, P] pixelwise sample variance
    slope: torch.Tensor          # [B, K] exact or convolutional derivative
    alignment: torch.Tensor      # [B, K] derivative in impulse model
    norm: torch.Tensor           # [B, K] weighted energy
    deviation: torch.Tensor      # [B, K] total weighted response variance
    energy: torch.Tensor         # [B, K] full unmasked template energy
    base: torch.Tensor           # [B, 1] weighted initial SSE
    rate: torch.Tensor           # [B, K] frozen likelihood + context and header corrections


def estimates(support, actions, correction, header, maps, std):
    ids,delta = actions['ids'],actions['delta']
    t = translate(maps,support,ids,delta)
    var = translate(std,support,ids,delta).square()
    w = (support.mask*t.new_tensor([.8,.18,.02])[None,:,None]).sum(1)
    err = support.error
    b = 2*(t*(w*err)[:,None]).sum(-1)
    a = -actions['feature'][...,0]
    norm = (t.square()*w[:,None]).sum(-1)
    dev = (var*w[:,None]).sum(-1)
    energy = maps.flatten(1).square().sum(1)[ids//256]
    base = (w*err.square()).sum(-1,keepdim=True)
    rate = actions['feature'][...,7]+header+correction
    return Estimates(t,var,a,b,norm,dev,energy,base,rate)


def convolutional_gradient(error,masks,maps):
    weights = (masks[:,:3]*error.new_tensor([.8,.18,.02])[None,:,None,None]).sum(1)
    return F.conv2d(2*(weights*error)[:,None],maps[:,None],padding=OFFSET,stride=STRIDE)


def amplitude(est):
    a,b = est.slope,est.alignment
    return ((a*b+.1*(a.square()+b.square())+1)/(1.2*b.square()+1)).clamp(.75,2)


def fixed(support, actions, est, noise=.25, context=True):
    """A fixed surrogate, useful for testing the value of learning."""
    x = actions['feature']
    saving = x[...,10]
    projection = est.template*amplitude(est)[...,None]
    independent = noise*(est.variance[:,None]*support.mask[:,:,None]).sum(-1)
    energy = (est.energy*1.5+40).clamp_max(500)*(1-saving)+300*saving
    full_change = (1-(.6+x[...,1])*(1-saving))*energy
    rate = est.rate + .4 + saving*(1. if context else 1.4)
    return projection, independent, energy, full_change, rate


def distortion(support, components):
    response, noise, energy, full_change, rate = components
    l,g = sparse_distortion(support,response)
    g = g+torch.diag_embed(noise)
    linear = torch.cat([l,(full_change-energy)[:,None]],1)
    gram = torch.cat([g,torch.diag_embed(energy)[:,None]],1)
    return dict(linear=linear,gram=gram,rate=rate)


class TemplateWorld(nn.Module):
    """Shared action calibration. Outputs adjust an impulse, its variance and bit cost."""
    def __init__(self, width=64):
        super().__init__()
        self.channel = nn.Embedding(320,8)
        self.net = nn.Sequential(nn.Linear(32,width),nn.SiLU(),nn.Linear(width,width),
                                 nn.SiLU(),nn.Linear(width,6))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def features(self, actions, e):
        x = actions['feature']
        a,b = e.slope,e.alignment
        f = torch.stack([
            (x[...,0]/10).asinh(),2*x[...,1],x[...,2].asinh(),x[...,3].asinh(),
            x[...,4].clamp_min(.01).log(),x[...,5].log1p(),x[...,6].asinh(),
            x[...,7].asinh(),x[...,8],x[...,9],x[...,10],e.rate.asinh(),
            (e.rate-x[...,7]).asinh(),(b/10).asinh(),((a-b)/5).asinh(),
            (e.norm/10).log1p(),(e.deviation/10).log1p(),(e.energy/100).log1p(),
            (e.base/100).log1p().expand_as(b),amplitude(e),
            ((a.square()/(4*e.base+1))/(1+e.norm)).log1p(),
            b/(4*e.base*e.norm+1).sqrt(), a/(4*e.base*e.norm+1).sqrt(),
            (e.deviation/(1+e.norm)).log1p(),
        ],-1)
        return torch.cat([f.clamp(-8,8),self.channel(actions['ids']//256)],-1)

    def forward(self, support, actions, e):
        # An additive correction along the current residual is cheap and keeps
        # the response Gram symmetric PSD. Independent variance acts on its diagonal.
        z = self.net(self.features(actions,e))
        scale = amplitude(e)*torch.exp(z[...,0].clamp(-2,2))
        shift = z[...,1].tanh()*(e.slope-scale*e.alignment)/(2*e.base+1)
        response = e.template*scale[...,None]+shift[...,None]*support.error[:,None]
        residual = (e.variance[:,None]*support.mask[:,:,None]).sum(-1)
        confidence = torch.exp((z[...,2]-1.4).clamp(-7,3))
        noise = residual*confidence[:,None]
        saving = actions['feature'][...,10]
        energy = (e.energy+50)*torch.exp(z[...,3].clamp(-2,3))
        full_change = energy*(.4-actions['feature'][...,1])+100*z[...,4]
        rate = e.rate+.4+saving+z[...,5]
        return response,noise,energy,full_change,rate


def load_templates(path, weights, device):
    raw = torch.load(path,weights_only=True,map_location=device)
    mean,std = raw['mean'],raw['std']
    assert mean.shape==std.shape==(320,64,64)
    model = None
    if weights:
        model = TemplateWorld().to(device)
        model.load_state_dict(torch.load(weights,weights_only=True,map_location=device))
        model.eval().requires_grad_(False)
    return mean,std,model


def bank(support, actions, correction, header, templates, noise=.25, context=True):
    maps,std,model = templates
    e = estimates(support,actions,correction,header,maps,std)
    if model is None:
        result = fixed(support,actions,e,noise,context)
    else:
        result = model(support,actions,e)
    return distortion(support,result)


@torch.no_grad()
def template_state(net,s,h,used,config,templates,*,with_error=False,spatial=None):
    from action_bank import propose, regions, sensitivity
    from search import luma
    from seq_reinforce import estimated_bits

    masks = regions(s)
    context = config.world=='gradient'
    if context:
        error,grad = sensitivity(net,s,h,spatial)
        if spatial is not None:
            masks = spatial(masks,error)
    else:
        corr = net.tca(h,s.q)[2]
        rec = net.g_s(s.q+.5*corr.tanh()).clamp(0,1)
        error = luma(rec)-luma(s.image)
        if spatial is not None:
            masks = spatial(masks,error)
        grad = convolutional_gradient(error,masks,templates[0])
    pool = max(64,config.direct)
    candidates = propose(net,s,grad,pool,max(16,config.saving),used)
    keep = torch.cat([torch.arange(config.direct),torch.arange(pool,pool+config.saving)]).to(s.q.device)
    act = {k:v[keep] for k,v in candidates.items()}
    if context:
        correction,header = context_rate(net,s,h,act)
    else:
        correction = act['delta']*0.
        header = channel_header_bits(s.q,act['ids'],act['delta'])
    support = pad_support([pack_support(error,masks,soft=spatial is not None)])
    actions = {k:v[None] for k,v in act.items()}
    values = bank(support,actions,correction[None],header[None],templates,config.noise,context)
    initial = (masks*error[:,None].square()).sum((2,3))
    values.update(actions,initial=initial,area=masks.sum((2,3)),base_rate=estimated_bits(net,s)[:,None])
    return (values,error) if with_error else values
