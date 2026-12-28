"""Approximate the predicted-region response to an edit using channel impulse maps.

Calibration can be done once for a frozen decoder, using a small set of training
inputs without target annotations. The map origin is stride-16 latent position
minus 24 pixels. Samples outside the 64x64 support have zero response.
"""
from typing import NamedTuple

import torch


SIZE = 64
OFFSET = 24
STRIDE = 16


class SparseSupport(NamedTuple):
    pixel: torch.Tensor      # [image, active_pixel] in 256x256 raster order
    mask: torch.Tensor       # [image, 3, active_pixel] core, halo, box
    error: torch.Tensor      # [image, active_pixel] initial luminance residual


def pack_support(err, masks, *, soft=False):
    # Union includes core/halo at borders even if boxes were clipped.
    weights = masks[0,:3].flatten(1)
    pixel, = weights.bool().any(0).nonzero(as_tuple=True)
    kept = weights[:,pixel]
    return SparseSupport(pixel,kept if soft else kept.bool(),err.reshape(-1)[pixel])


def pad_support(items):
    size = max(len(s.pixel) for s in items)
    def pad(x):
        return torch.nn.functional.pad(x,(0,size-x.size(-1)))
    return SparseSupport(*(torch.stack([pad(s[i]) for s in items]) for i in range(3)))


def translation_indices(ids, pixel):
    # [B,K] coordinates -> [B,K,N] local addresses
    dy = pixel[:,None]//256 - (ids[:,:,None]//16%16)*STRIDE + OFFSET
    dx = pixel[:,None]%256 - (ids[:,:,None]%16)*STRIDE + OFFSET
    inside = (dy>=0)&(dx>=0)&(dy<SIZE)&(dx<SIZE)
    address = (ids[:,:,None]//256*SIZE + dy)*SIZE+dx
    return address.masked_fill(~inside,0), inside


def translate(maps, support, ids, delta):
    address, inside = translation_indices(ids, support.pixel)
    impulse = maps.view(-1)[address]
    return (impulse*inside)*delta[...,None]


def sparse_distortion(support, response):
    """Three region measurements. A padded zero-mask pixel never contributes."""
    masks = support.mask.to(response)
    weight = masks[:,:,None]*response[:,None]
    gram = weight@response.transpose(1,2)[:,None]
    linear = 2*(weight*support.error[:,None,None]).sum(-1)
    return linear,gram


def channel_header_bits(q,ids,delta):
    # The action feature already prices symbol activations. Include a group
    # bitmap change only when an entire group of four channels changes state.
    cnt = q[0].ne(0).sum((1,2))
    members = cnt.ne(0).view(-1,4).sum(1)
    old = q.flatten()[ids]
    at = ids//256
    empty = (cnt[at]==0)&(members[at//4]==0)&(delta!=0)
    closing = (cnt[at]==1)&(members[at//4]==1)&(old!=0)&(old+delta==0)
    return 4.*(empty.float()-closing.float())


@torch.no_grad()
def context_rate(net, s, h, actions):
    """First-order rate effect on later coding slices, excluding the edited symbol."""
    with torch.enable_grad():
        v = s.q.detach().requires_grad_(True)
        mu,sd,_ = net.tca(h,v)
        # Symbols are kept fixed in the likelihood. Only the conditioning changes.
        b = -net._likelihood(s.q.detach(),sd,mu).clamp_min(1/65536).log2()
        bits = (b.sum((2,3))*s.q.ne(0).any((2,3))).sum()
        g, = torch.autograd.grad(bits,v)
    ids,delta = actions['ids'],actions['delta']
    correction = g.flatten()[ids]*delta
    return correction,channel_header_bits(s.q,ids,delta)
