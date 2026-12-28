"""Extend the 256-pixel response dictionary to a larger native FTIC lattice.

A spatial latent channel is not a coding block at 512 pixels: its symbols form
four consecutive blocks of 256. The embedding and impulse coordinates use
spatial channels while entropy and header accounting use coding blocks.
"""
import struct

import torch
from torch.nn import functional as F

from action_bank import gather
from impulse import OFFSET, SIZE, STRIDE, channel_header_bits
from pack import Coder, DS, MODE, RangeDecoder, decode_slice, parse_header, wire
from seq_reinforce import estimated_bits
from template_world import Estimates


def blocks(v):
    return v.reshape(len(v),-1,16,16)


def bit_count(net,s):
    if s.q.shape[-1]!=16:
        s = s._replace(q=blocks(s.q),mu=blocks(s.mu),sigma=blocks(s.sigma))
    return estimated_bits(net,s)


def block_header(q,ids,delta):
    return channel_header_bits(blocks(q),ids,delta)


@torch.no_grad()
def propose_blocks(net,s,grad,direct,save,used=None,norm=None,rule="raw"):
    """Same signed-gradient and saving ranks as action_bank.propose."""
    assert len(s.q)==1 and s.q.shape[-1]==s.q.shape[-2] in (16,32)
    near = F.max_pool2d(F.max_pool2d(s.box.float(),STRIDE),3,1,1).bool()
    near = blocks(near.expand_as(s.q))
    q,y,mu,sd,grad = [blocks(t) for t in (s.q,s.y,s.mu,s.sigma,grad)]
    active = q.ne(0)
    counts = active.sum((2,3),keepdim=True)
    sign = -grad.sign()
    prox = (sign*(y-q)).clamp(-.5,.5)
    priority = grad.abs()*(1+1.5*prox)*torch.where(counts>0,1.,.4)
    taken = torch.zeros_like(active) if used is None else blocks(used)
    priority.masked_fill_(~near | (sign==0) | taken,-torch.inf)
    if rule=='raw':
        a,i = priority.flatten().topk(direct)
    else:
        energy = blocks(norm)
        normalized = priority/(1.+energy).sqrt()
        if rule=='net':
            normalized = priority-energy
        if rule=='ratio':
            normalized = priority/(1.+energy)
        if rule=='mixed':
            half = direct//2
            u,j = priority.flatten().topk(half)
            yhat = normalized.flatten().clone()
            yhat[j] = -torch.inf
            v,k = yhat.topk(direct-half)
            a,i = torch.cat([u,v]),torch.cat([j,k])
        else:
            a,i = normalized.flatten().topk(direct)
    step = gather(sign,i)
    def bits(v):
        return -net._likelihood(v,sd,mu).clamp_min(1/65536).log2()
    old = bits(q)
    zero = q-q.sign()
    mode = q+(mu.round()-q).sign()
    total = old.sum((2,3),keepdim=True)
    zero_gain = torch.where((counts==1)&(zero==0),total,old-bits(zero))
    mode_gain = old-bits(mode)
    saving = torch.where(mode_gain>zero_gain,mode,zero)-q
    value = torch.maximum(zero_gain,mode_gain)
    close = ((y-q)*saving+.5).clamp(0,1)
    rank = value*(.02+close.square())/(1+grad.abs())
    excluded = taken.flatten().clone()
    excluded[i[a.isfinite()]] = True
    rank.masked_fill_(excluded.view_as(q)|~active|(saving==0)|(value<=0),-torch.inf)
    b,j = rank.flatten().topk(save)
    ids = torch.cat([i,j])
    valid = torch.cat([a,b]).isfinite() & s.core.bool().any()
    delta = torch.cat([step,gather(saving,j)])*valid
    iq,im,scale = [gather(v,ids) for v in (q,mu,sd)]
    cnt = gather(counts.expand_as(q),ids)
    after = iq+delta
    before_cost = gather(old,ids)
    after_cost = -net._likelihood(after,scale,im).clamp_min(1/65536).log2()
    inactive = gather(total.expand_as(q),ids)
    dr = after_cost-before_cost
    dr = torch.where((cnt==1)&(after==0)&(iq!=0),-inactive,dr)
    dr = torch.where(cnt==0,dr+inactive,dr)
    feature = torch.stack([gather(grad,ids)*-delta,(gather(y,ids)-iq)*delta,
                           iq*delta,(iq-im)*delta,scale,cnt,before_cost,dr,
                           gather(near,ids).float(),delta,
                           (torch.arange(len(ids),device=q.device)>=direct).float()],1)
    return dict(ids=ids,delta=delta,valid=valid,feature=feature)


def local_templates(support,actions,header,maps,std,side):
    ids,delta = actions['ids'],actions['delta']
    pixel = support.pixel
    chan = ids//(side*side)
    width = STRIDE*side
    dy = pixel[:,None]//width-(ids[:,:,None]//side%side)*STRIDE+OFFSET
    dx = pixel[:,None]%width-(ids[:,:,None]%side)*STRIDE+OFFSET
    inside = (dy>=0)&(dx>=0)&(dy<SIZE)&(dx<SIZE)
    index = ((chan[:,:,None]*SIZE+dy)*SIZE+dx).masked_fill(~inside,0)
    def translate(v):
        return (v.flatten()[index]*inside)*delta[...,None]
    t = translate(maps)
    var = translate(std).square()
    w = (support.mask*t.new_tensor([.8,.18,.02])[None,:,None]).sum(1)
    error = support.error
    b = 2*(t*(w*error)[:,None]).sum(-1)
    a = -actions['feature'][...,0]
    norm = (t.square()*w[:,None]).sum(-1)
    dev = (var*w[:,None]).sum(-1)
    energy = maps.flatten(1).square().sum(1)[chan]
    base = (w*error.square()).sum(-1,keepdim=True)
    rate = actions['feature'][...,7]+header
    # The frozen calibrator indexes its channel embedding with ids // 256.
    # Only its embedding sees these surrogate addresses, never the actual edits.
    embedded = dict(actions,ids=chan*256)
    return Estimates(t,var,a,b,norm,dev,energy,base,rate),embedded


DIMS = (512,512)


class NativeCoder(Coder):
    """Same FLX1/CEL1 payload. Both dimensions in the fixed header must be 512."""
    @torch.no_grad()
    def encode(self,q,r,dy=1.,idx=0,explicit=False):
        assert self.m.name=='L' and q.shape[-2:]==(32,32) and r.shape[-2:]==(8,8)
        frame=super().encode(q,r,dy,idx,explicit)
        off=4+(DS.size if frame[:4]==b'CEL1'else 0)
        assert struct.unpack_from('>4I',frame,off)==(256,256,8,8)
        return frame[:off]+struct.pack('>2I',*DIMS)+frame[off+8:]

    @torch.no_grad()
    def decode(self,frame):
        dy,idx=1.,0
        magic=frame[:4];n=self.net
        if magic not in (b'FLX1',b'CEL1'):raise ValueError(magic)
        if magic==b'CEL1':
            dy,idx=DS.unpack_from(frame,4)
            if not(.04<=dy<=8. and -3<=idx<=3):raise ValueError('step')
            frame=frame[:4]+frame[4+DS.size:]
        hw,sh,head,zb,yb=wire.frame_unpack(b'FLX1'+frame[4:])
        assert hw==DIMS and sh==(8,8)
        z,r=self.zdecode(zb,idx,sh)
        h=wire.hyper_features(n,z)
        q=h.new_zeros((1,n.M,sh[0]*4,sh[1]*4))
        correction=torch.zeros_like(q)
        self.tmp.write_bytes(yb);dec=RangeDecoder(str(self.tmp))
        for j,plan in enumerate(parse_header(head,q.shape,MODE,n.num_slices)):
            mu,sd,lrp=self.dist(h,q,dy)
            width=n.M//n.num_slices;sl=slice(j*width,(j+1)*width)
            q[:,sl]=decode_slice(n,dec,mu[:,sl],sd[:,sl],plan)[0]
            correction[:,sl]=lrp[:,sl]
        del dec
        im=n.g_s(q*dy+.5*correction.tanh()).clamp(0.,1.)
        assert im.shape[-2:]==DIMS
        return q,r,im,dy,idx
