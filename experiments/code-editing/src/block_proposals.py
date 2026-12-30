"""Vectorized R4 proposals for diverged suffixes of the same image.

No training labels, reward variables or FTIC synthesis layers are accessed.
K and motion masks match reduced_dynamic.proposal. Test against the original
unbatched implementation on both unedited and edited states.
"""
import torch
from torch.nn import functional as F

from dynamic_geometry import bit_count
from dynamic_spatial import predict
from edit_world import observe
from impulse import SparseSupport
from search import luma
from template_world import convolutional_gradient


def proposals(net,state,gradient,used,*,direct=128,saving=16):
    q,y,mu,sd=state.q,state.y,state.mu,state.sigma
    b=len(q)
    assert y.shape==q.shape==mu.shape==sd.shape==used.shape
    active=q.ne(0)
    counts=active.sum((2,3),keepdim=True)
    near=F.max_pool2d(F.max_pool2d(state.box.float(),16),3,1,1).bool()
    sign=-gradient.sign()
    prox=(sign*(y-q)).clamp(-.5,.5)
    priority=gradient.abs()*(1+1.5*prox)*torch.where(counts>0,1.,.4)
    priority.masked_fill_(~near | used | (sign==0),-torch.inf)
    a,i=priority.flatten(1).topk(direct,dim=-1)
    def get(field,index):
        return field.expand_as(q).reshape(b,-1).gather(1,index)
    def bits(v):
        return -net._likelihood(v,sd,mu).clamp_min(1./65536).log2()
    old=bits(q)
    total=old.sum((2,3),keepdim=True)
    zero=q-q.sign()
    mode=q+(mu.round()-q).sign()
    zero_gain=torch.where((counts==1)&(zero==0),total,old-bits(zero))
    mode_gain=old-bits(mode)
    direction=torch.where(mode_gain>zero_gain,mode,zero)-q
    value=torch.maximum(zero_gain,mode_gain)
    close=((y-q)*direction+.5).clamp(0,1)
    rank=value*(.02+close.square())/(1+gradient.abs())
    excluded=used.flatten(1) | torch.zeros_like(used.flatten(1)).scatter(1,i,a.isfinite())
    rank.masked_fill_(excluded.view_as(q) | ~active | (direction==0) | (value<=0),-torch.inf)
    cost,j=rank.flatten(1).topk(saving,dim=-1)
    ids=torch.cat([i,j],1)
    valid=torch.cat([a,cost],1).isfinite() & state.core.bool().flatten(1).any(1,keepdim=True)
    delta=torch.cat([get(sign,i),get(direction,j)],1)*valid
    iq,im,scale,cnt,before,inactive=(get(v,ids) for v in (q,mu,sd,counts,old,total))
    after=iq+delta
    rate=-net._likelihood(after,scale,im).clamp_min(1./65536).log2()-before
    rate=torch.where((cnt==1)&(after==0)&(iq!=0),-inactive,rate)
    rate=torch.where(cnt==0,rate+inactive,rate)
    is_saving=(torch.arange(ids.size(1),device=q.device)>=direct).float().expand_as(ids)
    features=torch.stack([get(gradient,ids)*-delta,(get(y,ids)-iq)*delta,iq*delta,
                   (iq-im)*delta,scale,cnt,before,rate,get(near,ids).float(),delta,is_saving],2)
    members=counts.ne(0).reshape(b,-1,4).sum(2).gather(1,ids//1024)
    empty=(cnt==0)&(members==0)&(delta!=0)
    closing=(cnt==1)&(members==1)&(iq!=0)&(after==0)
    header=4.*(empty.float()-closing.float())
    return dict(ids=ids,delta=delta,valid=valid,feature=features),header


def table(net,initial,masks,pixel,point,error,templates):
    b=len(point.q)
    expand=lambda t:t.expand(b,-1,-1,-1)
    state=initial._replace(q=point.q,mu=point.mu,sigma=point.sigma,y=expand(initial.y),
                           core=expand(initial.core),box=expand(initial.box))
    masks=expand(masks)
    gradient=convolutional_gradient(error,masks,templates[0])
    actions,header=proposals(net,state,gradient,point.q.ne(initial.q))
    coords=pixel.expand(b,-1)
    support=SparseSupport(coords,masks[0,:3].flatten(1)[:,pixel].bool()[None].expand(b,-1,-1),
                          error.flatten(1).gather(1,coords))
    values=predict(support,actions,header,templates,16,(luma(initial.image)+error).clamp(0,255))
    values.update(actions,initial=(masks*error[:,None].square()).sum((2,3)),
                  area=masks.sum((2,3)),base_rate=bit_count(net,state)[:,None])
    return observe(values,torch.arange(actions['ids'].shape[1],device=error.device))
