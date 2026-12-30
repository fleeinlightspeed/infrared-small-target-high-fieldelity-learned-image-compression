"""R4 same-parent sampling. Training observations are built without access to GT.

Prefixes are greedy and rebuilt with the current actor. A fork draws G independent
suffixes. Their first block alone enters the policy loss. Rebuilding entropy
contexts and predicting residual changes never uses an intermediate synthesis.
"""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from action_bank import apply_moves, regions
from block_credit import Sample
from block_proposals import table
from dynamic_geometry import bit_count
from dynamic_policy import readout, signals
from edit_world import advance, begin, take, weighted
from impulse import pack_support
from response_policy import static_features, valid_moves
from search import luma


class Point(NamedTuple):
    q: torch.Tensor
    mu: torch.Tensor
    sigma: torch.Tensor
    corr: torch.Tensor
    error: torch.Tensor
    score: torch.Tensor
    bits: torch.Tensor
    eligible: torch.Tensor


class Root(NamedTuple):
    scene: object
    x: torch.Tensor
    masks: torch.Tensor
    pixel: torch.Tensor
    initial: Point
    rate: torch.Tensor


class Path(NamedTuple):
    depth: int
    points: list
    reached: torch.Tensor
    selected: torch.Tensor
    sample: Sample
    counts: torch.Tensor


@torch.no_grad()
def root(net,scene,error):
    state=scene.state
    masks=regions(state)
    pixels=pack_support(error,masks).pixel
    if not len(pixels):
        raise ValueError('No candidates on empty detections')
    initial=weighted((masks*error.square()[:,None]).sum((2,3)))
    point=Point(state.q,state.mu,state.sigma,scene.corr,error,initial,
                initial.new_zeros(1),initial.new_zeros(1,dtype=torch.bool))
    return Root(scene,luma(state.image),masks,pixels,point,bit_count(net,state))


def choose(points,baseline,*,stable):
    # Include earlier common-prefix points for every candidate. -1 selects L.
    n=len(points[-1].q)
    scores=torch.stack([p.score.expand(n) for p in points])
    bits=torch.stack([p.bits.expand(n) for p in points])
    eligible=torch.stack([p.eligible.expand(n) for p in points])
    acceptable=eligible & scores.lt(baseline) & torch.isfinite(scores)
    safe=acceptable & bits.le(-3.)
    allowed=torch.where(safe.any(0),safe,acceptable)
    costs=scores.masked_fill(~allowed,torch.inf)
    best,which=costs.min(0)
    if stable:
        eps=16*torch.finfo(costs.dtype).eps*best.abs().clamp_min(1.)
        which=(costs<=best+eps).long().argmax(0)
    return which.masked_fill(~allowed.any(0),-1)


def decide(actor,obs,offset,period,groups,greedy,generator):
    """Keep all effective decisions including STOP; terminal padding has no weight."""
    s=begin(obs,groups)
    s=s._replace(spent=s.spent+offset)
    x0=torch.cat([static_features(obs),signals(obs,s,period)[:,0]],-1)
    allowed=valid_moves(obs,s,period)[:,0]
    form=actor(x0,allowed)
    steps=[]
    if not greedy:
        # Gumbel max with fixed Gumbels per step. No sampling gradient.
        noise=torch.empty((period,len(s.alive),groups,obs.valid.size(1)+1),
                          device=x0.device).exponential_(1.,generator=generator).log_()
    for j in range(period):
        signal=signals(obs,s,period-j)
        mask=valid_moves(obs,s,period-j)
        logits=readout(form,signal,mask)
        action=(logits if greedy else logits-noise[j]).argmax(-1)
        logp=take(logits.log_softmax(-1),action)
        before=s.alive
        s=advance(obs,s,action)
        steps.append((signal,mask,before,action,logp,weighted(s.error),s.spent))
    state,mask,active,action,lp,scores,bits=(torch.stack(v) for v in zip(*steps))
    return Sample(x0,allowed,state,mask,active,action,lp),scores,bits


def selected_moves(sample,scores,bits,baseline,final):
    """Last eligible prefix in the terminal round. Earlier rounds take all actions."""
    choices=sample.action
    effective=sample.active & choices.ne(0)
    if final:
        valid=scores.lt(baseline) & scores.isfinite() & effective
        safe=valid & bits.le(-3.)
        allowed=torch.where(safe.any(0),safe,valid)
        seq=torch.arange(1,len(choices)+1,device=choices.device)[:,None,None]
        stop=(seq*allowed).amax(0)
        effective=effective & (seq<=stop)
    indicator=F.one_hot(choices,num_classes=sample.mask.shape[-1]+1)[...,1:]
    return (indicator*effective[...,None]).sum(0).flatten(0,1)


class TCA:
    """Replay the *single-image* TCA even in grouped training. Avoid batch-dependent
    CDF rounding in the actual final entropy encoder. Output is copied per replay.
    """
    def __init__(self,net,graph=True):
        self.net=net
        self.enabled=graph
        self.graph=None

    def apply(self):
        tca=self.net.tca
        projected=tca.hyper_trans(self.h.flatten(2).permute(0,2,1)).permute(0,2,1)
        return tca(self.h,self.q,decode_context=(projected,None,self.masks))

    @torch.no_grad()
    def __call__(self,h,q):
        if not self.enabled or not q.is_cuda:
            outputs=[self.net.tca(h,item) for item in q.split(1)]
            return tuple(torch.cat(x) for x in zip(*outputs))
        if self.graph is None:
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            self.h=h.clone()
            self.q=q[:1].clone()
            # Masks are constant CPU tensors in the original TCA, not buffers.
            # Supply them via its existing context interface before capture.
            self.masks=tuple(layer.mask.to(q.device) for layer in self.net.tca.TCA.layers)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.apply()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.output=self.apply()
        self.h.copy_(h)
        batch=[t.new_empty((len(q),*t.shape[1:])) for t in self.output]
        for i in range(len(q)):
            self.q.copy_(q[i:i+1])
            self.graph.replay()
            for dest,src in zip(batch,self.output):
                dest[i:i+1].copy_(src)
        return tuple(batch)


class Sampler:
    def __init__(self,net,templates,refiner,*,period=8,stable=True,graph=True):
        if period not in (1,2,4,8,16,32):
            raise ValueError('Expected a divisor of 32')
        self.net=net
        self.templates=templates
        self.refiner=refiner
        self.period=period
        self.rounds=32//period
        self.stable=stable
        self.tca=TCA(net,graph)

    def observe(self,start,p):
        return table(self.net,start.scene.state,start.masks,start.pixel,p,p.error,self.templates)

    def advance(self,start,p,obs,moves,alive):
        q=apply_moves(p.q,dict(ids=obs.ids,delta=obs.delta),moves*alive[:,None])
        changed=(moves.sum(1)>0)&alive
        mu,sd,corr=self.tca(start.scene.h,q)
        t=start.initial
        expand=lambda x:x.expand(len(q),*x.shape[1:])
        anchor=tuple(expand(x) for x in (t.q,t.corr,t.error))
        estimate,var=self.refiner.estimate(anchor,start.scene,expand(start.x),q,corr,self.templates)
        pred=weighted((start.masks*(estimate.square()+var)[:,None]).sum((2,3)))
        state=start.scene.state._replace(q=q,mu=mu,sigma=sd)
        bits=bit_count(self.net,state)-start.rate
        return Point(q,mu,sd,corr,estimate,pred,bits,changed)

    @torch.no_grad()
    def rollout(self,actor,start,depth,group,generator,*,greedy=False):
        if not 0<=depth<self.rounds or not (group>=2 or greedy):
            raise ValueError('Invalid starting depth or group size')
        p=start.initial
        points=[]
        counts=[]
        reached=[]
        i=0
        # If the greedy policy would terminate before the requested depth, fork
        # at the last reachable state. Never start a group from padding.
        while i<depth:
            obs=self.observe(start,p)
            sample,scores,bits=decide(actor,obs,obs.base_rate-start.rate,self.period,1,True,None)
            moves=selected_moves(sample,scores,bits,start.initial.score,False)
            if not bool(moves.any()):
                break
            p=self.advance(start,p,obs,moves,p.eligible.new_ones(1))
            points.append(p)
            i+=1
        depth=i
        alive=p.eligible.new_ones(group)
        first=None
        for j in range(depth,self.rounds):
            obs=self.observe(start,p)
            sample,scores,bits=decide(actor,obs,obs.base_rate-start.rate,self.period,
                                  group if j==depth else 1,greedy,generator)
            if first is None:
                first=sample
            moves=selected_moves(sample,scores,bits,start.initial.score,j==self.rounds-1)
            counts.append(torch.stack(((sample.action!=0).sum(0).flatten()*alive,
                                       moves.sum(1)*alive,sample.active.sum(0).flatten()*alive),1))
            reached.append(alive)
            p=self.advance(start,p,obs,moves,alive)
            points.append(p)
            alive=p.eligible
            if not bool(alive.any()):
                break
        selected=choose(points,start.initial.score,stable=self.stable)
        return Path(depth,points,torch.stack(reached),selected,first,torch.stack(counts))
