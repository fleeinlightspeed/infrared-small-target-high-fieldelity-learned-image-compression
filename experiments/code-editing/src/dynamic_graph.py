"""Optional CUDA Graph replay for a warmed, fixed-shape encoder.

Each graph executes the same actor and score updates as eager evaluation.
A padded suffix can only choose STOP. Drop it before prefix selection.
"""
import time

import torch

from dynamic_policy import readout, signals
from edit_world import advance, begin
from response_policy import Trace, static_features, valid_moves


def padded(actor,obs,period,offset):
    state = begin(obs)
    state = state._replace(spent=state.spent+offset)
    x = torch.cat((static_features(obs),signals(obs,state,period)[:,0]),-1)
    form = actor(x,valid_moves(obs,state,period)[:,0])
    history = []
    for remaining in range(period,0,-1):
        valid = valid_moves(obs,state,remaining)
        choice = readout(form,signals(obs,state,remaining),valid).argmax(-1)
        state = advance(obs,state,choice)
        history.append(Trace(choice,state.error,state.spent))
    return tuple(torch.stack(seq) for seq in zip(*history))


def unpack(result):
    choice,error,spent = result
    if choice.shape[1:]!=(1,1):
        raise ValueError('Graph path requires single-image deterministic inference')
    length = min(len(choice),int(choice.count_nonzero())+1)
    return [Trace(*row) for row in zip(choice[:length],error[:length],spent[:length])]


def copy_obs(obs,other=None):
    def visit(t):
        if isinstance(t,tuple):
            return type(t)(*(visit(v) for v in t))
        return t.clone()
    if other is None:
        return visit(obs)
    for a,b in zip((*obs.distortion,*obs[1:]),(*other.distortion,*other[1:])):
        if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device:
            raise ValueError('Observation layout changed during graph replay')
        a.copy_(b)


class Replay:
    def __init__(self,actor,obs,period,offset):
        self.obs = copy_obs(obs)
        self.bits = offset.clone()
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                padded(actor,self.obs,period,self.bits)
        torch.cuda.current_stream().wait_stream(self.stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=self.stream):
            self.output = padded(actor,self.obs,period,self.bits)

    def __call__(self,obs,offset):
        copy_obs(self.obs,obs)
        self.bits.copy_(offset)
        self.graph.replay()
        # Materialize the tiny output to allow reuse without aliasing old traces.
        return unpack(tuple(t.clone() for t in self.output))


class GraphActor:
    """One instance per serial encoder. The first call prepares the requested shape."""
    def __init__(self,actor):
        if actor.rate_head is not None or actor.training:
            raise ValueError('Use a frozen score-only actor')
        self.actor = actor
        self.graphs = {}
        self.setup_seconds = 0.
        self.executions = 0

    @torch.no_grad()
    def block(self,obs,period,offset):
        if not obs.rate.is_cuda:
            raise ValueError('Use the eager actor on CPU')
        key = (obs.rate.shape,period)
        if key not in self.graphs:
            t = time.monotonic()
            self.graphs[key] = Replay(self.actor,obs,period,offset)
            torch.cuda.synchronize()
            self.setup_seconds += time.monotonic()-t
        self.executions += 1
        return self.graphs[key](obs,offset)


def enable(policy):
    actor,opts,templates = policy
    if opts.mode!='dynamic' or opts.feedback or (opts.extension!='none' and opts.reveal) or opts.selection not in ('last','peak'):
        raise ValueError('Graph mode supports ordinary dynamic proposal rounds')
    return GraphActor(actor),opts,templates
