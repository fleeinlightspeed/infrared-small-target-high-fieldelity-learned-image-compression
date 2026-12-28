"""Optional CUDA graph replay of the frozen encoder-side FTIC-L transforms.

The fixed release still supplies the actor, candidate generation, byte guard,
entropy coding and the complete reference decoder. This module does not write
to those modules. A session belongs to one device and one serial caller.
"""
from time import perf_counter

import torch

from dynamic_infer import Coder, Encoder, NativeCoder


def copy_result(value):
    if isinstance(value,tuple):
        return tuple(copy_result(t) for t in value)
    return value.clone()


def equal_result(a,b):
    if isinstance(a,tuple):
        return isinstance(b,tuple) and len(a)==len(b) and all(equal_result(i,j) for i,j in zip(a,b))
    return torch.equal(a,b)


class Recording:
    def __init__(self,fn,args):
        self.inputs = tuple(t.clone(memory_format=torch.preserve_format) for t in args)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn(*self.inputs)
        torch.cuda.current_stream().wait_stream(stream)
        self.stream = stream
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.result = fn(*self.inputs)

    def replay(self,args):
        for stable,current in zip(self.inputs,args,strict=True):
            stable.copy_(current)
        self.graph.replay()
        # FrameCache retains multiple contexts at once. Never alias a graph buffer.
        return copy_result(self.result)


class Transform:
    def __init__(self,key,fn):
        self.key = key
        self.fn = fn
        self.recordings = {}
        self.setup_seconds = 0.
        self.calls = 0

    @torch.no_grad()
    def __call__(self,*args):
        if torch.is_autocast_enabled() or not all(t.is_cuda and t.dtype==torch.float32 and
            t.shape[0]==1 and t.device.index==torch.cuda.current_device() for t in args):
            raise ValueError('Expected one full-precision image on the active CUDA device')
        signature = tuple((t.shape,t.stride(),t.dtype,t.device) for t in args)
        if signature not in self.recordings:
            start = perf_counter()
            eager = self.fn(*args)
            entry = Recording(self.fn,args)
            replay = entry.replay(args)
            if not equal_result(eager,replay):
                raise ArithmeticError(f'CUDA graph changed the {self.key} output')
            self.recordings[signature] = entry
            self.setup_seconds += perf_counter()-start
            result = replay
        else:
            result = self.recordings[signature].replay(args)
        self.calls += 1
        return result

    def info(self):
        return dict(name=self.key,graphs=len(self.recordings),calls=self.calls,setup_s=self.setup_seconds)


class Proxy:
    def __init__(self,source):
        self.source = source

    def __getattr__(self,name):
        return getattr(self.source,name)


class ModelReplay(Proxy):
    """Keep inference graph inputs dynamic and attention masks fixed on the GPU."""
    def __init__(self,model):
        super().__init__(model)
        if model.name!='L' or model.net.training or any(p.requires_grad for p in model.net.parameters()):
            raise ValueError('Use the frozen FTIC-L model')
        self.net = Proxy(model.net)
        tca = model.net.tca
        device = next(tca.parameters()).device
        if device.type!='cuda':
            raise ValueError('A CUDA device is required')
        # In the reference implementation these stored boolean masks live on CPU.
        masks = tuple(block.mask.to(device) for block in tca.TCA.layers)
        def context(h,y):
            projected = tca.hyper_trans(h.flatten(2).permute(0,2,1)).permute(0,2,1)
            token = tca.TCA.start_token_from_hyperprior(h)
            return tca(h,y,decode_context=(projected,token,masks))
        self.enc = Transform('analysis',model.enc)
        self.net.tca = Transform('context',context)
        self.net.g_s = Transform('synthesis',model.net.g_s)
        self.net.h_mean_s = Transform('hyper_mean',model.net.h_mean_s)
        self.net.h_scale_s = Transform('hyper_scale',model.net.h_scale_s)

    def report(self):
        net = self.net
        return [r.info() for r in (self.enc,net.tca,net.g_s,net.h_mean_s,net.h_scale_s)]


class ReplayedEncoder(Encoder):
    """Same serial API as Encoder. Normal decoder readback is always enabled."""
    def __init__(self,*args,**kwargs):
        if any(key in kwargs for key in ('graph','reuse')):
            raise ValueError('ReplayedEncoder always uses actor graphs and frame-local reuse')
        super().__init__(*args,graph=True,reuse=True,**kwargs)
        raw_model = self.model
        self.model = ModelReplay(raw_model)
        for side,kind in [(256,Coder),(512,NativeCoder)]:
            # Only FrameCache accesses this proxy's network for encoding.
            # Its bound decode method uses the original network and software.
            codec = Proxy(kind(raw_model))
            codec.net = self.model.net
            self.coders[side] = codec

    def graph_info(self):
        actor = self.policy[0]
        return self.model.report()+[dict(name='actor',graphs=len(actor.graphs),calls=actor.executions,
                                         setup_s=actor.setup_seconds)]
