"""Frame-local reuse of the frozen hyper stream and already computed TCA parameters.

The decoder remains pack.Coder or NativeCoder. No cache crosses a frame boundary.
"""
import torch

from pack import DS, MODE, RangeEncoder, encode_slice, parse_header, prepare_header, wire


class FrameCache:
    def __init__(self,coder,r,dy):
        self.coder = coder
        self.zbytes = coder.zencode(r,0)
        self.shape = tuple(r.shape[-2:])
        z,rr = coder.zdecode(self.zbytes,0,self.shape)
        if not r.equal(rr):
            raise ArithmeticError('Hyper stream did not round-trip')
        self.h = wire.hyper_features(coder.net,z)
        self.dy = dy
        self.params = []
        self.calls = 0

    def remember(self,q,mu,sd):
        self.params.append((q,mu,sd))

    def context(self,q):
        mu,sd,corr = self.coder.net.tca(self.h,q*self.dy)
        self.remember(q,mu,sd)
        return mu,sd,corr

    def encode(self,q):
        if self.calls>=2:
            raise RuntimeError('One original and at most one changed frame are allowed')
        self.calls += 1
        if not (len(q)==1 and q.equal(q.round())):
            raise ValueError('Expected integer q')
        # The same tensor is the usual case. Some refresh paths reassemble an earlier prefix.
        for old,m,s in reversed(self.params):
            if q is old or q.equal(old):
                mu,sd = m/self.dy,s.clamp_min(.01)/self.dy
                break
        else:
            raise RuntimeError('No measured entropy context matches these indices')
        coder = self.coder
        n = coder.net.num_slices
        head = prepare_header(q,MODE,n)
        plan = parse_header(head,q.shape,MODE,n)
        writer = RangeEncoder(str(coder.tmp))
        for qs,ms,ss,pl in zip(q.chunk(n,1),mu.chunk(n,1),sd.chunk(n,1),plan):
            encode_slice(coder.net,writer,qs,ms,ss,pl)
        writer.close()
        size = tuple(16*v for v in q.shape[-2:])
        packet = wire.frame_pack(size,self.shape,head,self.zbytes,coder.tmp.read_bytes())
        if self.dy!=1.:
            return b'CEL1'+DS.pack(self.dy,0)+packet[4:]
        return b'FLX1'+packet[4:]


def finish(scene,coder,q):
    if scene.cache is not None:
        return scene.cache.encode(q)
    return coder.encode(q,scene.r,scene.dy)
