# FTIC dispatch for the existing Z baseline. The proposal code is unchanged.
from base import torch,analyze,F,wire
MODE='skip_local'
class Candidate:
 def __init__(self,net,y,z):self.net,self.y,self.z=net,y,z
 def __getattr__(self,name):return getattr(self.net,name)
 def g_a(self,x):return self.y
 def h_a(self,y):return self.z

def luma(x):
    return (.299*x[:,0]+.587*x[:,1]+.114*x[:,2])*255.

class Search:
    def __init__(self,net,x,box,core,scratch):
        self.net=net
        self.x=x
        self.scratch=scratch
        self.y,self.z=analyze(net,x,box)
        self.q=self.y.round()
        self.frame=self.pack(self.q)
        _,shape,_,zstr,_=wire.frame_unpack(self.frame)
        self.zh=net.entropy_bottleneck.decompress([zstr],shape)
        self.h=wire.hyper_features(net,self.zh)
        self.gray=luma(x)
        c=core.float()
        halo=F.max_pool2d(c,3,stride=1,padding=1)
        self.weights=(.8*c+.18*halo+.02*box)[:,0]
        self.core=c[:,0]
        self.adjacent=F.max_pool2d(F.max_pool2d(box,16),3,stride=1,padding=1).bool()
        self.n=0
    def pack(self,q):
        f,y,_=wire.encode(Candidate(self.net,q,self.z),self.x,(256,256),MODE,self.scratch)
        assert torch.equal(y,q)
        return f
    def measure(self,q):
        self.n+=len(q)
        mu,sigma,corr=self.net.tca(self.h.expand(len(q),-1,-1,-1),q)
        rec=self.net.g_s(q+.5*corr.tanh()).clamp(0.,1.)
        err=(luma(rec)-self.gray).square()
        roi=(err*self.weights).sum((1,2))
        full=err.sum((1,2))
        core=(err*self.core).sum((1,2))
        with torch.no_grad():
            # FLX1 skip_local flags enable coding for each active 256-symbol channel.
            bits=-self.net._likelihood(q,sigma,mu).clamp_min(1./65536).log2()
            live=(q!=0).any((2,3))
            flag=4.*live.reshape(len(q),-1,4).any(2).sum(1)
            rate=(bits.sum((2,3))*live).sum(1)+flag
        return roi,full,rate,core
    def options(self,q,grad,k,omit):
        # Compare single +/-1 steps. Prefer active channels and near-rounding ties.
        sign=-grad.sign()
        near=sign*(self.y-q)
        s=grad.abs()*(1.+near.clamp(-.5,.5)*1.5)
        active=(q!=0).any((2,3),keepdim=True)
        scores=torch.where(active,s,s*.40)
        scores.masked_fill_(~self.adjacent | omit,-1)
        scores.masked_fill_(sign==0,-1)
        ids=scores.flatten().topk(k).indices
        cand=q.repeat(k,1,1,1)
        cand.flatten(1)[torch.arange(k,device=q.device),ids]+=sign.flatten()[ids]
        return cand,ids
