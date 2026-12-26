"""Predict multi-coordinate changes by measuring one-step decoder responses."""
import torch,itertools,functools,sys,importlib.util
from search import HERE,Search,luma

@functools.lru_cache(maxsize=1)
def subsets(k):
    rows=[s for r in range(2,6) for s in itertools.combinations(range(k),r)]
    import numpy as np
    buf=np.zeros((len(rows),k),np.float32)
    for j,indices in enumerate(rows):buf[j,list(indices)]=1.
    return torch.from_numpy(buf).cuda()

class Joint(Search):
    def trial(self,q):
        self.n+=len(q)
        mu,sigma,corr=self.net.tca(self.h.expand(len(q),-1,-1,-1),q)
        rec=self.net.g_s(q+.5*corr.tanh()).clamp(0.,1.)
        err=luma(rec)-self.gray
        with torch.no_grad():
            bits=-self.net._likelihood(q,sigma,mu).clamp_min(1./65536).log2()
            live=(q!=0).any((2,3))
            rate=(bits.sum((2,3))*live).sum(1)+4.*live.reshape(len(q),-1,4).any(2).sum(1)
        return err,rate
    @torch.no_grad()
    def run(self,steps=1,k=24,price=.30,full_weight=.002,allow=0):
        assert k==24 and not allow
        q=self.q
        weight=self.weights+full_weight
        with torch.enable_grad():
            v=q.detach().requires_grad_(True)
            err0,r0=self.trial(v)
            d0=(err0.square()*weight).sum()
            grad,=torch.autograd.grad(d0,v)
        err0=err0.detach();d0=d0.detach()
        b0=err0.square().sum();c0=(err0.square()*self.core).sum()
        cand,idx=self.options(q,grad,k,torch.zeros_like(q,dtype=torch.bool))
        e,r=self.trial(cand)
        # If decoder responses add, the exact cross terms are given by this Gram matrix.
        w=weight.sqrt().flatten()
        delta=(e-err0).flatten(1)*w
        linear=2*delta@(err0.flatten()*w)
        gram=delta@delta.T
        a=subsets(k)
        delta_d=(a@gram*a).sum(1)+a@linear
        delta_b=a@(r-r0)
        # Multiple rate preferences, then remove duplicates. The proxy never decides the packet size.
        order=[]
        for shift,factor in [(0,.30),(4,1.),(0,.05),(8,1.8)]:
            rank=delta_d+.045*delta_b+factor*(delta_b+shift).relu()
            order.append(rank.topk(24,largest=False).indices)
        bank=list(dict.fromkeys(torch.stack(order,1).flatten().tolist()))[:24]
        edit=a[bank]*(-grad.flatten()[idx].sign())
        joint=q.repeat(len(bank),1,1,1)
        joint.flatten(1)[:,idx]+=edit
        e2,r2=self.trial(joint)
        allq=torch.cat((cand,joint))
        sq=torch.cat((e,e2)).square()
        full=sq.sum((1,2));core=(sq*self.core).sum((1,2))
        inc=(sq*weight).sum((1,2))-d0
        dr=torch.cat((r,r2))-r0
        vals=torch.stack((inc,dr,core-c0,full-b0),1).cpu().tolist()
        valid=[i for i,(o,a,dc,db) in enumerate(vals) if o<0 and db<=.01*b0.item() and a<11]
        order=sorted(valid,key=lambda i:vals[i][0]+.06*vals[i][1]+.20*max(vals[i][1],0))
        picks=list(dict.fromkeys(order[:2]+[i for i in order if vals[i][1]<=0][:2]+order[:6]))[:6]
        tries=0
        for i in picks+[None]:
            if i is None:
                f=self.frame;selected=q;value=rate=dc=db=0.
            else:
                selected=allq[i:i+1]
                f=self.pack(selected);tries+=1
                if len(f)>len(self.frame):continue
                value,rate,dc,db=vals[i]
            return f,selected,dict(base=len(self.frame),delta=len(f)-len(self.frame),measured=self.n,tries=tries,
                step=0 if i is None else 1+(i>=k),edits=int((selected!=q).sum()),estimated_change=rate,
                objective_change=value,core0=c0.item(),core_change=dc,full0=b0.item(),full_change=db,
                combinations=len(a))

if __name__=='__main__':
    spec=importlib.util.spec_from_file_location('runner',HERE/'run.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    runner.Search=Joint
    tag=sys.argv[1]
    pilot=tag=='pilotFast'
    runner.run('Q',tag,'train' if pilot else 'test',8 if pilot else 0,1,24)
