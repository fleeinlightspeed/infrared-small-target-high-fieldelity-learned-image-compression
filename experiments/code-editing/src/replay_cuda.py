"""Optional replay of only the differentiable forward/backward step on CUDA.

The stochastic inputs and the Adam step stay outside the captured graph.
The real encodes, discrete selections and scores always follow the eager path.
"""
import copy
import torch
import numpy as np

def cache_attention(m):
    if m.name in ('L','A'):
        for layer in m.net.tca.TCA.layers:
            layer.mask=layer.mask.to(m.med.device)
def capture_for(m,args,y,z,dy,dz,lam,x,w,base,sem,sga):
    assert m.med.is_cuda and not args.lock and args.rate_every==1
    assert x.shape[0]==1
    if not hasattr(m,'replay_graphs'):m.replay_graphs={}
    key=args.method,args.fixed,float(dz),float(lam),args.high,args.low
    if key not in m.replay_graphs:
        cache_attention(m)
        graph=OneStep(m,args,y,z,dy,dz,lam,x,w,base,sem,sga)
        m.replay_graphs[key]=graph
    graph=m.replay_graphs[key]
    graph.refresh(x,w,base,sem)
    return graph
class OneStep:
    def __init__(self,m,args,y,z,dy,dz,lam,x,w,base,sem,sga):
        self.inv_tau=x.new_tensor(2.)
        self.params=[a.detach().clone().requires_grad_(a.requires_grad)for a in (y,z,dy)]
        self.noise=[torch.full_like(a,.5) for a in (y,z)]
        self.x=x.detach().clone()
        self.w=w.detach().clone()
        self.base=base.detach().clone()
        if sem:
            self.sem=copy.copy(sem)
            self.sem.x=self.x
            self.sem.w=sem.w.clone()
            for k in ('a','g','maps','patches'):
                setattr(self.sem,k,[v.clone()for v in getattr(sem,k)])
        def step():
            u,v,d=self.params;N=x.size(2)*x.size(3)
            q=sga(u/d,None,self.noise[0],self.inv_tau)
            r=sga(v/dz,None,self.noise[1],self.inv_tau)
            rec,ry,rz=m.run(q,r,d,dz)
            R=(ry+rz)/N
            if args.method=='li':
                with torch.no_grad():
                    _,hy,hz=m.run((u/d).round(),(v/dz).round(),d,dz,image=False)
                    price=torch.where(hy+hz+40>self.base,args.high,args.low)
                D=self.sem(rec)
                loss=D+price*R
            else:
                D=((self.x-rec).square()*self.w).mean((1,2,3))*65025
                loss=lam*D+R
            gradients=torch.autograd.grad(loss.sum(),self.params[:2]if args.fixed else self.params)
            return (loss.detach(),R.detach(),D.detach()),gradients
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):step()
        torch.cuda.current_stream().wait_stream(stream)
        self.g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g,stream=stream):
            self.out,self.grad=step()
        print('CUDA graph captured',args.method,args.fixed,round(torch.cuda.memory_reserved()/2**30,3),'GiB reserved',flush=True)
    @torch.no_grad()
    def refresh(self,x,w,base,sem):
        self.x.copy_(x);self.w.copy_(w);self.base.copy_(base)
        if sem:
            self.sem.w.copy_(sem.w)
            for k in ('a','g','maps','patches'):
                for src,dst in zip(getattr(sem,k),getattr(self.sem,k)):dst.copy_(src)
    @torch.no_grad()
    def backward(self,y,z,dy,tau,gen):
        inputs=(y,z,dy)
        for cur,tar in zip(inputs,self.params):tar.copy_(cur)
        # Match torch's CUDA float32 / Python scalar kernel (reciprocal
        # multiplication). Plain division by a device tensor rounds differently.
        self.inv_tau.fill_(float(1./np.float32(tau)))
        for noise in self.noise:noise.uniform_(0.,1.,generator=gen).clamp_(1.e-7,1.-1.e-7)
        self.g.replay()
        for p,v in zip(inputs,self.grad):p.grad=v
        return self.out
