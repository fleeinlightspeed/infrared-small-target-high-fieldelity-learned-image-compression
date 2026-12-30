"""Encoder-only extension of the greedy search. Explore rate-saving moves as well."""
from search import Search
import torch

class Balance(Search):
    @torch.no_grad()
    def savings(self,q,grad,mu,sigma,n):
        # Consider one step towards the conditional mode or zero.
        # Estimate the local decrease in entropy, then recompute complete candidate contexts.
        def cost(v):return -self.net._likelihood(v,sigma,mu).clamp_min(1./65536).log2()
        live=q.ne(0)
        only=live.sum((2,3),keepdim=True)==1
        bits=cost(q)
        toward_zero=q-q.sign()
        toward_mu=q+(mu.round()-q).sign()
        gain=bits-cost(toward_zero)
        gain=torch.where(only & (toward_zero==0),bits.sum((2,3),keepdim=True),gain)
        mgain=bits-cost(toward_mu)
        step=torch.where(mgain>gain,toward_mu,toward_zero)-q
        value=torch.maximum(gain,mgain)
        # Prefer positions near a rounding threshold that point toward the original analysis value.
        proximity=((self.y-q)*step+.5).clamp(0,1)
        key=value*(.02+proximity.square())/(1.+grad.abs())
        ids=key.masked_fill(~live | (step==0),-1.).flatten().topk(n).indices
        v=q.repeat(n,1,1,1)
        v.flatten(1)[torch.arange(n,device=q.device),ids]+=step.flatten()[ids]
        return v

    @torch.no_grad()
    def run(self,steps=16,k=16,price=.30,full_weight=.002,allow=0):
        assert allow==0
        q=self.q
        d0,b0,r0,c0=[t.item() for t in self.measure(q)]
        omit=torch.zeros_like(q,dtype=torch.bool)
        pool=[]
        stall=0
        last=0.
        if self.core.any():
            for t in range(steps):
                with torch.enable_grad():
                    v=q.detach().requires_grad_(True)
                    mu,sigma,corr=self.net.tca(self.h,v)
                    from search import luma
                    r=self.net.g_s(v+.5*corr.tanh()).clamp(0.,1.)
                    error=(luma(r)-self.gray).square()
                    grad,=torch.autograd.grad((error*(self.weights+full_weight)).sum(),v)
                    self.n+=1
                direct,idx=self.options(q,grad,k,omit)
                omit.flatten()[idx]=True
                save=self.savings(q,grad,mu,sigma,8)
                cand=torch.cat((direct,save))
                d,b,r,c=self.measure(cand)
                dr=r-r0
                obj=d-d0+full_weight*(b-b0)
                score=obj+.075*dr+price*(dr+2).relu()+1.8*(dr-8).relu()
                valid=torch.isfinite(b)
                score.masked_fill_(~valid,torch.inf)
                # Keep all useful intermediate candidates. Break near ties in favor of small packets.
                vals=torch.stack((obj,dr,c-c0,b-b0,score),1).cpu().tolist()
                best=min(range(len(vals)),key=lambda j:vals[j][-1])
                choices=[j for j,(o,a,dc,db,sc) in enumerate(vals) if sc<float('inf') and o<0 and a<=12]
                for j in choices:
                    o,a,dc,db,sc=vals[j]
                    pool.append((o+.08*a,a,cand[j:j+1],dc,db,t+1,o))
                if vals[best][-1]<last-1e-4:
                    q=cand[best:best+1].clone()
                    last=vals[best][-1]
                    stall=0
                    omit.zero_()
                else:
                    stall+=1
                    if stall>=3:break
        # Reserve explicit slots for likely byte-feasible states.
        few=sorted(pool,key=lambda z:z[0])
        order=few[:3]+[v for v in few if v[1]<=0][:4]+[v for v in few if v[1]<=-4][:4]+few[:16]
        used=set();tries=0
        for _,dr,cand,dc,db,t,value in order+[(0.,0.,self.q,0.,0.,0,0.)]:
            if (value,dr) in used or (t and tries>=12):continue
            used.add((value,dr))
            if t:
                f=self.pack(cand)
                tries+=1
                if len(f)>len(self.frame):continue
            else:f=self.frame
            return f,cand,dict(base=len(self.frame),delta=len(f)-len(self.frame),measured=self.n,tries=tries,
                step=t,edits=int((cand!=self.q).sum()),estimated_change=dr,objective_change=value,core0=c0,
                core_change=dc,full0=b0,full_change=db)
        raise RuntimeError('original packet was not considered')
