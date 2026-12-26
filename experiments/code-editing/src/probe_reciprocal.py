"""Compare scalar division to equivalent precomputed reciprocal multiplication on CUDA."""
from fit import *
assert DEVICE=='cuda'
torch.manual_seed(27)
x=torch.randn(1024,device=DEVICE,requires_grad=True)*.33
u=torch.rand_like(x).clamp(1e-7,1.-1e-7)
def test(x,inv):
 lo=x.floor();hi=x.ceil()
 a=torch.atanh((x-lo).clamp(0.,1.-1.e-5))
 b=torch.atanh((hi-x).clamp(0.,1.-1.e-5))
 q=torch.sigmoid(((a-b)*inv+torch.logit(u))*inv)
 return lo+(hi-lo)*q
with torch.enable_grad():
 sums=[]
 for i in range(699,2000):
  tau=temperature(i,2000)
  cands=[float(1./tau),float(1./np.float32(tau))]
  v=sga(x,tau,u);g=torch.autograd.grad(v.sum(),x)[0]
  z=[]
  for c in cands:
   iv=x.new_tensor(c)
   t=test(x,iv);h=torch.autograd.grad(t.sum(),x)[0]
   z.extend([(t!=v).sum(),(g!=h).sum()])
  sums.append(torch.stack(z))
 a=torch.stack(sums)
 print(a.sum(dim=0).tolist(),(a>0).sum(dim=0).tolist())
