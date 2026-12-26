"""Check CUDA scalar promotion before selecting the execution mode for long runs."""
from fit import *
assert DEVICE=='cuda' and torch.are_deterministic_algorithms_enabled()
torch.manual_seed(27)
t=torch.randn(81920,device=DEVICE,requires_grad=True)*.37
u=torch.rand_like(t).clamp_(1.e-7,1.-1.e-7)
for i in [0,700,701,710,800,910,1200,1550,1852,1999]:
 a=temperature(i,2000);b=t.new_tensor(a)
 v=sga(t,a,u);g=torch.autograd.grad(v.sum(),t)[0]
 w=sga(t,b,u);h=torch.autograd.grad(w.sum(),t)[0]
 print(i,a,int((v!=w).sum()),int((g!=h).sum()),float((v.detach()-w.detach()).abs().max()),float((g-h).abs().max()))
