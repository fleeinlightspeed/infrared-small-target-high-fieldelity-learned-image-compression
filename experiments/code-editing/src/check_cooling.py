from fit import *
assert DEVICE=='cuda' and torch.are_deterministic_algorithms_enabled()
torch.manual_seed(56)
t=torch.randn(2048,device=DEVICE,requires_grad=True)*.37
u=torch.rand_like(t).clamp_(1.e-7,1.-1.e-7)
tests=[]
for i in range(700,2000):
 tau=temperature(i,2000)
 iv=t.new_tensor(float(1./np.float32(tau)))
 v=sga(t,tau,u);g=torch.autograd.grad(v.sum(),t)[0]
 w=sga(t,None,u,iv);h=torch.autograd.grad(w.sum(),t)[0]
 tests.append(torch.stack(((v!=w).sum(),(g!=h).sum())))
res=torch.stack(tests).sum(0).tolist()
print('temperatures',len(tests),'samples each',t.numel(),'different values and gradients',res)
assert res==[0,0]
