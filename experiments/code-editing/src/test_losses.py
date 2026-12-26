"""Independent sub-tests for Li's ROI weights and feature patch computations."""
from losses import *
from types import SimpleNamespace
from fit import maskweight
data=Images()
x,c,b=data.read(['000004.png'])
w=maskweight(c,b,'pred',.04)
assert c.sum()>0
f=Features().to(DEVICE)
for bg in [None,0.,.2,1.]:
    cfg=SimpleNamespace()if bg is None else SimpleNamespace(li_bg=bg)
    sem=Semantic(f,x,w,cfg)
    target=c*25.+1.-c if bg is None else c+(1.-c)*bg
    assert (sem.w-target).abs().max().item()<1e-6
    c0,p0,s0=sem.parts(x)
    assert p0==0 and s0==0 and abs(c0.item()-.001*target.mean().item())<1.e-6
    y=(x*.97).detach().requires_grad_(True)
    a,b1,t=sem.parts(y)
    grad,=torch.autograd.grad(10*a+b1+80*t,y)
    assert grad.isfinite().all() and grad.abs().sum()>0
    print('background',bg,'loss terms',10*a.item(),b1.item(),80*t.item(),'grad max',float(grad.abs().max()))
z=torch.rand((1,8,48,32),dtype=torch.float64, generator=torch.Generator().manual_seed(2026))
g=gram16(z)
for i in range(3):
    for j in range(2):
        patch=z[0,:,i*16:i*16+16,j*16:j*16+16].reshape(8,-1)
        truth=(patch@patch.T)/2048
        assert (g[0,i,j]-truth).abs().max()<1e-10
print('OK')
