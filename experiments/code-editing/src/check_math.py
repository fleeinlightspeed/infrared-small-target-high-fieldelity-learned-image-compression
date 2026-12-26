"""Independent checks of the relaxed binary rounding law, rate and gradient in floating point."""
from base import *
from fit import sga,temperature
for t in [.5,.25,.14]:
 inpt=torch.tensor([-.31,.03,.33,.5,.79,.92,1.0,3.0,2.24],dtype=torch.float64).requires_grad_()
 a=torch.Generator().manual_seed(101)
 actual=sga(inpt,t,a)
 u=torch.rand(inpt.shape,generator=torch.Generator().manual_seed(101),dtype=inpt.dtype).clamp(1e-7,1-1e-7)
 bound=torch.stack([inpt.floor(),inpt.ceil()],dim=-1)
 logits=-torch.atanh((inpt[:,None]-bound).abs().clamp(0,1-1e-5))/t
 noise=torch.stack([torch.zeros_like(u),torch.log(u)-torch.log1p(-u)],-1)
 expected=(bound*torch.softmax((logits+noise)/t,-1)).sum(-1)
 v1=torch.autograd.grad(actual.sum(),inpt)[0];v2=torch.autograd.grad(expected.sum(),inpt)[0]
 assert (v1-v2).abs().max()<1e-9 and (actual-expected).abs().max()<1e-12
 print('SGA T',t,'value err',float((actual.detach()-expected.detach()).abs().max()),'grad err',float((v1-v2).abs().max()))
print('T 0/700/1999', [temperature(x,2000) for x in [0,700,1999]])
for arch in ['B','L']:
 m=Model(arch)
 d=Images();x,c,b=d.read(['000004.png'])
 y,z=m.enc(x,b);q=y.round();r=z.round()
 a=m.run(q,r);only=m.run(q,r,image=False)
 assert a[1].equal(only[1]) and a[2].equal(only[2])
 zhat=m.med+r;et=m.eb._likelihood(zhat.movedim(1,0).flatten(1).unsqueeze(1),True)[0]
 print('backbone',arch,'base bitrate (main+hyper bits)',a[1].item(),a[2].item(),'original z bits',float(-et.log2().sum()))
 assert abs(float(-et.log2().sum()-a[2]))<.05
 if arch=='L':
  h=wire.hyper_features(m.net,zhat);mu,sd,_=m.net.tca(h,q)
  bits=-m.net._likelihood(q,sd,mu).clamp_min(1/65536).log2().sum()
 else:
  bits=-m.net.gaussian_conditional._likelihood(q,m.net.h_s(zhat)).clamp_min(1e-9).log2().sum()
 print('original y bits',bits.item())
 assert abs(float(a[1]-bits))<.1
print('all checks passed')
