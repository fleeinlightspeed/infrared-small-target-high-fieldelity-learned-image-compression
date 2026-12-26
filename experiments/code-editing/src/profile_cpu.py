from base import *
import sys
for arch in sys.argv[1:]:
 start=now();m=Model(arch);b=Images()
 names=(HERE/'inputs/train.txt').read_text().splitlines()
 print('load',arch,now()-start,'threads',torch.get_num_threads(),DEVICE)
 for batch in [1,2]:
  x,c,box=b.read(names[:batch]);y,z=m.enc(x,box);d=1.
  print('latent',[(a.shape,float(a.min()),float(a.max()))for a in (y,z)])
  q=y.detach().round().requires_grad_();r=z.detach().round().requires_grad_()
  ts=[]
  for j in range(4):
   t=now()
   res,ry,rz=m.run(q,r)
   loss=ry.sum()+rz.sum()+.013*(255*(res-x)).square().sum()/3
   grad=torch.autograd.grad(loss,(q,r));ts.append(now()-t)
  print('times',ts, 'bits',ry.tolist(),rz.tolist(),'mse',float(((res-x).detach()*255).square().mean()),'grad',[float(t.abs().max())for t in grad])
