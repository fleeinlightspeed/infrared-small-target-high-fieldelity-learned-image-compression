from pack import *
from fit import *
import glob
m=Model('B');cd=Coder(m);x,c,box=Images().read(['001114.png']);y,z=m.enc(x,box)
with torch.no_grad():
 for f in ['start']+sorted(glob.glob('runs/B_grid/*z+0*.npz')):
  q,r,t,i=(y.round(),z.round(),1.,0) if f=='start' else read_npz(f)
  im,ry,rz=m.run(q,r,t,1.)
  b=cd.encode(q,r,t,i,f!='start')
  sz=len(m.eb.compress(r+m.med)[0])
  print(f,len(b),sz,round(ry.item()),round(rz.item()),int(q.ne(0).sum()),int(r.ne(0).sum()),'pmin',m.zlike(r+m.med,1).min().item())
print('num zeros',float((z.abs()<.01).float().mean()),float((y.abs()<.01).float().mean()))
