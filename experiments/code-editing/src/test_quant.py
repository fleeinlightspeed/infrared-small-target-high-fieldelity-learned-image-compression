from base import *
from fit import *
from pack import *
from losses import Features,Semantic
m=Model('B'); d=Images()
def quant():
 x,c,b=d.read(['000004.png'])
 y,z=m.enc(x,b)
 print('train image fraction',float(c.mean()),float(b.mean()))
 for r in [z,z.round(),z.round()+1]:
  t=r.movedim(1,0).reshape(128,1,-1)+m.med[0]
  a=m.eb._logits_cumulative(t-.5,True);h=m.eb._logits_cumulative(t+.5,True)
  ll=m.zlog(r+m.med,1)
  old=m.zlike(r+m.med,1)
  print('z',float(a.min()),float(a.max()),float(ll.min()),float(ll.max()),float(-ll.sum()/math.log(2.)),float(-old.log2().sum()))
 q0=z.round()+m.med
 a=m.eb._likelihood(q0.movedim(1,0).flatten(1).unsqueeze(1),True)[0]
 assert abs(float(a.log().sum()-m.zlog(q0,1).sum()))<.04
 fe=Features().to(DEVICE)
 l=Semantic(fe,x,maskweight(c,b,'pred',.04),None)
 out,ry,rz=m.run(y.round(),z.round())
 y1=out.detach().requires_grad_()
 t=now()
 a,p,s=l.parts(y1);g=torch.autograd.grad((10*a+p+80*s).sum(),y1)
 print('Li loss/grad',float(a),float(p),float(s),float(g[0].abs().max()),'time',now()-t)
 print('identity',float(l(x)));print('entropy',ry.tolist(),rz.tolist())
 assert torch.isfinite(g[0]).all()
quant()
