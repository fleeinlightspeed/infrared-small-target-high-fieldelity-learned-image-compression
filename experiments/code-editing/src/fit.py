"""SGA optimization of per-image latent variables. No access to reference labels."""
from base import *
import argparse
from torch import nn
def temperature(step,steps):
 pivot=700 if steps>=2000 else 100
 return min(.5,.5*math.exp(-.001*(step-pivot)))
def sga(x,tau,gen,inv_tau=None):
 # Difference of two iid Gumbel noises has logistic distribution.
 lo=x.floor();hi=x.ceil()
 a=torch.atanh((x-lo).clamp(0.,1.-1.e-5))
 b=torch.atanh((hi-x).clamp(0.,1.-1.e-5))
 u=gen if torch.is_tensor(gen) else torch.rand(x.shape,device=x.device,dtype=x.dtype,generator=gen).clamp_(1.e-7,1.-1.e-7)
 if inv_tau is None:q=torch.sigmoid(((a-b)/tau+torch.logit(u))/tau)
 else:q=torch.sigmoid(((a-b)*inv_tau+torch.logit(u))*inv_tau)
 return lo+(hi-lo)*q
def seed_for(n):return int.from_bytes(hashlib.sha256(n.encode()).digest()[:4],'big')%2000000000
def maskweight(c,b,kind,bg):
 if kind=='pred':return c*(1-bg)+bg
 if kind=='box':return b*(1-bg)+bg
 if kind=='full':return torch.ones_like(c)
 if kind=='Z':return (.8*c+.18*F.max_pool2d(c,3,1,1)+.02*b+.002)/1.002
 raise KeyError(kind)
def store_numpy(f,**values):
 tmp=f.with_suffix('.writing')
 with tmp.open('wb') as g:np.savez_compressed(g,**values)
 tmp.replace(f)
def save_text(f,info):
 tmp=f.with_suffix('.writing');tmp.write_text(json.dumps(info,indent=1,allow_nan=False));tmp.replace(f)
def run(m,db,names,args,idx,loss_net=None):
 dz=2.**(.5*idx)
 p=HERE/'runs'/args.tag
 p.mkdir(exist_ok=True,parents=True)
 paths=[p/(n[:-4]+f'_z{idx:+d}') for n in names]
 if all(v.with_suffix('.json').is_file() for v in paths):
  print('already done',names,idx);return
 start=now();x,c,box=db.read(names)
 with torch.no_grad():
  y0,z0=m.enc(x,box)
  base,by,bz=m.run(y0.round(),z0.round())
  base_bits=by+bz
  # Optional diagnostic. Do not perturb near-deterministic zero symbols.
  frozen=(m.zlog(m.med,dz)>=-1e-7)&((z0/dz).round()==0) if args.lock else None
  if frozen is not None: print('fixed hyper symbols',int(frozen.sum()),'/',frozen.numel(),flush=True)
  bg=.04
  w=maskweight(c,box,args.mask,bg)
  lam=args.lam or (.013 if m.name in ('L','A') else .0018)/bg
  if args.method=='li':
   from losses import Semantic
   sem=Semantic(loss_net,x,w,args)
 y=y0.detach().clone().requires_grad_()
 z=z0.detach().clone().requires_grad_()
 dy=x.new_ones(len(x),1,1,1)
 params=[y,z]
 if not args.fixed:params+=[dy.requires_grad_()]
 opt=torch.optim.Adam(params,lr=args.lr,foreach=False)
 if len(names)==1: gen=torch.Generator(device=x.device).manual_seed(seed_for(names[0]))
 else:gen=torch.Generator(device=x.device).manual_seed(seed_for(''.join(names)))
 N=x.shape[2]*x.shape[3]
 history=[[] for _ in names];targets=base_bits.detach()
 check=set(int(k)for k in args.save.split(',') if k)|{args.steps}
 graph=None
 if os.environ.get('CE_GRAPH','0')=='1':
  from replay_cuda import capture_for
  graph=capture_for(m,args,y,z,dy,dz,lam,x,w,targets,sem if args.method=='li' else None,sga)
 start_opt=now()
 for i in range(args.steps):
  opt.zero_grad(set_to_none=True)
  tau=temperature(i,args.steps)
  if graph is not None:
   cost,R,D=graph.backward(y,z,dy,tau,gen)
  else:
   q=sga(y/dy,tau,gen);r=sga(z/dz,tau,gen)
   if frozen is not None:r=r.masked_fill(frozen,0.)
   rec,ry,rz=m.run(q,r,dy,dz)
   R=(ry+rz)/N
   if args.method=='li':
    if i%args.rate_every==0:
     with torch.no_grad():
      qh=(y/dy).round();rh=(z/dz).round()
      _,hy,hz=m.run(qh,rh,dy,dz,image=False)
      over=(hy+hz+40>targets)
    price=torch.where(over,args.high,args.low)
    D=sem(rec)
    cost=D+price*R
   elif args.method=='gao':
    D=((x-rec).square()*w).mean((1,2,3))*65025
    cost=lam*D+R
   else:raise ValueError(args.method)
   cost.sum().backward()
  opt.step()
  with torch.no_grad():dy.clamp_(.05,8.)
  if i+1 in check or i==0 or (i+1)%args.log==0:
   vals=torch.stack([cost.detach(),R.detach(),D.detach(),dy.detach().flatten()],dim=1).tolist()
   if not np.isfinite(vals).all():raise ArithmeticError((names,i,vals))
   time_opt=now()-start_opt
   print(args.tag,names[0],len(names),idx,i+1,round(time_opt,3),[round(v,7)for v in vals[0]],flush=True)
  if i+1 in check:
   with torch.no_grad():
    qh=(y/dy).round();rh=(z/dz).round()
    h,hy,hz=m.run(qh,rh,dy,dz)
    realD=sem(h) if args.method=='li' else ((x-h).square()*w).mean((1,2,3))*65025
    quality=((luma(x)-luma(h)).square()*(.8*c+.18*F.max_pool2d(c,3,1,1)+.02*box+.002)).sum((1,2,3))
    rec0=((luma(x)-luma(base)).square()*(.8*c+.18*F.max_pool2d(c,3,1,1)+.02*box+.002)).sum((1,2,3))
    hard=torch.stack([hy,hz,realD,quality,rec0,base_bits],1).tolist()
    assert np.isfinite(hard).all() and max(qh.abs().max(),rh.abs().max())<32000
    for j,path in enumerate(paths):
     b1,b2,d,score,score0,b0=hard[j]
     obj=(b1+b2)/N+lam*d if args.method=='gao' else d+(args.high if b1+b2+40>b0 else args.low)*(b1+b2)/N
     a=dict(step=i+1,tau=tau,soft=vals[j][0],dy=vals[j][3],dz=dz,zidx=idx,est_y=b1,est_z=b2,dist=d,objective=obj,weight_score=score,start_score=score0,base_bits=b0,time=time_opt/len(names))
     history[j].append(a)
     store_numpy(path.parent/(path.name+f'_s{i+1}.npz'),q=qh[j].short().cpu().numpy(),r=rh[j].short().cpu().numpy(),dy=np.float32(a['dy']),idx=np.int8(idx))
 for j,path in enumerate(paths):
  rec=dict(config=vars(args),name=names[j],seed=seed_for(''.join(names)),batch=names,device=DEVICE,deterministic=torch.are_deterministic_algorithms_enabled(),cuda_graph=graph is not None,results=history[j],elapsed=(now()-start)/len(names))
  save_text(path.with_suffix('.json'),rec)
def parse():
 p=argparse.ArgumentParser()
 for key,v,t in [('tag',None,str),('arch','B',str),('method','gao',str),('mask','pred',str),('steps',2000,int),('start',0,int),('n',1,int),('batch',1,int),('split','test',str),('lr',.005,float),('lam',0.,float),('log',100,int),('save','50,100,200,500,1000',str),('grid','0',str),('high',4.,float),('low',.25,float),('rate_every',1,int)]:
  p.add_argument('--'+key,default=v,type=t)
 p.add_argument('--lock',action='store_true')
 p.add_argument('--fixed',action='store_true');a=p.parse_args()
 assert a.tag and a.method in ['gao','li'] and a.arch in ['B','L']
 return a
if __name__=='__main__':
 a=parse()
 m=Model(a.arch);db=Images()
 names=(HERE/'inputs'/(a.split+'.txt')).read_text().splitlines()[a.start:a.start+a.n]
 print(vars(a),DEVICE,'torch',torch.__version__,len(names))
 loss_net=None
 if a.method=='li':
  from losses import Features
  loss_net=Features().to(DEVICE)
 for i in range(0,len(names),a.batch):
  for idx in [int(v)for v in a.grid.split(',')]:
   run(m,db,names[i:i+a.batch],a,idx,loss_net)
