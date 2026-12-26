"""Run Xu's SGA code with the released first quality weight and original loss."""
from base import *
from fit import seed_for, save_text, store_numpy
sys.path.insert(0,str(HERE/'lib/xu'))
from net import ScaleHyperpriorSGA
import argparse
def met(img,output):
 px=math.prod(img.shape[-2:])
 bpp=-sum(p.log2().sum() for p in output['likelihoods'].values())/px
 mse=F.mse_loss(output['x_hat'],img)*65025.
 return bpp,mse,bpp+.0018*mse
def report(rec,x):
 r,mse,rd=met(x,rec)
 return dict(bpp_likelihood=float(r),mse=float(mse),psnr=10*math.log10(65025/float(mse)),rd=float(rd))
def run(n,steps,image=None):
 torch.manual_seed(seed_for(n))
 m=ScaleHyperpriorSGA(128,192)
 ck=torch_data(HERE/'cache/bmshj2018-hyperprior-1-7eb97409.pth.tar','7eb97409f2dcdd46afdd3cab13d288b76aa787dc74cfc4794988aa7504bb71fe')
 m.load_state_dict(load_state_dict(ck))
 m=m.eval().requires_grad_(False).to(DEVICE)
 if image is None:x=Images().read([n])[0]
 else:
  with Image.open(image) as f:x=torch.from_numpy(np.array(f.convert('RGB'))).to(DEVICE).float().permute(2,0,1)[None].contiguous()/255.
 out=HERE/'runs/Author';out.mkdir(parents=True,exist_ok=True)
 with torch.no_grad():
  init=m(x,'init');metrics=report(init,x)
  print('start',n,metrics)
 y=torch.nn.Parameter(init['y'].clone());z=torch.nn.Parameter(init['z'].clone())
 opt=torch.optim.Adam([y,z],lr=.005)
 t=now();rows=[]
 for i in range(steps):
  opt.zero_grad()
  values=m(x,'sga',y,z,i,steps)
  loss=met(x,values)[-1]
  loss.backward();opt.step()
  if (i+1)%200==0 or i+1 in (1,10,50,100,steps):
   with torch.no_grad():
    q=m(x,'round',y,z)
    acc=report(q,x);acc.update(step=i+1,seconds=now()-t)
    rows.append(acc)
    print(n,'SGA',acc,flush=True)
    assert math.isfinite(acc['rd'])
 with torch.no_grad():
  store_numpy(out/(Path(n).stem+'_'+str(steps)+'.npz'),y=y.detach().cpu().numpy(),z=z.detach().cpu().numpy(),y0=init['y'].cpu().numpy(),z0=init['z'].cpu().numpy())
 save_text(out/(Path(n).stem+'_'+str(steps)+'.json'),dict(name=n,steps=steps,device=DEVICE,init=metrics,trajectory=rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--image');p.add_argument('--steps',type=int,default=2000);p.add_argument('--key',default='001114.png');o=p.parse_args()
 run(o.key,o.steps,o.image)
