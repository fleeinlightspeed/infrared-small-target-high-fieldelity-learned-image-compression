"""Create and validate streams. Actual size and predicted losses only, no labels."""
from pack import *
from fit import save_text
import argparse
def score_prediction(x,c,b,recon):
 err=(luma(x)-luma(recon)).square()
 w=.8*c+.18*F.max_pool2d(c,3,1,1)+.02*b+.002
 return dict(score=(w*err).sum().item(),core=(c*err).sum().item(),all_sse=err.sum().item())
def check_base(m,cd,x,c,b):
 y,z=m.enc(x,b);q=y.round();r=z.round()
 t=now();f,recon=cd.checked(q,r);tt=now()-t
 return f,dict(size=len(f),sha=sha(f),time=tt,**score_prediction(x,c,b,recon))
@torch.no_grad()
def pack_one(m,cd,db,path,steps,do_all):
 tag=path.parent.name
 rec=json.loads(path.read_text());cfg=rec['config'];name=rec['name']
 out=path.parent/'packets';out.mkdir(exist_ok=True)
 x,c,box=db.read([name]);stem=name[:-4]
 base,base_info=check_base(m,cd,x,c,box)
 bp=out/(stem+'_base.bin')
 if bp.exists():assert bp.read_bytes()==base
 else:bp.write_bytes(base)
 trial=[]
 for r in rec['results']:
  if not (do_all or r['step'] in steps or r['step']==cfg['steps']):continue
  code=path.stem+'_s'+str(r['step'])
  q,z,dy,idx=read_npz(path.with_name(code+'.npz'))
  t=now()
  f,im=cd.checked(q,z,dy,idx,not cfg['fixed'])
  extra=now()-t
  (out/(code+'.bin')).write_bytes(f)
  metrics=score_prediction(x,c,box,im)
  assert abs(metrics['score']-r['weight_score'])<max(.25,.001*metrics['score']),(name,r['weight_score'],metrics['score'])
  trial.append(dict(**r,**metrics,stream=code+'.bin',sha=sha(f),size=len(f),packtime=extra))
 note=dict(name=name,config=cfg,base=base_info,trial=trial)
 save_text(out/path.name,note)
 print(tag,stem,base_info['size'],'->',[(v['step'],v['size'],round(v['dy'],3))for v in trial],flush=True)
 return note
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('jobs',nargs='+')
 p.add_argument('--all',action='store_true')
 p.add_argument('--steps',nargs='+',type=int,default=[])
 a=p.parse_args()
 data=Images();m=None
 for n in a.jobs:
  for rec in sorted((HERE/'runs'/n).glob('*_z*.json')):
   arch=json.loads(rec.read_text())['config']['arch']
   if not m or arch!=m.name:
    m=Model(arch);cd=Coder(m)
   pack_one(m,cd,data,rec,a.steps,a.all)
