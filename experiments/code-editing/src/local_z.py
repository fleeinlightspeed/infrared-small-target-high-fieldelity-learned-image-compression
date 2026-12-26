"""Re-run the previous, fixed Z baseline on the same device as the SGA trials."""
from pack_run import *
from balance import Balance
@torch.no_grad()
def one(m,db,cd,name,tag):
 out=HERE/'runs'/tag/'packets';out.mkdir(parents=True,exist_ok=True)
 stem=name[:-4];dst=out/(stem+'_z+0.json')
 if dst.exists():return
 x,c,b=db.read([name])
 t=now();s=Balance(m.net,x,b,c.bool(),cd.tmp)
 pkt,q,stats=s.run(16,16,.3,.002,0)
 timing=now()-t
 y,z=m.enc(x,b)
 start,base=check_base(m,cd,x,c,b)
 rec,im=cd.checked(q,z.round())
 assert pkt==rec and s.frame==start and len(rec)<=len(start)
 (out/(stem+'_base.bin')).write_bytes(start)
 code=stem+'_Z.bin';(out/code).write_bytes(rec)
 trial=dict(step=16,time=timing,sha=sha(rec),size=len(rec),stream=code,dy=1.,dz=1.,zidx=0,objective=stats['objective_change'],**score_prediction(x,c,b,im))
 save_text(dst,dict(name=name,config=dict(arch='L',method='Z',tag=tag,split='test',steps=16),base=base,trial=[trial],trace=stats))
 print(tag,name,base['size'],len(pkt),stats['edits'],timing,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--start',type=int,default=0);p.add_argument('--n',type=int,default=1)
 p.add_argument('--tag',default='Zlocal')
 a=p.parse_args()
 m=Model('L');db=Images();cd=Coder(m)
 for n in (HERE/'inputs/test.txt').read_text().splitlines()[a.start:a.start+a.n]:
  one(m,db,cd,n,a.tag)
