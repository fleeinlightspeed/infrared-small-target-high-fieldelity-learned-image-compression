"""Audit a single, pre-selected step setting after the frames have been produced."""
from score import *
import sys
def ps(e,n):return 10*math.log10(65025*n/e)
@torch.no_grad()
def one_score(f,save=None):
 d=json.loads(f.read_text());name=d['name'];c=d['config']
 m=Model(c['arch']);cd=Coder(m)
 data=Images();x,core,b=data.read([name])
 outputs=[]
 choice=[dict(d['base'],stream=name[:6]+'_base.bin',step=0)]+d['trial']
 gt=Labels().get(name)
 for j in choice:
  packet=(f.parent/j['stream']).read_bytes()
  assert sha(packet)==j['sha']
  q,r,im,dy,k=cd.decode(packet)
  stats,objects=metrics(x,core,im,gt)
  px=stats['target_px'];droi=stats['target_sse'];dbg=stats['bg_sse']
  row=dict(name=name,step=j['step'],bytes=len(packet),dy=dy,dz=2**(.5*k),target_psnr=ps(droi,px),bg_psnr=ps(dbg,65536-px),image_psnr=ps(droi+dbg,65536),**stats)
  print(name,j['step'],len(packet),'target',round(row['target_psnr'],3),'bg',round(row['bg_psnr'],3),'px',px)
  outputs.append(row)
 if save:rows_csv(save,outputs)
if __name__=='__main__':
 f=Path(sys.argv[1]);one_score(f,Path(sys.argv[2]) if len(sys.argv)>2 else None)
