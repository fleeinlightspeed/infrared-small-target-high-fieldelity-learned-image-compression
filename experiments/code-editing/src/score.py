"""Offline metrics after stream choices. No ground truth enters encoding or candidate selection."""
from pack_run import *
import csv
from scipy.ndimage import maximum_filter
def rows_csv(path,rows):
 assert rows
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
class Labels:
 def __init__(self):
  self.arc=zipfile.ZipFile(HERE/'inputs/gt.zip')
 def get(self,name):
  with Image.open(io.BytesIO(self.arc.read(name)))as im:
   return np.array(im.convert('L'))>0
def metrics(x,c,im,mask):
 err=(luma(x).cpu().numpy().astype(float)[0,0]-luma(im).cpu().numpy().astype(float)[0,0])**2
 assert np.isfinite(err).all()
 core=c[0,0].cpu().numpy().astype(bool)
 labels,count=label(mask,np.ones((3,3)))
 assert count>0
 objects=[]
 for j,sl in enumerate(find_objects(labels),1):
  t=labels[sl]==j
  objects.append(dict(obj=j,area=int(t.sum()),mse=float(err[sl][t].mean()),hit=int((core[sl]&t).any())))
 return dict(target_px=int(mask.sum()),target_sse=err[mask].sum(),bg_sse=err[~mask].sum(),object_count=count,instance_mse_sum=sum(a['mse']for a in objects),small_count=sum(a['area']<=16 for a in objects),small_mse_sum=sum(a['mse']for a in objects if a['area']<=16),miss_count=sum(a['hit']==0 for a in objects),miss_mse_sum=sum(a['mse']for a in objects if a['hit']==0)),objects
def select(grouped):
 # Selection depends only on quantized rate, decoder losses and prediction. No labels.
 final=[];all_s=[];packets=grouped[0][0].parent
 for path,meta in grouped:
  for trial in meta['trial']:
   if trial['step']==meta['config']['steps']:final.append(trial)
   all_s.append(trial)
 base=dict(grouped[0][1]['base'],step=0,dy=1.,dz=1.,zidx=0,stream=grouped[0][1]['name'][:-4]+'_base.bin',packtime=0,objective=0)
 assert all(a['base']['sha']==base['sha'] for _,a in grouped)
 nat=min(final,key=lambda r:r['objective'])
 admissible=[r for r in all_s if r['size']<=base['size'] and r['all_sse']<=1.01*base['all_sse']]
 safe=min([base]+admissible,key=lambda r:(r['score'],r['size']))
 choices={'base':base,'raw':nat,'cap':safe}
 if len(final)>1 and any(r['zidx']==0 for r in final):choices['dz1']=next(r for r in final if r['zidx']==0)
 return choices
def evaluate(tag,limit=0):
 folder=HERE/'runs'/tag
 packs=folder/'packets'
 groups={}
 for path in sorted(packs.glob('*_z*.json')):
  info=json.loads(path.read_text())
  assert info['config']['tag']==tag and info['config']['split']=='test'
  groups.setdefault(info['name'],[]).append((path,info))
 data=Images();out=[];obj=[]
 names=(HERE/'inputs/test.txt').read_text().splitlines()
 selection={}
 for name in names:
  if name not in groups:continue
  group=groups[name]
  if len(group)!=len(group[0][1]['config'].get('grid','0').split(',')):continue
  selection[name]=select(group)
  if limit and len(selection)>=limit:break
 assert selection,'no complete test samples'
 save_text(folder/'chosen.json',selection)
 labels=Labels()
 arch=next(iter(groups.values()))[0][1]['config']['arch']
 m=Model(arch);cd=Coder(m)
 with torch.no_grad():
  for n,(name,choices) in enumerate(selection.items()):
   x,c,b=data.read([name])
   base=choices['base'];gt=labels.get(name);cache={}
   for kind,r in choices.items():
    payload=(packs/r['stream']).read_bytes()
    assert sha(payload)==r['sha'] and len(payload)==r['size']
    if r['sha'] not in cache:
     q,z,im,dy,i=cd.decode(payload)
     assert float(np.float32(r['dy']))==dy and r['zidx']==i
     assert abs(score_prediction(x,c,b,im)['score']-r['score'])<.05
     cache[r['sha']]=metrics(x,c,im,gt)
    row,objs=cache[r['sha']]
    out.append(dict(tag=tag,arch=arch,name=name,kind=kind,step=r['step'],bytes=len(payload),dy=r['dy'],dz=r['dz'],seconds=r['time'],delta_bytes=len(payload)-base['size'],baseline=int(r['sha']==base['sha']),sha=r['sha'],**row))
    for ob in objs:obj.append(dict(tag=tag,name=name,kind=kind,**ob))
   if n%10==0:print('verified',name,len(cache),flush=True)
 rows_csv(folder/'results.csv',out);rows_csv(folder/'objects.csv',obj)
 print('finished',tag,len(selection),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('jobs',nargs='+');p.add_argument('--limit',type=int,default=0)
 a=p.parse_args()
 for tag in a.jobs:evaluate(tag,a.limit)
