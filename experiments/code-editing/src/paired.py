"""Fixed-order pairs on the same backbone. The writer never opens an annotation."""
from pack_run import *
from fit import run
from argparse import Namespace
from losses import Features
from local_z import one as run_z
LI_BG={'li02':.2,'li00':0.,'li10':1.}
def study(arch,start,n,steps,prefix,methods,save,high,mask):
 m=Model(arch);db=Images();coder=Coder(m)
 names=(HERE/'inputs/test.txt').read_text().splitlines()[start:start+n]
 fe=Features().to(DEVICE) if any(t.startswith('li') for t in methods) else None
 print('starting',DEVICE,arch,torch.__version__,torch.get_num_threads(),names[:1],n,'steps',steps,flush=True)
 for k,name in enumerate(names):
  for method in methods:
   if method=='z':
    assert arch=='L'
    run_z(m,db,coder,name,'Zlocal')
    continue
   tag=prefix+'_'+method
   cfg=Namespace(tag=tag,arch=arch,method=('gao' if method=='naive' else method),mask=mask,steps=steps,start=start,n=n,batch=1,split='test',
         lr=.005,lam=0.,log=50 if steps<1000 else 200,save=save,grid='0',high=high,low=.25,rate_every=1,lock=False,fixed=(method=="naive"))
   if method in LI_BG:
    assert mask=='pred'
    cfg.method='li'
    cfg.li_bg=LI_BG[method]
    cfg.high=high/5.
    cfg.low=.25/5.
   if mask=='Z':
    assert arch=='L' and method in ('naive','gao','li')
    cfg.matched=True
    cfg.lam=.013*501
   path=HERE/'runs'/tag/(name[:-4]+'_z+0.json')
   if path.exists():
    old=json.loads(path.read_text())['config']
    assert all(old.get(i)==v for i,v in vars(cfg).items() if i not in ('start','n','log'))
   if (path.parent/'packets'/path.name).exists():continue
   run(m,db,[name],cfg,0,fe)
   note=pack_one(m,coder,db,path,[],True)
   print('verified',tag,name, 'packet',note['trial'][-1]['size'],'base',note['base']['size'],flush=True)
  print('pair complete',k+1,'/',len(names),name,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for key,v,t in [('arch','L',str),('start',0,int),('n',1,int),('steps',100,int),('prefix','L100',str),('methods','gao,li,z',str),('save','1,5,10,25,50,75,100',str),('high',40.,float),('mask','pred',str)]:
  p.add_argument('--'+key,type=t,default=v)
 a=p.parse_args();a.methods=a.methods.split(',')
 assert all(k in ['gao','li','z','naive',*LI_BG]for k in a.methods)
 study(**vars(a))
