"""Bound each process to a short subset of the exact gridstudy.py trials."""
from fit import run
from pack_run import *
import gc
from argparse import Namespace
GRID=(0,-1,1,-2,2,-3,3)
STOPS='1,5,10,25,50,75,100,200,500,700,701,1000,1500'
def study(arch,tag,start,n,save,level):
    m=Model(arch);data=Images();codec=Coder(m)
    cfg=Namespace(tag=tag,arch=arch,method='gao',mask='pred',steps=2000,start=start,n=n,
        batch=1,split='test',lr=.005,lam=0.,log=200,save=save,grid=','.join(map(str,GRID)),
        high=4.,low=.25,rate_every=1,lock=False,fixed=False)
    names=(HERE/'inputs/test.txt').read_text().splitlines()[start:start+n]
    assert len(names)==n
    print('grid',arch,tag,len(names),'images',DEVICE,'strict',torch.are_deterministic_algorithms_enabled(),flush=True)
    assert level in GRID
    for i in (level,):
        for k,name in enumerate(names):
            f=HERE/'runs'/tag/(name[:-4]+f'_z{i:+d}.json')
            if f.exists():
                old=json.loads(f.read_text())['config']
                assert all(old.get(key)==value for key,value in vars(cfg).items()if key not in ('start','n','log'))
            if not (f.parent/'packets'/f.name).exists():
                run(m,data,[name],cfg,i)
                pack_one(m,codec,data,f,[],True)
            print('grid complete',i,k+1,'/',len(names),name,flush=True)
        if getattr(m,'replay_graphs',None):
            sync();m.replay_graphs.clear();gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arch',choices=['L','B'],required=True);p.add_argument('--tag',required=True)
    p.add_argument('--start',type=int,default=0);p.add_argument('--n',type=int,default=1);p.add_argument('--save',default=STOPS)
    p.add_argument('--level',type=int,choices=GRID,required=True)
    study(**vars(p.parse_args()))
