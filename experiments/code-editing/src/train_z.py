"""Fixed Z policy on training inputs, without loading any labels."""
from local_z import *
@torch.no_grad()
def screen(n,tag):
    m=Model('L');db=Images();cd=Coder(m)
    paths=HERE/'runs'/tag/'packets';paths.mkdir(parents=True,exist_ok=True)
    for name in (HERE/'inputs/train.txt').read_text().splitlines()[:n]:
        path=paths/(name[:-4]+'_z+0.json')
        if path.exists():continue
        x,c,b=db.read([name]);t=now()
        policy=Balance(m.net,x,b,c.bool(),cd.tmp)
        packet,index,note=policy.run(16,16,.3,.002,0)
        elapsed=now()-t
        _,z=m.enc(x,b)
        original,meta=check_base(m,cd,x,c,b)
        actual,im=cd.checked(index,z.round())
        assert original==policy.frame and actual==packet and len(actual)<=len(original)
        key=name[:-4]+'_Z.bin'
        (paths/(name[:-4]+'_base.bin')).write_bytes(original)
        (paths/key).write_bytes(actual)
        trial=dict(step=16,time=elapsed,sha=sha(actual),size=len(actual),stream=key,
            dy=1.,dz=1.,zidx=0,objective=note['objective_change'],**score_prediction(x,c,b,im))
        cfg=dict(arch='L',method='Z',tag=tag,split='train',steps=16)
        save_text(path,dict(name=name,config=cfg,base=meta,trial=[trial],trace=note))
        print('training Z',name,len(original),len(actual),note['edits'],elapsed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=16)
    p.add_argument('--tag',default='TrainZ')
    screen(**vars(p.parse_args()))
