"""Read previously selected FLX1 frames back on the original device, with no GT."""
from pack_run import *

@torch.no_grad()
def read_indices(start,n):
    assert DEVICE=='cuda' and torch.are_deterministic_algorithms_enabled()
    names=(HERE/'inputs/test.txt').read_text().splitlines()[start:start+n]
    assert n==len(names)
    model=Model('L');cd=Coder(model);data=Images()
    out=HERE/'runs/indices'
    out.mkdir(parents=True,exist_ok=True)
    packet=HERE/'runs/Zlocal/packets'
    for i,name in enumerate(names):
        stem=name[:-4]
        if (out/(stem+'.json')).exists():
            assert (out/(stem+'.npz')).exists()
            continue
        meta=json.loads((packet/(stem+'_z+0.json')).read_text())
        raw=meta['trial'][0];base=meta['base']
        origin=(packet/(stem+'_base.bin')).read_bytes()
        selected=(packet/raw['stream']).read_bytes()
        assert sha(origin)==base['sha'] and sha(selected)==raw['sha']
        x,c,b=data.read([name])
        y,z=model.enc(x,b)
        q0,r0,u,dy,dz=cd.decode(origin)
        assert dy==1. and dz==0 and q0.equal(y.round()) and r0.equal(z.round())
        q1,r1,v,dy,dz=cd.decode(selected)
        assert dy==1. and dz==0 and r0.equal(r1)
        assert int((q0!=q1).sum())==meta['trace']['edits']
        assert abs(score_prediction(x,c,b,u)['score']-base['score'])<.05
        assert abs(score_prediction(x,c,b,v)['score']-raw['score'])<.05
        near=F.max_pool2d(b,16)
        padded=F.max_pool2d(near,3,stride=1,padding=1)
        dst=out/(stem+'.npz')
        for t in (q0,q1,r0):assert t.short().float().equal(t)
        arr=lambda t:t[0].short().cpu().numpy()
        np.savez_compressed(dst,q=arr(q0),z=arr(r0),Z=arr(q1),box=arr(near),adjacent=arr(padded))
        save_text(out/(stem+'.json'),dict(name=name,base=base['sha'],Z=raw['sha'],sha=sha(dst.read_bytes())))
        if (i+1)%16==0:print('decoded L and Z',i+1,n,name,flush=True)
    print('verified',start,n,'frames',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--n',type=int,required=True)
    a=p.parse_args()
    read_indices(a.start,a.n)
