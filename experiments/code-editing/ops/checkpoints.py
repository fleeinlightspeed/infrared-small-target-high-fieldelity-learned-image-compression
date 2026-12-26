"""Compare any two method runs on the intersection of their time points and images."""
from analyze import *
import argparse
def validate(left,right,dest,count=0):
    a,b=[run/t for t in [left,right]]
    common=[]
    for name in (root/'inputs/test.txt').read_text().splitlines():
        f=name[:-4]+'_z+0.json'
        if not all((p/'packets'/f).exists() for p in (a,b)):continue
        common.append((name,f))
        if count and len(common)==count:break
    assert common and (not count or len(common)==count)
    rows=[]
    for name,f in common:
        ra,rb=[json.loads((p/'packets'/f).read_text())for p in (a,b)]
        assert ra['name']==rb['name']==name and ra['base']['sha']==rb['base']['sha']
        s={r['step']:r for r in rb['trial']}
        for r in ra['trial']:
            k=r['step']
            if k not in s:continue
            u=s[k]
            states=[np.load(p/(Path(t['stream']).stem+'.npz'),allow_pickle=False)for p,t in ((a,r),(b,u))]
            da,db=states
            main=int(np.count_nonzero(da['q']!=db['q']))
            hyper=int(np.count_nonzero(da['r']!=db['r']))
            dy=float(db['dy']-da['dy'])
            wire=[(p/'packets'/t['stream']).read_bytes()for p,t in ((a,r),(b,u))]
            assert all(hashlib.sha256(c).hexdigest()==d['sha']for c,d in zip(wire,(r,u)))
            same=(wire[0]==wire[1])
            if same:assert main==hyper==dy==0 and r['dz']==u['dz']
            rows.append(dict(name=name,left=left,right=right,step=k,match=int(same),q_differences=main,r_differences=hyper,dy_delta=dy,bytes_a=r['size'],bytes_b=u['size'],score_a=r['score'],score_b=u['score']))
    output(root/'checks'/(dest+'.csv'),rows)
    print(left,right,len(common),'frames',len(rows),'packets',sum(r['match']for r in rows),'exact')
    if any(not r['match'] for r in rows):raise ValueError(next(r for r in rows if not r['match']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['left','right','dest']:p.add_argument(k)
    p.add_argument('--count',type=int,default=0);validate(**vars(p.parse_args()))
