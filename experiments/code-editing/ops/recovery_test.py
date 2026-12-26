"""Exercise bookkeeping of the Gao grid driver without starting GPU work."""
import contextlib,io,tempfile
from pathlib import Path
import numpy as np,grid_job as g
import check_overlap as audit
with tempfile.TemporaryDirectory()as d:
    p=Path(d)
    g.home=audit.root=p
    names=[f'{i:06d}.png' for i in range(32)]
    (p/'inputs').mkdir();(p/'inputs/test.txt').write_text('\n'.join(names)+'\n')
    root=p/'runs/L7';(root/'packets').mkdir(parents=True)
    g.os.environ['CE_STRICT']='1'
    done={-2:set(range(20)),2:set(range(1))}
    calls=[]
    def complete(k,level):return int(k)in done[level]
    def process(start,count,level,mode):
        calls.append((start,count,level,mode))
        for k in range(start,start+count):
            stem=g.prefix(names[k][:-4],level)
            assert k not in done[level]
            np.savez(root/(stem+'_s1.npz'),q=1,r=3,idx=level,dy=1.)
            if mode and k==21 and level==-2:
                return 1,'CUDA error: an illegal memory access was encountered'
            done[level].add(k)
        return 0,''
    def verified(level,first,n):
        assert all(i in done[level]for i in range(first,first+n))
        return [p/'inputs/test.txt']*(n*31)
    g.process=process;g.complete=complete;g.grid_export.list_files=verified
    with contextlib.redirect_stdout(io.StringIO()):g.run(20,-2,4,2)
    assert calls[:3]==[(20,4,-2,1),(21,1,-2,0),(22,2,-2,1)]
    assert len(done[-2])==len(done[2])==32
    audit.compare('interrupted_grid_m2_022','L7',1)
    print('passed interrupted/independent trial and next level bookkeeping')
