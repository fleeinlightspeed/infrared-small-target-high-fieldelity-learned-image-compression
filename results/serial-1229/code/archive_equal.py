"""Compare text & numeric cells, recording strict hashes and max difference."""
from report import ROOT,read,save_csv
from check_legacy import hashfile
from pathlib import Path
import sys,csv,math
def compare(p,q):
    matrices=[]
    for f in (p,q):
        with f.open(encoding='utf-8-sig') as stream:
            matrices.append(list(csv.reader(stream)))
    a,b=matrices
    assert len(a)==len(b) and a[0]==b[0],(p,q,'rows/headers')
    diffs=[];num=0
    for i,(u,v) in enumerate(zip(a,b)):
        assert len(u)==len(v)
        for j,(x,y) in enumerate(zip(u,v)):
            num+=1
            if x==y:continue
            try:z,t=float(x),float(y)
            except ValueError:raise ValueError((p,q,i,j,x,y))
            assert math.isclose(z,t,rel_tol=1e-10,abs_tol=1e-10),(p,q,i,j,x,y)
            diffs.append(abs(z-t))
    return dict(file=p.name,reference=hashfile(q),actual=hashfile(p),same_file=hashfile(p)==hashfile(q),
                rows=len(a)-1,cells=num,different_cells=len(diffs),max_abs=max(diffs,default=0.))
def run(folder,archive):
    results=[]
    for p in sorted(folder.glob('*.csv')):
        if p.name=='comparison.csv':continue
        results.append(compare(p,archive/p.name))
    save_csv(folder/'comparison.csv',results)
    print(len(results),'tables',sum(r['rows'] for r in results),'rows,',sum(r['different_cells'] for r in results),
          'cells differ, worst',max(r['max_abs'] for r in results))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))

