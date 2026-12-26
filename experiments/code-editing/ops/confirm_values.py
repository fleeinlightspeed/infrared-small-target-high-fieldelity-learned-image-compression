"""Compare the full-precision local summary with an archived run on another NumPy build."""
import math,json,sys,tarfile,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def compare(a,b,d):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k],d)
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y,d)
    elif isinstance(a,float) or isinstance(b,float):
        delta=abs(a-b)
        assert math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=1e-13,abs_tol=1e-12),(a,b)
        d.append(delta)
    else:assert a==b,(a,b)
def verify(archive,items):
    f=root/'archives'/(archive+'.tgz')
    with f.open('rb')as s:assert hashlib.file_digest(s,'sha256').hexdigest()==f.with_suffix('.tgz.sha256').read_text().split()[0]
    with tarfile.open(f)as t:
        for rel in items:
            values=[]
            compare(json.load(t.extractfile(rel)),json.loads((root/rel).read_text()),values)
            print(archive,rel,len(values),'floats, maximum absolute difference',max(values,default=0.))
if __name__=='__main__':verify(sys.argv[1],sys.argv[2:])
