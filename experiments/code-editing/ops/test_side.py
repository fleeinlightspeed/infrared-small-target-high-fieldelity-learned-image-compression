"""Round trips and input validation without a model or any real image."""
import sys,struct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from anchor_stream import *
def reject(f,*args):
    try:f(*args)
    except ValueError:return
    raise AssertionError('bad data accepted')
def test():
    rng=np.random.default_rng(1226)
    count=0
    for h,w in [(256,256),(512,512),(31,90),(257,200)]:
        shape=h,w
        base=b'FLX1'+struct.pack('>6I',h,w,4,4,1,4)+b'\xff'*24
        for n in [0,1,2,5,12,40]:
            support=np.zeros(shape,bool)
            for _ in range(n):
                y,x=(rng.integers(k)for k in shape)
                support[max(0,y-2):y+1,max(0,x-2):x+1]=1
            if n:support[0,0]=support[-1,-1]=True
            for scale in [0.,3.,100.]:
                e=rng.normal(0,scale,shape).astype(np.float32)
                for kind in (1,3):
                    blob=pack_side(e,support,kind)
                    assert blob==pack_side(e,support,kind)
                    assert len(blob)==1+blob[-1]*((2 if max(shape)<=256 else 3)+kind)
                    out=wrap(base,blob,kind)
                    assert len(out)==len(base)+len(blob)
                    original,d,m=unwrap(out)
                    c=m.astype(bool)
                    assert original==base and not any(c[~support]) and not any(d[~c])
                    assert blob[-1]<=m.sum()<=kind*blob[-1]
                    q=(np.clip(np.rint(e*4),-128,127)*.25 if kind==1 else np.clip(np.rint(e/2),-7,7)*2)
                    assert np.array_equal(d[c],q[c])
                    count+=1
                    if len(blob)>1:reject(unpack_side,blob[1:],shape,kind)
        reject(unwrap,base[:3])
        reject(unwrap,BASE+b'\xff'*24)
        reject(wrap,base,b'\xff',3)
        reject(unpack_side,b'\x00'*(2*(layout(shape,1)[0]+1))+b'\x02',shape,1)
    a=np.zeros((256,256),np.float32)
    a[0:32:2,0:32:2]=1
    reject(pack_side,a,a>0,3)
    print('ok',count,'round trips, truncation, repetition, empty masks, borders, clipping and component limit')
if __name__=='__main__':test()
