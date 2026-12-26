from pathlib import Path
import sys,struct
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from block_stream import *
def test():
    rng=np.random.default_rng(1112)
    count=0
    for shape in [(256,256),(512,512),(1,2),(70,34)]:
        base=BASE+struct.pack('>6I',*shape,4,4,1,1)+b'a'*12
        for case in range(5):
            core=np.zeros(shape,bool)
            if case:
                core[0,0]=core[-1,-1]=1
                for _ in range(16):
                    y,x=[rng.integers(0,k)for k in shape]
                    core[y:y+case,x:x+case]=1
            a=rng.normal(0,4,shape).astype('f')
            for limit in (0,9,16,999999):
                b=block_side(a,core,limit)
                assert b[-1]==label(core,np.ones((3,3)))[1]
                assert b==block_side(a,core,limit)
                stream=attach(base,b);ref,d,m=separate(stream)
                assert ref==base and np.array_equal(d!=0,m)
                assert len(b)==1+b[-1]*(5 if max(shape)<=256 else 6)
                assert np.all((a*d)[m>0]>=0)
                count+=1
    for small in (True,False):
        for sample in range(100):
            signal=rng.normal(size=len(SUPPORT[small])).astype(np.float32)*rng.uniform(0,8)
            q=encode_values(signal,small)
            flag,x=decode_values(q)
            assert flag==small and 0<=q<2**24
            assert np.all(signal*x>=0)
            assert x.shape==signal.shape
            if not small:assert len(np.unique(np.abs(x)))==1
            if small:assert len(np.unique(np.abs(x)))<=2
    print('checked',count,'frames and 200 value records')
if __name__=='__main__':test()
