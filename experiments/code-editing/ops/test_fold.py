import sys,struct
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fold_stream import *
def check():
    rng=np.random.default_rng(12262026)
    tests=0
    for size in (256,512):
        frame=BASE+struct.pack('>6I',size,size,4,4,1,1)+b'a'*14
        for b in GRID:
            for edge in [False,True]:
                for count in [0,1,8]:
                    core=np.zeros((size,size),bool)
                    if count:core[0,0]=core[-1,-1]=True
                    for _ in range(count):
                        y,x=rng.integers(0,size,2)
                        core[y:y+4,x:x+6]=1
                    gray=rng.integers(0,256,core.shape).astype('f')
                    y=gray+rng.normal(0,2,gray.shape).astype('f')
                    cfg=dict(bits=b,texture=edge,step=3,coef=[2.,-.5,.1,0])
                    side=encode_fold(gray,core,cfg)
                    assert len(side)==1+(5 if size==256 else 6)*label(core,np.ones((3,3)))[1]
                    assert encode_fold(gray,core,cfg)==side
                    buf=wrap_fold(frame,side)
                    raw,s=parts_fold(buf)
                    assert raw==frame and side==s
                    r,m=restore(s,y,cfg)
                    assert np.isfinite(r).all()and np.max(np.abs(r))<2.61
                    assert not np.any(r[m==0])
                    truth,r2=restore(s,gray,cfg,True)
                    assert np.array_equal(m,r2)
                    assert (np.abs(truth)<=1.0001).all()
                    d,t=restore(s,y,cfg,True)
                    assert np.all((d+y)[t>0].round().astype(int)%3==1)
                    assert np.all((d+y)[t>0].round().astype(int)//3%(1<<b)==gray[t>0].astype(int)//3%(1<<b))
                    tests+=1
    print('verified',tests,'synthetic 256/512 modulo packet roundtrips')
if __name__=='__main__':check()
