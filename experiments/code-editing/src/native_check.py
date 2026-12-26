"""Smoke test on training inputs only. Verify native geometry and both packet markers."""
from native import *
@torch.no_grad()
def check():
    db=NativeData()
    m=Model('L');cd=NativeCoder(m)
    file=names('train')[0]
    x,c,b=db.read([file])
    y,z=m.enc(x,b)
    q,r=y.round(),z.round()
    basic,chart=cd.checked(q,r)
    ref,rec,_=wire.decode(m.net,basic,MODE,cd.tmp)
    assert ref.equal(q) and torch.equal(rec,chart)
    wrapped,chart2=cd.checked(q,r,1.,0,True)
    assert wrapped[9:]==basic[4:] and torch.equal(chart,chart2)
    adaptive,changed=cd.checked(q,r,1.125,0,True)
    task=Large(m.net,x,b,c.bool(),cd.tmp)
    assert task.frame==basic
    values=task.details(q)
    assert abs(values[1].item()-score_prediction(x,c,b,chart)['all_sse'])<=1.
    print('native',file,tuple(x.shape),int(c.sum()),int(b.sum()),tuple(q.shape),tuple(r.shape),
          len(basic),len(wrapped),len(adaptive),'verified CPU or CUDA with no annotations')
if __name__=='__main__':check()
