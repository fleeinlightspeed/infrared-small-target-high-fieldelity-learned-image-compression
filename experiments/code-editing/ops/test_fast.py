"""Compare shared encoder condition with independent synthesis, then decode in-range bytes."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fast_codec import *
from plain_edit import synth
from correction_data import Train
@torch.no_grad()
def test(n):
    routes=['A','One','Three','Block']
    if DEVICE=='cuda':
        from direct_a import memory_bound
        memory_bound()
    m=Fast(routes)
    for side in [256,512]:
        if side==256:
            train=Train()
            names=(HERE/'inputs/train.txt').read_text().splitlines()
        else:
            from native_hints import NativeData,names as nativelist
            train=NativeData()
            names=nativelist('train')
        for name in names[:n]:
            tick=now()
            x,c,b=train.read([name])
            real=m.mask(x)
            with Image.open(io.BytesIO(train.zip.read(name)if side==256 else train.src.read(name)))as im:
                a=np.array(im.convert('RGB'))
            assert x.equal(to_model(a))
            assert real.equal(c)
            y,z=m.m.enc(x,b)
            q,r=y.round(),z.round()
            original,check,_=wire.encode(m.net,x,(side,side),MODE,m.tmp)
            assert check.equal(q)
            pixels=wire.decode(m.net,original,MODE,m.tmp)[1]
            l=luma(pixels)[0,0].cpu().numpy()
            err=(luma(x)-luma(synth(m.m,q,r)))[0,0].cpu().numpy()
            for route in routes:
                raw=m.send(x,real,route)
                ref,d,idx=(separate if route=='Block'else unwrap)(raw)
                assert ref==original
                if route=='Block':
                    assert attach(original,block_side(err,c[0,0].cpu().numpy(),20))==raw
                elif route!='A':
                    k=EXTRA[route]
                    assert wrap(original,pack_side(err,c[0,0].cpu().numpy(),k),k)==raw
                yhat=m.receive(raw)
                assert np.array_equal(yhat,np.clip(l+d,0.,255.))
                print(name,route,len(raw),sha(raw),int(idx.sum()),'elapsed',now()-tick,flush=True)
if __name__=='__main__':test(int(sys.argv[1])if len(sys.argv)>1 else 1)
