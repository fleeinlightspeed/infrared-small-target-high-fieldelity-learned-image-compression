"""Compare equal-length records on fixed training predictions, never use test data or annotations."""
import zipfile,json,zlib,hashlib,time
from pathlib import Path
from PIL import Image
from anchor_stream import unpack_side
from block_stream import block_side,recover
from scipy.ndimage import label
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
FOLDER=ROOT/'runs/extraA'
LIMITS=[0,7,10,13,16,20,25,32,48,64,100000]
def train():
    source=ROOT/'inputs/correction'
    sealed=(source/'train_predictions.z').read_bytes()
    assert hashlib.sha256(sealed).hexdigest()==json.loads((source/'inputs.json').read_text())['cues']
    allm=json.loads(zlib.decompress(sealed))
    names=(ROOT/'inputs/train.txt').read_text().splitlines();assert names==list(allm)and len(names)==663
    folder=FOLDER/'block_fit';folder.mkdir(exist_ok=True)
    data=[];t0=time.perf_counter()
    with zipfile.ZipFile(source/'train.zip')as z:
        for i,name in enumerate(names):
            stem=name[:-4]
            with z.open(name)as fd,Image.open(fd)as im:p=np.asarray(im.convert('RGB')).astype(np.float32)/255.
            x=((.299*p[:,:,0]+.587*p[:,:,1])+.114*p[:,:,2])*255.
            y=np.load(ROOT/'scratch/extraA/train'/(stem+'.npy'),allow_pickle=False)
            checked=json.loads((FOLDER/'train'/(stem+'.json')).read_text())
            assert hashlib.sha256(y.tobytes()).hexdigest()==checked['recon']
            c=np.zeros((256,256),bool);c.flat[allm[name]]=True
            assert int(c.sum())==checked['pred']
            idx=label(c,np.ones((3,3)))[0]
            areas=np.bincount(idx.ravel())[1:]
            ref=(FOLDER/'train'/(stem+'_3.bin')).read_bytes()
            correction,_=unpack_side(ref,x.shape,3)
            def sse(v):return float(np.sum((np.clip(y+v,0,255)[c].astype(float)-x[c].astype(float))**2))
            results={};errors=[]
            for threshold in LIMITS:
                key=tuple(areas<=threshold)
                if key not in results:
                    b=block_side(x-y,c,threshold)
                    assert len(b)==len(ref) and b[-1]==len(areas)
                    d,m=recover(b,x.shape)
                    results[key]=sse(d)
                errors.append(results[key])
            data.append(dict(name=name,pixels=int(c.sum()),baseline=sse(0.),three=sse(correction),block=errors))
            if i%128==0:print(i+1,name,round(time.perf_counter()-t0,3),flush=True)
    base=sum(r['baseline']for r in data)
    three=sum(r['three']for r in data)
    scores=np.asarray([r['block']for r in data]).sum(0)
    best=int(scores.argmin())
    doc=dict(n=len(names),limits=LIMITS,limit=LIMITS[best],scores=scores.tolist(),three=three,base=base,rows=data)
    (folder/'fit.json').write_text(json.dumps(doc,allow_nan=False))
    print('frozen limit',LIMITS[best],'three',10*np.log10(base/three),'block',10*np.log10(base/scores),flush=True)
if __name__=='__main__':train()
