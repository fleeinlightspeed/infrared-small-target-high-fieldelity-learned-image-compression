"""Build prompt maps from predictions only. L and M use binary maps with K’s dropout schedule. K drops whole components before merging."""
from pathlib import Path
import json,zlib,math
import numpy as np
from scipy.ndimage import label,find_objects,binary_dilation
import torch
HERE=Path(__file__).resolve().parent
DROP=.15
def read(name):
    return json.loads(zlib.decompress((HERE/name).read_bytes()))

def expand(a):
    mid=(a.start+a.stop)/2
    half=max(8,.75*(a.stop-a.start))
    return slice(max(0,math.floor(mid-half)),min(256,math.ceil(mid+half)))

class Regions:
    def __init__(self,paths,split,g):
        self.g=g
        cache=torch.load(HERE/(split+'_maps.pt'),weights_only=True)
        assert cache['names']==[p.name for p in paths]
        self.binary=cache['adaptive']
        self.parts=[]
        if g=='I': return
        digest,cores=read('cores.z')
        ref,boxes=read('pred.z')
        assert digest==ref and cores.keys()==boxes.keys()
        for p in paths:
            m=np.zeros((256,256),bool)
            m.flat[cores[p.name]]=True
            lab,_=label(m,np.ones((3,3)))
            items=[]
            for k,(y,x) in enumerate(find_objects(lab),1):
                assert [x.start,y.start,x.stop,y.stop]==boxes[p.name][k-1]
                r=(expand(y),expand(x))
                core=lab[r]==k
                patch=np.full(core.shape,3,np.uint8)
                patch[binary_dilation(core,structure=np.ones((3,3)))]=6
                patch[core]=10
                items.append((r,patch))
            assert len(items)==len(boxes[p.name])
            self.parts.append(items)
        self.full=self.render()
        assert torch.equal(self.full>0,self.binary)
    def render(self,rng=None):
        result=np.zeros(tuple(self.binary.shape),np.uint8)
        self.dropped=0
        for i,entries in enumerate(self.parts):
            for r,patch in entries:
                if rng is not None and rng.random()<DROP:
                    self.dropped+=1
                    continue
                dest=result[i,0][r]
                np.maximum(dest,patch,out=dest)
        return torch.from_numpy(result)
    def get(self,epoch=None,device='cuda'):
        if self.g=='I':
            return self.binary.to(device,torch.float32)
        scaled=self.full
        if self.g in ('K','L','M') and epoch is not None:
            scaled=self.render(np.random.default_rng(73642+epoch))
        if self.g in ('L','M'):
            return (scaled>0).to(device,torch.float32)
        return scaled.to(device,torch.float32)/10.
