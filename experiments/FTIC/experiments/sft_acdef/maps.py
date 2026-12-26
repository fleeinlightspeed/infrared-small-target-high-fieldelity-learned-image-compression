from train import HERE, images, get_image, save, sha
import numpy as np
import torch
from scipy.ndimage import label,find_objects
from MSHNet import MSHNet

def boxes(m,minimum):
    comp,n=label(m,np.ones((3,3)))
    result=np.zeros_like(m)
    def expand(r):
        mid=(r.start+r.stop)/2
        half=max(minimum/2,(r.stop-r.start)*.75)
        return slice(max(0,int(np.floor(mid-half))),min(256,int(np.ceil(mid+half))))
    for y,x in find_objects(comp):
        result[expand(y),expand(x)]=True
    assert not (m & ~result).any()
    return result

@torch.no_grad()
def prepare():
    torch.set_num_threads(3)
    path=HERE/'NUDT.pt'
    assert sha(path)=='16df487cba46577d8ace25e6a114e9310e86040ee79337a03fafeb83ccf6a0fa'
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype('float64')),type(np.dtype('float32'))]):
        ck=torch.load(path,weights_only=True,map_location='cpu')
    net=MSHNet(3)
    net.load_state_dict({k.removeprefix('module.'):v for k,v in ck.get('state_dict',ck).items()})
    net.cuda().eval()
    for split in ['train','test']:
        paths=images(split)
        predictions=[]
        for i in range(0,len(paths),16):
            x=torch.stack([get_image(p) for p in paths[i:i+16]]).cuda().float()/255
            x=(x-x.new_tensor([.485,.456,.406])[:,None,None])/x.new_tensor([.229,.224,.225])[:,None,None]
            p=net(x,True)[1].sigmoid()
            assert p.shape==(len(x),1,256,256)
            predictions.extend((p[:,0]>.5).cpu().numpy())
        result=dict(names=[p.name for p in paths])
        for key,size in [('fixed',0),('adaptive',16)]:
            masks=torch.from_numpy(np.stack([boxes(m,size) for m in predictions]))[:,None]
            print(split,key,len(masks),masks.float().mean().item(),masks.flatten(1).any(1).sum().item(),flush=True)
            result[key]=masks
        assert (result['adaptive']>=result['fixed']).all()
        save(result,HERE/(split+'_maps.pt'))

if __name__=='__main__':
    prepare()
