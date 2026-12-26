"""One-sided instance loss on training examples. No teacher in the codec."""
import torch
import numpy as np
from scipy.ndimage import label, find_objects
STRENGTH={'N':.25,'O':1.}
TEACHER='043a6d9bf23d7d55679f6d53514eade6f85fd8bec2f3faacd04d7870b7f6dc6b'
def components(masks):
    items=[]
    for m in masks:
        lab,n=label(m[0].numpy(),np.ones((3,3)))
        assert n>0
        objects=[]
        for i,sl in enumerate(find_objects(lab),1):
            y,x=np.where(lab[sl]==i)
            objects.append((y+sl[0].start)*lab.shape[1]+(x+sl[1].start))
        items.append(objects)
    out=np.full((len(items),max(map(len,items)),max(len(a) for t in items for a in t)),-1,np.int64)
    for i,objs in enumerate(items):
        for j,idx in enumerate(objs):
            out[i,j,:len(idx)]=idx
    idx=torch.from_numpy(out)
    assert torch.equal((idx>=0).sum((1,2)),masks.sum((1,2,3)))
    return idx

def flipcode(dims):
    return int(2 in dims)+2*int(3 in dims)

def fields(xhat,x,roi,coords,dims):
    # Components keep their original identity through four possible flips.
    delta=xhat.clamp(0,1)-x
    dy=(.299*delta[:,0]+.587*delta[:,1]+.114*delta[:,2]).square()
    region=roi[:,0]
    if dims:
        rev=[k-1 for k in dims]
        dy,region=dy.flip(rev),region.flip(rev)
    valid=coords>=0
    idx=coords.clamp_min(0).flatten(1)
    def gather(t):
        return t.flatten(1).gather(1,idx).view_as(coords)
    sse=(gather(dy)*valid).sum(2)
    hits=((gather(region)>0)&valid).any(2)
    count=valid.sum(2)
    return sse/count.clamp_min(1),hits,count

def guard_loss(rd,out,im,mask,roi,coords,dims,reference,alpha):
    # Keep L's original RGB distortion, pixel weights, bpp and detached rescaling.
    orig=rd(out,im,mask)
    xhat=out['x_hat']
    mse,hits,areas=fields(xhat,im,roi,coords,dims)
    gap=mse-reference.detach()
    # Area times positive MSE difference = excess squared error per instance.
    excess=(gap.relu()*hits*areas).sum(1)
    pix=im.shape[-1]*im.shape[-2]
    nt=mask.sum((1,2,3))
    r=((pix-nt)/nt.clamp_min(rd.target_min_pixels)).clamp_max(rd.target_ratio_max)
    r=torch.where(nt>0,r,torch.ones_like(r))
    diff=(xhat-im).square()
    tgt=(diff*mask).mean((1,2,3))
    bg=(diff*(~mask)).mean((1,2,3))
    bonus=alpha*r*excess/pix
    total=bg+r*tgt+bonus
    scale=((bg+tgt)/(total+rd.eps)).detach()
    loss=rd.beta*orig['bpp_loss']+rd.lmbda_bg*255**2*(scale*total).mean()
    stats=torch.stack([(areas>0).sum(),hits.sum(),(hits&(gap>0)).sum(),
                       (scale*bonus).sum()*rd.lmbda_bg*255**2]).detach()
    return loss,orig,stats
