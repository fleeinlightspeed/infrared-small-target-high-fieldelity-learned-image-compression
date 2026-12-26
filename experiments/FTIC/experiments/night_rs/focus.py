"""Guard a larger fraction of target excess SSE. Visibility uses train GT only."""
import numpy as np
import torch
from guard import fields, label, find_objects

def visibility(x, gt, coords):
    weights=np.zeros(tuple(coords.shape[:2]),np.float32)
    for b,(im,mask) in enumerate(zip(x.cpu().numpy(),gt.cpu().numpy())):
        lab,_=label(mask[0],np.ones((3,3)))
        gray=np.einsum('chw,c->hw',im,[.299,.587,.114])
        for j,(ys,xs) in enumerate(find_objects(lab)):
            h,w=ys.stop-ys.start,xs.stop-xs.start
            pad=max(4,int(np.ceil(max(h,w)/2)))
            s=(slice(max(0,ys.start-pad),ys.stop+pad),slice(max(0,xs.start-pad),xs.stop+pad))
            bg=gray[s][lab[s]==0]
            fg=gray[lab==j+1]
            assert len(fg)==(coords[b,j]>=0).sum().item() and bg.size
            scr=abs(fg.mean()-bg.mean())/max(1.,bg.std())
            weights[b,j]=1+1/(1+(scr/3)**2)
    return torch.from_numpy(weights)

def focus_loss(rd,out,im,mask,roi,coords,dims,reference,alpha,weight,g):
    orig=rd(out,im,mask)
    xhat=out['x_hat']
    mse,hits,areas=fields(xhat,im,roi,coords,dims)
    gap=mse-reference.detach()
    if g=='R':
        gains=hits.float()
    elif g=='S':
        # Weaken but keep the guard on dropped and missed components.
        gains=weight*torch.where(hits,1.,.5)
    else: raise ValueError(g)
    excess=(gap.relu()*gains*areas).sum(1)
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
    stats=torch.stack([(areas>0).sum(),hits.sum(),((gains>0)&(gap>0)).sum(),
                       (scale*bonus).sum()*rd.lmbda_bg*255**2]).detach()
    return loss,orig,stats
