"""Offline supervision on aligned crops. No GT labels or test inputs are loaded."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from torch.nn import functional as F

from base import DEVICE,Model,sha
from dynamic_codec import load_manifest
from fit_reduced_gain import augment
from policy_data import partitions,train_images
from reduced_latent import signal,symbols
from reduced_match import MatchedProxy
from search import luma


def crop(pixels,state):
    """A 4x4 grid of pixel blocks and a two-site latent halo on all sides."""
    b,_,h,w=pixels.shape
    assert (h,w)==(256,256)
    core=pixels[:,4].flatten(1)
    loc=torch.multinomial(core+1.e-7,1)[:,0]
    def offsets(coord):
        # Nearest legal 16-grid crop. Leave its central 32x32 area for the loss.
        low=((coord-torch.randint(16,33,(b,),device=pixels.device))//16).clamp(0,12)
        return (low[:,None]*16+torch.arange(64,device=pixels.device),
                low[:,None]+torch.arange(-2,6,device=pixels.device))
    y,ty=offsets(loc//256)
    x,tx=offsets(loc%256)
    idx=torch.arange(b,device=pixels.device)[:,None,None]
    patch=pixels.permute(0,2,3,1)[idx,y[:,:,None],x[:,None,:]]
    grid=state.permute(0,2,3,1,4)[idx,ty.clamp(0,15)[:,:,None],tx.clamp(0,15)[:,None,:]]
    valid=((ty>=0)&(ty<16))[:,:,None]&((tx>=0)&(tx<16))[:,None,:]
    grid=grid*valid[:,:,:,None,None]
    return patch.permute(0,3,1,2),grid.permute(0,3,1,2,4)


def transform(data,view):
    if view==0:
        return data
    im,core,box=[torch.rot90(t,view%4,(-2,-1)).contiguous() for t in data]
    if view<4:
        return im,core,box
    # The phase changes in each 16-view cycle. Reflection preserves borders.
    dy,dx=(view*5+view//16*3+1)%16,(view*7+view//16*5+2)%16
    im,core,box=(F.pad(t.flip(3) if view%8>=4 else t,(0,dx,0,dy),mode='reflect')
                  [:,:,dy:,dx:].contiguous() for t in (im,core,box))
    gain=.84+.32*torch.rand(len(im),1,1,1,device=im.device)
    offset=.10*(torch.rand(len(im),1,1,1,device=im.device)-.5)
    im=((im-.5)*gain+.5+offset).clamp(0,1)
    if view%4==0:
        im,core,box=augment(im,core,box)
    return (im*255).round()/255,core,box


@torch.no_grad()
def generate(teacher,model,maps,data):
    im,core,box=data
    y,z=teacher.enc(im,box)
    q,zh=y.round(),z.round()+teacher.med
    net=teacher.net
    h=torch.cat([net.h_mean_s(zh),net.h_scale_s(zh)],1)
    mu,sd,corr=net.tca(h,q)
    x=luma(im)[:,None]
    pixels,states=model.prepare(signal(x,core,box),symbols(y,q,mu,sd,corr),maps)
    truth=luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))[:,None]-x
    return torch.cat([pixels,truth],1),states


@torch.no_grad()
def cache(teacher,model,maps,db,names,views):
    n=len(names)*views
    patches=torch.empty((n,8,64,64),device=DEVICE,dtype=torch.float16)
    fields=torch.empty((n,320,8,8,9),device=DEVICE,dtype=torch.float16)
    original=[db.read(names[j:j+8]) for j in range(0,len(names),8)]
    pos=0
    for v in range(views):
        for data in original:
            pp,ss=crop(*generate(teacher,model,maps,transform(data,v)))
            patches[pos:pos+len(pp)].copy_(pp)
            fields[pos:pos+len(pp)].copy_(ss)
            pos+=len(pp)
        assert pos==(v+1)*len(names)
        print('views',v+1,views,'crops',pos,flush=True)
    for x in (patches,fields):
        for chunk in x.split(32):
            if not torch.isfinite(chunk).all():
                raise RuntimeError('Non-finite training inputs')
    return patches,fields


@torch.no_grad()
def validate(net,dev,maps):
    sums=torch.zeros(4,4,device=DEVICE,dtype=torch.float64)
    for pixels,fields in dev:
        target=pixels[:,7:]
        pred=net(pixels[:,:7],fields,maps)
        core=pixels[:,4:5]
        box=pixels[:,5:6]
        roi=.8*core+.18*F.max_pool2d(core,3,1,1)+.02*box
        weights=torch.cat([core,box,roi,torch.ones_like(core)],1)
        values=torch.cat([(pred-target).square(),target.square(),pred.square(),pred*target],1)
        sums+=torch.einsum('bin,bjn->ij',weights.flatten(2).double(),values.flatten(2).double())
    metrics={}
    for label,(error,den,energy,cross) in zip(('core','box','roi','all'),sums.tolist()):
        metrics[label]=dict(relative_mse=error/den,correlation=cross/(energy*den)**.5,
                            calibration=cross/max(energy,1.e-12))
    return metrics


def fit(a):
    if a.steps<1 or not 1<=a.views<=40:
        raise ValueError('Invalid training budget')
    a.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(1234)
    parts=partitions()
    names,hold=parts['train'][:583],parts['train'][583:]
    assert (len(names),len(hold))==(583,64)
    assert set(names).isdisjoint(hold) and set(names+hold).isdisjoint(parts['val']+parts['test'])
    assert sha(a.initial.read_bytes())=='e962aa2ffcc0cd054619edb2ba1308b705dca0f345f3ce215c9a9b835e58ba11'
    teacher,db=Model('L'),train_images()
    maps=load_manifest(a.config,Path.cwd(),method='R4')['R4'][2][0]
    model=MatchedProxy()
    state=torch.load(a.initial,map_location='cpu',weights_only=True)
    assert state['kind']=='latent'
    model.anchor.load_state_dict(state['state'])
    model.to(DEVICE)
    fitted=[p for p in model.parameters() if p.requires_grad]
    import reduced_match,fit_reduced_gain
    meta=dict(train=names,dev=hold,views=a.views,seed=1234,steps=a.steps,patch=64,halo=2,
              weights=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in fitted),
              code=sha(Path(__file__).read_bytes()),config=sha(a.config.read_bytes()),
              model_source=sha(Path(reduced_match.__file__).read_bytes()),initial=sha(a.initial.read_bytes()),
              augmentation_source=sha(Path(fit_reduced_gain.__file__).read_bytes()))
    (a.out/'fit.json').write_text(json.dumps(meta,indent=2))
    start=monotonic()
    dev=[generate(teacher,model,maps,db.read(hold[i:i+4])) for i in range(0,len(hold),4)]
    data=cache(teacher,model,maps,db,names,a.views)
    del teacher
    torch.cuda.empty_cache()
    optimizer=torch.optim.AdamW(fitted,lr=.0006,weight_decay=.0005)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,a.steps,eta_min=.00002)
    best=float('inf')
    for step in range(a.steps+1):
        loss=torch.zeros((),device=DEVICE)
        if step:
            ids=torch.randint(len(data[0]),(16,),device=DEVICE)
            patch,grid=(x.index_select(0,ids).float() for x in data)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(patch[:,:7],grid,maps)
            diff=pred-patch[:,7:8]
            w=1+2*patch[:,5:6]+5*patch[:,4:5]
            low=F.avg_pool2d(diff,5,1,2)
            value=(diff.square()+.04).pow(.61)+.18*(low.square()+.04).pow(.61)
            loss=(w*value)[:,:,14:-14,14:-14].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fitted,1.)
            optimizer.step()
            decay.step()
        if step in (1,100) or step%400==0 or step==a.steps:
            metrics=validate(model,dev,maps)
            score=metrics['core']['relative_mse']+.3*metrics['box']['relative_mse']
            rec=dict(step=step,seconds=monotonic()-start,score=score,loss=float(loss),**metrics)
            print(step,round(rec['seconds'],2),round(score,6),metrics['roi'],flush=True)
            with (a.out/'learning.jsonl').open('a') as f:
                f.write(json.dumps(rec,allow_nan=False)+'\n')
            if score<best:
                best=score
                torch.save(dict(kind='matched',state=model.state_dict()),a.out/'proxy.pt')
                (a.out/'best.json').write_text(json.dumps(rec,indent=2))
    print('best',best,sha((a.out/'proxy.pt').read_bytes()),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','initial','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--steps',type=int,default=9600)
    p.add_argument('--views',type=int,default=32)
    fit(p.parse_args())
