"""Fit a residual correction with an auxiliary continuous-latent bias objective."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from base import DEVICE, Model, sha
from dynamic_codec import load_manifest
from fit_reduced_gain import augment, sample
from policy_data import partitions, train_images
from reduced_latent import signal, symbols
from reduced_split import SplitProxy
from search import luma


@torch.no_grad()
def collect(model,db,names,views):
    # Supervision only, never called by an inference entry point.
    n=len(names)*views
    pixels=torch.empty((n,256,256,8),device=DEVICE,dtype=torch.float16)
    states=torch.empty((n,16,16,320,5),device=DEVICE,dtype=torch.float16)
    net=model.net
    for v in range(views):
        for j in range(0,len(names),8):
            im,core,box=[torch.rot90(t,v%4,(-2,-1)).contiguous() for t in db.read(names[j:j+8])]
            if v>=4:
                dy,dx=(5*v+3)%16,(13*v+1)%16
                im,core,box=[F.pad(t.flip(3) if v%8>=4 else t,(0,dx,0,dy),mode='reflect')
                             [:,:,dy:,dx:].contiguous() for t in (im,core,box)]
                scale=torch.rand(len(im),1,1,1,device=DEVICE)
                offset=torch.rand(len(im),1,1,1,device=DEVICE)
                im=((im-.5)*(.8+.4*scale)+.5+.1*(offset-.5)).clamp(0,1)
                if v%2==0:
                    im,core,box=augment(im,core,box)
            y,z=model.enc(im,box)
            q,zh=y.round(),z.round()+model.med
            h=torch.cat([net.h_mean_s(zh),net.h_scale_s(zh)],1)
            mu,sd,corr=net.tca(h,q)
            x=luma(im)[:,None]
            measured=luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))[:,None]-x
            bias=luma(net.g_s(y).clamp(0,1))[:,None]-x
            start=v*len(names)+j
            region=slice(start,start+len(im))
            pixels[region].copy_(torch.cat([signal(x,core,box),measured,bias],1).permute(0,2,3,1))
            states[region].copy_(symbols(y,q,mu,sd,corr).permute(0,2,3,1,4))
        print('views',v+1,views,'images',len(names),flush=True)
    for arr in (pixels,states):
        for chunk in arr.split(32):
            assert torch.isfinite(chunk).all()
    return pixels,states


@torch.no_grad()
def validate(model,data,maps):
    pixels,states=data
    preds=[model.fields(x[:,:,:,:6].permute(0,3,1,2).float(),s.permute(0,3,1,2,4).float(),maps)
           for x,s in zip(pixels.split(4),states.split(4))]
    pred,bias=[torch.cat(seq)[:,0] for seq in zip(*preds)]
    target,drift=pixels[:,:,:,6].float(),pixels[:,:,:,7].float()
    core,box=pixels[:,:,:,4].float(),pixels[:,:,:,5].float()
    weights=.8*core+.18*F.max_pool2d(core[:,None],3,1,1)[:,0]+.02*box
    result={}
    for label,mask in [('core',core),('box',box),('roi',weights),('all',1.)]:
        raw=(mask*target.square()).sum()
        def ratio(a):
            return float((mask*a.square()).sum()/raw)
        result[label]=dict(error=ratio(pred-target),bias_error=ratio(bias-drift),
                           perturbation_error=ratio((pred-bias)-(target-drift)),
                           continuous=ratio(drift),perturbation=ratio(target-drift))
    return result


def train(a):
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(1233)
    parts=partitions()
    train_names,dev_names=parts['train'][:583],parts['train'][583:]
    assert len(train_names)==583 and len(dev_names)==64
    assert set(train_names+dev_names).isdisjoint(parts['test']+parts['val'])
    assert sha(a.initial.read_bytes())=='e962aa2ffcc0cd054619edb2ba1308b705dca0f345f3ce215c9a9b835e58ba11'
    backbone,db=Model('L'),train_images()
    maps=load_manifest(a.config,Path.cwd(),method='R4')['R4'][2][0]
    dev=collect(backbone,db,dev_names,1)
    data=collect(backbone,db,train_names,a.views)
    del backbone
    torch.cuda.empty_cache()
    model=SplitProxy()
    model.anchor.load_state_dict(torch.load(a.initial,map_location='cpu',weights_only=True)['state'])
    model.to(DEVICE)
    fitted=[p for p in model.parameters() if p.requires_grad]
    import reduced_split
    meta=dict(train=train_names,dev=dev_names,views=a.views,seed=1233,steps=a.steps,
              weights=sum(p.numel() for p in model.parameters()),trainable=sum(p.numel() for p in fitted),
              initial=sha(a.initial.read_bytes()),code=sha(Path(__file__).read_bytes()),
              model_source=sha(Path(reduced_split.__file__).read_bytes()),config=sha(a.config.read_bytes()))
    (out/'fit.json').write_text(json.dumps(meta,indent=2))
    opt=torch.optim.AdamW(fitted,lr=.0008,weight_decay=.0001)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.00004)
    best=float('inf')
    start=monotonic()
    def robust(v):
        return (v.square()+.04).pow(.65)
    for step in range(a.steps+1):
        loss=torch.tensor(0.)
        if step:
            patch,state=sample(*data,n=16)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred,bias=model.fields(patch[:,:6],state,maps)
            diff=pred-patch[:,6:7]
            aux=bias-patch[:,7:8]
            weight=1.+patch[:,5:6]+4.*patch[:,4:5]
            cost=robust(diff)+.35*robust(aux)+.17*robust(diff-aux)
            cost=cost+.15*robust(F.avg_pool2d(diff,5,1,2))
            loss=(cost*weight)[:,:,10:-10,10:-10].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fitted,1.)
            opt.step()
            decay.step()
        if step in (1,100) or step%400==0 or step==a.steps:
            metrics=validate(model,dev,maps)
            score=metrics['core']['error']+.3*metrics['box']['error']
            rec=dict(step=step,score=score,seconds=monotonic()-start,loss=float(loss),**metrics)
            print(step,round(rec['seconds'],1),round(score,5),metrics['roi'],flush=True)
            with (out/'learning.jsonl').open('a') as f:
                f.write(json.dumps(rec,allow_nan=False)+'\n')
            if score<best:
                best=score
                torch.save(dict(kind='split',state=model.state_dict()),out/'proxy.pt')
                (out/'best.json').write_text(json.dumps(rec,indent=2))
    print('best',best,sha((out/'proxy.pt').read_bytes()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for param in ['out','config','initial']:
        p.add_argument('--'+param,required=True,type=Path)
    p.add_argument('--views',type=int,default=10)
    p.add_argument('--steps',type=int,default=6400)
    train(p.parse_args())
