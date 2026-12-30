"""Estimate initial quantization errors from retained texture and per-channel context."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from base import DEVICE, Model, sha
from dynamic_codec import load_manifest
from fit_reduced_latent import validate
from policy_data import partitions, train_images
from reduced_gain import GainProxy
from reduced_latent import signal, symbols
from search import luma


def augment(im,core,box):
    """Generate extra spots only on selected fit views, without ground-truth annotations."""
    b = len(im)
    device = im.device
    def uniform():
        return torch.rand((b,4,1,1),device=device)
    cy,cx = 12+232*uniform(),12+232*uniform()
    sy,sx = .85+2.0*uniform(),.85+2.0*uniform()
    t = torch.arange(256,device=device)
    r2 = ((t[None,None,:,None]-cy)/sy).square()+((t[None,None,None]-cx)/sx).square()
    contrast = (4+26*uniform())*torch.exp(-.5*r2)
    synthetic = (r2<3.25).any(1,keepdim=True).float()
    new_box = ((t[None,None,:,None]-cy).abs()<8)&((t[None,None,None]-cx).abs()<8)
    return ((im+contrast.sum(1,True)/255).clamp(0,1), torch.maximum(synthetic,core),
            torch.maximum(box,new_box.any(1,keepdim=True).float()))


@torch.no_grad()
def collect(net,db,names,views):
    n = len(names)*views
    pixels = torch.empty((n,256,256,7),device=DEVICE,dtype=torch.float16)
    states = torch.empty((n,16,16,320,5),device=DEVICE,dtype=torch.float16)
    for r in range(views):
        for j in range(0,len(names),8):
            im,co,bo = [torch.rot90(t,r%4,(-2,-1)).contiguous() for t in db.read(names[j:j+8])]
            if r>=4:
                dy,dx = (r*5+1)%16,(r*11+3)%16
                im,co,bo = (F.pad(t.flip(3) if r%8>=4 else t,(0,dx,0,dy),mode='reflect')
                            [:,:,dy:,dx:].contiguous() for t in (im,co,bo))
                brightness = torch.rand((len(im),1,1,1),device=DEVICE)
                im = ((im-.5)*(.8+.4*brightness)+.5+.08*(brightness-.5)).clamp(0,1)
                if r%2==0:
                    im,co,bo = augment(im,co,bo)
            y,z = net.enc(im,bo)
            q,zh = y.round(),z.round()+net.med
            m = net.net
            h = torch.cat([m.h_mean_s(zh),m.h_scale_s(zh)],1)
            mu,sd,corr = m.tca(h,q)
            x = luma(im)[:,None]
            err = luma(m.g_s(q+.5*corr.tanh()).clamp(0,1))[:,None]-x
            start = r*len(names)+j
            pixels[start:start+len(im)].copy_(torch.cat([signal(x,co,bo),err],1).permute(0,2,3,1))
            states[start:start+len(im)].copy_(symbols(y,q,mu,sd,corr).permute(0,2,3,1,4))
        print('view',r+1,'of',views,'images',len(names),flush=True)
    for table in (pixels,states):
        for v in table.split(32):
            assert torch.isfinite(v).all()
    return pixels,states


def sample(pixels,states,n=12):
    ids = torch.randint(len(pixels),(n,),device=DEVICE)
    focus = pixels[ids,:,:,4].float().flatten(1)
    loc = torch.multinomial(focus+1.e-7,1)[:,0]
    loc[n*3//4:] = torch.randint(65536,(n-n*3//4,),device=DEVICE)
    def axis(p):
        lo = ((p-torch.randint(11,22,(n,),device=DEVICE))//16).clamp(0,13)
        return lo[:,None]*16+torch.arange(48,device=DEVICE),lo[:,None]+torch.arange(-2,5,device=DEVICE)
    y,ry = axis(loc//256)
    x,rx = axis(loc%256)
    patch = pixels[ids[:,None,None],y[:,:,None],x[:,None,:]].float().permute(0,3,1,2)
    latent = states[ids[:,None,None],ry.clamp(0,15)[:,:,None],rx.clamp(0,15)[:,None,:]].float()
    def valid(t):
        return (t>=0)&(t<16)
    inside = (valid(ry)[:,:,None]&valid(rx)[:,None,:])[:,:,:,None,None]
    return patch,(latent*inside).permute(0,3,1,2,4)


@torch.no_grad()
def calibrate(model,dev,maps,out):
    data = torch.load(out/'proxy.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(data['state'])
    pixels,states = dev
    target = pixels[:,:,:,6].float()
    core = pixels[:,:,:,4].float()
    weight = .80*core+.18*F.max_pool2d(core[:,None],3,1,1)[:,0]+.02*pixels[:,:,:,5].float()
    pred = torch.cat([model(img[:,:,:,:6].permute(0,3,1,2).float(),s.permute(0,3,1,2,4).float(),maps)
                      for img,s in zip(pixels.split(4),states.split(4))])[:,0]
    factor = float(((weight*pred*target).sum()/(weight*pred.square()).sum()).clamp(.75,1.25))
    def error(y):
        return float((weight*(y-target).square()).sum()/(weight*target.square()).sum())
    metrics = dict(factor=factor,ratio_before=error(pred),ratio_after=error(factor*pred))
    assert metrics['ratio_after']<=metrics['ratio_before']+1.e-6
    (out/'calibration.json').write_text(json.dumps(metrics,indent=2))
    torch.save(dict(data,factor=factor),out/'scaled.pt')
    print('calibrated',metrics,sha((out/'scaled.pt').read_bytes()),flush=True)


def fit(a):
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(1232)
    parts,db = partitions(),train_images()
    train,hold = parts['train'][:583],parts['train'][583:]
    assert not set(train+hold)&set(parts['test']+parts['val'])
    assert sha(a.initial.read_bytes())=='e962aa2ffcc0cd054619edb2ba1308b705dca0f345f3ce215c9a9b835e58ba11'
    net = Model('L')
    maps = load_manifest(a.config,Path.cwd(),method='R4')['R4'][2][0]
    dev = collect(net,db,hold,1)
    data = collect(net,db,train,a.views)
    del net
    torch.cuda.empty_cache()
    model = GainProxy()
    model.initialize(torch.load(a.initial,map_location='cpu',weights_only=True)['state'])
    model.to(DEVICE)
    meta = dict(train=train,dev=hold,views=a.views,seed=1232,steps=a.steps,
                initial=sha(a.initial.read_bytes()),
                synthetic_views=[r for r in range(4,a.views,2)],weights=sum(p.numel() for p in model.parameters()),
                code=sha(Path(__file__).read_bytes()),config=sha(a.config.read_bytes()))
    (out/'fit.json').write_text(json.dumps(meta,indent=2))
    opt = torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.000015)
    best = float('inf')
    start = monotonic()
    for step in range(a.steps+1):
        loss = torch.tensor(0.)
        if step:
            patch,state = sample(*data)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred = model(patch[:,:6],state,maps)
            diff = pred.float()-patch[:,6:7]
            d = (diff.square()+.04).sqrt()
            smooth = (F.avg_pool2d(diff,3,1,1).square()+.04).sqrt()
            weight = 1+1.5*patch[:,5:6]+6*patch[:,4:5]
            loss = (weight*(d+.02*diff.square()+.22*smooth))[:,:,9:-9,9:-9].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            decay.step()
        if step in (1,100) or step%400==0 or step==a.steps:
            metrics = validate(model,dev,maps)
            value = metrics['core'][0]+.3*metrics['box'][0]
            rec = dict(step=step,score=value,seconds=monotonic()-start,loss=float(loss),**metrics)
            print(step,round(rec['seconds'],1),metrics,flush=True)
            with (out/'learning.jsonl').open('a') as f:
                f.write(json.dumps(rec,allow_nan=False)+'\n')
            if value<best:
                best = value
                torch.save(dict(kind='gain',state=model.state_dict()),out/'proxy.pt')
                (out/'best.json').write_text(json.dumps(rec,indent=2))
    print('best',best,sha((out/'proxy.pt').read_bytes()),flush=True)
    calibrate(model,dev,maps,out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['out','config','initial']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--views',type=int,default=12)
    p.add_argument('--steps',type=int,default=8000)
    fit(p.parse_args())
