"""Fit the zero-call per-symbol residual estimator on the training partition only."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from base import DEVICE, Model, sha
from dynamic_codec import load_manifest
from policy_data import partitions, train_images
from reduced_latent import LatentProxy, signal, symbols
from search import luma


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


def sample(pixels,states,n=20):
    ids = torch.randint(len(pixels),(n,),device=DEVICE)
    focus = pixels[ids,:,:,4].float().flatten(1)
    loc = torch.multinomial(focus+1.e-7,1)[:,0]
    loc[n*3//4:] = torch.randint(65536,(n-n*3//4,),device=DEVICE)
    def axis(p):
        lo = ((p-torch.randint(8,25,(n,),device=DEVICE))//16).clamp(0,13)
        return lo[:,None]*16+torch.arange(48,device=DEVICE),lo[:,None]+torch.arange(-1,4,device=DEVICE)
    y,ry = axis(loc//256)
    x,rx = axis(loc%256)
    patch = pixels[ids[:,None,None],y[:,:,None],x[:,None,:]].float().permute(0,3,1,2)
    latent = states[ids[:,None,None],ry.clamp(0,15)[:,:,None],rx.clamp(0,15)[:,None,:]].float()
    valid = lambda t: (t>=0)&(t<16)
    inside = (valid(ry)[:,:,None]&valid(rx)[:,None,:])[:,:,:,None,None]
    return patch,(latent*inside).permute(0,3,1,2,4)


@torch.no_grad()
def validate(model,dev,maps):
    pixels,states = dev
    target = pixels[:,:,:,6:7].float().permute(0,3,1,2)
    pred = torch.cat([model(img[:,:,:,:6].permute(0,3,1,2).float(),s.permute(0,3,1,2,4).float(),maps)
                      for img,s in zip(pixels.split(4),states.split(4))])
    metrics = {}
    for label,mask in [('core',pixels[:,:,:,4].float()[:,None]),
                       ('box',pixels[:,:,:,5].float()[:,None]),('all',1.)]:
        scale = (mask*target.square()).sum().clamp_min(.01)
        ratio = float((mask*(pred-target).square()).sum()/scale)
        corr = float((mask*target*pred).sum()/((mask*pred.square()).sum()*scale).clamp_min(.01).sqrt())
        metrics[label] = [ratio,corr]
    return metrics


def fit(a):
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(1231)
    parts,db = partitions(),train_images()
    train,hold = parts['train'][:583],parts['train'][583:]
    assert not set(train+hold)&set(parts['test']+parts['val'])
    net = Model('L')
    maps = load_manifest(a.config,Path.cwd(),method='R4')['R4'][2][0]
    dev = collect(net,db,hold,1)
    data = collect(net,db,train,a.views)
    del net
    torch.cuda.empty_cache()
    model = LatentProxy().to(DEVICE)
    meta = dict(train=train,dev=hold,views=a.views,seed=1231,steps=a.steps,
                weights=sum(p.numel() for p in model.parameters()),
                code=sha(Path(__file__).read_bytes()),config=sha(a.config.read_bytes()))
    (out/'fit.json').write_text(json.dumps(meta,indent=2))
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.00002)
    best = float('inf')
    start = monotonic()
    for step in range(1,a.steps+1):
        patch,state = sample(*data)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred = model(patch[:,:6],state,maps)
        d = (pred.float()-patch[:,6:7]).square()
        weight = 1+2*patch[:,5:6]+9*patch[:,4:5]
        loss = (weight*(d+.04).sqrt())[:,:,8:-8,8:-8].mean()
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
                torch.save(dict(kind='latent',state=model.state_dict()),out/'proxy.pt')
                (out/'best.json').write_text(json.dumps(rec,indent=2))
    print('best',best,sha((out/'proxy.pt').read_bytes()),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--views',type=int,default=10)
    p.add_argument('--steps',type=int,default=8000)
    fit(p.parse_args())
