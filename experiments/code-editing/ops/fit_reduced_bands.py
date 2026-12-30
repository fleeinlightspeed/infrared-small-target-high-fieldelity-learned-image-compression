"""Train a small error estimator using 583 fit images, without human annotations."""
import argparse
import json
from pathlib import Path
import time

import torch
from base import DEVICE, Model, sha
from dynamic_codec import load_manifest
from policy_data import partitions, train_images
from reduced_bands import Bands as Proxy, band_features as features
from search import luma


@torch.no_grad()
def collect(model,db,names,maps,rotations):
    data = torch.empty((len(names)*rotations,25,256,256),dtype=torch.float16,device=DEVICE)
    for rot in range(rotations):
        for j in range(0,len(names),8):
            x,core,box = [torch.rot90(t,rot,(-2,-1)).contiguous() for t in db.read(names[j:j+8])]
            # Vary sub-block phases during training, reflecting at the image edge.
            if rot:
                dy,dx = [(0,0),(5,11),(13,3),(9,9)][rot%4]
                x,core,box = [torch.nn.functional.pad(v,(0,dx,0,dy),mode='reflect')[:,:,dy:,dx:].contiguous() for v in (x,core,box)]
            y,z = model.enc(x,box)
            zhat = z.round()+model.med
            q = y.round()
            net = model.net
            h = torch.cat((net.h_mean_s(zhat),net.h_scale_s(zhat)),1)
            _,_,corr = net.tca(h,q)
            err = luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))-luma(x)
            v = features(x,core,box,y,q,corr,maps)
            offset = rot*len(names)+j
            data[offset:offset+len(x)].copy_(torch.cat([v,err[:,None]],1))
        print('collected',rot+1,len(names),flush=True)
    for chunk in data.split(64):
        assert torch.isfinite(chunk).all()
    return data


def sample(data,n=32,k=48):
    i = torch.randint(len(data),(n,),device=data.device)
    core = data[:,22].view(len(data),-1)[i].float()
    # 75% of samples favour predicted targets. No target labels enter training.
    point = torch.multinomial(core+1.e-6,1)[:,0]
    point[n*3//4:] = torch.randint(65536,(n-n*3//4,),device=data.device)
    def axis(a):
        start = (a-torch.randint(10,k-10,(n,),device=data.device)).clamp(0,256-k)
        return start[:,None]+torch.arange(k,device=data.device)
    y,x = axis(point//256),axis(point%256)
    patch = data.permute(0,2,3,1)[i[:,None,None],y[:,:,None],x[:,None,:]]
    return patch.permute(0,3,1,2).float()


@torch.no_grad()
def validate(model,dev):
    err = dev[:,24:25].float()
    pred = torch.cat([model(chunk[:,:24].float()) for chunk in dev.split(8)])
    outputs = {'template':dev[:,16:17].float(),'corrected':dev[:,16:17].float()+dev[:,17:18].float(),
               'learned':pred}
    metrics = {}
    for name,p in outputs.items():
        for region,mask in [('core',dev[:,22:23].float()),('box',dev[:,23:24].float()),('all',1.)]:
            scale = (mask*err.square()).sum().clamp_min(.01)
            ratio = float((mask*(p-err).square()).sum()/scale)
            corr = float((mask*err*p).sum()/((mask*p.square()).sum()*scale).clamp_min(.01).sqrt())
            metrics[name+'_'+region] = [ratio,corr]
    return metrics


def fit(a):
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(1228)
    db = train_images()
    parts = partitions()
    names = parts['train'][:583]
    dev_names = parts['train'][583:]
    assert set(names+dev_names).isdisjoint(parts['test']+parts['val'])
    ckpt = Model('L')
    maps = load_manifest(a.config,Path.cwd(),method='R4')['R4'][2][0]
    dev = collect(ckpt,db,dev_names,maps,1)
    data = collect(ckpt,db,names,maps,a.rotations)
    del ckpt
    torch.cuda.empty_cache()
    model = Proxy().to(DEVICE,memory_format=torch.channels_last)
    meta = dict(train=names,dev=dev_names,rotations=a.rotations,seed=1228,steps=a.steps,
                weights=sum(p.numel() for p in model.parameters()),
                code=sha(Path(__file__).read_bytes()),config=sha(a.config.read_bytes()))
    (out/'fit.json').write_text(json.dumps(meta,indent=2))
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.000025)
    best = float('inf')
    time0 = time.monotonic()
    for step in range(1,a.steps+1):
        batch = sample(data)
        target = batch[:,24:25]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred = model(batch[:,:24])
        diff = pred.float()-target
        weight = 1+batch[:,23:24]*2+batch[:,22:23]*15
        loss = ((diff.square()+.04).sqrt()*weight)[:,:,5:-5,5:-5].mean()
        smooth = torch.nn.functional.avg_pool2d(diff,3,1,1)
        loss = loss+.5*((smooth.square()+.04).sqrt()*weight)[:,:,7:-7,7:-7].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        anneal.step()
        if step in (1,50,100) or step%250==0 or step==a.steps:
            metrics = validate(model,dev)
            metric = metrics['learned_core'][0]+.3*metrics['learned_box'][0]
            rec = dict(step=step,score=metric,seconds=time.monotonic()-time0,loss=float(loss),**metrics)
            print(step,round(rec['seconds'],1),metrics['learned_core'],metrics['learned_box'],flush=True)
            with (out/'learning.jsonl').open('a') as f:
                f.write(json.dumps(rec,allow_nan=False)+'\n')
            if metric<best:
                best = metric
                torch.save(dict(kind="bands",state=model.state_dict()),out/'proxy.pt')
                (out/'best.json').write_text(json.dumps(rec,indent=2))
    print('best',best,sha((out/'proxy.pt').read_bytes()),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--rotations',type=int,default=4)
    p.add_argument('--steps',type=int,default=5000)
    fit(p.parse_args())
