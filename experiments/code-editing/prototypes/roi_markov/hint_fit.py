"""Fit an optional static latent embedding to G32's actual initial gradient.

The original unlabeled encoder caches and the queried G32 training split are
the only inputs. Validation images are used exclusively for model selection.
"""
from pathlib import Path
import argparse
import json
import time
import torch
import torch.nn.functional as F
from hints import GuidedPolicy
from labels import digest,FROZEN_SHA
from targets import read_split,scene_input


def read(a,group):
    images,names,_=read_split(a.cache,a.soft,group,a.device)
    data=[]
    for n in names:
        rec=torch.load(a.visited/group/Path(n).with_suffix('.pt'),map_location='cpu',weights_only=True)
        assert rec['name']==n and rec['times'][0]==0 and rec['check']['same']
        data.append(rec['grad'][0])
    return images,torch.stack(data).to(a.device,dtype=torch.float32),names


def objective(model,images,g,indices):
    inp=scene_input(images,indices)
    roi=inp.roi.to(inp.q)
    gate=F.pixel_unshuffle(F.avg_pool2d(.8*roi+.18*F.max_pool2d(roi,3,1,1),2),8)
    pos=model.hint(inp,model.kernel,gate)*2
    pred=pos.flatten(1)
    truth=g[indices].flatten(1)
    dot=F.cosine_similarity(pred,truth,dim=1)
    error=(pred-truth).square().sum(1)/truth.square().sum(1).clamp_min(100)
    # Equal image weight. Keep both the scale and direction of sensitivity.
    loss=error*.2+1-dot
    return loss.mean(),torch.stack((loss.detach().sum(),dot.detach().sum(),error.detach().sum()))


def main(a):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(a.seed)
    meta=json.loads((a.visited/'manifest.json').read_text())
    assert meta['config']==FROZEN_SHA and meta['labels']==digest(a.cache/'labels.json')
    assert json.loads((a.visited/'complete.json').read_text())['manifest']==digest(a.visited/'manifest.json')
    model=GuidedPolicy().to(a.device)
    model.seed_kernel(a.maps)
    x,y,names=read(a,'fit')
    vx,vy,vnames=read(a,'val')
    assert set(names).isdisjoint(vnames)
    cfg=dict(fit=names,val=vnames,source=digest(__file__),hint=digest(Path(__file__).with_name('hints.py')),
             expert=meta['config'],student=meta['student'],params=sum(p.numel() for p in model.hint.parameters()),
             select='val loss, including untrained initialization',args=vars(a))
    a.out.mkdir(exist_ok=False,parents=True)
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2,default=str))
    model.hint.requires_grad_(True)
    optim=torch.optim.AdamW(model.hint.parameters(),lr=a.lr,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=a.epochs,eta_min=a.lr*.05)
    best=float('inf')
    start=time.monotonic()
    for epoch in range(a.epochs+1):
        train=None
        if epoch:
            model.hint.train()
            log=[]
            for i in torch.randperm(len(y),device=a.device).split(a.batch):
                optim.zero_grad(set_to_none=True)
                loss,stats=objective(model,x,y,i)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.hint.parameters(),2.,error_if_nonfinite=True)
                optim.step()
                log.append(stats)
            schedule.step()
            train=(torch.stack(log).sum(0)/len(y)).tolist()
        model.hint.eval()
        with torch.no_grad():
            _,stats=objective(model,vx,vy,torch.arange(len(vy),device=a.device))
        valid=(stats/len(vy)).tolist()
        row=dict(epoch=epoch,seconds=round(time.monotonic()-start,2),train=train,
                 val_loss=valid[0],val_cosine=valid[1],val_mse=valid[2])
        text=json.dumps(row,allow_nan=False)
        with (a.out/'progress.jsonl').open('a') as f:
            f.write(text+'\n')
        if epoch in (0,1,2,a.epochs) or epoch%5==0:
            print(text,flush=True)
        if valid[0]<best:
            best=valid[0]
            torch.save(model.hint.state_dict(),a.out/'hint.pt')
            (a.out/'chosen.json').write_text(json.dumps(row,indent=2))
    print('DONE',digest(a.out/'hint.pt'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','soft','out','visited'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--maps',type=Path,default=Path('overnight-1227/impulse/impulses16.pt'))
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--lr',type=float,default=.004)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--device',default='cuda')
    main(p.parse_args())
