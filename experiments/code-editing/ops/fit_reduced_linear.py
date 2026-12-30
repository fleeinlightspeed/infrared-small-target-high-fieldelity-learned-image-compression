"""Fit local quantization-to-error maps by ridge regression. No test images or GT."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from base import Model, sha
from policy_data import partitions, train_images
from search import luma


@torch.no_grad()
def samples(model,db,names,turns):
    for rot in range(turns):
        for j in range(0,len(names),8):
            x,core,box = [torch.rot90(t,rot,(-2,-1)).contiguous() for t in db.read(names[j:j+8])]
            y,z = model.enc(x,box)
            zhat = z.round()+model.med
            q = y.round()
            net = model.net
            h = torch.cat((net.h_mean_s(zhat),net.h_scale_s(zhat)),1)
            mu,sd,corr = net.tca(h,q)
            c = .5*corr.tanh()
            err = luma(net.g_s(q+c).clamp(0,1))-luma(x)
            yield q-y,c,q,mu,sd,err,core[:,0],box[:,0]


def unfold(v):
    return F.unfold(v,3,padding=1).transpose(1,2).reshape(-1,v.size(1)*9)


def blocks(err):
    return F.pixel_unshuffle(err[:,None],16).permute(0,2,3,1).reshape(-1,256)


@torch.no_grad()
def fit(a):
    a.out.mkdir(exist_ok=False,parents=True)
    parts = partitions()
    fit_names,hold = parts['train'][:583],parts['train'][583:]
    net = Model('L')
    db = train_images()
    per = 9*320
    size = per*2
    cov = torch.zeros(size,size,device='cuda')
    cross = torch.zeros(size,256,device='cuda')
    for i,(d,c,q,mu,sd,e,core,box) in enumerate(samples(net,db,fit_names,a.rotations)):
        x = torch.cat([unfold(d),unfold(c)],1)
        w = (1+blocks(box).mean(1,keepdim=True)*2+blocks(core).mean(1,keepdim=True)*30)
        wx = x*w
        cov.addmm_(wx.T,x)
        cross.addmm_(wx.T,blocks(e))
        if not i%50:
            print('fit',i,flush=True)
    valid = list(samples(net,db,hold,1))
    def score(weight,kind):
        total = torch.zeros(3,4,device='cuda',dtype=torch.float64)
        for d,c,q,mu,sd,e,core,box in valid:
            x = {'d':d,'dc':d+c,'joint':torch.cat((d,c),1)}[kind]
            est = F.pixel_shuffle(F.conv2d(x,weight,padding=1),16)[:,0]
            region = torch.stack([core,box,torch.ones_like(e)])
            metrics = torch.stack([e.square(),est.square(),(est-e).square(),e*est])
            total += (region[:,None]*metrics[None]).sum((2,3,4))
        err = total[:,2]/total[:,0]
        corr = total[:,3]/(total[:,0]*total[:,1]).sqrt()
        return err.tolist(),corr.tolist()
    results = []
    for kind in ['d','dc','joint']:
        if kind=='joint':
            g,b = cov,cross
        elif kind=='dc':
            g = cov.view(2,per,2,per).sum((0,2))
            b = cross.view(2,per,-1).sum(0)
        else:
            g,b = cov[:per,:per],cross[:per]
        for ridge in [.0003,.003,.03,.3]:
            mat = g.clone()
            mat.diagonal().add_(ridge*g.diagonal().mean().clamp_min(1))
            coef = torch.cholesky_solve(b,torch.linalg.cholesky(mat))
            weight = coef.T.contiguous().view(256,-1,3,3)
            err,corr = score(weight,kind)
            print(kind,ridge,err,corr,flush=True)
            value = err[0]+.3*err[1]
            if not results or value<min(r['value'] for r in results):
                torch.save(dict(kind=kind,weight=weight.cpu()),a.out/'linear.pt')
            results.append(dict(kind=kind,ridge=ridge,err=err,corr=corr,value=value))
    meta = dict(train=fit_names,dev=hold,rotations=a.rotations,metrics=results,code=sha(Path(__file__).read_bytes()),
                sha=sha((a.out/'linear.pt').read_bytes()))
    (a.out/'fit.json').write_text(json.dumps(meta,indent=2))
    print('best',min(results,key=lambda r:r['value']),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--rotations',type=int,default=4)
    fit(p.parse_args())
