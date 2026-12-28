"""Fit a response dictionary by regularized regression on exact decoder gradients.

The learned kernel replaces a single 64x64 convolution and requires no backward
pass at encoding. No semantic target annotations are read.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from impulse import OFFSET, SIZE, STRIDE


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(a,hashes,names):
    kept = ('error','weights','q','delta','label','full')
    items = []
    for n in names:
        f = a.data/'data'/(Path(n).stem+'.pt')
        assert digest(f)==hashes[f.name]
        items.append(torch.load(f,map_location='cpu',weights_only=True))
    return {k:torch.stack([v[k] for v in items]).to(a.device).float() for k in kept}


def design(batch):
    w = batch['weights']
    x = 2*(w*batch['error'])
    return F.unfold(x[:,None],SIZE,padding=OFFSET,stride=STRIDE).transpose(1,2)


def quality(g,gt,item):
    """Directional top-128 recall and image-averaged normalized squared error."""
    q = item['q']
    near = F.max_pool2d(F.max_pool2d((item['weights']>0).float()[:,None],16),3,1,1).bool()
    region = near.flatten(1).any(1)
    active = (q!=0).any((2,3),keepdim=True)
    def top(a):
        grad = a.transpose(1,2).reshape_as(q)
        sign = -grad.sign()
        score = grad.abs()*(1+1.5*(item['delta']*sign).clamp(-.5,.5))*torch.where(active,1.,.4)
        index = score.masked_fill(~near,-torch.inf).flatten(1).topk(128).indices
        return torch.zeros_like(score).flatten(1).scatter_(1,index,sign.flatten(1).gather(1,index))
    match = (top(g)*top(gt)>0).sum(1)/128
    ratio = (g-gt).square().sum((1,2))/gt.square().sum((1,2)).clamp_min(1.e-6)
    return dict(nmse=float(ratio[region].mean()),recall=float(match[region].mean()))


def train(a):
    torch.set_num_threads(2)
    start = time.monotonic()
    meta = json.loads((a.data/'config.json').read_text())
    hashes = json.loads((a.data/'hashes.json').read_text())
    groups = json.loads(a.split.read_text())
    fit,hold = meta['fit'],meta['hold']
    assert fit+hold==groups['train'] and len(fit)==583 and len(hold)==64
    assert not set(fit+hold)&set(groups['val']+a.test.read_text().splitlines())
    raw = torch.load(a.prior,map_location=a.device,weights_only=True)
    assert set(raw['names'])<=set(fit)
    prior = raw['mean'].flatten(1).T.contiguous()
    a.out.mkdir(exist_ok=False,parents=True)
    n,m = prior.shape
    stats = {'unweighted':(prior.new_zeros(n,n),prior.new_zeros(n,m)),
             'balanced':(prior.new_zeros(n,n),prior.new_zeros(n,m))}
    for i in range(0,len(fit),a.batch):
        batch = read(a,hashes,fit[i:i+a.batch])
        x = design(batch)
        y = batch['label'].flatten(2).transpose(1,2)
        rms = x.square().sum((1,2)).add(64).sqrt()
        for key,(gram,rhs) in stats.items():
            keep = x.square().sum(-1)>1.e-10
            mat,val = x[keep],y[keep]
            if key=='balanced':
                scale = (1/rms).view(-1,1).expand_as(keep)[keep][:,None]
                mat = mat*scale
                val = val*scale
            gram.addmm_(mat.T,mat)
            rhs.addmm_(mat.T,val-mat@prior)
        if i%(a.batch*8)==0:
            print(i,'of',len(fit),round(time.monotonic()-start,2),flush=True)
    val = read(a,hashes,hold)
    design_hold = design(val)
    truth = val['label'].flatten(2).transpose(1,2)
    def validate(coeff):
        return quality(design_hold@coeff,truth,val)
    report = dict(split=digest(a.split),prior=digest(a.prior),data=digest(a.data/'hashes.json'),
                  script=digest(Path(__file__)),initial=validate(prior),trials=[])
    print('initial',report['initial'],flush=True)
    best = float('-inf')
    for key,(gram,rhs) in stats.items():
        diag = gram.diagonal().mean()
        for factor in (.05,.25,1.,4.,16.,64.):
            mat = gram.double()
            mat.diagonal().add_(diag*factor)
            change = torch.cholesky_solve(rhs.double(),torch.linalg.cholesky(mat))
            coeff = prior+change.float()
            metric = validate(coeff)
            row = dict(weights=key,factor=factor,**metric)
            print(row,flush=True)
            report['trials'].append(row)
            if metric['recall']>best:
                best = metric['recall']
                report['best'] = row
                maps = dict(names=fit,mean=coeff.T.contiguous().reshape_as(raw['mean']).cpu(),
                            std=raw['std'].cpu())
                torch.save(maps,a.out/'map.pt')
    report.update(seconds=time.monotonic()-start,weights=digest(a.out/'map.pt'))
    (a.out/'report.json').write_text(json.dumps(report,indent=1))
    print('best',report['best'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('dynamic-1227/derivatives'))
    p.add_argument('--prior',type=Path,default=Path('overnight-1227/impulse/impulses16.pt'))
    p.add_argument('--split',type=Path,default=Path('large/split.json'))
    p.add_argument('--test',type=Path,default=Path('inputs/test.txt'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch',type=int,default=16)
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    train(p.parse_args())
