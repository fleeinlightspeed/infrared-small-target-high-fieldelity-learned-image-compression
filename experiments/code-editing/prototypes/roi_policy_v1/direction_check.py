"""How informative are the true symbol statistics if both location and channel are given?
This diagnostic is conditional and cannot be used as an end-to-end result.
"""
import json
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def load(directory,split):
    items=torch.load(directory/f'first8_{split}.pt',weights_only=True,map_location='cpu')
    rows=torch.cat([d['symbol_stats'] for d in items])
    residual,q,offset,sigma=rows.unbind(1)
    x=torch.stack([q.asinh(),residual,offset.asinh(),sigma.clamp_min(.01).log()],1)
    truth=torch.cat([d['delta'] for d in items]).gt(0).long()
    group=torch.repeat_interleave(torch.arange(len(items)),torch.tensor([len(d['delta']) for d in items]))
    return x,truth,group,[d['name'] for d in items]


def train(x,y,v,seed):
    torch.manual_seed(seed)
    model=nn.Sequential(nn.Linear(x.size(1),48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,2))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    for _ in range(24):
        for ix in torch.randperm(len(y)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x[ix]),y[ix])
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return model(v).softmax(-1)


def interval(values,group,n):
    count=np.bincount(group.numpy())
    hits=np.bincount(group.numpy(),weights=values.numpy())
    idx=np.random.default_rng(1227).integers(n,size=(10000,n))
    result=hits[idx].sum(1)/count[idx].sum(1)
    return np.percentile(result,[2.5,97.5]).tolist()


def run(a):
    torch.set_num_threads(1)
    x,y,g,fit=load(a.cache,'fit')
    v,z,group,hold=load(a.cache,'hold')
    assert len(fit)==583 and len(hold)==64 and set(fit).isdisjoint(hold)
    assert len(z)==443 and len(y)==4067
    hits={}
    hits['majority']=(z==int(y.float().mean()>=.5)).float()
    hits['rounding_sign']=(z==(v[:,1]>0)).float()
    hits['toward_mean']=(z==(v[:,2]<0)).float()
    results={}
    for name,ids in [('quantized',[0]),('residual',[1]),('quantized_and_residual',[0,1]),('four',[0,1,2,3])]:
        probs=[train(x[:,ids],y,v[:,ids],seed) for seed in [1729,2718,3141]]
        hits[name]=(torch.stack(probs).mean(0).argmax(-1)==z).float()
        results[name]=[int((p.argmax(-1)==z).sum()) for p in probs]
    report={k:dict(correct=int(m.sum()),accuracy=float(m.mean()),interval=interval(m,group,len(hold)),
                  seed_hits=results.get(k)) for k,m in hits.items()}
    report['paired_four_vs_rounding_sign']=interval(hits['four']-hits['rounding_sign'],group,len(hold))
    report['paired_four_vs_quantized_and_residual']=interval(hits['four']-hits['quantized_and_residual'],group,len(hold))
    report.update(fit=len(fit),hold=len(hold),fit_moves=len(y),hold_moves=len(z),condition='G32 position and channel supplied',
                  seeds=[1729,2718,3141])
    print(json.dumps(report,indent=2))
    a.out.write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
