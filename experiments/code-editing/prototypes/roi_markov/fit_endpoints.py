"""Freeze the action policy and distil G32's checkpoint rule into 273 parameters."""
from pathlib import Path
import argparse
import json
import torch
import torch.nn.functional as F
from halt import PrefixPolicy
from labels import digest,FROZEN_SHA
from fit import save


def examples(data):
    x=data['input']
    n,t,f=x.shape
    assert f==15 and t==32 and (data['target']<=data['length']).all()
    time=torch.arange(t)[None]
    label=(time>=data['target'][:,None]).float()
    valid=time<data['length'][:,None]
    # Give equal weight to each image and emphasize earlier decisions which
    # must be taken for later states to be reached.
    weight=valid.float()/(1+time).sqrt()
    weight=weight/weight.sum(1,keepdim=True).clamp_min(1)
    return x,label,weight


def loss(pred,label,weight):
    return (F.binary_cross_entropy_with_logits(pred,label,reduction='none')*weight).sum(1).mean()


def run(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    summary=json.loads((a.cache/'complete.json').read_text())
    meta=json.loads((a.cache/'manifest.json').read_text())
    assert meta['config']==FROZEN_SHA and meta['student']==digest(a.student)
    def read(group):
        file=a.cache/(group+'.pt')
        assert summary[group]['sha']==digest(file)
        return torch.load(file,map_location='cpu',weights_only=True)
    fit,val=read('fit'),read('val')
    assert set(fit['names']).isdisjoint(val['names'])
    x,y,w=examples(fit)
    vx,vy,vw=examples(val)
    raw=torch.load(a.student,weights_only=True,map_location='cpu')
    model=PrefixPolicy(raw['arch'])
    model.base.load_state_dict(raw['weights'])
    model.base.eval()
    assert not any(p.requires_grad for p in model.base.parameters())
    head=model.head
    head.center.copy_(x[w>0].mean(0))
    head.scale.copy_(x[w>0].std(0).clamp_min(.01))
    arch=dict(kind='prefix',base=raw['arch'])
    cfg=dict(args=vars(a),arch=arch,train_names=fit['names'],val_names=val['names'],
             base=digest(a.student),manifest=digest(a.cache/'manifest.json'),
             trainable=sum(p.numel() for p in head.parameters()),
             criterion='minimum weighted stop BCE on val, epoch 1 onwards')
    a.out.mkdir(exist_ok=False,parents=True)
    (a.out/'config.json').write_text(json.dumps(cfg,indent=2,default=str))
    optim=torch.optim.AdamW(head.parameters(),lr=.006,weight_decay=.005)
    best=float('inf')
    for epoch in range(a.epochs+1):
        if epoch:
            head.train()
            for idx in torch.randperm(len(x)).split(64):
                optim.zero_grad(set_to_none=True)
                ce=loss(head(x[idx]),y[idx],w[idx])
                ce.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),2.,error_if_nonfinite=True)
                optim.step()
        head.eval()
        with torch.no_grad():
            z=head(vx)
            score=float(loss(z,vy,vw))
            grid=torch.arange(32)[None,:]
            chosen=torch.minimum(val['length'],torch.where(z>=0,grid,32).amin(1))
            row=dict(epoch=epoch,train=float(loss(head(x),y,w)),val=score,
                     mean=float(chosen.float().mean()),stopped_before_first=int(chosen.eq(0).sum()),
                     teacher=float(val['target'].float().mean()),
                     mae=float((chosen-val['target']).float().abs().mean()))
        s=json.dumps(row,allow_nan=False)
        with (a.out/'progress.jsonl').open('a') as f:
            f.write(s+'\n')
        if epoch in (0,1,2,a.epochs) or epoch%10==0:
            print(s,flush=True)
        if epoch and score<best:
            best=score
            save(model,arch,epoch,a.out/'chosen.pt')
            (a.out/'chosen.json').write_text(json.dumps(row,indent=2))
    print('DONE',digest(a.out/'chosen.pt'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('cache','student','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--seed',type=int,default=1729)
    run(p.parse_args())
