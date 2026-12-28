"""Train one joint student or multiple controlled variants on the same G32 examples."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from torch import nn
from joint import JointPolicy, MAX_EDITS, WIDTH, unpack
from targets import read_split, prefix, objective, scene_input
from labels import digest


def batches(lengths, batch, share, rng=None):
    """Visit each committed edit and each eligible STOP exactly once per epoch."""
    pieces=[]
    for image,length in enumerate(lengths):
        steps=list(range(length))
        if rng is not None:
            rng.shuffle(steps)
        for i in range(0,length,share):
            pieces.append((image,steps[i:i+share]))
    if rng is not None:
        rng.shuffle(pieces)
    for j in range(0,len(pieces),batch):
        part=pieces[j:j+batch]
        rows=[]; t=[]; owner=[]
        for i,(image,steps) in enumerate(part):
            rows.append(image)
            owner.extend([i]*len(steps))
            t.extend(steps)
        cap=([rng.choice((1,4,8,16,32,32,32,32,32,32)) for _ in t]
             if rng is not None else [32]*len(t))
        # Never turn a truncated prefix into a positive STOP.
        yield rows,owner,t,[c if c>step else 32 for c,step in zip(cap,t)]


def forward(net,data,bundle,temperature,mass_weight,stats=False):
    device=data['image'].device
    rows,owner,t,cap=[torch.as_tensor(x,dtype=torch.long,device=device) for x in bundle]
    scene=net.prepare(scene_input(data,rows))
    img=rows[owner]
    goal=data['ids'][img,t]
    z=data['logits'][img,t]
    stopping=t==data['length'][img]
    q=prefix(scene.q0[owner],data['moves'][img],t)
    pred=net.predict(scene,q,cap,owner)
    loss,nll=objective(pred,goal,z,stopping,temperature,mass_weight)
    totals=[loss.detach().sum(),nll.sum(),nll.new_tensor(len(t))]
    if stats:
        raw=pred.logits.flatten(1)
        want=goal.gather(1,z.argmax(1,keepdim=True)).squeeze(1)
        candidates=raw.topk(5,dim=1).indices
        move=(pred.stop<0) & ~stopping
        chosen=candidates[:,0]
        same=chosen==want
        valid=z.isfinite()
        teacher_mass=(torch.logsumexp(raw.gather(1,goal).masked_fill(~valid,-torch.inf),1)-
                      torch.logsumexp(raw,1)).exp().masked_fill(stopping,0.)
        totals.extend(v.sum() for v in (
            ~stopping,move&same,move&(chosen//WIDTH==want//WIDTH),
            move&((chosen%WIDTH)//2==(want%WIDTH)//2),
            move&(candidates==want[:,None]).any(1),teacher_mass,
            move&same&t.eq(0),t.eq(0),stopping,(pred.stop>=0)&stopping,(pred.stop>=0)&~stopping))
    return loss.mean(),torch.stack(totals)


@torch.no_grad()
def validate(net,data,lengths,opt):
    net.eval()
    tot=[]
    for bundle in batches(lengths,opt.batch,opt.share):
        tot.append(forward(net,data,bundle,opt.temp,opt.mass,True)[1])
    val,nll,n,m,hit,cell,ch,top5,mass,first,images,stop,tp,fp=torch.stack(tot).sum(0).tolist()
    assert int(n)==sum(lengths) and math.isfinite(val+nll)
    return dict(nll=nll/n,val_loss=val/n,moves=int(m),exact=hit/m,top5=top5/m,
                cell=cell/m,channel=ch/m,first=first/images,support_mass=mass/m,
                stop=int(stop),stop_tp=int(tp),stop_fp=int(fp))


def fit(opt,db,vl):
    d,names,lens=db
    v,valid,vlens=vl
    assert set(names).isdisjoint(valid)
    torch.manual_seed(opt.seed)
    rng=random.Random(opt.seed)
    arch=dict(dim=opt.dim,head=opt.head)
    model=JointPolicy(**arch).to(opt.device)
    out=opt.out
    out.mkdir(exist_ok=False,parents=True)
    if opt.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    meta=dict(**vars(opt),teacher='G32',split='fit',validation='val',images=len(names),
              train_edits=int(d['length'].sum()),stops=int(d['stop'].sum()),val_images=len(valid),
              params=sum(p.numel() for p in model.parameters()),version=str(torch.__version__),
              source={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
              score_sha=digest(opt.soft/'manifest.json'),selector='minimum hard NLL on val')
    (out/'config.json').write_text(json.dumps(meta,indent=2,default=str))
    print('BEGIN',out,'temperature',opt.temp,len(names),sum(lens),'params',meta['params'],flush=True)
    def save(file,epoch):
        tmp=out/(file+'.tmp')
        torch.save(dict(weights=model.state_dict(),arch=arch,epoch=epoch),tmp)
        tmp.replace(out/file)
    optimizer=torch.optim.AdamW(model.parameters(),lr=opt.lr,weight_decay=.001)
    best=math.inf
    start=time.monotonic()
    for epoch in range(opt.epochs+1):
        tr=None; hard=None
        if epoch:
            for group in optimizer.param_groups:
                group['lr']=opt.lr*(.12+.88*.5*(1+math.cos(math.pi*(epoch-1)/opt.epochs)))
            model.train()
            train=[]
            for bundle in batches(lens,opt.batch,opt.share,rng):
                optimizer.zero_grad(set_to_none=True)
                loss,totals=forward(model,d,bundle,opt.temp,opt.mass)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
                train.append(totals)
            tl,hn,seen=torch.stack(train).sum(0).tolist()
            assert int(seen)==sum(lens) and math.isfinite(tl+hn)
            tr,hard=tl/seen,hn/seen
        val=validate(model,v,vlens,opt)
        peak=torch.cuda.max_memory_allocated()/2**20 if opt.device.startswith('cuda') else 0
        record=dict(epoch=epoch,seconds=round(time.monotonic()-start,3),
                    train_loss=tr,train_nll=hard,peak_MiB=round(peak),**val)
        text=json.dumps(record,allow_nan=False)
        print(text,flush=True)
        with (out/'progress.jsonl').open('a') as f:
            f.write(text+'\n')
        if epoch in {0,1,2,4,8,12,16,24,32,opt.epochs}:
            save('epoch_%03d.pt'%epoch,epoch)
        if epoch and val['nll']<best:
            best=val['nll']
            save('chosen.pt',epoch)
            (out/'chosen.json').write_text(json.dumps(record,indent=2))
    print('DONE',out.name,digest(out/'chosen.pt'),flush=True)


def cli():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--soft',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--share',type=int,default=4)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--dim',type=int,default=32)
    p.add_argument('--head',choices=('pair','conv'),default='pair')
    p.add_argument('--temps',type=float,nargs='+',default=[2.])
    p.add_argument('--mass',type=float,default=1.)
    p.add_argument('--limit',type=int,default=0,help='smoke tests only, use a prefix of fit')
    opt=p.parse_args()
    assert 0<opt.mass<=1 and all(t>=0 for t in opt.temps)
    assert opt.epochs>0 and opt.share>0 and opt.batch>0 and opt.limit>=0
    assert len(set(opt.temps))==len(opt.temps)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    print('Reading validation and fit caches',flush=True)
    vl=read_split(opt.cache,opt.soft,'val',opt.device,16 if opt.limit else 0)
    db=read_split(opt.cache,opt.soft,'fit',opt.device,opt.limit)
    base=opt.out
    for tmp in opt.temps:
        opt.temp=tmp
        opt.out=base/('T%g'%tmp)
        fit(opt,db,vl)


if __name__=='__main__':
    cli()
