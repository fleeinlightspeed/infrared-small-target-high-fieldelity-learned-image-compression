"""Matched-budget G32 behaviour cloning and student-state aggregation."""
import argparse
import json
import math
from pathlib import Path
import random
import time
import torch

from markov import initialize
from targets import read_split, objective
from labels import digest
from states import batches,initial_states,read_visited,merge,inputs


def losses(model,images,data,bundle,opt,stats=False):
    scene,q,cap,owner,row=inputs(model,images,data,bundle)
    idx,z,stop=[data[k][row] for k in ('ids','logits','stop')]
    pred=model.predict(scene,q,cap,owner)
    loss,nll=objective(pred,idx,z,stop,opt.temperature,opt.mass)
    totals=[loss.detach().sum(),nll.sum(),loss.new_tensor(len(row))]
    if stats:
        raw=pred.logits.flatten(1)
        target=idx.gather(1,z.argmax(1,keepdim=True)).flatten()
        top=raw.topk(5,1).indices
        move=(pred.stop<0) & ~stop
        hit=move & (top[:,0]==target)
        chosen=raw.gather(1,idx).masked_fill(~z.isfinite(),-torch.inf)
        mass=(chosen.logsumexp(1)-raw.logsumexp(1)).exp().masked_fill(stop,0.)
        totals.extend(x.sum() for x in (
            ~stop,hit,move & (top==target[:,None]).any(1), mass, stop,
            (pred.stop>=0)&stop,(pred.stop>=0)&~stop,hit&(data['t'][row]==0)))
    return loss.mean(),torch.stack(totals)


@torch.no_grad()
def validate(model,images,db,opt):
    model.eval()
    data,slots=db
    values=[losses(model,images,data,b,opt,True)[1] for b in batches(slots,None,opt.batch,opt.share)]
    loss,nll,n,m,hit,top5,mass,stop,tp,fp,first=torch.stack(values).sum(0).tolist()
    assert int(n)==sum(map(len,slots)) and math.isfinite(nll+loss)
    return dict(nll=nll/n,soft=loss/n,moves=int(m),hit=int(hit),top5=int(top5),
                support_mass=mass/max(m,1),stops=int(stop),stop_tp=int(tp),stop_fp=int(fp),
                first=int(first))


def save(model,arch,epoch,path):
    tmp=path.with_suffix('.part')
    torch.save(dict(weights=model.state_dict(),arch=arch,epoch=epoch),tmp)
    tmp.replace(path)


def run(a):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(a.seed)
    rng=random.Random(a.seed)
    device=a.device
    print('Reading inputs',flush=True)
    valid,vnames,vlens=read_split(a.cache,a.soft,'val',device)
    training,names,lens=read_split(a.cache,a.soft,'fit',device,a.limit)
    assert set(names).isdisjoint(vnames)
    offline=initial_states(training,lens)
    visited=[read_visited(d,'fit',a.cache,names,device,include_initial=a.aggregate)
             for d in a.visited]
    records,assignment=merge(visited) if visited else (None,None)
    train,combined=merge([offline,(records,assignment)]) if visited else offline
    # DAgger samples the rollout population before collecting teacher labels.
    # In full aggregation mode each occurrence, including repeated visits,
    # is used once. Do not independently downsample or replace demonstrations.
    ref,pool=(combined,None) if a.aggregate else (offline[1],assignment)
    exposure=sum(map(len,ref))
    if a.aggregate:
        assert exposure == len(train['t']) and a.visited and not a.limit
        for folder,(rows,_) in zip(a.visited,visited):
            status=json.loads((folder/'complete.json').read_text())
            assert status['totals']['fit']['selected']==len(rows['t'])
    valsets={'expert':initial_states(valid,vlens)}
    if a.validation:
        valsets['student']=read_visited(a.validation,'val',a.cache,vnames,device)
    arch=dict(kind=a.kind,dim=32,head='pair')
    if a.kind in ('aligned','guided'):
        arch=dict(kind=a.kind,width=a.width)
    model=initialize(arch,a.init).to(device)
    if a.kind in ('aligned','guided') and not a.init:
        model.seed_kernel(a.maps)
        if a.kind=='guided':
            if a.hint is None:
                raise ValueError('Missing fitted G32 hint')
            model.hint.load_state_dict(torch.load(a.hint,map_location=device,weights_only=True))
            assert not any(p.requires_grad for p in model.hint.parameters())
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    a.out.mkdir(exist_ok=False,parents=True)
    meta=dict(args=vars(a),arch=arch,params=sum(p.numel() for p in model.parameters()),
              trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
              hint=digest(a.hint) if a.hint else None,
              labels=digest(a.cache/'labels.json'),start=digest(a.init) if a.init else None,
              rounds=[digest(d/'manifest.json') for d in a.visited],train_names=names,
              val_names=vnames,criterion='minimum expert NLL, epoch 1 onwards',
              offline=sum(lens),student_states=len(records['t']) if visited else 0,
              per_epoch=exposure,
              source={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')})
    (a.out/'config.json').write_text(json.dumps(meta,indent=2,default=str))
    print('TRAIN',a.out,meta['params'],meta['offline'],meta['student_states'],flush=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.001)
    start=time.monotonic()
    best=math.inf
    for epoch in range(a.epochs+1):
        tr=hard=None
        seen=0
        if epoch:
            for group in optimizer.param_groups:
                group['lr']=a.lr*(.12+.88*.5*(1+math.cos(math.pi*(epoch-1)/a.epochs)))
            model.train()
            log=[]
            for b in batches(ref,pool,a.batch,a.share,rng,a.ratio):
                optimizer.zero_grad(set_to_none=True)
                loss,totals=losses(model,training,train,b,a)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
                log.append(totals)
            tl,hn,seen=torch.stack(log).sum(0).tolist()
            assert int(seen)==exposure and math.isfinite(tl+hn)
            tr,hard=tl/seen,hn/seen
        val={k:validate(model,valid,v,a) for k,v in valsets.items()}
        peak=torch.cuda.max_memory_allocated()/2**20 if device.startswith('cuda') else 0
        record=dict(epoch=epoch,seconds=round(time.monotonic()-start,3),train_loss=tr,
                    train_nll=hard,seen=int(seen),peak_MiB=round(peak),**val)
        out=json.dumps(record,allow_nan=False)
        with (a.out/'progress.jsonl').open('a') as f:
            f.write(out+'\n')
        print(out,flush=True)
        if epoch in {0,1,2,4,6,8,12,16,24,32,a.epochs}:
            save(model,arch,epoch,a.out/('epoch_%03d.pt'%epoch))
        if epoch and val['expert']['nll']<best:
            best=val['expert']['nll']
            save(model,arch,epoch,a.out/'chosen.pt')
            (a.out/'chosen.json').write_text(json.dumps(record,indent=2))
    print('DONE',a.out,digest(a.out/'chosen.pt'),flush=True)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('cache','soft','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--validation',type=Path)
    p.add_argument('--visited',type=Path,nargs='+',default=[])
    p.add_argument('--init',type=Path)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--kind',choices=['joint','state','aligned','guided'],default='state')
    p.add_argument('--hint',type=Path)
    p.add_argument('--width',type=int,default=24)
    p.add_argument('--maps',type=Path,default=Path('overnight-1227/impulse/impulses16.pt'))
    p.add_argument('--temperature',type=float,default=2.)
    p.add_argument('--mass',type=float,default=1.)
    mixing=p.add_mutually_exclusive_group()
    mixing.add_argument('--ratio',type=float,default=.5)
    mixing.add_argument('--aggregate',action='store_true',
                        help='Use every G32 demonstration and every selected visit per epoch.')
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--share',type=int,default=4)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--lr',type=float,default=.0006)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--limit',type=int,default=0)
    return p


if __name__=='__main__':
    a=parser().parse_args()
    assert a.epochs>0 and a.batch>0 and a.share>0 and 0<a.mass<=1
    assert 0<=a.ratio<=1 and a.temperature>=0
    run(a)
