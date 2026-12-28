"""Supervise a compact impulse model with measured, predicted-region edit responses.

There are no target annotations in the objective. Ground truth fields in the
bank are explicitly discarded. The fitted simulator can supply observations
for a separate GRPO run with measured rewards.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from edit_world import stack_data, subset
from impulse import SparseSupport, pad_support
from template_world import TemplateWorld, bank, load_templates
from train_response import digest, records, save


def inputs(args,names):
    root = args.impulses.parent/'context'
    context = [torch.load(root/(Path(n).stem+'.pt'),map_location='cpu',weights_only=True)
               for n in names]
    fields = SparseSupport._fields
    support = pad_support([SparseSupport(*(item[k] for k in fields)) for item in context])
    result = {k:v.to(args.device) for k,v in support._asdict().items()}
    result.update({k:torch.stack([d[k] for d in context]).to(args.device)
                   for k in ('correction','header')})
    data = stack_data(args.bank/'train',names,args.device)
    result.update({k:data[k] for k in ('feature','ids','delta','valid','linear','gram','rate')})
    for i,item in enumerate(context):
        assert all(data[k][i].cpu().equal(item[k]) for k in ('ids','delta'))
    return result


def predicted(batch, templates):
    support = SparseSupport(*(batch[k] for k in SparseSupport._fields))
    actions = {k:batch[k] for k in ('feature','ids','delta')}
    return bank(support,actions,batch['correction'],batch['header'],templates)


def terms(item):
    w = item['linear'].new_tensor([.8,.18,.02])
    l = (w[None,:,None]*item['linear'][:,:3]).sum(1)
    gram = (w[None,:,None,None]*item['gram'][:,:3]).sum(1)
    norm = gram.diagonal(dim1=-1,dim2=-2)
    full = item['linear'][:,3]+item['gram'][:,3].diagonal(dim1=-1,dim2=-2)
    return l,gram,norm,full,item['rate']


def errors(truth, result):
    # Measure a single-step change, the mixed interaction and nuisance variables separately.
    l,g,n,d,r = terms(truth)
    x,h,p,f,b = terms(result)
    valid = truth['valid']
    denom = valid.sum().clamp_min(1)
    def huber(delta):
        return F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none')
    def loss(delta):
        return (huber(delta)*valid).sum()/denom
    local = loss((x+p-l-n)/(3+.12*(l+n).abs()))
    norm = loss((p.clamp_min(0).log1p()-n.clamp_min(0).log1p())*2)
    slope = loss((x-l)/(4+.15*l.abs()))
    weight = (n+3).rsqrt()
    pair = valid[:,:,None]&valid[:,None,:]
    pair = pair&~torch.eye(n.size(-1),dtype=torch.bool,device=l.device)
    # Normalize by the geometric mean of both measured response energies.
    cross = huber((h-g)*weight[:,:,None]*weight[:,None,:]*4)
    interactions = (cross*pair).sum()/pair.sum().clamp_min(1)
    rate = loss(b-r)
    full = loss((f/100).asinh()-(d/100).asinh())
    total = local+norm*.5+slope*.25+interactions+rate*.8+full*.5
    return torch.stack([total,local,norm,slope,interactions,rate,full,
                        ((x+p-l-n).abs()*valid).sum()/denom,((b-r).abs()*valid).sum()/denom])


def ascpu(x):
    return [round(float(v),6) for v in x.detach().cpu()]


@torch.no_grad()
def evaluate(batch, templates, size):
    values = []
    for ix in torch.arange(len(batch['delta']),device=batch['delta'].device).split(size):
        data = subset(batch,ix)
        error = errors(data,predicted(data,templates))
        values.append(error*len(ix))
    return torch.stack(values).sum(0)/len(batch['delta'])


@torch.no_grad()
def export(out, names, data, templates, size):
    predictions = {key:[] for key in ('linear','gram','rate')}
    for ix in torch.arange(len(names),device=data['delta'].device).split(size):
        block = predicted(subset(data,ix),templates)
        for k,values in predictions.items():
            values.append(block[k].cpu())
    info = {k:torch.cat(v) for k,v in predictions.items()}
    info.update(names=names, ids=data['ids'].cpu(), delta=data['delta'].cpu())
    assert all(v.isfinite().all() for k,v in info.items() if k!='names')
    torch.save(info,out/'estimates.pt')


def main(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    fit,hold = records(a)
    raw = torch.load(a.impulses,map_location='cpu',weights_only=True)
    assert set(raw['names']).issubset(fit)
    start = time.monotonic()
    data = inputs(a,fit+hold)
    training,val = subset(data,slice(0,len(fit))),subset(data,slice(len(fit),None))
    mu,sigma,_ = load_templates(a.impulses,None,a.device)
    model = TemplateWorld().to(a.device)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.lr*.1)
    templates = (mu,sigma,model)
    a.out.mkdir(exist_ok=False)
    meta = dict(args=vars(a),split_sha256=digest(a.split),templates_sha256=digest(a.impulses),
                fit=fit,hold=hold,parameters=sum(p.numel() for p in model.parameters()),
                source={Path(f).name:digest(f) for f in [__file__,*[sys.modules[x].__file__
                        for x in ('impulse','template_world','train_response')]]},
                metrics=['total','single','norm','slope','pair','rate','full','mae_sse','mae_bits'])
    (a.out/'config.json').write_text(json.dumps(meta,indent=1,default=str))
    best = float('inf')
    with (a.out/'metrics.jsonl').open('x') as log:
        def report(row):
            row.update(seconds=round(time.monotonic()-start,3))
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            print(row['epoch'], row['seconds'],row['hold'],row.get('best'),flush=True)

        report(dict(epoch=0,hold=ascpu(evaluate(val,(mu,sigma,None),a.batch))))
        for epoch in range(1,a.epochs+1):
            model.train()
            logs = []
            for ix in torch.randperm(len(fit),device=a.device).split(a.batch):
                batch = subset(training,ix)
                metric = errors(batch,predicted(batch,templates))
                opt.zero_grad(set_to_none=True)
                metric[0].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
                opt.step()
                logs.append(metric.detach()*len(ix))
            model.eval()
            validate = evaluate(val,templates,a.batch)
            score = float(validate[0])
            if score<best:
                best = score
                save(model,a.out/'world.pt')
            report(dict(epoch=epoch,train=ascpu(torch.stack(logs).sum(0)/len(fit)),
                        hold=ascpu(validate),best=score==best,lr=opt.param_groups[0]['lr']))
            sched.step()
    best_templates = load_templates(a.impulses,a.out/'world.pt',a.device)
    check = evaluate(val,best_templates,a.batch)
    assert abs(float(check[0])-best)<1e-5
    export(a.out,fit+hold,data,best_templates,a.batch)
    print('best',ascpu(check),'weights',digest(a.out/'world.pt'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--impulses',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',type=Path,default=Path('large/split.json'))
    p.add_argument('--test',type=Path)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--threads',type=int,default=2)
    main(p.parse_args())
