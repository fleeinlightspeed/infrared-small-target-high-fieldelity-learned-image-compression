"""Fit image-disjoint file-overflow predictor on actual entropy-coded prefixes.

The movement parameters never receive gradients from this fit. Each sampled
prefix contributes one binary outcome, including the complete FTIC-L header.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dynamic_policy import DynamicActor


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensors(a):
    cfg = json.loads((a.data/'config.json').read_text())
    split = json.loads(a.split.read_text())
    assert cfg['fit']==split['train'][:583] and cfg['hold']==split['train'][583:]
    assert len(set(cfg['names']))==len(cfg['names'])==647
    assert cfg['fit']+cfg['hold']==cfg['names']
    assert not set(cfg['names']).intersection(a.test.read_text().splitlines()+split['val'])
    rows = json.loads((a.data/'records.json').read_text())
    assert [r['name'] for r in rows]==cfg['names']
    features,rate,true,valid,inputs,labels,steps,index,endpoint = [],[],[],[],[],[],[],[],[]
    if a.bank:
        hashes = json.loads((a.bank/'hashes.json').read_text())
    for i,row in enumerate(rows):
        name = Path(row['name']).stem+'.pt'
        path = a.data/'features'/name
        assert digest(path)==row['features']
        f = torch.load(path,weights_only=True,map_location='cpu')
        x,r = f['x'],f['rate']
        assert x.shape==(144,28) and r.shape==(144,) and x[:,24].eq(1/16).all()
        assert x.isfinite().all() and r.isfinite().all()
        features.append(x)
        if a.bank:
            src = a.bank/'train'/name
            assert hashes['train/'+name]==digest(src)
            t = torch.load(src,weights_only=True,map_location='cpu')
            assert t['ids'].equal(f['ids'])
            torch.testing.assert_close(t['est_rate'],r,rtol=1.e-4,atol=1.e-4)
            true.append(t['rate']-r)
            valid.append(t['valid'].bool())
        for q in row['prefix']:
            used = torch.zeros_like(r)
            used[q['columns']] = 1
            assert int(used.sum())==len(q['columns']) and 0<used.sum()<=q['steps']<=32
            assert abs(q['pred_bits']-float(used@r))<1e-4
            index.append(i)
            inputs.append(used)
            rate.append(q['pred_bits'])
            steps.append(q['steps'])
            endpoint.append(q['endpoint'])
            labels.append(float(q['size']>row['size']))
    x = torch.stack(features)
    ids,mask,steps = torch.tensor(index),torch.stack(inputs),torch.tensor(steps)
    over,bits = torch.tensor(labels),torch.tensor(rate)
    # Only gather changed positions. Padded actions are masked out of both sums.
    n = int(mask.sum(-1).max())
    used,cols = mask.topk(n,dim=1)
    f = x[ids[:,None],cols]
    f[:,:,24] = steps[:,None].reciprocal()
    train = ids<583
    full = (x[:583],torch.stack(true)[:583],torch.stack(valid)[:583]) if a.bank else None
    return f,used,bits,over,train,torch.tensor(endpoint),full


def logits(params,used,bits):
    mean = bits + (params[...,0]*used).sum(-1)
    scale = (1+(F.softplus(params[...,1])*used).sum(-1)).sqrt()
    return mean/scale


def evaluate(z,y):
    p = z.sigmoid()
    assert z.isfinite().all() and y.numel()
    yes,no = p[y==1],p[y==0]
    auc = None
    if len(yes) and len(no):
        gap = yes[:,None]-no[None]
        auc = float(((gap>0).float()+.5*(gap==0)).mean())
    return dict(prefixes=len(y),observed=float(y.mean()),predicted=float(p.mean()),
                nll=float(F.binary_cross_entropy_with_logits(z,y)),auc=auc,
                brier=float((p-y).square().mean()))


def combine(actor,head,save):
    params = torch.load(actor,weights_only=True,map_location='cpu')
    model = DynamicActor(rate_head=True)
    missing,extra = model.load_state_dict(params,strict=False)
    assert not extra and missing and all(k.startswith('rate_head.') for k in missing)
    model.rate_head.load_state_dict(head)
    assert all(model.state_dict()[k].equal(t) for k,t in params.items())
    torch.save(model.state_dict(),save)


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    start = time.monotonic()
    a.out.mkdir(parents=True,exist_ok=False)
    x,used,bits,y,train,endpoint,full = tensors(a)
    hold = ~train
    model = DynamicActor(rate_head=True).rate_head
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.02)
    n = int(train.sum())
    meta = dict(args=vars(a),source={Path(p).name:digest(p) for p in
                    [__file__,sys.modules['dynamic_policy'].__file__]},
                files={p:digest(a.data/p) for p in ('config.json','records.json')},
                split=digest(a.split),actors={k:digest(p) for k,p in a.actor},
                fit=n,hold=int(hold.sum()),parameters=sum(p.numel() for p in model.parameters()))
    if a.bank:
        meta['bank'] = digest(a.bank/'hashes.json')
    def metrics(out):
        return dict(hold=evaluate(out[hold],y[hold]),end=evaluate(out[hold&endpoint],y[hold&endpoint]))
    prob = ((bits+3)/8).clamp(.001,.999)
    meta['linear'] = metrics(torch.logit(prob))
    # Best scalar logistic fit, optimized on the training prefixes alone.
    coeff = torch.tensor([.4,-1.],requires_grad=True)
    fit = torch.optim.LBFGS([coeff],max_iter=64,line_search_fn='strong_wolfe')
    def closure():
        fit.zero_grad()
        loss = F.binary_cross_entropy_with_logits(coeff[0]*bits[train]+coeff[1],y[train])
        loss.backward()
        return loss
    fit.step(closure)
    meta['logistic'] = dict(coef=coeff.tolist(),**metrics(coeff[0].detach()*bits+coeff[1].detach()))
    print('data',n,int(hold.sum()),'logistic',meta['logistic'],flush=True)
    history,best = [],float('inf')
    for epoch in range(1,a.epochs+1):
        model.train()
        indices = train.nonzero().flatten()[torch.randperm(n)]
        for idx in indices.split(a.batch):
            logit = logits(model(x[idx]),used[idx],bits[idx])
            loss = F.binary_cross_entropy_with_logits(logit,y[idx])
            if full is not None and a.aux>0:
                fx,delta,mask = full
                i = torch.randint(len(fx),(24,))
                pred = model(fx[i])[...,0]
                loss = loss+a.aux*F.smooth_l1_loss(pred[mask[i]],delta[i][mask[i]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            out = logits(model(x),used,bits)
            record = dict(epoch=epoch,fit_nll=float(F.binary_cross_entropy_with_logits(out[train],y[train])),
                          **metrics(out))
            history.append(record)
            if record['hold']['nll']<best:
                best = record['hold']['nll']
                meta['best'] = record
                torch.save(model.state_dict(),a.out/'risk.pt')
            if epoch==1 or epoch%10==0:
                print(epoch,record['hold'],flush=True)
    params = torch.load(a.out/'risk.pt',weights_only=True)
    for k,p in a.actor:
        assert k.isalnum()
        combine(p,params,a.out/(k+'_best.pt'))
    meta.update(elapsed=time.monotonic()-start,history=history)
    (a.out/'summary.json').write_text(json.dumps(meta,default=str,indent=1,allow_nan=False))
    print('best',meta['best'],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True,type=Path)
    p.add_argument('--bank',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--actor',nargs=2,action='append',required=True)
    p.add_argument('--split',type=Path,default=Path('large/split.json'))
    p.add_argument('--test',type=Path,default=Path('inputs/test.txt'))
    p.add_argument('--aux',type=float,default=.12)
    p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--batch',type=int,default=160)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--epochs',type=int,default=50)
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    run(p.parse_args())
