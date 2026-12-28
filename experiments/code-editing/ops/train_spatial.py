"""Fit local signed impulse corrections with frozen decoder, no target labels."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dynamic_spatial import SpatialWorld, image_features, patches
from impulse import SparseSupport,pad_support
from template_world import estimates,distortion
from train_response import records,digest,save
from train_template import errors,ascpu


def read_samples(a,names):
    bank_hash = json.loads((a.bank/'hashes.json').read_text())
    image_hash = json.loads((a.images/'hashes.json').read_text())
    def checked(path,expected):
        assert digest(path)==expected
        return torch.load(path,map_location='cpu',weights_only=True)
    samples = []
    for name in names:
        file = Path(name).stem+'.pt'
        data = checked(a.bank/'train'/file,bank_hash['train/'+file])
        aux = checked(a.bank/'context'/file,bank_hash['context/'+file])
        assert all(data[k].equal(aux[k]) for k in ('ids','delta'))
        img = checked(a.images/'data'/file,image_hash[file])
        # Only original decoded luminance is used. No derivative or GT label is a feature.
        support = SparseSupport(*(aux[k] for k in SparseSupport._fields))
        torch.testing.assert_close(img['error'].flatten()[support.pixel],support.error,atol=1.e-3,rtol=1.e-4)
        pixels = image_features(img['lum'][None],pad_support([support]))[0]
        sample = {k:data[k] for k in ('feature','ids','delta','valid','linear','gram','rate')}
        sample.update({k:aux[k] for k in ('header','correction','response')})
        samples.append(dict(sample,support=support,context=pixels,name=name))
    return samples


def pack(items,device):
    # Padding only contributes zero to both pixel and aggregate losses.
    size = max(1,max(len(x['support'].pixel) for x in items))
    def combine(t):
        return torch.stack(t).to(device)
    def pad(t):
        return F.pad(t,(0,size-t.size(-1)))
    result = {k:combine([row[k] for row in items]) for k in
              ('feature','ids','delta','valid','linear','gram','rate','header','correction')}
    result.update({k:combine([pad(getattr(x['support'],k)) for x in items]) for k in SparseSupport._fields})
    result['response'] = combine([pad(x['response']) for x in items])
    result['context'] = combine([pad(x['context'].T).T for x in items])
    return result


def batches(samples,a):
    order = sorted(range(len(samples)),key=lambda i:len(samples[i]['support'].pixel))
    groups = []
    while order:
        p = max(1,len(samples[order[-1]]['support'].pixel))
        n = max(1,min(a.batch,12000//p))
        index,order = order[-n:],order[:-n]
        groups.append((index,pack([samples[i] for i in index],a.device)))
    return groups


def model_outputs(v,maps,std,model):
    sup = SparseSupport(*(v[k] for k in SparseSupport._fields))
    e = estimates(sup,v,v['correction'],v['header'],maps,std)
    local = patches(sup,v,e,maps,16)
    parts = model(sup,v,e,v['context'],local)
    return distortion(sup,parts),parts[0]


def losses(v,maps,std,model,a):
    result,pixels = model_outputs(v,maps,std,model)
    base = errors(v,result)
    w = (v['mask']*pixels.new_tensor([.8,.18,.02])[None,:,None]).sum(1)
    weight = w[:,None]*v['valid'][...,None]
    d = pixels-v['response']
    # Normalize within action and retain an absolute floor for nearly inactive responses.
    cost = (weight*d.square()).sum(-1)/(.5+(weight*v['response'].square()).sum(-1))
    point = cost.log1p().sum()/v['valid'].sum().clamp_min(1)
    score = base[0]+a.pixel_weight*point
    return torch.cat([score[None],base,point[None]])


@torch.no_grad()
def evaluate(groups,maps,std,model,a):
    model.eval()
    return sum(losses(v,maps,std,model,a)*len(index) for index,v in groups)/sum(len(i) for i,_ in groups)


@torch.no_grad()
def export(a,groups,names,maps,std,net):
    out = {k:[] for k in ('gram','linear','rate','ids','delta')}
    order = []
    for offset,block in groups:
        for index,data in block:
            x,_ = model_outputs(data,maps,std,net)
            for k in out:
                v = data[k] if k in ('ids','delta') else x[k]
                assert v.isfinite().all()
                out[k].append(v.cpu())
            order.extend(offset+i for i in index)
    assert sorted(order)==list(range(len(names)))
    perm = torch.tensor(order).argsort()
    values = {k:torch.cat(v)[perm] for k,v in out.items()}
    torch.save(dict(names=names,**values),a.out/'estimates.pt')

def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    fit,hold = records(a)
    assert a.epochs>0 and a.batch>0 and a.width>0 and a.pixel_weight>=0
    for source in (a.images,a.bank):
        groups = json.loads((source/'config.json').read_text())
        assert groups['fit']==fit and groups['hold']==hold
    raw = torch.load(a.templates,map_location=a.device,weights_only=True)
    assert set(raw['names'])<=set(fit)
    maps,std = raw['mean'],raw['std']
    model = SpatialWorld(a.width).to(a.device)
    state = torch.load(a.start,map_location=a.device,weights_only=True)
    assert set(state)=={k for k in model.state_dict() if k.startswith(('net.','channel.'))}
    model.load_state_dict(state,strict=False)
    base_params = [p for k,p in model.named_parameters() if k in state]
    extra = [p for k,p in model.named_parameters() if k not in state]
    opt = torch.optim.AdamW([dict(params=base_params,lr=a.lr*a.relative),
                             dict(params=extra,lr=a.lr)],weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs,eta_min=a.lr*.04)
    a.out.mkdir(exist_ok=False)
    info = dict(args=vars(a),fit=fit,hold=hold,parameters=sum(p.numel() for p in model.parameters()),
                metrics=['score','aggregate','single','norm','slope','pair','rate','full','mae_sse','mae_bits','point'],
                source={Path(x).name:digest(x) for x in [__file__,*[sys.modules[k].__file__ for k in
                        ('dynamic_spatial','template_world','impulse','train_template','train_response')]]},
                hashes={str(f):digest(f) for f in (a.split,a.test,a.start,a.templates,
                                                  a.bank/'hashes.json',a.images/'hashes.json')})
    (a.out/'config.json').write_text(json.dumps(info,indent=1,default=str))
    print('Reading',len(fit),len(hold),info['parameters'],flush=True)
    start = time.monotonic()
    train = batches(read_samples(a,fit),a)
    val = batches(read_samples(a,hold),a)
    best = float('inf')
    with (a.out/'metrics.jsonl').open('x') as f:
        for epoch in range(a.epochs+1):
            training = []
            if epoch:
                model.train()
                rng.shuffle(train)
                for ix,data in train:
                    opt.zero_grad(set_to_none=True)
                    loss = losses(data,maps,std,model,a)
                    loss[0].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
                    opt.step()
                    training.append(loss.detach()*len(ix))
                sched.step()
            actual = evaluate(val,maps,std,model,a)
            score = float(actual[0])
            improved = score<best and epoch>0
            if improved:
                best = score
                save(model,a.out/'world.pt')
            row = dict(epoch=epoch,seconds=round(time.monotonic()-start,3),hold=ascpu(actual),
                       train=ascpu(sum(training)/len(fit)) if training else None,best=improved,
                       peak_mib=round(torch.cuda.max_memory_allocated()/2**20) if str(a.device)=='cuda' else 0)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(epoch,row['seconds'],*[round(k,4) for k in row['hold']],improved,row['peak_mib'],flush=True)
    model.load_state_dict(torch.load(a.out/'world.pt',map_location=a.device,weights_only=True))
    assert abs(float(evaluate(val,maps,std,model,a)[0])-best)<1.e-5
    export(a,[(0,train),(len(fit),val)],fit+hold,maps,std,model)
    print('best',best,digest(a.out/'world.pt'),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    for k,v in [('templates','overnight-1227/impulse/impulses16.pt'),('start','overnight-1227/world_conv/world.pt'),
                ('bank','dynamic-1227/wide'),('images','dynamic-1227/derivatives'),
                ('test','inputs/test.txt'),('split','large/split.json')]:
        p.add_argument('--'+k,type=Path,default=Path(v))
    p.add_argument('--device',default='cuda')
    for k,v in [('epochs',32),('width',24),('seed',1729),('batch',16)]:
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.003)
    p.add_argument('--relative',type=float,default=.25)
    p.add_argument('--pixel-weight',type=float,default=2.)
    main(p.parse_args())
