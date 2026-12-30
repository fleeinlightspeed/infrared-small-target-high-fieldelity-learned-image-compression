"""Train a reference-relative estimator of the joint effect of real integer moves."""
import argparse
import json
from pathlib import Path
from time import monotonic

import torch
from action_bank import apply_moves, regions
from base import DEVICE, Model, sha
from dynamic_codec import load_manifest
from dynamic_graph import enable
from dynamic_rounds import one_block
from policy_data import partitions, train_images
from reduced_delta import Delta, delta_features
from reduced_dynamic import proposal
from response_codec import select_prefix
from response_policy import indicators
from search import luma
from search_student import State


@torch.no_grad()
def collect(model, db, names, policy, views):
    actor, opts, templates = policy
    net = model.net
    assert (opts.rounds,opts.steps) == (4,32)
    data = torch.empty((len(names)*4*views,19,256,256),device=DEVICE,dtype=torch.float16)
    n = 0
    start = monotonic()
    for rot in range(views):
        for i,name in enumerate(names):
            image,core,box = (torch.rot90(t,rot,(-2,-1)).contiguous() for t in db.read([name]))
            if not core.any():
                continue
            x = luma(image)
            y,z = model.enc(image,box)
            zh = z.round()+model.med
            h = torch.cat((net.h_mean_s(zh),net.h_scale_s(zh)),1)
            q0 = y.round()
            mu,sigma,corr0 = net.tca(h,q0)
            state = State(y,q0,mu,sigma,image,core,box)
            masks = regions(state)
            e0 = luma(net.g_s(q0+.5*corr0.tanh()).clamp(0,1))-x
            obs_error = e0
            used = torch.zeros_like(q0,dtype=torch.bool)
            full = None
            for j in range(4):
                obs,px,response = proposal(net,state,masks,obs_error,full,used,templates,opts)
                if not j:
                    base, rate0 = obs.distortion.initial[0], obs.base_rate
                trace,_ = one_block(obs,actor,'dynamic',8,obs.base_rate-rate0)
                paths = indicators(trace,obs.valid.size(1))[:,0,0]
                moves = int(paths[-1].sum())
                if not moves:
                    break
                length = select_prefix(trace,base,opts) if j==3 else moves
                if not length:
                    break
                chosen = paths[length-1]
                q = apply_moves(state.q,dict(ids=obs.ids,delta=obs.delta),chosen[None])
                changed = q.ne(state.q)
                assert not (changed & used).any()
                used |= changed
                mu,sigma,corr = net.tca(h,q)
                actual = luma(net.g_s(q+.5*corr.tanh()).clamp(0,1))-x
                v = delta_features(q0,corr0,y,x,e0,q,corr,*templates[:2])
                data[n].copy_(torch.cat([v,(actual-e0)[:,None],core,box],1)[0])
                n += 1
                state = state._replace(q=q,mu=mu,sigma=sigma)
                if rot%2 == 0:
                    obs_error = actual
                else:
                    # Alternate views use the existing sparse rollout, without teacher feedback.
                    correction = chosen.to(response) @ response[0]
                    obs_error = obs_error.flatten(1).scatter_add(1,px,correction[None]).reshape_as(x)
                    obs_error = (x+obs_error).clamp(0,255)-x
                    full = trace[length-1].error[0,0,3].clamp_min(0)
            if i==0 or (i+1)%50==0 or i+1==len(names):
                print('views/images/records/sec',rot+1,i+1,n,round(monotonic()-start,1),flush=True)
    for chunk in data[:n].split(64):
        assert torch.isfinite(chunk).all()
    return data[:n]


def sample(data,n=32,k=48):
    a = torch.randint(len(data),(n,),device=data.device)
    focus = data[a,17].float()
    focus[n//2:] = data[a[n//2:],8].float().abs()
    p = torch.multinomial(focus.flatten(1)+1.e-7,1)[:,0]
    def axis(loc):
        lo = (loc-torch.randint(10,k-10,(n,),device=data.device)).clamp(0,256-k)
        return lo[:,None]+torch.arange(k,device=data.device)
    y,x = axis(p//256),axis(p%256)
    batch = data.permute(0,2,3,1)[a[:,None,None],y[:,:,None],x[:,None,:]]
    return batch.permute(0,3,1,2).float()


@torch.no_grad()
def validate(model,data):
    vals = {}
    pred,var = [torch.cat(seq) for seq in zip(*[model(chunk[:,:16].float())
                                               for chunk in data.split(8)])]
    target = data[:,16:17].float()
    base = data[:,10:11].float()
    w = .8*data[:,17:18].float()+.18*torch.nn.functional.max_pool2d(
        data[:,17:18].float(),3,1,1)+.02*data[:,18:19].float()
    for key,y in [('impulse',data[:,0:1].float()), ('with_tca',data[:,:2].float().sum(1,True)),
                  ('learned',pred)]:
        error = (y-target).square()
        vals[key+'_roi'] = float((w*error).sum()/(w*base.square()).sum())
        vals[key+'_full'] = float(error.sum()/target.square().sum())
    vals['uncertainty_ratio'] = float(var.sum()/(pred-target).square().sum())
    return vals


def fit(a):
    torch.manual_seed(1230)
    out = a.out
    out.mkdir(parents=True,exist_ok=False)
    db = train_images()
    parts = partitions()
    names = parts['train'][:583]
    dev_names = parts['train'][583:]
    assert not set(names+dev_names)&set(parts['test']+parts['val'])
    teacher = Model('L')
    policy = enable(load_manifest(a.config,Path.cwd(),method='R4')['R4'])
    dev = collect(teacher,db,dev_names,policy,1)
    data = collect(teacher,db,names,policy,a.views)
    del teacher,policy
    torch.cuda.empty_cache()
    model = Delta().to(DEVICE,memory_format=torch.channels_last)
    meta = dict(train=names,dev=dev_names,views=a.views,seed=1230,steps=a.steps,
                samples=len(data),dev_samples=len(dev),weights=sum(p.numel() for p in model.parameters()),
                code=sha(Path(__file__).read_bytes()),config=sha(a.config.read_bytes()))
    (out/'fit.json').write_text(json.dumps(meta,indent=2))
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.steps,eta_min=.00003)
    best = float('inf')
    start = monotonic()
    for step in range(1,a.steps+1):
        batch = sample(data)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred,var = model(batch[:,:16])
        diff = (pred-batch[:,16:17]).square()
        weight = 1 + 4*batch[:,17:18] + batch[:,18:19]
        nll = diff.detach()/(var+.0025) + (var+.0025).log()
        cost = (diff+.0025).sqrt()+.15*diff+.025*nll
        loss = (weight*cost)[:,:,6:-6,6:-6].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        anneal.step()
        if step in (1,100) or step%400==0 or step==a.steps:
            metrics = validate(model,dev)
            value = metrics['learned_roi']+.2*metrics['learned_full']
            rec = dict(step=step,score=value,seconds=monotonic()-start,loss=float(loss),**metrics)
            print(step,round(rec['seconds'],1),metrics,flush=True)
            with (out/'learning.jsonl').open('a') as f:
                f.write(json.dumps(rec,allow_nan=False)+'\n')
            if value<best:
                best = value
                torch.save(dict(kind='delta',state=model.state_dict()),out/'delta.pt')
                (out/'best.json').write_text(json.dumps(rec,indent=2))
    print('best',best,sha((out/'delta.pt').read_bytes()),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--views',type=int,default=2)
    p.add_argument('--steps',type=int,default=6000)
    fit(p.parse_args())
