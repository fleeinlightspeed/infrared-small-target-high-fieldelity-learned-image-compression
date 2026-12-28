"""Match hard vs softened G32 supervision on the same first-segment states.

Frozen image/state features are shared. The student receives neither costs nor
teacher scores as inputs. Missing symbol statistics are masked only in the
conditional training loss. The exported network can score the whole alphabet.
"""
import argparse
from pathlib import Path
import json
import math
import copy
import numpy as np

import torch
from torch.nn import functional as F
from labels import groups,digest
from policy import ROIPolicy,Move,start
from train_bc import load_first,initial,VisualOnly,prefix_arrays
from symbol_probe import load
from replay_one import get_inputs,observed_measurement,choose,rounding


@torch.no_grad()
def extract(a,model,names):
    data,metadata=load_first(a.data,names,'fit','cpu')
    rows=load(a.data/'first8_fit.pt')
    actions,_,_=prefix_arrays(metadata,'cpu')
    history={}
    def grab(key):
        def f(module,inp,out): history[key]=out.clone()
        return f
    h1=model.update.register_forward_hook(grab('grid'))
    h2=model.context.register_forward_hook(grab('ctx'))
    examples=[]
    for j in range(0,len(names),16):
        idx=list(range(j,min(j+16,len(names))))
        scene=initial(model,data,idx)
        state=start(scene)
        banks=[get_inputs(load(a.bank/'bank/train'/Path(names[i]).with_suffix('.pt'))) for i in idx]
        for info in banks:
            assert torch.equal(info['index'],torch.arange(72))
        coords=torch.stack([z['position'] for z in banks])
        for t in range(8):
            before=state.edits.flatten(1).gather(1,coords)==0
            state=model.step(scene,state,steps=8,forced=Move(*actions[idx,t].unbind(1))).state
            for k,i in enumerate(idx):
                if t>=len(rows[i]['position']):continue
                teacher=rows[i]['teacher_scores'][t]
                target=int(rows[i]['teacher_indices'][t])
                bank=banks[k]
                assert int(teacher.argmax())==target
                assert coords[k,target]==actions[i,t,0] and bank['sign'][target]==actions[i,t,1]
                assert not torch.isfinite(teacher[~before[k]]).any()
                examples.append((history['grid'][k],history['ctx'][k],scene.local[k],
                                  bank['position'],bank['stats'],bank['sign'],before[k],teacher))
    h1.remove()
    h2.remove()
    return [torch.stack(x) for x in zip(*examples)]


def loss(model,batch,temp):
    grid,ctx,local,coord,stats,sign,available,teacher=batch
    loc=coord%256
    n,k=coord.shape
    mass=(F.one_hot(teacher.argmax(-1),k).float() if temp==0 else (teacher/temp).softmax(-1))
    assert not (mass[~available]!=0).any()
    # Joint conditional log probability. The proposal direction is used only
    # for the supervision target. Competing signs are scored independently.
    active=local.gather(1,loc)
    route_logp=model.route(ctx).log_softmax(-1)
    region=route_logp.gather(1,torch.where(active,1,2))
    raw=model.cell(F.silu(grid+model.query(ctx)[:,:,None,None])).flatten(1)
    inside=raw.masked_fill(~local,-1e9).log_softmax(-1)
    outside=raw.masked_fill(local,-1e9).log_softmax(-1)
    point=torch.where(local,inside,outside).gather(1,loc)
    at=grid.flatten(2).transpose(1,2)[torch.arange(n)[:,None],loc]
    features=torch.cat((at,ctx[:,None].expand(-1,k,-1),model.channel(coord//256),stats),-1)
    logits=model.symbol(features).masked_fill(~available[:,:,None],-1e9)
    maximum=torch.full((n,256),-1e9).scatter_reduce(1,loc,logits.detach().amax(-1),reduce='amax')
    normalized=logits-maximum.gather(1,loc)[:,:,None]
    sums=torch.zeros(n,256).scatter_add(1,loc,normalized.exp().sum(-1)*available.float())
    pair=normalized.gather(2,(sign>0).long()[...,None]).squeeze(-1)
    logp=pair-sums.gather(1,loc).clamp_min(1e-30).log()
    return -((region+point+logp)*mass).sum(1).mean()


def train(init,batch,temp,seed,epochs):
    torch.manual_seed(seed)
    model=copy.deepcopy(init).requires_grad_(False)
    for layer in (model.cell,model.query,model.route,model.channel,model.symbol):
        layer.requires_grad_(True)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0015,weight_decay=.001)
    losses=[]
    for epoch in range(epochs):
        total=0.
        n=len(batch[0])
        for ids in torch.randperm(n).split(96):
            value=loss(model,[v[ids] for v in batch],temp)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            total+=float(value.detach())*len(ids)
        losses.append(total/n)
    model.requires_grad_(False)
    model.latent[0].weight.zero_()
    model.latent[0].bias.zero_()
    return model,losses


def run(a):
    torch.set_num_threads(2)
    split=groups(a.split)
    model=VisualOnly().eval()
    model.load_state_dict(load(a.run/'chosen.pt'))
    d=extract(a,model,split['fit'])
    assert len(d[0])==4067
    out=a.out
    out.mkdir(parents=True,exist_ok=False)
    cfg=dict(epochs=a.epochs,source_sha=digest(__file__),base_sha=digest(a.run/'chosen.pt'),
             scope='fit 583 sequences. Hold 64. One-step quality restricted to 72 historical signed actions.',
             counts=len(d[0]),experiments={})
    print('ready',len(d[0]),flush=True)
    for temp,name in [(0.,'hard'),(2.,'soft')]:
        for seed in (1729,2718,3141):
            net,curve=train(model,d,temp,seed,a.epochs)
            tag=name+str(seed)
            torch.save(net.state_dict(),out/(tag+'.pt'))
            cfg['experiments'][tag]=dict(temperature=temp,seed=seed,losses=curve,
                                         weights_sha=digest(out/(tag+'.pt')))
            print(tag,curve[0],curve[-1],flush=True)
    (out/'settings.json').write_text(json.dumps(cfg,indent=1))
    # Only after all six training runs are frozen, measure on held-out images.
    names=split['hold']
    x,_=load_first(a.data,names,'hold','cpu')
    x['reference'].zero_()
    raw=[load(a.bank/'bank/train'/Path(n).with_suffix('.pt')) for n in names]
    support=[get_inputs(v) for v in raw]
    choices={'L':[None]*len(names),'round_roi':rounding(support,x,True)}
    for key in cfg['experiments']:
        choices[key]=choose(out/(key+'.pt'),x,support,True)
    measured={k:np.array([observed_measurement(r,j) for r,j in zip(raw,acts)]) for k,acts in choices.items()}
    base=measured['L']
    summary={}
    gt=load(a.data/'first8_hold.pt')
    first=[int(t['teacher_indices'][0]) for t in gt]
    for k,v in measured.items():
        summary[k]=dict(gain=10*math.log10(base[:,0].sum()/v[:,0].sum()),
                        bg_delta=10*math.log10(base[:,1].sum()/v[:,1].sum()),
                        mean_est_bits=v[:,2].mean(),improved=int((v[:,0]<base[:,0]).sum()),
                        worse=int((v[:,0]>base[:,0]).sum()),
                        same_as_G32=sum(q==p for q,p in zip(choices[k],first)))
    boots=np.random.default_rng(1729).integers(len(names),size=(10000,len(names)))
    by_seed={k:v[:,0] for k,v in measured.items()}
    report={}
    for ctrl in ['soft','hard','round_roi','L']:
        w=np.stack([s for k,s in by_seed.items() if k.startswith(ctrl)])
        report[ctrl]=10*np.log10(base[:,0][boots].sum(1)[None,:]/w[:,boots].sum(2)).mean(0)
    for l,r in [('soft','hard'),('hard','round_roi'),('soft','round_roi')]:
        summary[l+'_vs_'+r]=dict(ci95=np.percentile(report[l]-report[r],[2.5,97.5]).tolist())
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    (out/'rows.json').write_text(json.dumps(dict(names=names,choices=choices,
                                                scores={k:v.tolist() for k,v in measured.items()})))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('out','run','data','bank','split'):
        p.add_argument('--'+n,required=True,type=Path)
    p.add_argument('--epochs',type=int,default=16)
    run(p.parse_args())
