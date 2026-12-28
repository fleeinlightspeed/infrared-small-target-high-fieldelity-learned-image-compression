"""Fit the v1 conditional head using the initial symbol statistics that were cached.
The restricted choice set is used only for a diagnostic loss and its measurement.
A standard ROIPolicy can load the result and score all 320 channels at deployment.
"""
import argparse
from pathlib import Path
import json
import copy
import numpy as np
import torch
from torch.nn import functional as F
from labels import digest,groups
from train_bc import load_first,initial,VisualOnly,prefix_arrays
from policy import start,Move,ROIPolicy


def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)


def observed(root,name):
    items={}
    same=opposite=0
    for sub in ('bank','convbank'):
        row=load(root/sub/'train'/Path(name).with_suffix('.pt'))
        # The action_bank.propose algebra stores (y-q)*direction, q*direction,
        # (q-mu)*direction and sigma. Undo orientation. No gradients, ranking,
        # savings labels or response estimates are inputs to either student.
        ok=row['valid']
        f=row['feature'][ok,1:5].clone()
        f[:,:3]*=row['delta'][ok,None]
        for p,sign,vector in zip(row['ids'][ok].tolist(),row['delta'][ok].tolist(),f):
            if p in items:
                assert items[p][1].equal(vector)
                same+=1
                opposite+=int(items[p][0]!=sign)
            items[p]=(sign,vector)
    return {i:v for i,(_,v) in items.items()},same,opposite


@torch.no_grad()
def examples(model,g,split,a):
    data,labels=load_first(a.data,g[split],split,'cpu')
    actions,counts,_=prefix_arrays(labels,'cpu')
    # Cache only network context (48 local features + 64 sequence features).
    context=[]
    def save_inputs(m,inp):
        context.append(inp[0][:,0,:112].clone())
    handle=model.symbol.register_forward_pre_hook(save_inputs)
    contexts=[]
    for j in range(0,len(labels),16):
        group=list(range(j,min(j+16,len(labels))))
        scene=initial(model,data,group)
        st=start(scene)
        context.clear()
        for t in range(8):
            step=model.step(scene,st,steps=8,forced=Move(*actions[group,t].unbind(1)))
            st=step.state
        contexts.append(torch.stack(context,1))
    handle.remove()
    h=torch.cat(contexts,0)
    examples=[]
    agreement=opposite=0
    for j,m in enumerate(labels):
        seen=set()
        info,same,opp=observed(a.bank,m['name'])
        agreement+=same
        opposite+=opp
        for t,(pos,sign) in enumerate(m['moves']):
            feasible=sorted(x for x in info if x%256==pos%256 and x not in seen)
            assert pos in feasible
            k=feasible.index(pos)
            direct=torch.stack([info[x] for x in feasible])
            rem,q,dev,sigma=direct.unbind(1)
            stats=torch.stack((q.asinh(),rem,dev.asinh(),sigma.clamp_min(.01).log()),-1)
            assert data['reference'][j].view(-1)[pos]==q[k]
            examples.append((j,t,h[j,t],torch.tensor([x//256 for x in feasible]),stats,k,sign))
            seen.add(pos)
    idx,step,feat,chs,values,best,sign=zip(*examples)
    pad=torch.nn.utils.rnn.pad_sequence
    return dict(context=torch.stack(feat),channel=pad(chs,True,padding_value=-1),
                stats=pad(values,True),label=torch.tensor(best)*2+torch.tensor(sign).gt(0).long(),
                index=torch.tensor(idx),step=torch.tensor(step),same=agreement,opposite=opposite)


def predict(net,d,idx,with_values):
    ids=d['channel'][idx]
    k=net.channel(ids.clamp_min(0))
    f=d['context'][idx,None].expand(-1,ids.shape[1],-1)
    stats=d['stats'][idx]
    if not with_values:
        stats=torch.zeros_like(stats)
    scores=net.symbol(torch.cat([f,k,stats],-1))
    return scores.masked_fill((ids<0).unsqueeze(-1),-torch.inf).flatten(1)


def measure(scores,d):
    choice=scores.argmax(-1)
    label=d['label']
    cell=scores.view(len(choice),-1,2)
    direction=cell[torch.arange(len(choice)),label//2].argmax(-1)
    options=d['channel'].ne(-1).sum(-1)
    many=options>1
    correct=(choice==label)
    ret=dict(n=len(label),correct=int(correct.sum()),channel=int(((choice//2)==(label//2)).sum()),
             direction_given_channel=int((direction==label%2).sum()),
             n_multi=int(many.sum()),correct_multi=int(correct[many].sum()),
             nll=float(F.cross_entropy(scores,label)),choices_mean=options.float().mean().item(),
             by_image=torch.bincount(d['index'],correct.float()).int().tolist())
    return ret


def compare(x,y,d):
    v=np.array(x['by_image'])-np.array(y['by_image'])
    draws=np.random.default_rng(1227).integers(len(v),size=(10000,len(v)))
    rates=v[draws].sum(1)/np.bincount(d['index'].numpy())[draws].sum(1)
    return dict(difference=v.sum().item()/len(d['label']),ci95=np.percentile(rates,[2.5,97.5]).tolist())


def fit(init,tr,te,with_values,seed):
    torch.manual_seed(seed)
    net=copy.deepcopy(init).requires_grad_(False)
    layers=[net.channel,net.symbol]
    for layer in layers:layer.requires_grad_(True)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.002,weight_decay=.001)
    net.train()
    for epoch in range(20):
        for idx in torch.randperm(len(tr['label'])).split(128):
            opt.zero_grad(set_to_none=True)
            scores=predict(net,tr,idx,with_values)
            loss=F.cross_entropy(scores,tr['label'][idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
    with torch.no_grad():
        net.eval()
        report=measure(predict(net,te,slice(None),with_values),te)
        net.latent[0].weight.zero_()
        net.latent[0].bias.zero_()
    return net,report


def run(a):
    torch.set_num_threads(a.threads)
    g=groups(a.split)
    model=VisualOnly().eval()
    model.load_state_dict(load(a.run/'chosen.pt'))
    assert json.loads((a.run/'config.json').read_text())['mode']=='visual_only_first_segment'
    tr=examples(model,g,'fit',a)
    te=examples(model,g,'hold',a)
    assert len(tr['label'])==4067 and len(te['label'])==443
    a.out.mkdir(exist_ok=False,parents=True)
    result=dict(description='Given the historical cell and observed channels, both signs always allowed. No image quality measured.',
                input_sha=digest(a.run/'chosen.pt'),matches=te['same'],opposite_sign_cross_checks=te['opposite'],
                train_matches=tr['same'],train_opposite=tr['opposite'],seeds={})
    print('observed',len(tr['label']),len(te['label']),te['same'],te['opposite'],flush=True)
    for seed in (1729,2718,3141):
        no,control=fit(model,tr,te,False,seed)
        yes,actual=fit(model,tr,te,True,seed)
        report=dict(visual=control,with_symbol=actual,paired=compare(actual,control,te))
        print(seed,control['correct'],actual['correct'],actual['channel'],actual['direction_given_channel'],report['paired'],flush=True)
        result['seeds'][str(seed)]=report
        if seed==1729:
            # Export a dense, ordinary student. Only the global latent projection
            # is zero. The per-symbol branch uses real inputs at every channel.
            weights=yes.state_dict()
            check=ROIPolicy().eval()
            check.load_state_dict(weights,strict=True)
            torch.save(weights,a.out/'student_first8.pt')
    result['output_sha']=digest(a.out/'student_first8.pt')
    (a.out/'results.json').write_text(json.dumps(result,indent=1))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',type=Path,required=True)
    p.add_argument('--threads',type=int,default=2)
    run(p.parse_args())
