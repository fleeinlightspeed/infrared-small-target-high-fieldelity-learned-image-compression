"""One paired fit with identical Z labels, minibatch schedule and starting weights."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from time import monotonic

import torch

import z_split_stream as st
import z_hard_fit as hard

SEED=122843
N=223
STEPS=280
BATCHES='6f15c05d53c109655dc99c450708177ca569430613ff4c6cf180b005738479c2'
HARD='c2e164a811210a73c2a3fc7cbbca4ad6d83f1cd44f36a5c1d492f740be58768c'


def fingerprint(named):
    h=hashlib.sha256()
    for k,v in named.items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def schedule():
    torch.manual_seed(SEED)
    m=st.ResponseActor()
    assert sum(p.numel() for p in m.parameters())==8498
    order=torch.stack([torch.randperm(N) for _ in range(40)])
    assert hashlib.sha256(order.numpy().tobytes()).hexdigest()==BATCHES
    return m.to('cuda'),order


def split_by_frame(b,names):
    groups=defaultdict(list)
    for j in b.tolist():
        groups[names[j]].append(j)
    return groups


def fit_data(c,cache=False):
    frames,rows={},[]
    for i in range(16):
        f=st.prepare(c,i)
        assert f.name not in frames
        frames[f.name]=f
        rows.extend((f.name,r) for r in f.rows)
    assert len(rows)==N and len(frames)==16
    y=torch.stack([r.targets for name,r in rows])
    assert y.shape==(N,144) and (y>1.e-4).sum()==7843 and (y < -1.e-4).sum()==24269
    assert (y.amax(1)>1.e-4).all() and (y.amin(1) < -1.e-4).all()
    if cache:
        fixed=st.model_for(st.SPLIT)
        xs=[]
        largest=[0.,0.]
        with torch.no_grad():
            for f in frames.values():
                e0=fixed.estimate(f.scene,c.templates[0])
                for r in f.rows:
                    x,g,p=st.one_step(c,f,r,e0)
                    xr,gr,pr=st.one_step(c,f,r,e0,True)
                    dx=float((x-xr).abs().max())
                    dg=float(((g+p)-(gr+pr)).abs().max())
                    assert dx<.002 and dg<.003,(f.name,r.t,dx,dg)
                    largest=[max(largest[0],dx),max(largest[1],dg)]
                    xs.append(x.cpu())
        c.meta['training_input_check']=largest
        bundle=dict(x=torch.stack(xs),targets=y,names=[name for name,r in rows],
                    steps=[r.t+1 for name,r in rows],keys=torch.stack([r.keys for name,r in rows]))
        assert torch.isfinite(bundle['x']).all()
        return frames,rows,bundle
    return frames,rows,y


def norms(module):
    totals={}
    for name,p in module.named_parameters():
        if p.requires_grad:
            assert p.grad is not None,name
            k=name.split('.')[0]
            totals[k]=totals.get(k,0.)+p.grad.detach().square().sum()
        else:
            assert p.grad is None,name
    return {k:float(v.sqrt()) for k,v in totals.items()}


def step(c,frames,rows,net,proxy,bundle,b,*,check=False):
    # Loss is a sum over states. Reuse each image's initial prediction only
    # within this optimizer update, then rebuild it with the updated weights.
    groups=split_by_frame(b,bundle['names'])
    size=len(b)
    assert size in (31,32)
    scores=torch.empty(size,145,device='cuda')
    indices=torch.empty(size,dtype=torch.long,device='cuda')
    positions={int(j):z for z,j in enumerate(b)}
    losses=torch.zeros(4,device='cuda')
    diff=torch.zeros((),device='cuda')
    for name,js in groups.items():
        if proxy is not None:
            frame=frames[name]
            e0=proxy.estimate(frame.scene,c.templates[0])
            assert e0.requires_grad
            if check:
                e0.retain_grad()
            x=torch.stack([st.one_step(c,frame,rows[j][1],e0)[0] for j in js])
            assert x.requires_grad
            if check:
                diff=torch.maximum(diff,(x.detach()-bundle['x'][js]).abs().max())
        else:
            x=bundle['x'][js]
        values=bundle['targets'][js]
        valid=torch.ones_like(values,dtype=torch.bool)
        labels=values.argmax(dim=1)+1
        logits=net(x,valid)
        ce,rank,negative,gaps=hard.objectives(logits,valid,labels,values)
        ((ce+rank)*(len(js)/size)).backward()
        if proxy is not None and check:
            assert e0.grad is not None and torch.isfinite(e0.grad).all() and e0.grad.norm()>0
        z=[positions[j] for j in js]
        scores[z]=logits.detach()
        indices[z]=negative
        losses[:2]+=torch.stack([ce.detach(),rank.detach()])*len(js)
        losses[2:]+=(gaps.detach()>0).sum(0)
    return scores,indices,losses,diff


def enable(bundle):
    for k in ('x','targets'):
        bundle[k]=bundle[k].to('cuda')


def check(a):
    c=st.setup(a,True)
    frames,rows,bundle=fit_data(c,True)
    st.save(bundle,a.out/'inputs.pt')
    enable(bundle)
    split=st.model_for(st.SPLIT,True)
    actor,order=schedule()
    b=order[0,:32]
    s0,i0,loss0,_=step(None,None,None,actor,None,bundle,b,check=True)
    actor.zero_grad(set_to_none=True)
    s,i,loss,diff=step(c,frames,rows,actor,split,bundle,b,check=True)
    drift=float((s-s0).abs().max())
    assert float(diff)<.002 and drift<.001 and torch.equal(i0,i)
    torch.testing.assert_close(loss,loss0,rtol=1.e-4,atol=.001)
    gradient=norms(split)
    assert set(gradient)=={'project','kernel','bias_head','residual_head'}
    assert all(0.<z<1.e7 for z in gradient.values())
    assert not norms(c.delta) and not norms(c.templates[2]) and not norms(c.model.net)
    c.meta.update(trainer=st.digest(Path(__file__)),hard=HARD,updates=0,seed=SEED,batches=BATCHES,
                  initial=fingerprint(actor.state_dict()),target=fingerprint({'targets':bundle['targets']}),
                  gradient=gradient,first_x_gap=float(diff),first_score_gap=drift,
                  outputs={'inputs.pt':st.digest(a.out/'inputs.pt')})
    st.save_json(c.meta,a.out/'manifest.json')
    print('PASS no update, 16 images, 223 states, 32112 labels, gradients',gradient,
          'max first input/logit gap',float(diff),drift,flush=True)


def train(a):
    joint=a.mode=='joint'
    ck=st.ready(a,'check')
    assert ck['trainer']==st.digest(Path(__file__)) and ck['hard']==HARD
    if joint:
        ctrl=st.ready(a,'control')
        assert ck['trainer']==ctrl['trainer']
    bundle=st.load(a.dest/'check/inputs.pt')
    assert len(set(bundle['names']))==16
    enable(bundle)
    assert ck['target']==fingerprint({'targets':bundle['targets']})
    if joint:
        c=st.setup(a,True)
        frames,rows,values=fit_data(c)
        assert torch.equal(values,bundle['targets'].cpu())
        assert [name for name,r in rows]==bundle['names']
        assert [r.t+1 for name,r in rows]==bundle['steps']
        assert torch.equal(torch.stack([r.keys for name,r in rows]),bundle['keys'])
        assert c.meta['labels']==ck['labels'] and c.meta['inputs']==ck['inputs']
        split=st.model_for(st.SPLIT,True)
        trainable=[p for p in split.parameters() if p.requires_grad]
        opt2=torch.optim.AdamW(trainable,lr=1.e-5,weight_decay=0.)
    else:
        c=frames=rows=split=None
    actor,order=schedule()
    assert ck['initial']==fingerprint(actor.state_dict())
    opt=torch.optim.AdamW(actor.parameters(),lr=.002,weight_decay=.001)
    meta={k:ck[k] for k in ('protocol','stream','split','delta','trainer','hard','inputs','labels',
              'fold','gpu','torch','syntheses','entropy_coding','seed','initial','target','batches')}
    meta.update(mode=a.mode,actor_parameters=8498,split_updates=591362 if joint else 0,
                frozen_input_sha=ck['outputs']['inputs.pt'],history=[],outputs={})
    scores=torch.zeros(40,N,145,device='cuda')
    mined=torch.zeros(40,N,device='cuda',dtype=torch.long)
    grads=torch.zeros(STEPS,2,device='cuda')
    first=None
    t0=monotonic()
    count=0
    for epoch,perm in enumerate(order,1):
        running=torch.zeros(4,device='cuda')
        for b in perm.split(32):
            opt.zero_grad(set_to_none=True)
            if joint:
                opt2.zero_grad(set_to_none=True)
            s,i,loss,diff=step(c,frames,rows,actor,split,bundle,b,check=(count==0))
            if count==0:
                first=s.cpu()
                if joint:
                    prior=st.load(a.dest/'control/first.pt')
                    gap=float((first-prior).abs().max())
                    assert gap<.001 and float(diff)<.002
                    meta.update(first_score_gap=gap,first_x_gap=float(diff),first_gradient=norms(split))
                st.save(first,a.out/'first.pt')
            grads[count,0]=torch.nn.utils.clip_grad_norm_(actor.parameters(),5.,error_if_nonfinite=True)
            if joint:
                grads[count,1]=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
            opt.step()
            if joint:
                opt2.step()
            scores[epoch-1,b]=s
            mined[epoch-1,b]=i
            running+=loss
            count+=1
        ce,rank,pos,neg=running.tolist()
        log=dict(epoch=epoch,updates=count,ce=ce/N,rank=rank/N,total=(ce+rank)/N,
                 active_positive=int(pos),active_negative=int(neg),elapsed=round(monotonic()-t0,2))
        assert torch.isfinite(running).all()
        meta['history'].append(log)
        print(json.dumps(log),flush=True)
    assert count==STEPS and (grads[:,0]>0).all() and torch.isfinite(scores).all()
    assert (mined>0).all() and (bundle['targets'][None].expand(40,-1,-1).gather(2,mined[:,:,None]-1)<-1.e-4).all()
    assert (grads[:,1]>0).all() if joint else not grads[:,1].any()
    st.save(actor.cpu().eval().state_dict(),a.out/'actor.pt')
    st.save(dict(scores=scores.cpu(),mined=mined.cpu(),norms=grads.cpu()),a.out/'trace.pt')
    if joint:
        current=split.cpu().eval().state_dict()
        original=st.load(st.SPLIT)['state']
        changes=defaultdict(float)
        for k,v in current.items():
            assert torch.isfinite(v).all()
            changes[k.split('.')[0]]+=float((v-original[k]).double().square().sum())
        assert changes['anchor']==0. and all(v>0 for k,v in changes.items() if k!='anchor')
        assert not norms(c.delta) and not norms(c.templates[2]) and not norms(c.model.net)
        meta.update(parameter_l2={k:v**.5 for k,v in changes.items()})
        st.save(dict(kind='split',state=current),a.out/'split.pt')
    meta.update(updates=count,peak_mebibytes=torch.cuda.max_memory_allocated()/2**20,
                outputs={p.name:st.digest(p) for p in sorted(a.out.glob('*.pt'))})
    st.save_json(meta,a.out/'manifest.json')
    print('PASS',a.mode,count,'updates, last epoch saved, no held-out inference, no synthesis',flush=True)


def main():
    a=st.arguments()
    assert st.digest(Path(hard.__file__))==HARD
    assert (a.dest/'swap.status').read_text().strip()=='0'
    if a.mode=='check':
        check(a)
    else:
        assert a.mode in ('control','joint')
        train(a)


if __name__=='__main__':
    main()
