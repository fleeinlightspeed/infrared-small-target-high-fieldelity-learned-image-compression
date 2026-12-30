"""Single dynamic-head ablation at 3374 updates. Same as fit.py except 22 batches in the final epoch.

The dynamic model, optimizers, per-step masks and RL returns are unchanged.
The data order uses an explicit generator independent of policy exploration.
GRPO-only and rule-only routes do not load a teacher. No early stopping.
"""
import argparse, os, random, hashlib, json, time, sys
from dataclasses import asdict
from pathlib import Path
import torch
import dynamic_train as dt
from dynamic_policy import DynamicActor, initial_input, readout, signals
from edit_world import advance,begin,stack_data,subset
from response_policy import valid_moves,proxy_score,static_features,ResponseActor
from response_train import Reward,draw
from train_dynamic import assemble
from train_response import save,digest,records

@torch.no_grad()
def demonstrate(actor,teacher,obs,steps,noise):
    if teacher is not None:
        return original_demo(actor,teacher,obs,steps,noise)
    x0,m=initial_input(obs,steps)
    form=actor(x0,m)
    state=begin(obs,2)
    path=[]
    for remaining in range(steps,0,-1):
        x=signals(obs,state,remaining)
        ok=valid_moves(obs,state,remaining)
        scores=proxy_score(obs,state)
        scores[...,1:].masked_fill_(~ok,-torch.inf)
        labels=scores.argmax(-1)
        chosen=labels.clone()
        student=readout(form,x,ok)[:,1]
        chosen[:,1]=draw(student/noise)[0] if noise else student.argmax(-1)
        path.append((x,ok,state.alive,labels))
        state=advance(obs,state,chosen)
    return x0,m,tuple(torch.stack(v) for v in zip(*path))
original_demo=dt.demonstrate

def save_json(path,thing):
    path.write_text(json.dumps(thing,indent=1,default=str,allow_nan=False)+'\n')
def sha_weights(actor):
    h=hashlib.sha256()
    for k,v in actor.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def train(a):
    assert a.start=="scratch" and a.objective=="linear" and a.batch in (None,16) and a.epochs==46 and a.seed==1729
    t0=time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    assert a.epochs>0 and __debug__
    assert a.teacher is not None or (a.start not in ('copy','project') and a.objective!='teacher')
    assert (a.start=='load')==(a.init is not None)
    assert a.teacher is None or a.start in ('copy','project') or a.objective=='teacher'
    out=Path(os.environ['O'])/'fit'
    out.mkdir()
    names,hold=records(a)
    bank=json.loads((a.bank/'config.json').read_text())
    assert (bank['fit'],bank['hold'])==(names,hold) and len(names)==583
    hashes=json.loads((a.bank/'hashes.json').read_text())
    for name in names+hold:
        rel='train/'+Path(name).stem+'.pt'
        assert digest(a.bank/rel)==hashes[rel]
    inputs=stack_data(a.bank/'train',names,a.device)
    val=stack_data(a.bank/'train',hold,a.device)
    assert all(v.isfinite().all() for v in [*inputs.values(),*val.values()])
    actor=DynamicActor().to(a.device)
    teacher=None
    if a.teacher:
        teacher=ResponseActor().to(a.device)
        teacher.load_state_dict(torch.load(a.teacher,map_location=a.device,weights_only=True))
        teacher.eval().requires_grad_(False)
    count=0
    if a.start=='load':
        actor.load_state_dict(torch.load(a.init,map_location=a.device,weights_only=True))
    elif a.start=='project':
        def examples():
            for ix in torch.arange(len(names),device=a.device).split(32):
                obs,_,_=assemble(subset(inputs,ix),128,16,a.observation)
                yield obs,16
        count=dt.initialise(actor,teacher,examples(),.001)
    elif a.start=='copy':
        for k in ('move','stop','body'):
            getattr(actor,k).load_state_dict(getattr(teacher,k).state_dict())
    if a.constant or a.start in ('copy','scratch'):
        for head in (actor.slope,actor.stop_slope):
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
            if a.constant: head.requires_grad_(False)
    assert a.start=='scratch' and not a.constant and a.freeze in ('action','stop')
    frozen=actor.slope if a.freeze=='action' else actor.stop_slope
    active=actor.stop_slope if a.freeze=='action' else actor.slope
    frozen.requires_grad_(False)
    assert all(p.requires_grad for p in active.parameters())
    rl=a.objective in ('linear','log')
    lr=a.lr or (.00025 if rl else .00065)
    batch=a.batch or (16 if rl else 24)
    reward=Reward(linear_mix=float(a.objective=='linear'))
    seed=a.seed
    rng=random.Random(seed)
    shuffle=torch.Generator(device=a.device).manual_seed(seed)
    torch.manual_seed(seed)
    dt.demonstrate=demonstrate
    val_obs,val_gt,val_real=assemble(val,128,16,a.observation)
    opt=torch.optim.AdamW(actor.parameters(),lr=lr,weight_decay=.01)
    inputs_sha=digest(a.bank/'hashes.json')
    cfg=dict(args=vars(a),fit=names,hold=hold,split=digest(a.split),bank=inputs_sha,
             teacher=digest(a.teacher) if a.teacher else None,initial=digest(a.init) if a.init else None,
             init_tensor_sha=sha_weights(actor),batch=batch,lr=lr,weight_decay=.01,passes=2 if rl else 1,
             reward=asdict(reward) if rl else None,group=32 if rl else 2,discount=.9 if rl else None,
             source={Path(p).name:digest(p) for p in [__file__]+[sys.modules[n].__file__ for n in
                   ('dynamic_train','dynamic_policy','edit_world','response_train','response_policy','train_dynamic','train_response')]},
             projected=count,trainable=sum(p.numel() for p in actor.parameters() if p.requires_grad),
             torch=str(torch.__version__),gpu=torch.cuda.get_device_name() if a.device=='cuda' else None)
    save_json(out/'config.json',cfg)
    steps=0
    total=0
    paths=[]
    print('initial',cfg['init_tensor_sha'],'objective',a.objective,'projection',count,flush=True)
    with (out/'metrics.jsonl').open('x') as f:
        for epoch in range(a.epochs+1):
            stats=[]
            order=[]
            if epoch:
                actor.train()
                for ix in torch.randperm(len(names),generator=shuffle,device=a.device).split(batch):
                    if steps==3374:break
                    direct=rng.choice(a.direct)
                    time_limit=rng.choice(a.steps)
                    obs,gt,actual=assemble(subset(inputs,ix),direct,16,a.observation)
                    order.append((ix.cpu().tolist(),direct,time_limit))
                    if not rl:
                        loss=dt.imitate(actor,opt,teacher if a.objective=='teacher' else None,
                                        obs,time_limit,noise=3.,temperature=3.)
                        steps+=1
                    else:
                        traj=dt.collect(actor,obs,gt,reward,time_limit,32,actual,1.)
                        weights=(gt.initial[:,0]/150).clamp(.1,6)**.5
                        loss=dt.update(actor,opt,obs,traj,discount=.9,weights=weights,passes=2)
                        steps+=2
                        del traj
                    stats.append(loss);total+=len(ix)
                if epoch==46: assert len(order)==22
                else: assert sorted(n for ix,_,_ in order for n in ix)==list(range(583))
            paths.append(order)
            assert all(p.count_nonzero()==0 for p in frozen.parameters())
            if epoch:assert any(p.count_nonzero()>0 for p in active.parameters())
            actor.eval()
            sm={str(k):dt.assess(actor,val_obs,val_gt,k,3.,val_real) for k in (16,32)}
            sha=save(actor,out/f'epoch_{epoch:03d}.pt')
            row=dict(epoch=epoch,updates=steps,samples=total,seconds=round(time.monotonic()-t0,3),hold=sm,
                     score=sum(t['risk_adjusted'] for t in sm.values())/2,sha=sha,tensor_sha=sha_weights(actor),
                     training=torch.stack(stats).mean(0).tolist() if stats else [],
                     order_sha=hashlib.sha256(json.dumps(order).encode()).hexdigest())
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print('epoch',epoch,'updates',steps,'s',row['seconds'],'proxy',round(row['score'],5),flush=True)
    save_json(out/'orders.json',paths)
    assert total==583*45+22*16 and steps==3374
    (out/'final.pt').write_bytes((out/('epoch_%03d.pt'%a.epochs)).read_bytes())
    assert digest(out/'final.pt')==row['sha']

def args():
    p=argparse.ArgumentParser()
    p.add_argument('--objective',required=True,choices=['teacher','rule','linear','log'])
    p.add_argument('--epochs',type=int,required=True)
    p.add_argument('--start',choices=['scratch','copy','project','load','random'],default='scratch')
    p.add_argument('--init',type=Path)
    p.add_argument('--teacher',type=Path)
    p.add_argument('--freeze',choices=['action','stop'],required=True)
    p.add_argument('--constant',action='store_true')
    p.add_argument('--batch',type=int)
    p.add_argument('--lr',type=float)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--direct',nargs='+',type=int,default=[64,128,128])
    p.add_argument('--steps',nargs='+',type=int,default=[16,16,32])
    p.add_argument('--observation',choices=['estimated','exact'],default='estimated')
    p.add_argument('--device',default='cuda')
    p.add_argument('--split',type=Path,default=Path('large/split.json'))
    p.add_argument('--test',type=Path,default=Path('inputs/test.txt'))
    p.add_argument('--bank',type=Path,default=Path('dynamic-1227/wide'))
    return p.parse_args()
if __name__=='__main__':
    train(args())

