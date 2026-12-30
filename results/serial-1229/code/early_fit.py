"""Reproduce one first-state or early sequential training branch on fit583.

Training names exclude hold64. The split, candidate labels, time budgets, data
order and optimizer settings are recorded. No test examples enter this program.
"""
import os,sys,json,time,argparse,random
from pathlib import Path
import torch
from torch.distributions import Categorical
from base import Model,DEVICE,sha
from policy_data import partitions,train_images
from pack import Coder
from balance import Balance
import distill_large,distill_online,seq_reinforce as seq,seq_grpo,search_student
from search_student import SearchStudent,Values,distillation_loss
from train_response import digest,save
def zero_state_loss(model,student,s,h,labels,mode):
    ids,steps,g,bits=labels
    v=student(s)
    loss=distillation_loss(v,ids,steps,Values(g,bits))
    if mode in ('bc','continue','control'):return loss
    scores,choices=distill_online.shortlist(s,v)
    if mode=='mine':
        chosen=choices[:8]
        gain,rate=distill_online.feedback(model.net,h,s,chosen)
        mid=(chosen%s.q.numel())[None]
        sign=(2*(chosen//s.q.numel())-1)[None]
        hard=distillation_loss(v,mid,sign,Values(gain[None],rate[None]))
        return .5*(loss+hard)
    assert mode=='bandit'
    policy=Categorical(logits=torch.cat([scores,scores.new_zeros(1)])/10.)
    draws=policy.sample((8,))
    active=draws<len(choices)
    chosen=choices[draws[active]]
    rewards=scores.new_zeros(8)
    if len(chosen):
        gain,rate=distill_online.feedback(model.net,h,s,chosen)
        rewards[active]=torch.tanh((gain-.3*rate)/10.)
    adv=(rewards-rewards.mean())*(8/7)
    return loss-10*(policy.log_prob(draws)*adv).mean()

def train(a):
    start=time.monotonic()
    out=Path(os.environ['O'])/'fit';out.mkdir()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    parts=partitions();names=parts['train'][:583]
    assert len(names)==583 and not set(names)&set(parts['val']+parts['test']+parts['train'][583:])
    if a.pilot:
        assert a.mode=='bc' and a.epochs==10
        names=names[:64]
        assert names==json.loads(Path('pilot/split.json').read_text())['train']
    used_names=names.copy()
    db,model=train_images(),Model('L')
    coder=Coder(model)
    student=SearchStudent().to(DEVICE)
    if a.init:
        student.load_state_dict(torch.load(a.init,map_location=DEVICE,weights_only=True))
    assert (a.mode=='bc')==(not a.init)
    cache={}
    def state(name):
        if name not in cache:cache[name]=seq.prepare(model,db,name)
        return cache[name]
    bits_evaluations=0
    def packet_bits(q):
        nonlocal bits_evaluations
        bits_evaluations+=1
        return 8*len(coder.encode(q,r))
    labels={}
    label_calls=[]
    label_hook=model.net.g_s.register_forward_hook(lambda _,ins,y:label_calls.append(len(ins[0])))
    if a.mode=='bc':
        for j,n in enumerate(names):
            s,r,h=state(n)
            assert s.core.any()
            with torch.no_grad():
                t=Balance(model.net,s.image,s.box,s.core.bool(),coder.tmp)
                ids,steps,values=distill_large.label_actions(t,s,chunk=4 if a.pilot else 16)
            labels[n]=[ids,steps,*values]
            if (j+1)%32==0:print('labeled',j+1,'s',round(time.monotonic()-start,1),flush=True)
        torch.save({n:[t.detach().cpu() for t in label] for n,label in labels.items()},out/'labels.pt')
    label_hook.remove()
    if a.mode in ('continue','control','mine','bandit'):
        labels=torch.load(a.labels,map_location=DEVICE,weights_only=True)
        assert set(labels)==set(names)
    if a.mode=='continue':
        for _ in range(30): random.shuffle(names)
    lr=a.lr or (.001 if a.mode in ('bc','continue') else .00003 if a.mode=='process' else .0001)
    cfg=dict(args=vars(a),seed=a.seed,fit=used_names,label_syntheses=sum(label_calls),label_seconds=time.monotonic()-start,hold=parts['train'][583:],lr=lr,
             init=digest(a.init) if a.init else None,labels=digest(a.labels or out/'labels.pt') if labels else None,
             actions=sum(v[0].numel() for v in labels.values()),prep_seconds=time.monotonic()-start,
             source={Path(p).name:digest(p) for p in [__file__,seq.__file__,seq_grpo.__file__,
                      distill_online.__file__,distill_large.__file__,search_student.__file__]})
    (out/'config.json').write_text(json.dumps(cfg,default=str,indent=1))
    opt=torch.optim.AdamW(student.parameters(),lr=lr)
    calls=[]
    hook=model.net.g_s.register_forward_hook(lambda _,inp,y:calls.append(len(inp[0])))
    n_updates=0
    with (out/'metrics.jsonl').open('x') as logs, (out/'order.jsonl').open('x') as order:
        for epoch in range(1,a.epochs+1):
            student.train()
            random.shuffle(names)
            seq_names=names[:a.limit] if a.limit else names
            print(json.dumps(seq_names),file=order,flush=True)
            losses=[]
            for j,n in enumerate(seq_names):
                s,r,h=state(n)
                if a.mode=='process':
                    rec,rew=seq_grpo.collect(student,model.net,h,s,packet_bits,seq_grpo.Reward(),a.group,a.steps)
                    loss=seq_grpo.update(student,opt,rec,rew,a.passes,.2)
                    losses.append(float(loss))
                    n_updates=max([int(st.get('step',0)) for st in opt.state.values()] or [0])
                else:
                    opt.zero_grad(set_to_none=True)
                    if a.mode=='seq':
                        loss,_,_=seq.rollout(student,model.net,h,s,samples=a.group,steps=a.steps)
                    else:
                        loss=zero_state_loss(model,student,s,h,labels[n],a.mode)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(),5,error_if_nonfinite=True)
                    opt.step();n_updates+=1
                    losses.append(float(loss.detach()))
                if a.mode in ('process','seq','mine','bandit') and (j+1)%32==0:
                    print('epoch',epoch,'step',j+1,'s',round(time.monotonic()-start,2),flush=True)
            seconds=round(time.monotonic()-start,3)
            checkpoint=None
            if epoch==a.epochs or epoch%10==0 or a.epochs<=3:
                checkpoint=save(student,out/f'epoch_{epoch:03d}.pt')
            row=dict(epoch=epoch,seconds=seconds,loss=sum(losses)/len(losses),updates=n_updates,sha=checkpoint,
                     reconstructions=sum(calls),synth_calls=len(calls),terminal_encodes=bits_evaluations)
            print(json.dumps(row,allow_nan=False),file=logs,flush=True)
            print('epoch',epoch,'loss',round(row['loss'],4),'updates',n_updates,'s',seconds,flush=True)
    hook.remove()
    (out/'final.pt').write_bytes((out/f'epoch_{a.epochs:03d}.pt').read_bytes())
    assert digest(out/'final.pt')==checkpoint

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--mode',required=True,choices=['bc','continue','control','mine','bandit','seq','process'])
    p.add_argument('--epochs',type=int,required=True)
    p.add_argument('--init',type=Path)
    p.add_argument('--labels',type=Path)
    p.add_argument('--limit',type=int)
    p.add_argument('--steps',type=int,default=32)
    p.add_argument('--group',type=int,default=4)
    p.add_argument('--passes',type=int,default=2)
    p.add_argument('--lr',type=float)
    train(p.parse_args())

