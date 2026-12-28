"""Variable-horizon FTIC policy gradient. No image decoding inside deployment decisions."""
import argparse
import io
import json
import random
import zlib
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.distributions import Categorical

from base import HERE, DEVICE, Model, Images
from pack import Coder
from search import luma
from search_student import State, SearchStudent, ftic_state, select_symbols


@torch.no_grad()
def energy(net, s, corr):
    """Potential = predicted-region weighted SSE plus a skip_local rate estimate."""
    q = s.q
    rec = net.g_s(q + .5*corr.tanh()).clamp(0,1)
    w = .8*s.core + .18*F.max_pool2d(s.core,3,1,1) + .02*s.box + .002
    d = ((luma(rec)-luma(s.image)).square()*w[:,0]).sum((1,2))
    return d + .3*estimated_bits(net,s)


def estimated_bits(net, s):
    q = s.q
    bits = -net._likelihood(q,s.sigma,s.mu).clamp_min(1/65536).log2()
    live = q.ne(0).any((2,3))
    r = (bits.sum((2,3))*live).sum(1) + 4*live.reshape(len(q),-1,4).any(2).sum(1)
    return r


MAX_STEPS = 32


@torch.no_grad()
def candidates(v, s, used, budget, alive):
    """Encode direction and position together. -1 marks unavailable slots."""
    q = s.q
    sign = q.new_tensor([-1.,1.]).view(1,2,1,1,1)
    near = F.max_pool2d(F.max_pool2d(s.box,16),3,1,1).bool()
    toward = ((-q.sign())[:,None]==sign) | ((s.mu.round()-q).sign()[:,None]==sign)
    eligible = near[:,None] | (toward & q.ne(0)[:,None] & (v.bits<0))
    eligible &= ~used[:,None] & (v.bits <= budget[:,None,None,None,None])
    scores = (v.gain - .3*v.bits).masked_fill(~eligible,-torch.inf)
    best, direction = scores.max(1)
    top, ids = best.flatten(1).topk(32,dim=1)
    actions = ids + direction.flatten(1).gather(1,ids)*q[0].numel()
    return actions.masked_fill(~(top.isfinite() & alive[:,None]),-1)


def action_dist(v, actions):
    """Recompute probabilities on the exact sampled support, including STOP."""
    scores = (v.gain - .3*v.bits).flatten(1).gather(1,actions.clamp_min(0))
    scores = scores.masked_fill(actions<0,-torch.inf)
    valid = (actions>=0).any(1)
    logits = torch.where(valid[:,None],scores/10,0.)
    gate = torch.where(valid,logits.max(1).values,-torch.inf)
    # Factorize the probability of continuing and the conditional symbol choice.
    cont = F.logsigmoid(gate)[:,None] + logits.log_softmax(1)
    dist = Categorical(logits=torch.cat([F.logsigmoid(-gate)[:,None],cont],1))
    return dist,gate


def apply_action(q, v, used, budget, actions, choice):
    move = choice.ne(0)
    action = actions.gather(1,(choice-1).clamp_min(0)[:,None]).clamp_min(0)
    pos = action % q[0].numel()
    di = action // q[0].numel()
    step = ((2*di-1)*move[:,None]).to(q)
    new_q = q.flatten(1).scatter_add(1,pos,step).reshape_as(q)
    spent = v.bits.detach().flatten(1).gather(1,action).squeeze(1)
    new_used = used.flatten(1).scatter(1,pos,True).reshape_as(q)
    new_used = torch.where(move[:,None,None,None],new_used,used)
    return new_q, new_used, budget-torch.where(move,spent,0.), move


def choose(v, s, used, budget, alive, sample, fixed_steps=False):
    actions = candidates(v,s,used,budget,alive)
    dist,gate = action_dist(v,actions)
    choice = dist.sample() if sample else (gate.isfinite() if fixed_steps else gate>0).long()
    return (*apply_action(s.q,v,used,budget,actions,choice), dist.log_prob(choice))


def rollout(student, net, h, initial, samples=0, static=False, *, steps=MAX_STEPS,
            fixed_steps=False):
    if type(steps) is not int or not 1 <= steps <= MAX_STEPS:
        raise ValueError("steps must be an integer from 1 to 32")
    if samples and (fixed_steps or samples < 2):
        raise ValueError("Training uses STOP and requires at least two trajectories")
    count = samples or 1
    s = State(*(x.expand(count,-1,-1,-1) for x in initial))
    h = h.expand(count,-1,-1,-1)
    used = torch.zeros_like(s.q,dtype=torch.bool)
    budget = s.q.new_zeros(count)
    alive = s.core.flatten(1).bool().any(1)
    if samples:
        with torch.no_grad():
            prev = energy(net,initial,net.tca(h[:1],initial.q)[2]).expand(count)
    logps, rewards, path = [], [], []
    for t in range(steps):
        if not static or t==0:
            v = student(s)
        q,used,budget,alive,lp = choose(v,s,used,budget,alive,bool(samples),fixed_steps)
        path.append(q)
        if not alive.any():
            if samples:
                rewards.append(torch.zeros_like(prev))
                logps.append(lp)
            path.extend([q]*(steps-1-t))
            break
        with torch.no_grad():
            if samples or (not static and t+1<steps):
                mu,sd,corr = net.tca(h,q)
                s = s._replace(q=q,mu=mu,sigma=sd)
            else:
                s = s._replace(q=q)
            if samples:
                cost = energy(net,s,corr)
                rewards.append(torch.where(alive,prev-cost,0.))
                prev = cost
                logps.append(lp)
    if not samples:
        return path
    assert samples>1
    rewards = torch.stack(rewards)
    returns = rewards.flip(0).cumsum(0).flip(0)
    # Other independent trajectories for this image provide an action-independent baseline.
    advantage = (returns - returns.mean(1,keepdim=True))*samples/(samples-1)
    loss = -(torch.stack(logps)*advantage.detach()/10).sum(0).mean()
    return loss, returns[0].mean().item(), (q!=initial.q).flatten(1).sum(1).float().mean().item()


@torch.no_grad()
def prepare(model,db,name):
    s,r = ftic_state(model,*db.read([name]))
    z = r+model.med
    return s,r,torch.cat([model.net.h_mean_s(z),model.net.h_scale_s(z)],1)


@torch.no_grad()
def evaluate(model, students, db, names, root, test, steps=MAX_STEPS):
    rows = []
    coder = Coder(model)
    with zipfile.ZipFile(HERE/'inputs/gt.zip') as gt:
        for name in names:
            s,r,h = prepare(model,db,name)
            variants = {'L':s.q}
            for label,student in students.items():
                student.eval()
                seq = rollout(student,model.net,h,s,steps=steps)
                fixed = rollout(student,model.net,h,s,static=True,steps=steps)
                assert torch.equal(fixed[0],seq[0])
                n = int((seq[-1]!=s.q).sum())
                variants[label+'_parallel'] = select_symbols(s,student(s),k=steps)
                variants[label+'_static'] = fixed[-1]
                for k in sorted({j for j in (1,2,4,8,16,32,steps) if j<=steps}):
                    variants[label+str(k)] = seq[k-1]
                assert n<=steps
            decoded = {}
            cache = {}
            for key,q in variants.items():
                idx = q.short().cpu().numpy().tobytes()
                if idx not in cache:
                    cache[idx] = coder.checked(q,r)
                decoded[key] = cache[idx]
            mask = s.core[0,0].bool()
            if test:
                with Image.open(io.BytesIO(gt.read(name))) as im:
                    mask = torch.tensor(np.asarray(im.convert('L'))>0,device=DEVICE)
            for key,(frame,rec) in decoded.items():
                err = (luma(s.image)-luma(rec))[0].double().square()
                rows.append(dict(name=name,method=key,size=len(frame),target=int(mask.sum()),
                                 sse=float(err[mask].sum()),bg=float(err[~mask].sum()),
                                 edits=int((variants[key]!=s.q).sum())))
    (root/('test32.json' if test else 'val16.json')).write_text(json.dumps(rows,indent=1))


def main():
    random.seed(1729)
    torch.manual_seed(1729)
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-steps', type=int, choices=range(1, MAX_STEPS+1), default=MAX_STEPS)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    root = args.out or Path(f'seq{args.max_steps}')
    root.mkdir()
    split = json.loads(Path('large/split.json').read_text())
    names,val = split['train'], split['val']
    test = (HERE/'inputs/test.txt').read_text().splitlines()[:32]
    assert len(names)==647 and len(val)==16 and len(set(names+val+test))==695
    (root/'split.json').write_text(json.dumps(split))
    model = Model('L')
    assert not any(p.requires_grad for p in model.net.parameters())
    db = Images()
    db.zip.close()
    db.zip = zipfile.ZipFile(HERE/'inputs/correction/train.zip')
    db.cores = json.loads(zlib.decompress((HERE/'inputs/correction/train_predictions.z').read_bytes()))
    students = {}
    for label in ('init','rl'):
        student = SearchStudent().to(DEVICE)
        student.load_state_dict(torch.load('large/student.pt',map_location=DEVICE,weights_only=True))
        students[label] = student
    opt = torch.optim.AdamW(student.parameters(),lr=1e-4)
    log, data = [], {}
    for epoch in (1,2):
        random.shuffle(names)
        for i,name in enumerate(names):
            if name not in data:
                data[name] = prepare(model,db,name)
            s,_,h = data[name]
            opt.zero_grad(set_to_none=True)
            loss,ret,steps = rollout(student,model.net,h,s,samples=4,steps=args.max_steps)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(),5,error_if_nonfinite=True)
            opt.step()
            log.append(dict(epoch=epoch,name=name,reward=ret,steps=steps,loss=loss.item()))
            if i%100==0:
                print(epoch,i+1,ret,steps,flush=True)
        torch.save(student.state_dict(),root/f'epoch{epoch}.pt')
        (root/'training.json').write_text(json.dumps(log))
    print('validation',flush=True)
    evaluate(model,students,db,val,root,False,args.max_steps)
    print('test',flush=True)
    evaluate(model,students,Images(),test,root,True,args.max_steps)
    print('DONE',flush=True)


if __name__=='__main__':
    main()
