"""Matched first-state online mining and contextual-bandit fine-tuning."""
import json
import random
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from base import HERE, DEVICE, Images, Model
from search import Search, luma
from pack import Coder
from search_student import SearchStudent, Values, distillation_loss, ftic_state
from distill_pilot import evaluate
from distill_check import check


def shortlist(s, v):
    # Single-image frontier before prefix budgeting. Include near misses even if
    # their predicted gain is negative so the student cannot stop collecting data.
    q = s.q
    near = F.max_pool2d(F.max_pool2d(s.box,16),3,1,1).bool()
    direction = q.new_tensor([-1,1]).view(1,2,1,1,1)
    toward = ((-q.sign())[:,None] == direction) | (
        (s.mu.round()-q).sign()[:,None] == direction)
    allowed = near[:,None] | (toward & q.ne(0)[:,None] & (v.bits < 0))
    score = v.gain - .3*v.bits
    best, sign = score.masked_fill(~allowed,-torch.inf).max(1)
    vals, ids = best.flatten().topk(32)
    assert vals.isfinite().all()
    return vals, ids + q.numel()*sign.flatten()[ids]


@torch.no_grad()
def feedback(net, h, s, actions):
    # Use exactly Search.measure, avoiding trial bitstreams for training.
    q = s.q
    c = s.core
    t = SimpleNamespace(net=net, h=h, gray=luma(s.image), n=0, core=c[:,0],
        weights=(.8*c+.18*F.max_pool2d(c,3,1,1)+.02*s.box)[:,0])
    unique, inverse = actions.unique(return_inverse=True)
    ids, steps = unique % q.numel(), 2*(unique // q.numel())-1
    moves = q.repeat(len(ids)+1,1,1,1)
    moves.flatten(1)[torch.arange(len(ids), device=q.device)+1,ids] += steps.to(q)
    d,b,r,_ = Search.measure(t,moves)
    gain = d[0]-d[1:]+.002*(b[0]-b[1:])
    bits = r[1:]-r[0]
    return gain[inverse], bits[inverse]


def train(model, db, names, labels, out):
    nets = {}
    for name in ('control','B','RL'):
        net = SearchStudent().to(DEVICE)
        net.load_state_dict(torch.load('large/student.pt',map_location=DEVICE,weights_only=True))
        nets[name] = net
    opts = {key:torch.optim.AdamW(net.parameters(), lr=.0001) for key,net in nets.items()}
    data = {}
    log = []
    for epoch in (1,2):
        random.shuffle(names)
        for i,name in enumerate(names):
            if name not in data:
                with torch.no_grad():
                    x,c,b = db.read([name])
                    s,r = ftic_state(model,x,c,b)
                    z = r+model.med
                    h = torch.cat((model.net.h_mean_s(z),model.net.h_scale_s(z)),1)
                    assert c.any()
                    data[name] = (s,h)
            s,h = data[name]
            ids,steps,g,bits = labels[name]
            v = {k:net(s) for k,net in nets.items()}
            losses = {k:distillation_loss(pred,ids,steps,Values(g,bits)) for k,pred in v.items()}
            _, mined = shortlist(s,v['B'])
            mined = mined[:8]
            scores, choices = shortlist(s,v['RL'])
            # One-step REINFORCE, 8 independent draws including a zero-reward pass.
            policy = Categorical(logits=torch.cat([scores, scores.new_zeros(1)])/10.)
            draws = policy.sample((8,))
            active = draws < len(choices)
            chosen = choices[draws[active]]
            gain, rate = feedback(model.net,h,s,torch.cat([mined,chosen]))
            mid = (mined % s.q.numel())[None]
            sign = (2*(mined // s.q.numel())-1)[None]
            hard = distillation_loss(v['B'],mid,sign,Values(gain[:8][None],rate[:8][None]))
            losses['B'] = .5*(losses['B'] + hard)
            rewards = scores.new_zeros(8)
            rewards[active] = torch.tanh((gain[8:]-.3*rate[8:])/10.)
            advantage = (rewards - rewards.mean()) * (8/7)
            pg = -(policy.log_prob(draws)*advantage).mean()
            losses['RL'] = losses['RL'] + 10*pg
            for key,opt in opts.items():
                opt.zero_grad(set_to_none=True)
                losses[key].backward()
                torch.nn.utils.clip_grad_norm_(nets[key].parameters(),5,error_if_nonfinite=True)
                opt.step()
            log.append(dict(epoch=epoch,image=name,B_positive=int((gain[:8]>0).sum()),
                            B_gain=float(gain[:8].mean()),RL_reward=float(rewards.mean()),
                            RL_pass=int((~active).sum()),RL_positive=int((gain[8:]>0).sum())))
            if i%100==0:
                print('epoch',epoch,'image',i+1,flush=True)
        (out/'feedback.json').write_text(json.dumps(log))
        for key,net in nets.items():
            folder = out/key
            folder.mkdir(exist_ok=True)
            torch.save(net.state_dict(), folder/f'epoch{epoch}.pt')
    return nets


def main():
    torch.manual_seed(1729)
    random.seed(1729)
    out = Path('online2')
    out.mkdir()
    split = json.loads(Path('large/split.json').read_text())
    test = (HERE/'inputs/test.txt').read_text().splitlines()[:32]
    names,val = split['train'],split['val']
    assert len(names)==647 and len(val)==16
    assert not set(names)&set(val+test) and not set(val)&set(test)
    db,model = Images(),Model('L')
    db.zip.close()
    db.zip = zipfile.ZipFile(HERE/'inputs/correction/train.zip')
    db.cores = json.loads(zlib.decompress((HERE/'inputs/correction/train_predictions.z').read_bytes()))
    labels = torch.load('continue100/labels.pt',weights_only=True,map_location=DEVICE)
    assert set(labels)==set(names)
    nets = train(model, db, names.copy(), labels, out)
    coder = Coder(model)
    for key,net in nets.items():
        folder = out/key
        torch.save(net.state_dict(),folder/'student.pt')
        (folder/'split.json').write_text(json.dumps(split))
        print('evaluate',key,flush=True)
        evaluate(model,coder,net,db,val,folder/'val_predicted',True)
        evaluate(model,coder,net,Images(),test,folder/'test32')
        check(folder)
    print('DONE',flush=True)


if __name__=='__main__':
    main()
