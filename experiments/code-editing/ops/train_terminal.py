"""Train a single-pass actor from decoder-checked group outcomes and process rewards."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from base import DEVICE, Model, sha
from dynamic_policy import DynamicActor, trajectory
from dynamic_codec import Options, select
from edit_world import stack_data, subset, weighted
from pack import Coder
from response_policy import indicators
from response_train import Reward
from search import luma
from terminal_policy import improve, sample, terminal_utility
from train_dynamic import assemble,calibrated
from train_response import digest, records, save


@torch.no_grad()
def endpoints(model,coder,obs,data,selected,chunk,coded):
    """Measure selected prefixes with FTIC-L. Optionally include actual entropy coding."""
    b,g,k = selected.shape
    assert obs.valid.shape==(b,k)
    assert not (selected & ~obs.valid[:,None]).any()
    err,errors,rates,sizes = [],[],[],[]
    net = model.net
    flat = selected.flatten(0,1)
    for pos in torch.arange(b*g,device=selected.device).split(chunk):
        row = pos//g
        src = data['q'][row].float()
        delta = obs.delta[row]*flat[pos]
        q = src.flatten(1).scatter_add(1,obs.ids[row],delta).view_as(src)
        assert (q-src).abs().sum()==delta.abs().sum()
        mu,sd,corr = net.tca(data['h'][row],q)
        out = net.g_s(q+.5*corr.tanh()).clamp(0,1)
        residual = (luma(out)-data['src'][row]).square()
        true = (residual*data['gt'][row]).sum((1,2))
        local = (residual[:,None]*data['masks'][row]).sum((2,3))
        error = torch.cat([local,residual.sum((1,2))[:,None]],1)
        live = q.ne(0).any((2,3))
        bits = -net._likelihood(q,sd,mu).clamp_min(1/65536).log2()
        rate = (bits.sum((2,3))*live).sum(1)+4*live.view(len(q),-1,4).any(2).sum(1)
        spent = rate-obs.base_rate[row].view(-1)
        err.append(true)
        errors.append(error)
        rates.append(spent)
        if coded:
            ok = ((weighted(error)<weighted(obs.distortion.initial[row])) &
                  (error[:,3]<=1.01*obs.distortion.initial[row,3]) & flat[pos].any(-1))
            size = data['size'][row].clone()
            for j in ok.nonzero().flatten().tolist():
                packet = coder.encode(q[j:j+1],data['r'][row[j]][None].float())
                size[j] = len(packet)
            sizes.append(size)
    return (torch.cat(errors).view(b,g,4),torch.cat(err).view(b,g),torch.cat(rates).view(b,g),
            torch.cat(sizes).view(b,g) if coded else None)


@torch.no_grad()
def assess(actor,model,coder,tables,state,budget,reserve):
    """Single-image decoding and actual file guard on the 64 held-out training images."""
    opts = Options(steps=budget,reserve=reserve)
    results = []
    actor.eval()
    for i in range(len(state['q'])):
        part = slice(i,i+1)
        obs,gt,actual = assemble(subset(tables,part),128,16,'estimated')
        base = actual.distortion.initial
        trace,_ = trajectory(obs,actor,budget)
        path = indicators(trace,len(obs.ids[0]))[:,0,0]
        n,_ = select(trace,path,None,base[0],opts)
        chosen = path[n-1].bool() if n else torch.zeros_like(obs.valid[0])
        before = float(gt.initial[0,0])
        bg0 = float(base[0,3])-before
        size0 = int(state['size'][i])
        after,bg1,size,reason = before,bg0,size0,'stop'
        if chosen.any():
            error,true,spent,sizes = endpoints(model,coder,obs,subset(state,part),chosen[None,None],1,True)
            current = error[0,0]
            if current[3]>base[0,3]*1.01 or weighted(current)>=weighted(base[0]):
                reason = 'quality'
            elif int(sizes[0,0])>size0:
                reason = 'bytes'
            else:
                reason = 'accepted'
                after = float(true[0,0])
                bg1 = float(current[3])-after
                size = int(sizes[0,0])
        results.append(dict(before=before,after=after,bg0=bg0,bg1=bg1,reason=reason,extra=size-size0))
    def total(k):
        return sum(r[k] for r in results)
    import math
    return dict(gain=10*math.log10(total('before')/total('after')),
                bg=10*math.log10(total('bg0')/total('bg1')),
                extra_bytes=total('extra'),counts={key:sum(r['reason']==key for r in results)
                    for key in ('accepted','bytes','quality','stop')})


def read(a,fit,hold):
    meta = json.loads((a.state/'config.json').read_text())
    assert meta['fit']==fit and meta['hold']==hold
    assert meta['bank']==digest(a.bank/'hashes.json')
    checks = {}
    for root,key in [(a.state,'state'),(a.bank,'train')]:
        checks[key] = digest(root/'hashes.json')
        hashes = json.loads((root/'hashes.json').read_text())
        for name in fit+hold:
            k = Path(name).stem+'.pt'
            assert digest(root/key/k)==hashes[k if key=='state' else 'train/'+k]
    return checks


def train(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rng = random.Random(a.seed)
    start = time.monotonic()
    fit,hold = records(a)
    checks = read(a,fit,hold)
    if a.limit:
        fit,hold = fit[:a.limit],hold[:min(8,a.limit)]
    print('Reading scenes',len(fit),len(hold),flush=True)
    tables,vt = [stack_data(a.bank/'train',names,DEVICE) for names in (fit,hold)]
    calibration = calibrated(a,fit,hold,tables,vt)
    scenes,vs = [stack_data(a.state/'state',names,DEVICE) for names in (fit,hold)]
    model = Model('L')
    coder = Coder(model)
    actor = DynamicActor().to(DEVICE)
    actor.load_state_dict(torch.load(a.init,weights_only=True,map_location=DEVICE))
    reward = Reward(linear_mix=a.linear_mix,gt_mix=a.gt_mix,reserve=a.reserve)
    optimizer = torch.optim.AdamW(actor.parameters(),lr=a.lr,weight_decay=.01)
    a.out.mkdir(exist_ok=False,parents=True)
    meta = dict(args=vars(a),calibration=calibration,fit=fit,hold=hold,files=checks,reward=asdict(reward),
                source={Path(f).name:digest(f) for f in [__file__,*[sys.modules[k].__file__
                        for k in ('terminal_policy','dynamic_train','dynamic_policy','edit_world',
                                  'response_train','response_policy','dynamic_codec','train_dynamic',
                                  'train_response','pack','models.flic','models.tca')]]},
                split=digest(a.split),initial=digest(a.init),torch=str(torch.__version__),device=DEVICE)
    (a.out/'config.json').write_text(json.dumps(meta,indent=1,default=str))
    best = float('-inf')
    for epoch in range(a.epochs+1):
        actor.train()
        logs = []
        if epoch:
            for j,ix in enumerate(torch.randperm(len(fit),device=DEVICE).split(a.batch)):
                obs,gt,measured = assemble(subset(tables,ix),128,16,'estimated')
                state = subset(scenes,ix)
                steps = rng.choice(a.steps)
                trial = sample(actor,obs,gt,measured,reward,steps,a.group,a.reserve,a.temperature)
                error,truth,spent,sizes = endpoints(model,coder,obs,state,trial.selected,a.chunk,a.coded)
                over = sizes>state['size'][:,None] if a.coded else None
                proposed = trial.batch.choice.ne(0).sum(0)
                value = terminal_utility(reward,measured.distortion.initial,gt.initial,error,truth,spent,proposed,over)
                # The actual guard returns L on STOP, including tiny batch/singleton numerical drift.
                value = torch.where(trial.selected.any(-1),value,-reward.step_cost*proposed)
                weights = (gt.initial[:,0]/150).clamp(.1,6)**a.power
                result = improve(actor,optimizer,obs,trial.batch,value,weights,mix=a.mix,
                                 discount=a.discount,temperature=a.temperature)
                logs.append(torch.cat((result,torch.stack([value.mean(),truth.sum(),trial.proxy_gt.sum(),
                            proposed.float().mean(),trial.selected.sum(-1).float().mean(),
                            (spent-trial.proxy_bits).abs().mean()]))))
                if j%12==0:
                    print('step',epoch,j,len(fit),round(time.monotonic()-start,2),
                          'utility',round(float(value.mean()),4),'peak',round(torch.cuda.max_memory_allocated()/2**20)
                          if DEVICE=='cuda' else 0,flush=True)
                del trial
        report = assess(actor,model,coder,vt,vs,a.eval_steps,a.reserve)
        weight = a.out/f'epoch_{epoch:03d}.pt'
        h = save(actor,weight)
        score = report['gain']
        if score>best and epoch:
            (a.out/'grpo_best.pt').write_bytes(weight.read_bytes())
            best = score
        train_metrics = {}
        if logs:
            stack = torch.stack(logs)
            keys = ('loss','grad','clipped','utility','true_sse','surrogate_sse','planned','selected','rate_mae')
            train_metrics = dict(zip(keys,stack.mean(0).tolist()))
        info = dict(epoch=epoch,seconds=round(time.monotonic()-start,3),hold=report,sha=h,
                    training=train_metrics,best=epoch>0 and score==best)
        with (a.out/'metrics.jsonl').open('a') as f:
            f.write(json.dumps(info,allow_nan=False)+'\n')
        print('epoch',epoch,'hold',report,'elapsed',info['seconds'],flush=True)
    print('Finished',a.out,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=Path('dynamic-1227/wide'))
    p.add_argument('--state',type=Path,default=Path('dynamic-1227/terminaldata'))
    p.add_argument('--split',type=Path,default=Path('large/split.json'))
    p.add_argument('--test',type=Path,default=Path('inputs/test.txt'))
    p.add_argument('--calibration',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--init',type=Path,default=Path('dynamic-1227/linear/grpo_best.pt'))
    p.add_argument('--steps',nargs='+',type=int,default=[16,24,32])
    p.add_argument('--coded',action='store_true')
    for k,v in [('threads',2),('seed',1729),('epochs',6),('batch',8),('group',32),('chunk',24),
                ('eval-steps',24),('limit',0)]:
        p.add_argument('--'+k,type=int,default=v)
    for k,v in [('lr',.00010),('power',.5),('temperature',1.),('mix',.6),('reserve',3.),
                ('linear-mix',1.),('gt-mix',.7),('discount',.95)]:
        p.add_argument('--'+k,type=float,default=v)
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    train(p.parse_args())
