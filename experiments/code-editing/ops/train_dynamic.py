"""Fit a score function once per image: teacher projection, distillation, then GRPO."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dynamic_policy import DynamicActor
from dynamic_train import assess, collect, imitate, initialise, update
from edit_world import columns, field, observe, stack_data, subset
from response_policy import ResponseActor
from response_train import Reward, evaluate_world
from train_response import digest, records, save


def assemble(data,direct,saving,observation):
    pool = int(data['feature'][0,:,10].eq(0).sum().item())
    ix = columns(data,direct,saving,start=pool)
    gt = field(data,ix,'gt_')
    actual = observe(data,ix)
    if observation=='exact':
        return actual,gt,None
    estimated = dict(data,**{k:data['est_'+k] for k in ('gram','linear','rate','initial')})
    return observe(estimated,ix),gt,actual


def calibrated(a,fit,hold,inputs,val):
    if a.calibration is None:
        return None
    if a.limit or getattr(a,'observation','estimated')!='estimated':
        raise ValueError('Calibration requires the full paired table')
    root = a.calibration
    meta = json.loads((root/'config.json').read_text())
    assert meta['fit']==fit and meta['hold']==hold
    file = root/'estimates.pt'
    pred = torch.load(file,map_location='cpu',weights_only=True)
    assert pred['names']==fit+hold
    for target,offset,n in [(inputs,0,len(fit)),(val,len(fit),len(hold))]:
        def part(k):
            return pred[k][offset:offset+n].to(target['ids'].device)
        for k in ('ids','delta'):
            assert part(k).equal(target[k])
        for k in ('linear','gram','rate'):
            v = part(k)
            assert v.shape==target[k].shape and v.isfinite().all()
            target['est_'+k] = v
    return {p.name:digest(p) for p in (file,root/'config.json',root/'world.pt')}


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    a.out.mkdir(exist_ok=False,parents=True)
    start = time.monotonic()
    fit,hold = records(a)
    if a.limit:
        fit,hold = fit[:a.limit],hold[:min(8,a.limit)]
    elif a.observation=='estimated':
        meta = json.loads((a.bank/'config.json').read_text())
        assert meta['fit']==fit and meta['hold']==hold
    files = {name:digest(a.bank/'train'/(Path(name).stem+'.pt')) for name in fit+hold}
    if (a.bank/'hashes.json').exists():
        hashes = json.loads((a.bank/'hashes.json').read_text())
        assert all(hashes['train/'+Path(k).stem+'.pt']==h for k,h in files.items())
    print('Reading',len(files),'paired response tables',flush=True)
    inputs = stack_data(a.bank/'train',fit,a.device)
    val = stack_data(a.bank/'train',hold,a.device)
    calibration = calibrated(a,fit,hold,inputs,val)
    assert all(v.isfinite().all() for d in [inputs,val] for v in d.values())
    teacher = ResponseActor().to(a.device)
    teacher.load_state_dict(torch.load(a.teacher,map_location=a.device,weights_only=True))
    teacher.eval().requires_grad_(False)
    actor = DynamicActor().to(a.device)
    if a.init:
        actor.load_state_dict(torch.load(a.init,map_location=a.device,weights_only=True))
        count = 0
    else:
        def examples():
            for ix in torch.arange(len(fit),device=a.device).split(32):
                obs,_,_ = assemble(subset(inputs,ix),max(a.direct),a.saving,a.observation)
                yield obs,16
        count = initialise(actor,teacher,examples(),a.ridge)
    # An independently fitted fixed-score control sees the same state masks and
    # prefixes as the dynamic model. Both the edit and STOP slopes are frozen at zero.
    if a.constant:
        for head in (actor.slope,actor.stop_slope):
            head.requires_grad_(False)
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
    reward = Reward(a.gt_mix,a.rate_weight,a.reserve,a.bg_tolerance,a.bg_weight,
                    a.step_cost,a.fail_weight,a.linear_mix)
    meta = dict(args=vars(a),calibration=calibration,trainable=sum(p.numel() for p in actor.parameters() if p.requires_grad),fit=fit,hold=hold,files=files,projection_actions=count,
                teacher=digest(a.teacher),initial=digest(a.init) if a.init else None,
                split=digest(a.split),reward=asdict(reward),parameters=sum(p.numel() for p in actor.parameters()),
                source={Path(p).name:digest(p) for p in [__file__,*[sys.modules[k].__file__
                        for k in ('train_response','edit_world','dynamic_train','dynamic_policy',
                                  'response_train','response_policy')]]},
                torch=str(torch.__version__),gpu=torch.cuda.get_device_name() if a.device=='cuda' else None)
    (a.out/'config.json').write_text(json.dumps(meta,indent=1,default=str))
    val_obs,gt,real = assemble(val,max(a.direct),a.saving,a.observation)
    times = sorted(set(a.eval_steps))
    print('Training',len(fit),'hold',len(hold),'projected',count,'parameters',meta['parameters'],flush=True)
    with (a.out/'metrics.jsonl').open('x') as logs:
        def report(stage,epoch,training,best=float('-inf')):
            actor.eval()
            def metric(t):
                if stage=='teacher':
                    return evaluate_world(teacher,val_obs,gt,t,a.prefix_reserve,real)
                return assess(actor,val_obs,gt,t,a.prefix_reserve,real)
            scores = {str(t):metric(t) for t in times}
            score = sum(v['risk_adjusted'] for v in scores.values())/len(scores)
            weight = None
            if stage!='teacher':
                file = a.out/f'{stage}_{epoch:03d}.pt'
                weight = save(actor,file)
                if score>best:
                    (a.out/(stage+'_best.pt')).write_bytes(file.read_bytes())
            row = dict(stage=stage,epoch=epoch,seconds=round(time.monotonic()-start,3),
                       hold=scores,score=score,training=training,sha=weight,best=score>best,
                       peak_mib=round(torch.cuda.max_memory_allocated()/2**20) if a.device=='cuda' else None)
            print(json.dumps(row,allow_nan=False),file=logs,flush=True)
            print(stage,epoch,row['seconds'],*[round(v,4) for v in training],
                  'score',round(score,4),'hold',*[round(v['gain'],4) for v in scores.values()],
                  'peak',row['peak_mib'],flush=True)
            return max(score,best)
        report('teacher',0,[])
        report('init',0,[])
        for stage,rounds,bs,lr in [('distill',a.warm,a.warm_batch,a.warm_lr),
                                   ('grpo',a.epochs,a.batch,a.lr)]:
            if not rounds:
                continue
            if stage=='grpo' and a.warm:
                actor.load_state_dict(torch.load(a.out/'distill_best.pt',map_location=a.device,weights_only=True))
            opt = torch.optim.AdamW(actor.parameters(),lr=lr,weight_decay=.01)
            best = float('-inf')
            for epoch in range(1,rounds+1):
                actor.train()
                stats = []
                for ix in torch.randperm(len(fit),device=a.device).split(bs):
                    obs,gt_train,measured = assemble(subset(inputs,ix),rng.choice(a.direct),a.saving,a.observation)
                    horizon = rng.choice(a.steps)
                    if stage=='distill':
                        loss = imitate(actor,opt,teacher,obs,horizon,noise=a.noise,temperature=a.temperature)
                    else:
                        batch = collect(actor,obs,gt_train,reward,horizon,a.group,measured,a.sample_temp)
                        weights = (gt_train.initial[:,0]/150).clamp(.1,6)**a.power
                        loss = update(actor,opt,obs,batch,discount=a.discount,weights=weights,
                                      temperature=a.sample_temp)
                        del batch
                    stats.append(loss)
                best = report(stage,epoch,torch.stack(stats).mean(0).tolist(),best)
    print('Finished',a.out,flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--teacher',type=Path,default=Path('overnight-1227/actor_exact/grpo_best.pt'))
    p.add_argument('--init',type=Path)
    p.add_argument('--calibration',type=Path)
    p.add_argument('--constant',action='store_true',help='Fit a static-ranking and static STOP control')
    p.add_argument('--split',type=Path,default=Path('large/split.json'))
    p.add_argument('--test',type=Path,default=Path('inputs/test.txt'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--observation',choices=['exact','estimated'],default='estimated')
    p.add_argument('--direct',type=int,nargs='+',default=[64,128,128])
    p.add_argument('--steps',type=int,nargs='+',default=[16,16,32])
    p.add_argument('--eval-steps',type=int,nargs='+',default=[16,32])
    for key,default in [('threads',2),('seed',1729),('warm',12),('epochs',14),('group',32),
                        ('batch',16),('warm-batch',24),('saving',16),('limit',0)]:
        p.add_argument('--'+key,type=int,default=default)
    for key,default in [('lr',.00025),('warm-lr',.00065),('noise',3.),('temperature',3.),
                        ('sample-temp',1.),('ridge',.001),('power',.5),('discount',.9),
                        ('gt-mix',.7),('rate-weight',.025),('bg-tolerance',.015),('bg-weight',12.),
                        ('step-cost',.004),('fail-weight',1.),('linear-mix',0.),
                        ('reserve',3.),('prefix-reserve',3.)]:
        p.add_argument('--'+key,type=float,default=default)
    return p.parse_args()


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    train(arguments())
