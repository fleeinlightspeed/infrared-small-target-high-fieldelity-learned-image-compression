"""Train one R4 block-GRPO arm with real per-state synthesis and real FLX1 delivery."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
from time import monotonic

import torch

from base import DEVICE, HERE, sha
from block_credit import ARMS, optimize
from block_data import Bank
from block_feedback import feedback
from block_validation import validate


def save(path,data):
    work=path.with_suffix(path.suffix+'.partial')
    work.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    work.replace(path)


def save_model(path,data):
    tmp=path.with_suffix('.partial')
    torch.save(data,tmp)
    tmp.replace(path)


def source_id():
    parts=[*sorted((HERE/'src').glob('block_*.py')),
           Path(__file__),*[HERE/'src'/(s+'.py') for s in ('dynamic_policy','dynamic_codec',
             'reduced_roi','reduced_dynamic','reduced_delta','reduced_gain','reduced_proxy',
             'reduced_latent','edit_world','base','dynamic_cache','pack','policy_metrics')]]
    return {f.name:sha(f.read_bytes()) for f in parts}


def schedule(names,seed,epochs,rounds):
    # Give each image all depths over each complete cycle. Shuffle order per epoch.
    rng=random.Random(seed)
    labels=list(names)
    rng.shuffle(labels)
    phase={n:i%rounds for i,n in enumerate(labels)}
    result=[]
    for epoch in range(epochs):
        rng.shuffle(labels)
        result.append([(name,(phase[name]+epoch)%rounds,rng.randrange(1,2**31)) for name in labels])
    return result


def to_record(name,requested,seed,path,result,start):
    outputs=result['outcomes']
    raw=lambda x:x.detach().cpu().tolist()
    return dict(name=name,requested=requested,depth=path.depth,seed=seed,steps=raw(path.counts),
            real_states=result['scored'],reached=raw(path.reached),quality=raw(result['quality']),
            returned=raw(result['delivered']),rewards=raw(result['rewards']),
            rtg=raw(result['rtg']),advantages=raw(result['advantages']),
            selected=raw(path.selected),bytes_L=len(start.scene.packet),
            bytes_sent=[len(r.sent) for r in outputs],bytes_trial=[len(r.trial) for r in outputs],
            L_sha=sha(start.scene.packet),sent_sha=[sha(r.sent) for r in outputs],
            trials_distinct=len({r.trial for r in outputs if r.trial}),
            reason=[r.reason for r in outputs],reconciliation=float(result['residual']),
            trials=sum(bool(r.trial) for r in outputs),planned=raw(path.counts[:,:,0].sum(0)),
            drift=raw(result['drift'].sum(1)),delta_drift=raw(result['delta_drift'].sum(1)),
            pre_delivery=raw(result['before']))


def train(a):
    if a.arm not in ARMS or a.batch<1 or a.group<2 or a.epochs<1:
        raise ValueError('Invalid arm or schedule')
    if a.run in ARMS:
        assert a.run==a.arm and not a.one
    assert a.run!='B1' or a.one
    assert a.run!='B3' or (not a.one and a.supervised)
    assert a.supervised==(a.run=='B3')
    if a.resume:
        assert a.out.is_dir()
    else:
        a.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(a.seed)
    bank=Bank(a.config,one=a.one)
    train_names=bank.folds['fit'][:a.fit_limit]
    dev=bank.folds['hold'][:a.dev_limit]
    assert set(train_names).isdisjoint(dev)
    schedule_all=schedule(train_names,a.seed,a.epochs,bank.sampler.rounds)
    meta=dict(run=a.run,arm=a.arm,method=ARMS[a.arm][0],gamma=ARMS[a.arm][1],
              seed=a.seed,epochs=a.epochs,group=a.group,batch=a.batch,lr=a.lr,
              block=bank.sampler.period,one=a.one,supervised=a.supervised,
              temperature=1.,passes=2,clip=.2,weight_decay=0.,kl_penalty=0.,
              reward_weights=[.7,.3],sse_epsilon=1.,standardization_floor=1e-6,
              planned=train_names,hold=dev,val=bank.folds['val'],
              test_name_digest=sha(json.dumps(bank.folds['test']).encode()),
              schedule_digest=sha(json.dumps(schedule_all).encode()),job=bank.job,
              frozen=json.loads(a.config.read_text()),sources=source_id(),
              device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    f=a.out/'config.json'
    if a.resume:
        assert json.loads(f.read_text())==meta
    else:
        save(f,meta)
    opt=torch.optim.AdamW(bank.trainable(),lr=a.lr,weight_decay=0.)
    teacher=None
    if a.supervised:
        from block_auxiliary import Auxiliary
        teacher=Auxiliary(bank)
    history=[]
    best=-math.inf
    begin=0
    if a.resume:
        state=torch.load(a.out/'resume.pt',weights_only=True,map_location=DEVICE)
        bank.actor.load_state_dict(state['actor'])
        opt.load_state_dict(state['optimizer'])
        if teacher:
            teacher.restore(state['auxiliary'])
        history=state['history']
        best=max(r['validation']['gain'] for r in history)
        begin=history[-1]['epoch']+1
    generator=torch.Generator(device=DEVICE)
    tic=monotonic()
    name_count=len(train_names)
    print('START',a.run,a.arm,begin,'group',a.group,'fit',name_count,'hold',len(dev),
          '1-call' if a.one else 'zero-call',flush=True)
    for ep in range(begin,a.epochs+1):
        tick=monotonic()
        logs=[]
        updates=[]
        empty=[]
        if ep:
            samples=[]
            adv=[]
            out=a.out/f'groups-{ep:02d}.jsonl'
            with out.with_suffix('.partial').open('w') as log:
                if teacher:
                    teacher.start_epoch()
                for j,(name,requested,seed) in enumerate(schedule_all[ep-1]):
                    start,truth=bank.get(name)
                    if start is None:
                        empty.append(name)
                    else:
                        generator.manual_seed(seed)
                        calls=[]
                        hook=bank.net.g_s.register_forward_hook(lambda *_:calls.append(1))
                        try:
                            path=bank.sampler.rollout(bank.actor,start,requested,a.group,generator)
                        finally:
                            hook.remove()
                        if calls:
                            raise RuntimeError('Intermediate synthesis leaked into actor sampling')
                        result=feedback(bank.net,bank.coder,start,path,truth,a.arm,collect=teacher)
                        samples.append(path.sample)
                        adv.append(result['advantages'])
                        row=to_record(name,requested,seed,path,result,start)
                        log.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
                        logs.append(row)
                        del result,path
                    if len(samples)==a.batch or (j==name_count-1 and samples):
                        info=optimize(bank.actor,bank.reference,opt,samples,adv)
                        updates.append(info)
                        adv.clear()
                        samples.clear()
                    if j==0 or (j+1)%40==0 or j==name_count-1:
                        log.flush()
                        wall=monotonic()-tick
                        print(a.run,'epoch',ep,j+1,name_count,round(wall,1),'s',
                              round(wall/(j+1),3),'s/group','KL',round(updates[-1]['kl_to_frozen'],6) if updates else '-',
                              'GPU',round(torch.cuda.max_memory_allocated()/2**20),'MB',flush=True)
            out.with_suffix('.partial').replace(out)
            save(a.out/f'updates-{ep:02d}.json',updates)
            assert all(v.grad is None for mod in (bank.reference,bank.net,bank.templates[2])
                       for v in mod.parameters())
            assert all(v.grad is None for v in bank.delta.parameters())
            if teacher:
                teacher.end_epoch(ep,a.out)
        train_seconds=monotonic()-tick
        rows,metrics=validate(bank,dev,a.run)
        save(a.out/f'hold-{ep:02d}.json',rows)
        ck=a.out/f'actor-{ep:02d}.pt'
        save_model(ck,bank.actor.state_dict())
        record=dict(epoch=ep,validation=metrics,train_seconds=train_seconds,
                    epoch_seconds=monotonic()-tick,elapsed_s=monotonic()-tic,skipped=empty,
                    checkpoint=ck.name,digest=sha(ck.read_bytes()),groups=len(logs),updates=len(updates))
        if teacher:
            aux=a.out/f'delta-{ep:02d}.pt'
            save_model(aux,dict(kind='delta',state=bank.delta.state_dict()))
            record.update(delta=aux.name,delta_sha256=sha(aux.read_bytes()))
        if ep:
            record.update(real_states=sum(r['real_states'] for r in logs),
                trial_files=sum(r['trials'] for r in logs),
                corrected_to_prior=sum(r['requested']!=r['depth'] for r in logs),
                depths=dict(sorted(Counter(str(r['depth']) for r in logs).items())),
                group_return=mean(mean(r['returned']) for r in logs),
                failures=sum(r['reason'].count('bytes') for r in logs),
                zero_advantage_groups=sum(max(map(abs,r['advantages']))<=1e-6 for r in logs),
                training={k:mean(u[k] for u in updates) for k in updates[0]})
        history.append(record)
        if metrics['gain']>best:
            best=metrics['gain']
            save(a.out/'best.json',record)
        save(a.out/'history.json',history)
        resume=dict(actor=bank.actor.state_dict(),optimizer=opt.state_dict(),history=history,
                    auxiliary=teacher.state() if teacher else None)
        save_model(a.out/'resume.pt',resume)
        print('HOLD',a.run,ep,'gain',round(metrics['gain'],6),'small',round(metrics['small_gain'],5),
              'best',round(best,6),'wall',round(record['epoch_seconds'],2),'s',flush=True)
    best_record=max(history,key=lambda r:r['validation']['gain'])
    assert json.loads((a.out/'best.json').read_text())==best_record
    print('DONE',a.run,best_record['epoch'],best,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--run',required=True)
    p.add_argument('--arm',choices=list(ARMS),required=True)
    p.add_argument('--one',action='store_true')
    p.add_argument('--supervised',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--fit-limit',type=int,default=583)
    p.add_argument('--dev-limit',type=int,default=64)
    p.add_argument('--group',type=int,default=8)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--seed',type=int,default=122809)
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--lr',type=float,default=1.e-5)
    train(p.parse_args())
