"""Finite GRPO trial. Checkpoint, trace and validate at every reporting block.

One permutation of the 563 fit images per epoch, with no dropped final batch.
Test results are unavailable here. The first trial must start from the locked
DAgger winner. The actor architecture and greedy inference are unchanged.
"""
import argparse
from dataclasses import asdict
import math
from pathlib import Path
import random
import time

import torch
from shared28 import (WORK,BASE,CAP,P_SHA,bind,read,digest,save,load,stamp,write,fix_precision,
                      from_checkpoint,split80)
from protocol28 import POLICY
from dev28 import DEVICE,Model,Validator,now
from lock28 import seed_path
from process28 import Terms
from rl_policy28 import Options,optimizer,update
from rl_env28 import TrainingEnvironment


def schedules(n,options,seed,blocks,block_size):
    epoch=0
    produced=0
    while produced<blocks:
        epoch+=1
        order=list(range(n))
        random.Random(seed+epoch).shuffle(order)
        batches=[order[i:i+options.images] for i in range(0,n,options.images)]
        for i in range(0,len(batches),block_size):
            if produced==blocks:
                break
            produced+=1
            yield produced,epoch,i,batches[i:i+block_size]


def summary(audits):
    rows=[r['stats'] for r in audits]
    total=lambda k:sum(row[k] for row in rows)
    sample_mean=lambda k:sum(row[k]*row['paths'] for row in rows)/total('paths')
    return dict(updates=len(rows),images=total('images'),paths=total('paths'),
                mean_steps=sample_mean('mean_steps'),gain_proxy=sample_mean('avg_q'),
                reward=sample_mean('avg_return'),edits=total('edits'),decisions=total('decisions'),
                unique=total('unique_states'),fallback=total('fallback'),
                avg_delta=sample_mean('mean_delta_bytes'),sent_bytes_delta=total('sent_bytes_delta'),
                policy_time=total('policy_time'),synthesis_time=total('synthesis_time'),
                packet_time=total('packet_time'),gradient_time=total('gradient_time'),
                avg_norm=sum(r['passes'][-1]['norm'] for r in audits)/len(audits),
                avg_clipped=sum(r['passes'][-1]['clipped'] for r in audits)/len(audits),
                replay_max=max(r['passes'][0]['max_log_ratio'] for r in audits))


def paths(d,i):
    return d/f'block_{i:04d}.pt',d/f'trace_{i:04d}.pt',d/f'validation_{i:04d}.json'


def get_start(arg):
    if arg=='best':
        return seed_path()
    if arg=='P':
        file=BASE/'stop/chosen.pt'
        assert digest(file)==P_SHA
        return file
    trial,b=arg.split('/')
    assert trial.isalnum()
    folder=WORK/'grpo'/trial
    f,_,rec=paths(folder,int(b))
    assert read(rec)['sha']==digest(f)
    return f


def run(args,cfg,terms):
    fix_precision()
    assert args.trial.isalnum() and args.blocks>0 and args.block_size>0
    seed_path()  # Refuse to run before the DAgger selection has been fixed.
    assert not (WORK/'grpo/selection.json').exists()
    if not list((WORK/'grpo').glob('*/validation_*.json')):
        assert args.start=='best'
    src=get_start(args.start)
    trial=WORK/'grpo'/args.trial
    trial.mkdir(exist_ok=True,parents=True)
    fit,valid=split80()
    specs=dict(options=asdict(cfg),reward=asdict(terms),block_size=args.block_size,seed=args.seed,
               teacher=None,reference=None,kl_penalty=0,decoder='FTIC-L',test_access=False,
               start=args.start,source_sha=digest(src),seed_lock=digest(WORK/'rl_seed.json'),
               fit=fit,validation=valid,calibration='same fixed kernel as initial student',
               code={p:digest(Path(__file__).with_name(p)) for p in
                     ('process28.py','rl_env28.py','rl_policy28.py','train_grpo28.py','dev28.py')})
    bind(trial/'config.json',specs)
    stamp('GRPO_START',args.trial,args.start,digest(src),cfg,terms)
    model=Model('L')
    validator=Validator(model)
    env=TrainingEnvironment(model)
    assert all(not p.requires_grad for p in model.net.parameters())
    completed=0
    while paths(trial,completed+1)[2].exists():
        completed+=1
        f,tr,v=paths(trial,completed)
        doc=read(v)
        assert doc['sha']==digest(f) and doc['trace_sha']==digest(tr)
    init=paths(trial,completed)[0] if completed else src
    policy=from_checkpoint(init,DEVICE).eval()
    opt=optimizer(policy,cfg)
    if completed:
        opt.load_state_dict(load(init)['optimizer'])
    stamp('GRPO_PARAMETERS',sum(v.numel() for v in policy.parameters() if v.requires_grad),
          'resume',completed)
    if not (trial/'initial.json').exists():
        result=validator.evaluate(policy,tag=args.trial+'Start')
        assert not completed
        if args.start=='best':
            s=read(WORK/'rl_seed.json')['seed']
            old=read(WORK/s['group']/'epochs'/('epoch_%03d.json'%s['epoch']))
            assert result['stats']==old['stats']
            assert [r['sha'] for r in result['rows']]==[r['sha'] for r in old['rows']]
        write(trial/'initial.json',result)
        stamp('GRPO_BASE',args.trial,result['stats']['gain'])
    initial_weights=load(src)['weights']
    torch.cuda.reset_peak_memory_stats()
    for b,epoch,offset,pack in schedules(len(fit),cfg,args.seed,args.blocks,args.block_size):
        if b<=completed:
            continue
        start=now()
        audits=[]
        for step,ids in enumerate(pack):
            seed=args.seed+100000*epoch+offset+step
            torch.manual_seed(seed)
            inp,record,adv,log=env.collect_batch(policy,ids,cfg,terms)
            t=now()
            log['passes']=update(policy,opt,inp,record,adv,cfg)
            log['stats']['gradient_time']=now()-t
            log.update(seed=seed,epoch=epoch,update=offset+step+1)
            audits.append(log)
            del inp,record,adv
            if (step==0 and b==1) or (step+1)%8==0 or step+1==len(pack):
                partial=summary(audits)
                stamp('GRPO_STEP',args.trial,b,step+1,len(pack),'seconds %.2f'%(now()-start),
                      'edits %.2f'%partial['mean_steps'],'reward %.3f'%partial['reward'],
                      'clip %.3f'%partial['avg_clipped'],'fallback',partial['fallback'],
                      'peak',round(torch.cuda.max_memory_allocated()/2**20))
        stats=summary(audits)
        train_time=now()-start
        assert initial_weights['base.kernel'].equal(policy.base.kernel.detach().cpu())
        pf,tf,vf=paths(trial,b)
        save(pf,dict(arch=POLICY,epoch=epoch,block=b,weights=policy.state_dict(),
                     optimizer=opt.state_dict(),source=digest(src)))
        save(tf,dict(block=b,epoch=epoch,offset=offset,audits=audits))
        frozen=from_checkpoint(pf,DEVICE)
        result=validator.evaluate(frozen,tag=f'{args.trial}B{b:03d}')
        write(vf,dict(result,sha=digest(pf),trace_sha=digest(tf),train=stats,block=b,
                      epoch=epoch,train_seconds=train_time,peak_mib=round(torch.cuda.max_memory_allocated()/2**20)))
        s=result['stats']
        stamp('GRPO_VAL',args.trial,'block',b,'epoch',epoch,
              'gain %.6f'%s['gain'],'trial %.6f'%s['trial_gain'],'bits_guard',s['fallback'],
              'edits %.2f'%s['mean_edits'],'delta_B',s['delta_bytes'],'seconds %.1f'%(now()-start))
        del frozen
    stamp('GRPO_TRIAL_DONE',args.trial,args.blocks)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trial')
    p.add_argument('--start',default='best')
    p.add_argument('--seed',type=int,default=27101)
    p.add_argument('--blocks',type=int,required=True)
    p.add_argument('--block-size',type=int,default=32)
    for cls in (Options,Terms):
        for key,value in asdict(cls()).items():
            p.add_argument('--'+key.replace('_','-'),type=type(value),default=value)
    a=p.parse_args()
    cfg,terms=[c(**{k:getattr(a,k) for k in asdict(c())}) for c in (Options,Terms)]
    run(a,cfg,terms)
