"""Isolated synchronized timing; identical data path, no parameter updates or selection."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from base import DEVICE,now,sha
from block_data import Bank
import block_feedback
import block_validation
from dynamic_cache import FrameCache
from train_block_grpo import schedule


@torch.no_grad()
def profile(a):
    assert DEVICE=='cuda' and a.fit<=583 and a.hold<=64
    bank=Bank(a.config)
    names=bank.folds['hold'][:a.hold]
    plan=schedule(bank.folds['fit'],122809,1,4)[0][:a.fit]
    gen=torch.Generator(device=DEVICE)
    for name,_,_ in plan:
        bank.get(name)
    original=block_feedback.deliver
    slices=FrameCache.encode
    original_check=block_validation.check_frame
    def timed(*args,**kw):
        begin=now()
        result=original(*args,**kw)
        row['delivery_s']=now()-begin
        return result
    def encode(self,q):
        begin=now()
        packet=slices(self,q)
        timers.append(now()-begin)
        return packet
    def verify(*args,**kw):
        stats={}
        result=original_check(*args,**kw,timings=stats)
        times.append(stats)
        return result
    def rollout(name,depth,seed):
        start,truth=bank.get(name)
        gen.manual_seed(seed)
        t=now()
        path=bank.sampler.rollout(bank.actor,start,depth,8,gen)
        t1=now()
        result=block_feedback.feedback(bank.net,bank.coder,start,path,truth,'A4')
        t2=now()
        row.update(name=name,depth=path.depth,rollout_s=t1-t,feedback_s=t2-t1,group_s=t2-t,
             states=result['scored'],file_candidates=sum(bool(o.trial) for o in result['outcomes']),
             unique_candidates=len({o.trial for o in result['outcomes'] if o.trial}),
             unmodified=sum(o.reason=='selection' for o in result['outcomes']))
    # Prime TCA and synthesis before starting the fit timer.
    row={}
    rollout(*plan[0])
    rollout(*plan[-1])
    records=[]
    with patch.object(block_feedback,'deliver',timed),patch.object(FrameCache,'encode',encode):
        for triplet in plan:
            timers=[]
            row={}
            rollout(*triplet)
            row.update(encode_s=sum(timers),encodes=len(timers))
            assert row['encodes']<=row['file_candidates'] and row['encode_s']<=row['delivery_s']
            assert row['delivery_s']<=row['feedback_s']
            records.append(row)
            if len(records)%8==0:
                print('fit',len(records),'/',a.fit,flush=True)
    # Warm cache with baseline verification exactly as in validation epoch 0.
    warmup,_=block_validation.validate(bank,names,'timing')
    print('development baseline primed',len(warmup),flush=True)
    times=[]
    timers=[]
    with patch.object(block_validation,'check_frame',verify),patch.object(FrameCache,'encode',encode):
        t=now()
        out,_=block_validation.validate(bank,names,'timing')
        duration=now()-t
    assert len(times)==len(out)==a.hold and len(timers)<=a.hold
    matched=sum(x['sha']==y['sha'] for x,y in zip(out,warmup))
    for item,row in zip(times,out):
        item.update(name=row['name'],sha=row['sha'],calls=row['calls'])
    result=dict(purpose='profile only, frozen A0, no updates',device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),source=sha(Path(__file__).read_bytes()),fit=records,
            hold=times,validation_s=duration,validation_encode=timers,repeat_matches=matched)
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'timing.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('fit',a.fit,'parents',sum(r['group_s'] for r in records),'s',
          'FLX1 encoding',sum(r['encode_s'] for r in records),'s')
    print('validation',duration,'s','decoded',sum(x['decode_seconds'] for x in times),'s',
          'extra check',sum(x['verify_seconds'] for x in times),'s','matches',matched,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--fit',type=int,default=64)
    p.add_argument('--hold',type=int,default=64)
    profile(p.parse_args())
