"""One-stage training for the original dynamic student, with no teacher input or model selection.

Run from the FTIC experiment root with the project src/ on PYTHONPATH.
The existing response cache is a training asset. Ground-truth fields are used for rewards only.
"""
from pathlib import Path
import argparse, hashlib, json, random, time
import torch
from dynamic_policy import DynamicActor
from dynamic_train import collect, update
from edit_world import columns, field, observe, stack_data, subset
from response_train import Reward

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def inputs(data,direct):
    pool=int(data['feature'][0,:,10].eq(0).sum().item())
    ix=columns(data,direct,16,start=pool)
    estimated=dict(data,**{k:data['est_'+k] for k in ('gram','linear','rate','initial')})
    return observe(estimated,ix),field(data,ix,'gt_'),observe(data,ix)

def train(bank,out,seed,updates):
    if not __debug__ or not torch.cuda.is_available(): raise RuntimeError('CUDA and assertions are required')
    start=time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((bank/'config.json').read_text())
    files=json.loads((bank/'hashes.json').read_text())
    names=meta['fit']
    assert len(names)==len(set(names))==583 and set(names).isdisjoint(meta['hold'])
    for name in names:
        rel='train/'+Path(name).stem+'.pt'
        assert digest(bank/rel)==files[rel]
    data=stack_data(bank/'train',names,'cuda')
    actor=DynamicActor().cuda().train()
    for head in actor.slope,actor.stop_slope:
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
    opt=torch.optim.AdamW(actor.parameters(),lr=.00025,weight_decay=.01)
    reward=Reward(linear_mix=1.)
    rng=random.Random(seed)
    shuffle=torch.Generator(device='cuda').manual_seed(seed)
    torch.manual_seed(seed)
    n=epoch=0
    record=dict(seed=seed,updates=updates,fit=len(names),source=digest(Path(__file__)),
                bank=digest(bank/'hashes.json'),device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    (out/'config.json').write_text(json.dumps(record,indent=1))
    with (out/'progress.jsonl').open('x') as log:
        while n<updates:
            epoch+=1
            for ix in torch.randperm(len(names),generator=shuffle,device='cuda').split(16):
                d=rng.choice((64,128,128))
                steps=rng.choice((16,16,32))
                obs,target,real=inputs(subset(data,ix),d)
                batch=collect(actor,obs,target,reward,steps,32,real,1.)
                weight=(target.initial[:,0]/150).clamp(.1,6)**.5
                update(actor,opt,obs,batch,discount=.9,weights=weight,passes=2)
                del batch
                n+=2
                if n==updates: break
            tmp=out/f'epoch_{epoch:03d}.tmp'
            torch.save({k:v.detach().cpu() for k,v in actor.state_dict().items()},tmp)
            saved=tmp.with_suffix('.pt')
            tmp.replace(saved)
            row=dict(epoch=epoch,updates=n,seconds=round(time.monotonic()-start,3),sha=digest(saved))
            print(json.dumps(row),file=log,flush=True)
            if epoch%5==0 or n==updates:print(row,flush=True)
    assert n==updates
    (out/'final.pt').write_bytes(saved.read_bytes())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank',type=Path,default=Path('dynamic-1227/wide'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--updates',type=int,choices=[1036,3374],default=1036)
    train(**vars(p.parse_args()))

