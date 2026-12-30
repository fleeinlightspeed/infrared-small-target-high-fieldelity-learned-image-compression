"""Experiment 1. Identical to M07 through sampling. Only reward measurement changes."""
from pathlib import Path
import argparse, hashlib, json, random, time, sys
import torch
from contexts import BANK,ROOT,load_names
from real_reward import RealReward
from train_direct import inputs, digest
from dynamic_policy import DynamicActor
from dynamic_train import collect,update
from edit_world import stack_data,subset
from response_train import Reward
from dataclasses import asdict

def sig(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def dump(path,obj):
    p=path.with_suffix('.partial')
    p.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n')
    p.replace(path)
def save_epoch(actor,out,e):
    p=out/f'epoch_{e:03d}.tmp'
    torch.save({k:v.detach().cpu() for k,v in actor.state_dict().items()},p)
    p.replace(p.with_suffix('.pt'))
    return digest(p.with_suffix('.pt'))

def train(out,resume=False):
    assert __debug__ and torch.cuda.is_available()
    seed=1729
    torch.set_num_threads(2)
    begin=time.monotonic()
    names=load_names()
    orders=json.loads(Path('serial-1229/runs/M07/fit/orders.json').read_text())
    ref=json.loads(Path('serial-1229/runs/M07/fit/metrics.jsonl').read_text().splitlines()[0])
    assert len(orders)==47 and sum(map(len,orders))==1687
    assert len(names)==583
    data=stack_data(BANK/'train',names,'cuda')
    engine=RealReward(data)
    torch.manual_seed(seed)
    actor=DynamicActor().cuda().train()
    for h in (actor.slope,actor.stop_slope):
        torch.nn.init.zeros_(h.weight);torch.nn.init.zeros_(h.bias)
    assert sig(actor)==ref['tensor_sha']
    opt=torch.optim.AdamW(actor.parameters(),lr=.00025,weight_decay=.01)
    reward=Reward(linear_mix=1.)
    rng=random.Random(seed)
    shuffle=torch.Generator(device='cuda').manual_seed(seed)
    torch.manual_seed(seed)
    schedule=[]
    for e,rows in enumerate(orders[1:],1):
        perm=torch.randperm(len(names),generator=shuffle,device='cuda')
        for j,ix in enumerate(perm.split(16)):
            if len(schedule)==1687:break
            d=rng.choice((64,128,128))
            t=rng.choice((16,16,32))
            assert [ix.tolist(),d,t]==rows[j]
            schedule.append((e,j,ix,d,t))
    assert len(schedule)==1687
    config=dict(seed=seed,actor='DynamicActor',width=48,parameters=sum(p.numel() for p in actor.parameters()),
                updates=3374,fit=len(names),initial_tensor=sig(actor),device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),bank=digest(BANK/'hashes.json'),contexts=digest(ROOT/'contexts.json'),
                schedule=digest(Path('serial-1229/runs/M07/fit/orders.json')),reward=asdict(reward),
                loss='direct fp32 TCA + g_s joint SSE, estimated rates, no reward in observations',
                code={m:digest(Path(sys.modules[m].__file__)) for m in
                      ['__main__','contexts','real_reward','dynamic_train','dynamic_policy','train_direct',
                       'response_train','edit_world','response_policy','base','models.flic','models.tca']})
    start=0
    old_time=0.
    snapshot=out/'resume.pt'
    if not resume:
        out.mkdir(exist_ok=False,parents=True)
        dump(out/'config.json',config)
        save_epoch(actor,out,0)
        (out/'batches').mkdir()
    else:
        assert config==json.loads((out/'config.json').read_text())
        state=torch.load(snapshot,weights_only=True,map_location='cpu')
        actor.load_state_dict(state['actor']);opt.load_state_dict(state['opt'])
        torch.cuda.set_rng_state(state['rng'])
        torch.set_rng_state(state['cpu'])
        start=state['batch'];old_time=state['duration']
    print('ready',config['initial_tensor'],'nparams',config['parameters'],'next',start+1,flush=True)
    for k in range(start,len(schedule)):
        e,j,ix,d,steps=schedule[k]
        t0=time.monotonic()
        obs,gt,real=inputs(subset(data,ix),d)
        b=collect(actor,obs,gt,reward,steps,32,real,1.)
        snap=torch.cuda.get_rng_state()
        scored,diag=engine.score(b,ix.tolist(),gt,real,reward,d,check=(j==0 or k==start or k==2))
        assert torch.equal(snap,torch.cuda.get_rng_state())
        assert all(v is w for v,w in zip(b[:-1],scored[:-1]))
        weights=(gt.initial[:,0]/150).clamp(.1,6)**.5
        if k==0:
            dump(out/'first_verify.json',diag)
            print('initial measurement',diag['scalar_checks'],flush=True)
        stats=update(actor,opt,obs,scored,discount=.9,weights=weights,passes=2)
        assert torch.isfinite(stats).all()
        record=dict(batch=k+1,epoch=e,within=j+1,updates=2*(k+1),images=ix.tolist(),direct=d,
                    steps=steps,training=stats.tolist(),actions_sha=hashlib.sha256(b.choice.cpu().numpy().tobytes()).hexdigest(),
                    elapsed=old_time+time.monotonic()-begin,seconds=time.monotonic()-t0,
                    peak_mib=torch.cuda.max_memory_allocated()/2**20,**diag)
        del b,scored
        if j+1==len(orders[e]):
            record['sha']=save_epoch(actor,out,e)
            record['tensor_sha']=sig(actor)
        dump(out/'batches'/f'{k+1:04d}.json',record)
        tmp=out/'state.partial'
        torch.save(dict(actor=actor.state_dict(),opt=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                        cpu=torch.get_rng_state(),duration=record['elapsed'],batch=k+1),tmp)
        tmp.replace(snapshot)
        print(f"{k+1}/1687 epoch {e}.{j+1} updates {2*k+2} edits {diag['active']} fresh {diag['unique_new']} "
              f"sec {record['seconds']:.2f} total {record['elapsed']:.0f} grad {stats[1].item():.4g}",flush=True)
    (out/'final.pt').write_bytes((out/'epoch_046.pt').read_bytes())
    print('done',digest(out/'final.pt'),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    train(**vars(p.parse_args()))
