"""One from-scratch arm at a time. No teacher, validation-based selection or warm start."""
from pathlib import Path
import argparse,hashlib,json,random,time,sys
from dataclasses import asdict
import torch
from train_direct import digest,inputs
from dynamic_policy import DynamicActor
from dynamic_train import collect,update
from edit_world import stack_data,subset
from response_train import Reward
from full_policy import FullActor,sample,update_full

ROOT=Path('strategy-1230')
OLD=Path('serial-1229')
ARMS={'E2':(48,False,True),'E3W':(96,False,False),'E3D':(48,True,False),'E3DW':(96,True,False)}

def sig(actor):
    h=hashlib.sha256()
    for k,v in actor.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def load(bank,expected):
    meta=json.loads((bank/'config.json').read_text())
    names=meta['fit']
    assert names==expected and len(set(names))==len(names) and not set(names)&set(meta['hold'])
    hashes=json.loads((bank/'hashes.json').read_text())
    for name in names:
        rel='train/'+Path(name).stem+'.pt'
        assert digest(bank/rel)==hashes[rel]
    data=stack_data(bank/'train',names,'cuda')
    assert all(x.isfinite().all() for x in data.values())
    return names,data
def data_for(joint):
    old=OLD/'clean_cache'
    assert digest(old/'hashes.json')==json.loads((ROOT/'contexts.json').read_text())['bank']
    names,data=load(old,json.loads(Path('large/split.json').read_text())['train'][:583])
    banks=[digest(old/'hashes.json')]
    if joint:
        bank=ROOT/'additional'
        expected=json.loads((ROOT/'splits.json').read_text())['added']
        assert len(expected)==1023
        other,d2=load(bank,[k.replace('_train/','_') for k in expected])
        assert set(d2)==set(data) and set(names).isdisjoint(other)
        for k in data:
            assert data[k].dtype==d2[k].dtype and data[k].shape[1:]==d2[k].shape[1:],k
        data={k:torch.cat([v,d2[k]],0) for k,v in data.items()}
        names=names+other
        banks.append(digest(bank/'hashes.json'))
    assert len(names)==(1606 if joint else 583)
    return names,data,banks

def train(arm,out):
    width,joint,full=ARMS[arm]
    seed=1729
    assert __debug__ and torch.cuda.is_available()
    torch.set_num_threads(2)
    start=time.monotonic()
    names,data,banks=data_for(joint)
    order_path=OLD/'runs/M07/fit/orders.json'
    original=json.loads(order_path.read_text())
    order=[row for epoch in original for row in epoch]
    assert len(order)==1687
    torch.manual_seed(seed)
    actor=(FullActor if full else DynamicActor)(width=width).cuda().train()
    for h in actor.slope,actor.stop_slope:
        torch.nn.init.zeros_(h.weight);torch.nn.init.zeros_(h.bias)
    if width==48:
        assert sig(actor)=='c8d6582d3558918276f8173292880f73f6e3385a3b111aff9cd372797bef1320'
    opt=torch.optim.AdamW(actor.parameters(),lr=.00025,weight_decay=.01)
    reward=Reward(linear_mix=1.)
    shuffle=torch.Generator(device='cuda').manual_seed(seed)
    rng=random.Random(seed)
    torch.manual_seed(seed)
    out.mkdir(parents=True,exist_ok=False)
    cfg=dict(arm=arm,seed=seed,width=width,initial_tensor=sig(actor),parameters=sum(p.numel() for p in actor.parameters()),
             actor=actor.__class__.__name__,fit=len(names),names=names,updates=3374,torch=str(torch.__version__),
             device=torch.cuda.get_device_name(),banks=banks,schedule=digest(order_path),reward=asdict(reward),
             code={k:digest(Path(sys.modules[k].__file__)) for k in
                   ['__main__','full_policy','dynamic_policy','dynamic_train','edit_world','train_direct',
                    'response_train','response_policy']})
    (out/'config.json').write_text(json.dumps(cfg,indent=1))
    def save(i):
        p=out/f'epoch_{i:03d}.tmp'
        torch.save({k:v.detach().cpu() for k,v in actor.state_dict().items()},p)
        p.replace(p.with_suffix('.pt'))
    print('begin',arm,'inputs',len(names),'params',cfg['parameters'],'init',sig(actor),flush=True)
    save(0)
    remaining=torch.empty((0,),device='cuda',dtype=torch.long)
    seen=0
    counters=[0]*len(names)
    with (out/'batches.jsonl').open('x') as log:
        for k,(indices,d,steps) in enumerate(order):
            assert (d,steps)==(rng.choice((64,128,128)),rng.choice((16,16,32)))
            if len(remaining)<len(indices):
                # Preserve the exact baseline batch sizes. On a joint epoch boundary, avoid
                # drawing any image twice in the same batch by deferring it within the new cycle.
                perm=torch.randperm(len(names),generator=shuffle,device='cuda')
                if len(remaining):
                    repeated=torch.isin(perm,remaining)
                    perm=torch.cat([perm[~repeated],perm[repeated]])
                remaining=torch.cat([remaining,perm])
            ix=remaining[:len(indices)]
            remaining=remaining[len(indices):]
            ids=ix.tolist()
            assert len(ids)==len(set(ids))
            if not joint:assert ids==indices
            for x in ids:counters[x]+=1
            seen+=len(ids)
            obs,target,real=inputs(subset(data,ix),d)
            weights=(target.initial[:,0]/150).clamp(.1,6)**.5
            if full:
                if k==0:
                    # Replay the old block policy once at the identical initial point.
                    # The first action must agree. Later decisions use different logits.
                    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                        base=DynamicActor().cuda()
                        base.load_state_dict(actor.state_dict())
                        ref=collect(base,obs,target,reward,steps,32,real,1.)
                        ref_hash=hashlib.sha256(ref.choice.cpu().numpy().tobytes()).hexdigest()
                        orig=json.loads((ROOT/'runs/E1/fit/batches/0001.json').read_text())
                        assert ref_hash==orig['actions_sha']
                b=sample(actor,obs,target,reward,steps,32,real)
                if k==0:
                    assert torch.equal(b.choice[0],ref.choice[0])
                    torch.testing.assert_close(b.old_logp[0],ref.old_logp[0],atol=2e-5,rtol=2e-5)
                    report=dict(baseline_sha=ref_hash,first_total=b.choice[0].numel(),
                                first_matches=int((b.choice[0]==ref.choice[0]).sum()),
                                later_differ=int((b.choice[1:]!=ref.choice[1:]).sum()))
                    (out/'initial_probe.json').write_text(json.dumps(report,indent=1))
                    print('first decision check',report,flush=True)
                    del ref,base
                stats=update_full(actor,opt,obs,b,weights,chunk=4,verify=k==0)
            else:
                b=collect(actor,obs,target,reward,steps,32,real,1.)
                stats=update(actor,opt,obs,b,discount=.9,weights=weights,passes=2)
            assert torch.isfinite(stats).all()
            row=dict(batch=k+1,updates=(k+1)*2,images=ids,direct=d,steps=steps,training=stats.tolist(),
                     actions_sha=hashlib.sha256(b.choice.cpu().numpy().tobytes()).hexdigest(),
                     peak_mib=torch.cuda.max_memory_allocated()/2**20,elapsed=time.monotonic()-start)
            del b
            if (k+1)%37==0 or k+1==len(order):
                n=(k//37)+1
                save(n)
                row.update(tensor_sha=sig(actor),sha=digest(out/f'epoch_{n:03d}.pt'))
                print(k+1,seen,'elapsed',round(row['elapsed'],1),'grad',round(stats[1].item(),3),
                      'edits',round(stats[3].item(),3),flush=True)
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
    assert max(counters)-min(counters)<=1 and sum(counters)==seen==45*583+22*16
    (out/'counts.json').write_text(json.dumps(counters))
    (out/'final.pt').write_bytes((out/'epoch_046.pt').read_bytes())
    print('done',arm,seen,digest(out/'final.pt'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',choices=tuple(ARMS),required=True)
    p.add_argument('--out',type=Path,required=True)
    train(**vars(p.parse_args()))
