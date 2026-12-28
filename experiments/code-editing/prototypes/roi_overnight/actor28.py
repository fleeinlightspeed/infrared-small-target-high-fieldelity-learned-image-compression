"""Random-start DAgger with a fixed 4:1 demonstration to relabelled exposure ratio."""
import argparse
import hashlib
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace
import torch

from shared28 import (BASE,CACHE,SOFT,EPOCHS,bind,read,save,load,split80,fix_precision,
                      stamp,write,digest)
from protocol28 import ARMS,ARCH,DEMO,EXTRA,PER_EPOCH,assert_manifest,round_dir,source
from markov import build
from fit import losses
from targets import read_split
from states import batches,initial_states,read_visited,merge
from pack_labels import run as pack_labels

MAPS=Path('overnight-1227/impulse/impulses16.pt')
LR=.005
BATCH=24
SHARE=4


def parameter_hash(model):
    h=hashlib.sha256()
    for k,v in model.named_parameters():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def exposure(slots,seed):
    """Use every demonstration once plus uniform visits from all rounds."""
    total=sum(map(len,slots))
    rng=random.Random(seed)
    pool=range(DEMO,total)
    chosen=rng.sample(pool,min(EXTRA,len(pool)))
    if len(chosen)<EXTRA:
        chosen+=rng.choices(pool,k=EXTRA-len(chosen))
    assert len(chosen)==EXTRA
    # Each visit is assigned to exactly one image by merge(). Keep duplicates
    # only if the full set of visits is smaller than a single epoch's quota.
    counts={}
    for x in chosen:
        counts[x]=counts.get(x,0)+1
    selected=[[x for x in group if x<DEMO]+
              [x for x in group if x>=DEMO for _ in range(counts.get(x,0))] for group in slots]
    assert sum(map(len,selected))==PER_EPOCH
    return selected,chosen


def run(arm,i,device='cuda',*,paired_output=None):
    fix_precision()
    donor=round_dir(arm,i)
    root=donor if paired_output is None else paired_output
    root.mkdir(exist_ok=True,parents=True)
    paired=paired_output is not None
    if paired:
        assert arm=='M' and root!=donor and (donor/'action.done.json').exists()
    dirs=[round_dir(arm,j)/'visits' for j in range(1,i+1)]
    checks=[assert_manifest(arm,j) for j in range(1,i+1)]
    if not (root/'labels.pt').exists():
        pack_labels(dirs[-1],root/'labels.part')
        (root/'labels.part').replace(root/'labels.pt')
    out=root/'action'
    out.mkdir(exist_ok=True,parents=True)
    stamp('READING',root.name)
    training,names,lens=read_split(CACHE,SOFT,'fit',device)
    assert names==split80()[0] and len(names)==563 and sum(lens)==DEMO
    demos=initial_states(training,lens)
    visited=[read_visited(f,'fit',CACHE,names,device,include_initial=True) for f in dirs]
    records,slots=merge([demos,*visited])
    sizes=[s['totals']['fit']['selected'] for s in checks]
    assert len(records['t'])==DEMO+sum(sizes) and len(slots)==563
    assert sorted(x for group in slots for x in group)==list(range(DEMO+sum(sizes)))
    seed=20300+i
    torch.manual_seed(seed)
    model=build(ARCH)
    model.seed_kernel(MAPS)
    if paired:
        from markov import from_checkpoint
        model.load_state_dict(from_checkpoint(source(arm,i)).base.state_dict(),strict=True)
    assert model.kernel.equal(load(BASE/'stop/chosen.pt')['weights']['base.kernel'])
    init_hash=parameter_hash(model)
    model=model.to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.001)
    config=dict(arm=root.name[0],round=i,seed=seed,lr=LR,batch=BATCH,share=SHARE,arch=ARCH,epochs=EPOCHS,
                start=digest(source(arm,i)) if paired else None,
                init_trainable_sha=init_hash,action_script=digest(__file__),
                rollout_student=digest(source(arm,i)),kernel_source=digest(MAPS),
                visits=[v['manifest'] for v in checks],visit_sizes=sizes,
                names=names,demos=DEMO,aggregated=sum(sizes),student_per_epoch=EXTRA,
                total_per_epoch=PER_EPOCH,ratio=EXTRA/PER_EPOCH,
                parameters=sum(x.numel() for x in model.parameters() if x.requires_grad),
                temperature=2.,mass=1.)
    assert config['parameters']==1995
    bind(out/'config.json',config)
    cfg=SimpleNamespace(temperature=config['temperature'],mass=config['mass'])
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    stamp('PAIRED_START' if paired else 'RANDOM_START',root.name,seed,init_hash,DEMO,EXTRA,'pool',sum(sizes))
    for e in range(EPOCHS+1):
        f=out/f'epoch_{e:03d}.pt'
        receipt=f.with_suffix('.json')
        if receipt.exists():
            assert digest(f)==read(receipt)['sha']
            if e<EPOCHS and (out/f'epoch_{e+1:03d}.json').exists():
                continue
            pt=load(f)
            assert pt['epoch']==e and pt['arch']==ARCH
            model.load_state_dict(pt['weights'])
            opt.load_state_dict(pt['optimizer'])
            stamp('RESUME',root.name,e)
            continue
        start=time.monotonic()
        model.train()
        stats=dict(epoch=e,seen=0,steps=0,hash=init_hash)
        chosen=[]
        if e:
            lr=LR*(.12+.88*.5*(1+math.cos(math.pi*(e-1)/EPOCHS)))
            for group in opt.param_groups:
                group['lr']=lr
            row_seed=1000*seed+e
            selected,chosen=exposure(slots,row_seed)
            log=[]
            actual=[]
            for b in batches(selected,None,BATCH,SHARE,random.Random(row_seed+1000000)):
                actual.extend(b[2])
                opt.zero_grad(set_to_none=True)
                loss,totals=losses(model,training,records,b,cfg)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                log.append(totals)
            assert sorted(actual)==list(range(DEMO))+sorted(chosen)
            if paired:
                reference=load(donor/'action'/f.name)
                assert chosen==reference['visit_indices'] and len(log)==reference['stats']['steps']
                assert lr==reference['stats']['lr']
            tl,hn,n=torch.stack(log).sum(0).tolist()
            assert int(n)==PER_EPOCH and math.isfinite(tl+hn)
            freq=[sum(DEMO+sum(sizes[:j])<=x<DEMO+sum(sizes[:j+1]) for x in chosen)
                  for j in range(i)]
            idx=torch.tensor(chosen,device=device)
            stats.update(seen=int(n),steps=len(log),lr=lr,train_loss=tl/n,train_nll=hn/n,
                         visit_seed=row_seed,distinct=len(set(chosen)),by_round=freq,
                         demos=DEMO,visits=EXTRA,late=int(records['t'][idx].ge(16).sum()),
                         stops=int(records['stop'][idx].sum()),hash=parameter_hash(model))
        peak=torch.cuda.max_memory_allocated()/2**20 if device.startswith('cuda') else 0
        stats.update(peak_mib=round(peak),seconds=round(time.monotonic()-start,3))
        save(f,dict(arch=ARCH,epoch=e,weights=model.state_dict(),optimizer=opt.state_dict(),
                    stats=stats,visit_indices=chosen))
        write(receipt,dict(stats,sha=digest(f)))
        stamp('ACTION',root.name,e,stats['steps'],stats.get('train_nll'),stats['seconds'],
              's',stats['peak_mib'],'MiB')
    bind(root/'action.done.json',dict(epochs=EPOCHS,init=init_hash,
         hashes=[digest(out/f'epoch_{e:03d}.pt') for e in range(EPOCHS+1)]))
    stamp('TRAINED',root.name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=list(ARMS))
    p.add_argument('round',type=int)
    a=p.parse_args()
    run(a.arm,a.round)
