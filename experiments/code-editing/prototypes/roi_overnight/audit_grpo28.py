"""Independent CPU arithmetic and provenance checks on actual GRPO trajectories."""
import math
from pathlib import Path
import random

import torch

from shared28 import read,write,load,digest,stamp,P_SHA
from audit28 import verify_validation,tested,policy_path
from measure_fraction import write_csv


def normalize(x,ok,floor):
    counts=ok.sum(2,keepdim=True).clamp_min(1)
    mean=(x*ok).sum(2,keepdim=True)/counts
    diff=ok*(x-mean)
    sigma=((diff**2).sum(2,keepdim=True)/counts).sqrt()
    return diff/sigma.clamp_min(floor)


def audit_batch(a,config):
    v=a['metrics'].double()
    r=config['reward']
    opts=config['options']
    choice=a['actions'].long()
    t,m=choice.shape
    g=opts['group']
    b=len(a['indices'])
    assert m==g*b and len(a['packets'])==m
    assert (choice.ge(-1)&choice.lt(163840)).all()
    length=(choice>=0).sum(0)
    assert torch.equal(length,a['lengths']) and v.shape==(t+1,m,4)
    moves=torch.arange(t)[:,None]<length[None]
    valid=torch.arange(t)[:,None]<=length[None]
    assert torch.equal(valid,a['valid']) and torch.equal(moves,choice>=0)
    assert a['old_logp'].isfinite().all() and a['old_logp'].max()<=1.e-3
    assert len(a['passes'])==opts['passes']
    assert a['passes'][0]['max_log_ratio']<=.02
    for j,packet in enumerate(a['packets']):
        seen=choice[:,j][moves[:,j]]//2
        assert len(seen.unique())==int(length[j])
        assert packet['name']==config['fit'][a['indices'][j//g]]
        assert packet['delta']==packet['trial']-packet['base']
        if not len(seen):
            assert packet['delta']==0
    assert v.isfinite().all() and (v[:,:,:3]>=0).all()
    assert torch.equal(v[0].view(b,g,4),v[0,::g,None,:].expand(b,g,4))
    assert not (v[1:]-v[:-1])[~moves].count_nonzero()
    # Recalculate in double precision with a different algebraic expression.
    initial=v[0,:,:3]+1.
    current=v[:,:,:3]+1.
    d_log=10*torch.log10(initial/current)
    d_lin=(1-current/initial)*10/math.log(10)
    d=d_lin if r['quality']=='linear' else d_log
    q=r['gt']*d[:,:,0]+(1-r['gt'])*d[:,:,1]
    q-=r['background']*torch.clamp(-d_log[:,:,2]-r['allowance'],min=0.)
    rate=(v[:,:,3]-v[0,:,3]).clamp_min(-r['reserve'])
    cost=r['rate']*rate
    edits=moves.double().cumsum(0)
    phi=q[1:]-cost[1:]-r['edit']*edits
    reward=torch.diff(torch.cat((torch.zeros_like(phi[:1]),phi)),dim=0)
    extra=torch.tensor([x['delta'] for x in a['packets']]).double()
    terminal=q[-1]*(extra<=0)-r['oversize']*extra.clamp(min=0,max=4)-r['edit']*length.double()
    assert torch.allclose(a['total'].double(),terminal,atol=3.e-4,rtol=1.e-4)
    assert torch.allclose(a['reward'].double(),reward,atol=4.e-4,rtol=1.e-4)
    assert (a['reward'][~moves]==0).all()
    assert torch.allclose(a['reward'].double().sum(0),phi[-1],atol=4.e-4,rtol=1.e-4)
    # Use recorded FP32 rewards here to isolate the credit-assignment check.
    stopvalid=valid.view(t,b,g)
    local=normalize(a['reward'].view(t,b,g).double(),stopvalid,r['min_step_sd'])
    z=a['total'].reshape(1,b,g).double()
    ends=normalize(z,torch.ones_like(z,dtype=torch.bool),r['min_terminal_sd'])
    scale=(v[0,::g,0]/150.).clamp(.1,6.).pow(r['image_weight'])
    offset=torch.arange(t)[None,:]-torch.arange(t)[:,None]
    discount=r['discount']**offset.double().clamp_min(0)*(offset>=0)
    numerator=(discount@local.view(t,m)).view(t,b,g)
    denom=(discount.square()@valid.double()).view(t,b,g).clamp_min(1).sqrt()
    adv=(r['process']*numerator/denom+(1-r['process'])*ends)*scale[None,:,None]
    adv=(adv*stopvalid).view(t,m)
    assert torch.allclose(adv,a['advantage'].double(),atol=1.e-4,rtol=1.e-4)
    return dict(edits=int(length.sum()),decisions=int(valid.sum()),long=int((length>=16).sum()),
                early=int((length==0).sum()),fallback=int((extra>0).sum()),paths=m,images=b,
                saved=int(-extra.clamp_max(0).sum()),late=int((length-16).clamp_min(0).sum()))


def run(root,tags,output):
    grpo=root/'grpo'
    initial=read(root/'rl_seed.json')
    winner=max(initial['choices'],key=lambda v:v['score'])
    assert initial['seed']==winner
    for item in initial['choices']:
        d=root/item['group']
        meta=read(d/'selection.json')
        assert item['proof']==digest(d/'selection.json') and item['sha']==meta['best_sha']
        assert item['score']==meta['stats'][item['epoch']-1]['gain']
    seedfile=policy_path(root/winner['group'],winner['epoch'])
    assert digest(seedfile)==winner['sha']
    kernel=load(seedfile)['weights']['base.kernel']
    records=[]
    baseline=read(root/'val_P.json')['rows']
    for tag in tags:
        folder=grpo/tag
        cfg=read(folder/'config.json')
        assert cfg['kl_penalty']==0 and cfg['seed_lock']==digest(root/'rl_seed.json')
        assert set(cfg['fit']).isdisjoint(cfg['validation']) and len(cfg['fit'])==563
        assert cfg['validation']==[v['name'] for v in baseline]
        if cfg['start']=='best':
            assert cfg['source_sha']==winner['sha']
        elif cfg['start']=='P':
            assert cfg['source_sha']==P_SHA
        else:
            t,b=cfg['start'].split('/')
            assert cfg['source_sha']==digest(grpo/t/f'block_{int(b):04d}.pt')
        seen={}
        for i,f in enumerate(sorted(folder.glob('validation_*.json')),1):
            doc=read(f)
            ck=folder/f'block_{i:04d}.pt'
            tf=folder/f'trace_{i:04d}.pt'
            assert digest(ck)==doc['sha'] and digest(tf)==doc['trace_sha']
            assert kernel.equal(load(ck)['weights']['base.kernel'])
            trace=load(tf)
            assert trace['block']==i and trace['epoch']==doc['epoch']
            decoded=[]
            for a in trace['audits']:
                e=a['epoch']
                assert a['seed']==cfg['seed']+100000*e+a['update']-1
                seen.setdefault(e,[]).extend(a['indices'])
                decoded.append(audit_batch(a,cfg))
            details={k:sum(d[k] for d in decoded) for k in decoded[0]}
            for k in ('edits','decisions','fallback','paths','images'):
                assert details[k]==doc['train'][k]
            g=verify_validation(doc['rows'],baseline)
            assert abs(g-doc['stats']['gain'])<1.e-8
            records.append(dict(trial=tag,block=i,epoch=e,updates=len(decoded),validation_db=g,
                           train_reward=doc['train']['reward'],clip_fraction=doc['train']['avg_clipped'],
                           val_delta_bytes=doc['stats']['delta_bytes'],val_reverted=doc['stats']['fallback'],
                           val_sent_edits=doc['stats']['mean_edits'],peak=doc['peak_mib'],**details))
        for epoch,ids in seen.items():
            all_images=list(range(563))
            random.Random(cfg['seed']+epoch).shuffle(all_images)
            if epoch<max(seen):
                assert ids==all_images
            assert ids==all_images[:len(ids)]
        stamp('GRPO_TRACE_OK',tag,len(seen),sum(map(len,seen.values())))
    output.mkdir(exist_ok=True,parents=True)
    write_csv(output/'training_grpo.csv',records)
    if (grpo/'selection.json').exists():
        lock=read(grpo/'selection.json')
        top=max(records,key=lambda v:v['validation_db'])
        assert abs(lock['best']['gain']-top['validation_db'])<1.e-8
        assert lock['seed']==winner['sha']
    if (grpo/'test.done.json').exists():
        test,stats=tested(grpo,root/'reference/previous_test.json',rl=True)
        chosen=read(root/winner['group']/'test/rows.json')
        assert [r['sha'] for r in chosen if r['method']=='Best_32']==[r['sha'] for r in test['Imit_32']]
    return records
